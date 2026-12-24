"""Frequency ranges with strong interference in a uGMRT scan, measured from the data.

Which ranges are bad differs from day to day and from baseline to baseline, so they are found per scan and
per baseline. The difference of the visibilities of two consecutive time slots contains the noise and the
interference but hardly any signal of the source, so this works without calibration."""
import multiprocessing

import numpy as np
from casacore.tables import table  # type: ignore
from scipy.ndimage import label, median_filter

from submods.meerkat_cal.solve import nthreads
from submods.runtime_utils import terminal_print

BIN_MHZ = 1.
# a sample is bad if the difference exceeds this many times the normal noise of its baseline and channel
SAMPLE_LIMIT = 5.
# a bin of a baseline is flagged if more than this fraction of its samples is bad ...
BASELINE_FRACTION = 0.2
# ... and a bin is flagged for all baselines if this fraction of the baselines is flagged in it
ARRAY_FRACTION = 0.4
# ... together with the bins next to it with at least this fraction, so that no strips of poor data are
# left between flagged ranges
GROW_FRACTION = 0.2
# the normal noise against frequency is smoothed over this fraction of the band, to bridge bad ranges
SHAPE_FRACTION = 0.35
MAX_PAIRS = 12


def noisy_bins(diff, binsize, allbaselines=True):
    """
    Bins with interference, from the visibility differences.

    Parameters
    ----------
    diff : numpy.ndarray
        Absolute differences (time pair, baseline, channel, hand), NaN where flagged.
    binsize : int
        Number of channels per bin (the last bin can be smaller).
    allbaselines : bool, optional
        See flag_noisy_ranges.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Flags per (baseline, bin), including the bins flagged for all baselines, and per bin whether
        it is flagged for all baselines.
    """
    nchan = diff.shape[2]
    starts = np.arange(0, nchan, binsize)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN baselines and channels
            # noise per baseline, bin and hand
            noise = np.stack([np.nanmedian(diff[:, :, s:s + binsize], axis=(0, 2)) for s in starts], axis=1)
            level = np.nanpercentile(noise, 30, axis=1, keepdims=True)
            # normal noise against frequency: from the quietest baselines, smooth over the band
            shape = np.nanpercentile(noise / level, 20, axis=0)
            for hand in range(shape.shape[1]):
                known = np.isfinite(shape[:, hand])
                if known.any():
                    line = np.interp(np.arange(len(starts)), np.flatnonzero(known), shape[known, hand])
                    size = max(3, int(SHAPE_FRACTION * len(starts))) | 1
                    shape[:, hand] = median_filter(line, size=size, mode='nearest')
            level = np.nanpercentile(noise / shape, 30, axis=1, keepdims=True)
            limit = SAMPLE_LIMIT * level * shape
            bad = np.zeros(noise.shape[:2], dtype=bool)
            for i, s in enumerate(starts):
                block = diff[:, :, s:s + binsize]
                count = np.isfinite(block).sum(axis=(0, 2))
                over = (block > limit[None, :, i, None]).sum(axis=(0, 2))
                bad[:, i] = (over > BASELINE_FRACTION * np.maximum(count, 1)).any(axis=1)
    if not allbaselines:
        return bad, np.zeros(len(starts), dtype=bool)
    used = np.isfinite(diff).any(axis=(0, 3))  # baseline, channel
    used = np.stack([used[:, s:s + binsize].any(axis=1) for s in starts], axis=1)
    fraction = (bad & used).sum(axis=0) / np.maximum(used.sum(axis=0), 1)
    groups, _ = label(fraction > GROW_FRACTION)
    array = (groups > 0) & np.isin(groups, groups[fraction > ARRAY_FRACTION])
    return bad | array, array


def visibility_differences(ms):
    """
    Absolute visibility differences between consecutive time slots, for up to MAX_PAIRS pairs of slots.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray, numpy.ndarray)
        Differences (pair, baseline, channel, 2 parallel hands; NaN where flagged), baseline number
        per baseline, and baseline number per row of the MS (-1 for autocorrelations).
    """
    with table(ms, ack=False) as t:
        time, ant1, ant2 = t.getcol('TIME'), t.getcol('ANTENNA1'), t.getcol('ANTENNA2')
        nant = int(max(ant1.max(), ant2.max())) + 1
        number = np.where(ant1 == ant2, -1, ant1.astype(int) * nant + ant2)
        baselines = np.unique(number[number >= 0])
        slots = np.unique(time)

        def read(slot):
            rows = np.flatnonzero(time == slots[slot])
            first, n = int(rows[0]), int(rows[-1] - rows[0]) + 1
            data = t.getcol('DATA', first, n)[rows - first][:, :, [0, -1]]
            data[t.getcol('FLAG', first, n)[rows - first][:, :, [0, -1]]] = np.nan
            cross = number[rows] >= 0
            cube = np.full((len(baselines),) + data.shape[1:], np.nan, dtype=np.complex64)
            cube[np.searchsorted(baselines, number[rows][cross])] = data[cross]
            return cube

        starts = np.unique(np.linspace(0, len(slots) - 2, min(MAX_PAIRS, len(slots) - 1)).astype(int))
        diff = np.stack([np.abs(read(s + 1) - read(s)) for s in starts])
    return diff, baselines, number


def flag_noisy_ranges(ms, chunk=5000, allbaselines=True):
    """
    Flag the frequency ranges with strong interference of a one-scan MS, per baseline and where many
    baselines are affected for all baselines.

    Parameters
    ----------
    ms : str
        Measurement Set of one scan, the FLAG column is changed in place.
    chunk : int, optional
        Number of rows written at once.
    allbaselines : bool, optional
        Flag ranges in which many baselines are affected for all baselines. That is for calibrators, where
        a few remaining baselines give poor solutions. With False only the affected baselines are flagged.

    Returns
    -------
    dict
        ranges: frequency ranges (MHz) flagged for all baselines; fraction: fraction of the
        baselines and frequencies flagged.
    """
    with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
        freqs, width = t.getcell('CHAN_FREQ', 0) / 1e6, abs(float(t.getcell('CHAN_WIDTH', 0)[0])) / 1e6
    binsize = max(1, int(round(BIN_MHZ / width)))
    diff, baselines, number = visibility_differences(ms)
    bad, array = noisy_bins(diff, binsize, allbaselines)
    channels = np.repeat(bad, binsize, axis=1)[:, :len(freqs)]
    with table(ms, ack=False, readonly=False) as t:
        for start in range(0, t.nrows(), chunk):
            n = min(chunk, t.nrows() - start)
            cross = number[start:start + n] >= 0
            flag = t.getcol('FLAG', start, n)
            flag[cross] |= channels[np.searchsorted(baselines, number[start:start + n][cross])][:, :, None]
            t.putcol('FLAG', flag, start, n)
    edges = np.flatnonzero(np.diff(np.r_[False, array, False].astype(int)))
    ranges = [(float(freqs[first * binsize] - width / 2),
               float(freqs[min(last * binsize, len(freqs)) - 1] + width / 2)) for first, last in zip(edges[::2], edges[1::2])]
    where = ', '.join(f'{lo:.1f}-{hi:.1f}' for lo, hi in ranges)
    terminal_print(f'{ms}: strong interference flagged: {100 * bad.mean():.1f}% of all baselines and frequencies'
                   + (f', all baselines at {where} MHz' if ranges else ''))
    return dict(ranges=ranges, fraction=float(bad.mean()))


# clip_calibrator: limits in units of the median residual (narrow) and of the model (broad)
NARROW_LIMIT = 6.
BROAD_LIMIT = 0.15
BROAD_MEDIANS = 5.
SMOOTH_CHANNELS = 32
BROAD_CHANNELS = 192
CLIP_WORKERS = 16


def _blocks(values, size):
    """Median over blocks of size channels of a (row, channel, hand) array, NaN for blocks without data."""
    nrow, nchan, nhand = values.shape
    padded = np.full((nrow, -(-nchan // size) * size, nhand), np.nan, dtype=values.dtype)
    padded[:, :nchan] = values
    return np.nanmedian(padded.reshape(nrow, -1, size, nhand), axis=2)


def _smooth(values, size=SMOOTH_CHANNELS):
    """Median per block of channels, interpolated linearly between the blocks: the slow frequency structure."""
    nchan = values.shape[1]
    median = _blocks(values, size)
    # fill blocks without data with the median of the row, they only matter next to flagged ranges
    fill = np.nanmedian(median, axis=1, keepdims=True)
    median = np.where(np.isfinite(median), median, fill)
    centre = np.clip((np.arange(nchan) - (size - 1) / 2) / size, 0, median.shape[1] - 1)
    low = np.minimum(centre.astype(int), max(median.shape[1] - 2, 0))
    high = np.minimum(low + 1, median.shape[1] - 1)
    weight = (centre - low)[None, :, None]
    return median[:, low] * (1 - weight) + median[:, high] * weight


def residual_outliers(residual, model, profile=None):
    """
    Bad samples in the residual of a calibrated bright source.

    Narrow outliers deviate from the slow frequency structure of the same baseline and time slot by
    more than NARROW_LIMIT times the typical deviation. Broad outliers are wide blocks of channels
    in which the residual is a large fraction of the model, and large compared with other baselines.
    The other sources in the field and the slow gain errors of a bright calibrator are neither, but
    they are well above the noise.

    Parameters
    ----------
    residual : numpy.ndarray
        Calibrated data minus model (row, channel, parallel hand), NaN where flagged.
    model : numpy.ndarray
        Model with the same shape.
    profile : numpy.ndarray or None, optional
        Typical deviation against frequency (channel, hand) relative to that of the row, from an
        earlier call. By default it is measured.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray, numpy.ndarray)
        Narrow and broad outliers, and the profile.
    """
    import warnings
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # rows and blocks without data
        real, imag = residual.real, residual.imag
        deviation = np.hypot(real - _smooth(real), imag - _smooth(imag))
        level = np.nanmedian(deviation, axis=1, keepdims=True)
        if profile is None:
            profile = np.nanmedian(deviation / level, axis=0)
            size = max(3, len(profile) // 9) | 1
            for hand in range(profile.shape[1]):
                known = np.isfinite(profile[:, hand])
                line = np.interp(np.arange(len(profile)), np.flatnonzero(known), profile[known, hand]) \
                    if known.any() else np.ones(len(profile))
                profile[:, hand] = median_filter(line, size=size, mode='nearest')
        narrow = deviation > NARROW_LIMIT * level * profile[None]
        ratio = _blocks(np.abs(residual), BROAD_CHANNELS) / _blocks(np.abs(model), BROAD_CHANNELS)
        limit = np.maximum(BROAD_LIMIT, BROAD_MEDIANS * np.nanmedian(ratio, axis=0, keepdims=True))
        broad = np.repeat(ratio > limit, BROAD_CHANNELS, axis=1)[:, :residual.shape[1]] & np.isfinite(real)
    return narrow, broad, profile


def _clip_chunk(residual, model, profile):
    """Samples to flag, and the number of unflagged, narrow, broad and flagged samples of either hand."""
    narrow, broad, _ = residual_outliers(residual, model, profile)
    new = (narrow | broad).any(axis=2)
    return new, [int(x.sum()) for x in (np.isfinite(residual).any(axis=2), narrow.any(axis=2), broad.any(axis=2), new)]


def clip_calibrator(ms, datacolumn='CORRECTED_DATA', modelcolumn='MODEL_DATA', chunk=3000):
    """
    Flag the outliers (see residual_outliers) of a calibrated calibrator scan, for all correlations.

    Returns
    -------
    dict
        Fraction of the unflagged samples (of either hand) that is a narrow or a broad outlier, and that is
        flagged: an outlier in one hand flags both.
    """
    def read(t, start, n, step=1):
        data, model, flag = (t.getcol(c, start, n, step)[:, :, [0, -1]] for c in (datacolumn, modelcolumn, 'FLAG'))
        flag |= (t.getcol('ANTENNA1', start, n, step) == t.getcol('ANTENNA2', start, n, step))[:, None, None]
        return np.where(flag, np.nan, data - model), model

    workers = min(CLIP_WORKERS, nthreads())
    total = np.zeros(4)
    # the tables are read and written here, only the statistics are done in other processes
    with multiprocessing.get_context('fork').Pool(workers) as pool, table(ms, ack=False, readonly=False) as t:
        nrow = t.nrows()
        step = max(1, nrow // chunk)
        profile = residual_outliers(*read(t, 0, nrow // step, step))[2]  # from rows spread over the scan
        starts = range(0, nrow, chunk)
        for first in range(0, len(starts), workers):  # a limited number of chunks in memory
            group = [(start, pool.apply_async(_clip_chunk, (*read(t, start, min(chunk, nrow - start)), profile)))
                     for start in starts[first:first + workers]]
            for start, task in group:
                new, counts = task.get()
                total += counts
                t.putcol('FLAG', t.getcol('FLAG', start, len(new)) | new[:, :, None], start, len(new))
    result = {name: float(n / max(total[0], 1)) for name, n in zip(('narrow', 'broad', 'flagged'), total[1:])}
    terminal_print(f"{ms}: {100 * result['flagged']:.2f}% of the data flagged as outliers ({100 * result['narrow']:.2f}% narrow, "
                   f"{100 * result['broad']:.2f}% broad)")
    return result
