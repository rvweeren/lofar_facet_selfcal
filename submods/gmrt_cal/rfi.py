"""Frequency ranges with strong interference in a uGMRT scan, measured from the data.

Which ranges are bad differs from day to day and from baseline to baseline, so they are found per scan and
per baseline. The difference of the visibilities of two consecutive time slots contains the noise and the
interference but hardly any signal of the source, so this works without calibration."""
import numpy as np
from casacore.tables import table  # type: ignore
from scipy.ndimage import label, median_filter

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


def noisy_bins(diff, binsize):
    """
    Bins with interference, from the visibility differences.

    Parameters
    ----------
    diff : numpy.ndarray
        Absolute differences (time pair, baseline, channel, hand), NaN where flagged.
    binsize : int
        Number of channels per bin (the last bin can be smaller).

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


def flag_noisy_ranges(ms, chunk=5000):
    """
    Flag the frequency ranges with strong interference of a one-scan MS, per baseline and where many
    baselines are affected for all baselines.

    Parameters
    ----------
    ms : str
        Measurement Set of one scan, the FLAG column is changed in place.
    chunk : int, optional
        Number of rows written at once.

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
    bad, array = noisy_bins(diff, binsize)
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
    terminal_print(f'{ms}: strong interference on all baselines flagged at '
                   + (', '.join(f'{lo:.1f}-{hi:.1f}' for lo, hi in ranges) + ' MHz' if ranges else 'no frequencies')
                   + f'; {100 * bad.mean():.1f}% of all baselines and frequencies')
    return dict(ranges=ranges, fraction=float(bad.mean()))
