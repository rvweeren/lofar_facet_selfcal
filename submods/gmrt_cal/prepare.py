"""Preparation of the uGMRT calibrator scans for --gmrtcal: split per scan, repair the metadata, find the
usable frequency range and the antennas without signal, and flag."""
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from casacore.tables import table  # type: ignore
from scipy.ndimage import median_filter

from submods.flagging import aoflagger_column
from submods.gmrt_cal.discover import warn
from submods.gmrt_cal.rfi import flag_noisy_ranges
from submods.meerkat_cal.prepare import flag_fraction, split_scan
from submods.meerkat_cal.solve import nthreads
from submods.runtime_utils import run, terminal_print
from submods.vla_cal.prepare import quack_slots

SUBMODPATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AOFLAGGER_STRATEGY = 'bandpass1GMRT_StokesI.lua'
# usable band: smoothed amplitude at least this fraction of the median over the band, without the
# outermost channels of the band
MIN_AMPLITUDE = 0.3
SMOOTH_MHZ = 5.
EDGE_FRACTION = 0.03
# the number of channels is a multiple of this, so that it can be averaged by the common factors
CHANNEL_MULTIPLE = 32
# range (MHz) used for bands 3 and 4 if the amplitudes are good in all of it. Observations on different days then have
# the same channels, and WSClean divides them into the same output channels. The edges are channel edges, and the
# number of channels a multiple of CHANNEL_MULTIPLE, for 2048 or more channels over 200 MHz.
STANDARD_RANGES = ((307.421875, 482.421875), (558.0078125, 723.6328125))
# an antenna has no signal if its phase coherence between consecutive time slots, or its amplitude, is
# below this fraction of the median antenna
MIN_COHERENCE = 0.5
MIN_ANTENNA_AMPLITUDE = 0.2
# below this median coherence the source is too weak to judge the antennas on
MIN_MEDIAN_COHERENCE = 0.3
MAX_PAIRS = 20
NSPLIT = 4


def split_raw(ms, field_id, scan, outname):
    """One scan as a new MS with four correlations, increasing frequencies and repaired metadata."""
    split_scan(ms, field_id, scan, outname)
    run(f'python {SUBMODPATH}/fixuGMRT_revised.py {outname}', log=True)


def scan_statistics(ms, binwidth=8):
    """
    Amplitude per channel, and per antenna the amplitude and the phase coherence in time.

    The coherence of a baseline is the mean phasor of the visibility times the conjugate of that one time
    slot earlier. The delays and the bandpass phases cancel in it, so it needs no calibration. It is
    near one for a baseline that sees the calibrator, and near zero for noise.

    Parameters
    ----------
    ms : str
        MS of one scan with four correlations.
    binwidth : int, optional
        Number of channels averaged for the coherence.

    Returns
    -------
    dict
        freqs (Hz), amplitude (channel, 2 parallel hands; median over baselines and times), antennas
        (names with data), coherence and antenna_amplitude (antenna, 2; the latter relative to the median
        antenna).
    """
    with table(ms + '::ANTENNA', ack=False) as t:
        names = [str(n) for n in t.getcol('NAME')]
    with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
        freqs = t.getcell('CHAN_FREQ', 0)
    nant, nchan = len(names), len(freqs)
    nbin = max(1, nchan // binwidth)
    spectra, amps, cohs = [], [], []
    with table(ms, ack=False) as t:
        time, ant1, ant2 = t.getcol('TIME'), t.getcol('ANTENNA1'), t.getcol('ANTENNA2')
        slots = np.unique(time)
        if len(slots) < 2:
            raise ValueError(f'{ms} has only {len(slots)} time slot(s)')

        def read(slot):
            rows = np.flatnonzero(time == slots[slot])
            first = int(rows[0])
            data = t.getcol('DATA', first, int(rows[-1]) - first + 1)[rows - first][:, :, [0, -1]]
            cross = ant1[rows] != ant2[rows]
            cube = np.full((nant * nant, nchan, 2), np.nan, dtype=np.complex64)
            cube[ant1[rows][cross] * nant + ant2[rows][cross]] = data[cross]
            cube[(cube == 0) | ~np.isfinite(cube)] = np.nan
            return cube

        def binned(cube):
            data = cube[:, :nbin * (nchan // nbin)].reshape(nant * nant, nbin, -1, 2)
            count = np.isfinite(data).sum(axis=2)
            return np.where(count > 0, np.nansum(data, axis=2) / np.maximum(count, 1), np.nan)

        starts = np.unique(np.linspace(0, len(slots) - 2, min(MAX_PAIRS, len(slots) - 1)).astype(int))
        with np.errstate(all='ignore'):
            for start in starts:
                one, two = read(start), read(start + 1)
                amp = np.abs(two)
                have = np.isfinite(amp).any(axis=(1, 2))
                spectra.append(np.nanmedian(amp[have], axis=0) if have.any() else np.full((nchan, 2), np.nan))
                amps.append(_nanmedian(amp, axis=1))
                product = binned(two) * np.conj(binned(one))
                # median over the channels: insensitive to interference in part of the band
                cohs.append(_nanmedian((product / np.abs(product)).real, axis=1))
    amp = _nanmedian(np.array(amps), axis=0).reshape(nant, nant, 2)
    coh = _nanmean(np.array(cohs)).reshape(nant, nant, 2)

    def per_antenna(x):
        both = np.where(np.isfinite(x), x, np.transpose(x, (1, 0, 2)))
        return _nanmedian(both, axis=1)
    amp, coh = per_antenna(amp), per_antenna(coh)
    used = np.isfinite(amp).any(axis=1)
    return dict(freqs=freqs, amplitude=_nanmedian(np.array(spectra), axis=0),
                antennas=[n for n, u in zip(names, used) if u], coherence=coh[used],
                antenna_amplitude=amp[used] / _nanmedian(amp[used], axis=0))


def _nanmedian(x, axis):
    """np.nanmedian without warnings: NaN where there are no data."""
    out = np.full(np.delete(x.shape, axis), np.nan)
    have = np.isfinite(x).any(axis=axis)
    out[have] = np.nanmedian(np.moveaxis(x, axis, -1)[have], axis=-1)
    return out


def _nanmean(x):
    count = np.isfinite(x).sum(axis=0)
    return np.where(count > 0, np.nansum(x, axis=0) / np.maximum(count, 1), np.nan)


def usable_channels(freqs, amplitudes, freqrange=None):
    """
    First channel and number of channels of the usable part of the band.

    This is the standard range of the band (STANDARD_RANGES) if the amplitudes are good at least up to its edges.
    Otherwise it is the range of the good amplitudes.

    Parameters
    ----------
    freqs : numpy.ndarray
        Channel frequencies (Hz), increasing.
    amplitudes : list of numpy.ndarray
        Amplitude per channel (channel, 2) of each flux calibrator scan.
    freqrange : list of two floats or None, optional
        Range in MHz that is used instead of the amplitudes and the standard range.

    Returns
    -------
    (int, int)
        Start channel and number of channels (a multiple of CHANNEL_MULTIPLE if there are enough).
    """
    nchan = len(freqs)
    if freqrange is not None:
        if len(freqrange) != 2 or not freqrange[0] < freqrange[1]:
            raise ValueError('--gmrtcal-freqrange should be "[lowest,highest]" in MHz')
        good = (freqs >= freqrange[0] * 1e6) & (freqs <= freqrange[1] * 1e6)
        if not good.any():
            raise ValueError(f'--gmrtcal-freqrange {freqrange}: no channels of the data '
                             f'({freqs[0] / 1e6:.1f}-{freqs[-1] / 1e6:.1f} MHz) in this range')
    else:
        size = max(3, int(round(SMOOTH_MHZ * 1e6 / abs(freqs[1] - freqs[0]))) | 1)
        good = np.ones(nchan, dtype=bool)
        edge = int(np.ceil(EDGE_FRACTION * nchan))
        good[:edge] = good[nchan - edge:] = False
        for amplitude in amplitudes:
            for hand in np.transpose(np.nan_to_num(amplitude)):
                smooth = median_filter(hand, size=size, mode='nearest')
                good &= smooth >= MIN_AMPLITUDE * np.median(smooth[smooth > 0]) if np.any(smooth > 0) else False
        if not good.any():
            raise ValueError('--gmrtcal: no usable channels found from the flux calibrator amplitudes, '
                             'set --gmrtcal-freqrange')
    # from the lowest to the highest usable channel: gaps inside the band are left to the flagging
    first, last = np.flatnonzero(good)[[0, -1]]
    if freqrange is None:
        half = abs(freqs[1] - freqs[0]) / 2
        for low, high in STANDARD_RANGES:
            inside = np.flatnonzero((freqs > low * 1e6) & (freqs < high * 1e6))
            if freqs[0] - half > low * 1e6 or freqs[-1] + half < high * 1e6:
                continue  # another band, or data of a part of the band
            if first <= inside[0] and inside[-1] <= last:
                first, last = inside[[0, -1]]
            else:
                warn(f'the amplitudes of the flux calibrators are too low in a part of the standard range '
                     f'{low:.1f}-{high:.1f} MHz: only {(freqs[first] - half) / 1e6:.1f}-'
                     f'{(freqs[last] + half) / 1e6:.1f} MHz is used. For the same range on other days, use '
                     '--gmrtcal-freqrange')
    n = int(last - first + 1)
    extra = n % CHANNEL_MULTIPLE if n >= CHANNEL_MULTIPLE else 0
    return int(first) + extra // 2, n - extra


def dead_antennas(stats):
    """
    Antennas without signal in one scan.

    Returns
    -------
    dict
        Reason (text) per antenna name. Empty if the source is too weak to judge the antennas.
    """
    coherence, amplitude = stats['coherence'], stats['antenna_amplitude']
    typical = float(np.nanmedian(coherence))
    if not typical >= MIN_MEDIAN_COHERENCE:
        return {}
    dead = {}
    for name, coh, amp in zip(stats['antennas'], coherence, amplitude):
        low_coh, low_amp = ~(coh >= MIN_COHERENCE * typical), ~(amp >= MIN_ANTENNA_AMPLITUDE)
        if np.any(low_coh | low_amp):
            hands = 'both hands' if np.all(low_coh | low_amp) else 'one hand'
            dead[name] = f'coherence {np.nanmin(coh):.2f}, relative amplitude {np.nanmin(amp):.2f}, {hands}'
    return dead


def prepare_scan(raw, outname, startchan, nchan, antennas, args):
    """
    The usable channels of a scan as a new MS, with the start of the scan, zeros, antennas,
    shadowing, frequency ranges with strong interference and other interference (AOFlagger) flagged.

    Returns
    -------
    dict
        Flagged fraction and the ranges (MHz) with strong interference.
    """
    if os.path.isdir(outname):
        shutil.rmtree(outname)
    steps, cmd = ['zero'], 'zero.type=preflagger zero.amplmin=1e-30 '
    nquack = quack_slots(raw, args['gmrtcal_quack'])
    if nquack > 0:
        cmd += f'quack.type=preflagger quack.timeslot=[0..{nquack - 1}] '
        steps.append('quack')
    if antennas:
        cmd += 'ant.type=preflagger ant.baseline=[' + ','.join(f'[{a}]' for a in antennas) + '] '
        steps.append('ant')
    run(f'DP3 numthreads={nthreads()} msin={raw} msin.datacolumn=DATA msin.startchan={startchan} msin.nchan={nchan} '
        f'msout={outname} msout.uvwcompression=False msout.antennacompression=False msout.scalarflags=False '
        + cmd + 'steps=[' + ','.join(steps) + ']', log=True)
    with table(raw, ack=False) as t:
        fake = bool(t.getcolkeywords('DATA').get('FAKE_RLLR', False))
    with table(outname, ack=False, readonly=False) as t:
        t.putcolkeyword('DATA', 'FAKE_RLLR', fake)  # DP3 does not copy column keywords
    run(f'python {SUBMODPATH}/shadow_flag.py --ms={outname}')
    noisy = flag_noisy_ranges(outname)
    aoflagger_column([outname], aoflagger_strategy=AOFLAGGER_STRATEGY, column='DATA')
    return dict(flagged=flag_fraction(outname), noisy=noisy)


def plot_flags(ms, outname, chunk=5000):
    """Plot the flagged fraction per antenna and channel, and per channel for short and long baselines."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with table(ms + '::ANTENNA', ack=False) as t:
        names = [str(n) for n in t.getcol('NAME')]
    with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
        freqs = t.getcell('CHAN_FREQ', 0) / 1e6
    count, total = np.zeros((len(names), len(freqs))), np.zeros(len(names))
    lengths, perchan = [], []
    with table(ms, ack=False) as t:
        for start in range(0, t.nrows(), chunk):
            n = min(chunk, t.nrows() - start)
            ant1, ant2 = t.getcol('ANTENNA1', start, n), t.getcol('ANTENNA2', start, n)
            flag = t.getcol('FLAG', start, n)[:, :, [0, -1]].any(axis=2)
            cross = ant1 != ant2
            for ant in (ant1, ant2):
                for a in np.unique(ant[cross]):
                    sel = cross & (ant == a)
                    count[a] += flag[sel].sum(axis=0)
                    total[a] += sel.sum()
            live = cross & ~flag.all(axis=1)
            length = np.hypot(*t.getcol('UVW', start, n)[:, :2].T)
            for i, sel in enumerate((live & (length < 1000.), live & (length >= 1000.) & (length < 5000.),
                                     live & (length >= 5000.))):
                lengths.append((i, sel.sum()))
                perchan.append(flag[sel].sum(axis=0))
    used = np.flatnonzero(total > 0)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, height_ratios=[1, 2],
                                      constrained_layout=True)
    for i, label in enumerate(('< 1 km', '1-5 km', '> 5 km')):
        rows = sum(n for j, n in lengths if j == i)
        if rows:
            top.plot(freqs, sum(p for (j, _), p in zip(lengths, perchan) if j == i) / rows, lw=0.8, label=label)
    top.set_ylabel('Flagged fraction')
    top.set_ylim(-0.02, 1.02)
    top.legend(title='Projected baseline', loc='upper right')
    top.set_title(os.path.basename(ms))
    image = bottom.imshow(count[used] / total[used, None], aspect='auto', origin='lower', vmin=0, vmax=1,
                          interpolation='nearest', extent=[freqs[0], freqs[-1], -0.5, len(used) - 0.5])
    bottom.set_yticks(range(len(used)), [names[a] for a in used], fontsize=7)
    bottom.set_xlabel('Frequency (MHz)')
    fig.colorbar(image, ax=bottom, label='Flagged fraction')
    fig.savefig(outname, dpi=120)
    plt.close(fig)


def prepare_scans(ms, scans, args, channels=None):
    """
    Prepare calibrator scans.

    Parameters
    ----------
    ms : str
        The importgmrt MS (only read).
    scans : dict
        (field name, field id, scan number) per output MS.
    args : dict
        facetselfcal options.
    channels : (int, int) or None, optional
        First channel and number of channels to use. By default they are found from the amplitudes, which
        is for bright flux calibrators. With given channels, scans of less than two time slots are left out.

    Returns
    -------
    dict
        startchan, nchan, freqrange (MHz), and per output MS the flagged antennas with the reason, the
        flagged fraction and the ranges with strong interference.
    """
    raws = {out: out[:-3] + '.raw.ms' for out in scans}
    with ThreadPoolExecutor(NSPLIT) as pool:  # the work is done in subprocesses
        list(pool.map(lambda out: split_raw(ms, scans[out][1], scans[out][2], raws[out]), scans))
    stats = {}
    for out, raw in list(raws.items()):
        try:
            stats[out] = scan_statistics(raw)
        except ValueError as error:
            if channels is None:
                raise
            warn(f'{error}, left out')
            shutil.rmtree(raws.pop(out))
    if not stats:
        return dict(scans={})
    freqs = next(iter(stats.values()))['freqs']
    startchan, nchan = channels or usable_channels(freqs, [s['amplitude'] for s in stats.values()],
                                                   args['gmrtcal_freqrange'])
    half = abs(freqs[1] - freqs[0]) / 2
    freqrange = [float((freqs[startchan] - half) / 1e6), float((freqs[startchan + nchan - 1] + half) / 1e6)]
    terminal_print(f'Usable band: {freqrange[0]:.1f}-{freqrange[1]:.1f} MHz ({nchan} of {len(freqs)} channels, '
                   f'starting at {startchan})')
    result = dict(startchan=startchan, nchan=nchan, freqrange=freqrange, scans={})
    given = [str(a) for a in args['gmrtcal_flag_antennas'] or []]
    for out, raw in raws.items():
        antennas = stats[out]['antennas']
        unknown = [a for a in given if a not in antennas]
        if unknown:
            warn(f'--gmrtcal-flag-antennas: {", ".join(unknown)} not in {out}')
        if not float(np.nanmedian(stats[out]['coherence'])) >= MIN_MEDIAN_COHERENCE:
            warn(f'{out}: the signal is too weak to find antennas without signal')
        dead = dead_antennas(stats[out])
        for name, reason in dead.items():
            terminal_print(f'{out}: antenna {name} has no usable signal ({reason}), flagged')
        flagged = dict({a: 'given by the user' for a in given if a in antennas}, **dead)
        if len(flagged) > len(antennas) / 3:
            warn(f'{out}: {len(flagged)} of the {len(antennas)} antennas are flagged')
        item = prepare_scan(raw, out, startchan, nchan, sorted(flagged), args)
        terminal_print(f"{out}: {100 * item['flagged']:.1f}% flagged after preparation")
        plot_flags(out, f'plots/gmrtcal_flags_{os.path.basename(out)[:-3]}.png')
        result['scans'][out] = dict(item, field=scans[out][0], antennas=flagged)
        shutil.rmtree(raw)
    return result
