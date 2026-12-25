"""Flag noisy calibration solutions, in the way one would do by eye on plots of phase against time and frequency."""
import json
import os

import numpy as np
import tables

from submods.h5_helpers.solution_qa import _axes, _to_standard, freq_ranges
from submods.runtime_utils import get_logger, terminal_print

MIN_FREQS = 10  # fewer independent solutions along frequency do not show the noise of one time slot
MIN_TIMES = 5
SHORTEST_BLOCK, LONGEST_BLOCK = 600., 3600.  # s, parts of an observation that are judged on their own


def time_blocks(times, observed):
    """
    Divide the time slots of the solutions into blocks that are judged on their own.

    A Measurement Set can be one scan, but also a whole observation with many scans, in which the gaps are filled
    with flagged data. The slots in the gaps are in no block. A block is one scan if this has a reasonable
    length: long scans are divided, and short ones are put together with their neighbours.

    Parameters
    ----------
    times : numpy.ndarray
        Times in seconds.
    observed : numpy.ndarray
        True for the time slots with data.

    Returns
    -------
    list of numpy.ndarray
        Indices of the time slots per block.
    """
    index = np.flatnonzero(observed)
    if len(index) < 2:
        return [index] if len(index) else []
    step = float(np.median(np.diff(times)))
    parts = []
    for scan in np.split(index, np.flatnonzero(np.diff(times[index]) > 1.5 * step) + 1):
        parts += np.array_split(scan, max(1, int(np.ceil(len(scan) * step / LONGEST_BLOCK - 1e-6))))
    blocks = [parts[0]]
    for part in parts[1:]:
        if len(blocks[-1]) * step < SHORTEST_BLOCK:
            blocks[-1] = np.concatenate([blocks[-1], part])
        else:
            blocks.append(part)
    if len(blocks) > 1 and len(blocks[-1]) * step < SHORTEST_BLOCK:
        last = blocks.pop()
        blocks[-1] = np.concatenate([blocks[-1], last])
    return blocks


def _jumps(times, step):
    """True for the steps in time that go over a gap."""
    return np.diff(times) > 1.5 * step


def _coherence(steps, axis):
    """Length of the mean of unit vectors along an axis; zeros are missing values, NaN with fewer than 4 values."""
    n = np.sum(steps != 0, axis=axis)
    with np.errstate(all='ignore'):
        return np.where(n >= 4, np.abs(np.sum(steps, axis=axis)) / np.maximum(n, 1), np.nan)


def _remove_common(steps, axis):
    """Remove the phase of the sum along an axis."""
    total = np.sum(steps, axis=axis, keepdims=True)
    return steps * np.conj(total) / np.where(total == 0, 1, np.abs(total))


def _unit(values):
    size = np.abs(values)
    return np.where(size > 0, values / np.where(size > 0, size, 1), 0)


def _median(values, axis=None):
    good = np.isfinite(values)
    if not good.any():
        return np.nan if axis is None else np.full(np.delete(values.shape, axis), np.nan)
    with np.errstate(all='ignore'):
        return np.ma.median(np.ma.masked_invalid(values), axis=axis).filled(np.nan) if axis is not None \
            else float(np.median(values[good]))


def find_noisy_solutions(phase, valid, gainvalid=None, margin=1, mingood=6, noise_time=0.1, noise_freq=0.015,
                         partly=0.3, mostly=0.8, jumps=None):
    """
    Find antennas, time ranges and frequency ranges in which the phase solutions are noise.

    Solutions with enough signal change smoothly, so the phase steps between neighbouring solutions are
    nearly the same. The noise is one minus the length of the mean phase step (as unit vector): 0 for perfect
    solutions, 1 for random phases. The solutions must be independent in frequency (no smoothness constraint).

    Parameters
    ----------
    phase : numpy.ndarray
        Phases in radian, with axes time, frequency, antenna.
    valid : numpy.ndarray
        True for solutions that are not flagged.
    gainvalid : numpy.ndarray, optional
        The same for the amplitude solutions, on the same grid.
    margin : int
        Number of time slots flagged before and after a bad time slot.
    mingood : int
        Good time ranges of an antenna between bad ones are flagged if they are shorter than this (time slots).
    noise_time : float
        Noise of the steps along frequency from which a time slot of an antenna is bad.
    noise_freq : float
        Noise of the steps along time, median over the antennas, from which a frequency is bad for all antennas.
    partly : float
        A time slot of an antenna is bad if more than this fraction of its solutions is flagged already.
    mostly : float
        An antenna is flagged completely if more than this fraction of the time slots is bad.
    jumps : numpy.ndarray, optional
        True for the steps between time slots that go over a gap in the observation: these are not used.

    Returns
    -------
    badslots : numpy.ndarray
        True for bad solutions, with axes time, antenna.
    badfreqs : numpy.ndarray
        True for frequencies that are bad for all antennas.
    noise : numpy.ndarray
        Noise with axes time, antenna.
    """
    ntime, nfreq, nant = phase.shape
    unit = np.where(valid, np.exp(1j * np.where(np.isfinite(phase), phase, 0)), 0)
    # the steps that all antennas have in common belong to the reference antenna
    alongfreq = _remove_common(_unit(unit[:, 1:] * np.conj(unit[:, :-1])), 2)
    alongtime = _remove_common(_unit(unit[1:] * np.conj(unit[:-1])), 2)
    if jumps is not None:
        alongtime = alongtime * ~jumps[:, None, None]
    alongtime = _remove_common(alongtime, 1)  # changes that are the same at all frequencies are not noise

    empty = np.mean(valid, axis=(0, 2)) < 0.1
    freqnoise = _median(1 - _coherence(alongtime, 0), axis=1)
    typical = _median(freqnoise[~empty]) if (~empty).any() else np.nan
    with np.errstate(invalid='ignore'):
        badfreqs = freqnoise > max(noise_freq, 10 * typical)
        beside = np.zeros(nfreq, dtype=bool)
        beside[1:] |= badfreqs[:-1]
        beside[:-1] |= badfreqs[1:]
        badfreqs |= beside & (freqnoise > max(noise_freq / 3, 4 * typical))
    badfreqs &= ~empty

    use = ~(badfreqs | empty)
    noise = 1 - _coherence(alongfreq * (use[1:] & use[:-1])[None, :, None], 1)
    with np.errstate(invalid='ignore'):
        badslots = noise > max(noise_time, 6 * _median(noise))
    present = valid if gainvalid is None else valid & gainvalid
    use &= np.mean(present, axis=(0, 2)) > 0.5
    if use.any():
        badslots |= np.mean(~present[:, use], axis=1) > partly

    flags = badslots.copy()
    for shift in range(1, margin + 1):
        flags[shift:] |= badslots[:-shift]
        flags[:-shift] |= badslots[shift:]
    for ant in range(nant):
        edges = np.flatnonzero(np.diff(np.r_[1, flags[:, ant].astype(int), 1]))
        for first, last in zip(edges[::2], edges[1::2]):
            if last - first < mingood and (first > 0 or last < ntime):
                flags[first:last, ant] = True
    flags[:, np.mean(flags, axis=0) > mostly] = True
    return flags, badfreqs, noise


def _box_sum(values, half):
    """Sum in a box of 2 * half + 1 cells along the first two axes (cut off at the edges)."""
    for axis, h in enumerate(half):
        n = values.shape[axis]
        total = np.concatenate([np.zeros_like(np.take(values, [0], axis)), np.cumsum(values, axis=axis)], axis=axis)
        values = np.take(total, np.minimum(np.arange(n) + h + 1, n), axis) - \
            np.take(total, np.maximum(np.arange(n) - h, 0), axis)
    return values


def isolated_solutions(good, half, minfraction=0.3, minantenna=0.2):
    """
    Find good solutions with mostly flagged solutions around them, per antenna.

    A few solutions that are left between flagged ones are often wrong too, and they can make a self-calibration
    unstable. Frequencies and times without solutions for nearly all antennas do not count as flagged. The test is
    repeated until nothing changes. With the default fraction the corner of a large good area is kept.

    Parameters
    ----------
    good : numpy.ndarray
        True for good solutions, with axes time, frequency, antenna.
    half : tuple of int
        Half width of the area around a solution, in cells of time and frequency.
    minfraction : float
        Minimum fraction of good solutions in the area.
    minantenna : float
        Minimum fraction of good solutions of an antenna; below it all are flagged.

    Returns
    -------
    numpy.ndarray
        True for the solutions to flag.
    """
    expected = (np.mean(good, axis=(0, 2)) >= 0.1)[None, :] & (np.mean(good, axis=(1, 2)) >= 0.1)[:, None]
    number = np.maximum(_box_sum(expected.astype(float), half), 1)[:, :, None]
    left = good & expected[:, :, None]
    while True:
        keep = left & (_box_sum(left.astype(float), half) >= minfraction * number)
        keep &= np.sum(keep, axis=(0, 1)) >= minantenna * max(expected.sum(), 1)
        if np.array_equal(keep, left):
            return good & ~keep
        left = keep


def _read(h5parm, name):
    """Values, not-flagged and axis values of a soltab; axes time, freq, ant, pol (first direction)."""
    with tables.open_file(h5parm) as H:
        sol = H.root.sol000
        if name not in sol._v_children:
            return None
        soltab = getattr(sol, name)
        axes = _axes(soltab)
        val = _to_standard(soltab.val[:], axes)
        good = (_to_standard(soltab.weight[:], axes) > 0) & np.isfinite(val)
        ants = [a.decode() if isinstance(a, bytes) else str(a) for a in soltab.ant[:]]
        times = soltab.time[:] if 'time' in axes else np.zeros(1)
        freqs = soltab.freq[:] if 'freq' in axes else np.zeros(1)
    return val[:, :, :, 0], good[:, :, :, 0], times, freqs, ants


def _nearest(values, grid):
    return np.abs(np.asarray(values)[:, None] - np.asarray(grid)[None]).argmin(axis=1)


def _plot(filename, noise, flags, times, ants, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    minutes = (times - times[0]) / 60.
    fig, ax = plt.subplots(figsize=(8, 0.17 * len(ants) + 1.5))
    image = ax.imshow(noise.T, aspect='auto', origin='upper', vmin=0, vmax=0.5, cmap='viridis', interpolation='nearest',
                      extent=[minutes[0], minutes[-1], len(ants) - 0.5, -0.5])
    marked = np.ma.masked_equal(flags.T.astype(float), 0)
    ax.imshow(marked, aspect='auto', origin='upper', vmin=0, vmax=1, cmap='autumn_r', alpha=0.6, interpolation='nearest',
              extent=[minutes[0], minutes[-1], len(ants) - 0.5, -0.5])
    ax.set_yticks(range(len(ants)), ants, fontsize=7)
    ax.set_xlabel('Time [min]')
    ax.set_title(title, fontsize=8)
    fig.colorbar(image, label='Noise of the phase solutions (red: flagged)')
    fig.tight_layout()
    fig.savefig(filename, dpi=110)
    plt.close(fig)


def typical_noise(h5parm):
    """
    Typical noise and the intervals of the phase solutions in an h5parm.

    Returns
    -------
    tuple or None
        Median noise over antennas and time slots (see find_noisy_solutions; for little noise this is the variance of
        the phase in one solution, in radian squared), time interval (s) and frequency interval (Hz) of the solutions.
        None if there are too few solutions.
    """
    data = _read(h5parm, 'phase000')
    if data is None or data[0].shape[0] < MIN_TIMES or data[0].shape[1] < MIN_FREQS:
        return None
    noise = [_median(find_noisy_solutions(data[0][..., pol], data[1][..., pol])[2]) for pol in range(data[0].shape[3])]
    noise = [n for n in noise if np.isfinite(n)]
    return (float(np.median(noise)), float(np.median(np.diff(data[2]))), float(np.median(np.diff(data[3])))) if noise else None


def dead_antenna_slots(noise, present, window, dead=0.15, maxtypical=0.03, maxantennas=0.25, mostly=0.8):
    """
    Time slots in which an antenna gives only noise for a long time.

    A strict test for the first selfcal cycles, in which the model is still poor.

    Parameters
    ----------
    noise : numpy.ndarray
        Noise of the solutions with axes time, antenna (see find_noisy_solutions).
    present : numpy.ndarray
        True where an antenna has solutions, with the same axes.
    window : int
        Number of time slots of the running median of the noise: shorter bad periods are ignored.
    dead : float
        Noise from which an antenna is dead.
    maxtypical : float
        If the median noise of all antennas is above this, the signal is too weak to judge the antennas.
    maxantennas : float
        If more than this fraction of the data would be lost, the solutions are poor for another reason.
    mostly : float
        An antenna is flagged completely if it is dead for more than this fraction of the time.

    Returns
    -------
    numpy.ndarray or None
        True for the time slots to flag, with axes time, antenna. None if the antennas cannot be judged.
    """
    values = np.where(present, noise, np.nan)
    typical = _median(values[present]) if present.any() else np.nan
    if not typical <= maxtypical:
        return None
    half = max(window // 2, 1)
    padded = np.pad(values, ((half, half), (0, 0)), mode='reflect' if len(values) > half else 'edge')
    flags = _median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0), axis=-1) > dead
    flags &= present
    fraction = flags.sum(axis=0) / np.maximum(present.sum(axis=0), 1)
    flags[:, fraction > mostly] = True
    if (flags & present).sum() > maxantennas * present.sum():
        return None
    return flags


def _write_result(plotdir, h5parm, result):
    """Write the result of a test to noisy_solutions_<h5parm>.json in plotdir, for the HTML report."""
    if plotdir is None or not os.path.isdir(plotdir):
        return
    with open(os.path.join(plotdir, 'noisy_solutions_' + os.path.basename(h5parm)[:-3] + '.json'), 'w') as f:
        json.dump(result, f, indent=1)


def flag_dead_antennas(h5parm, minutes=5., plotdir=None):
    """
    Flag antennas that give only noise, in the phase solutions of one Measurement Set (see dead_antenna_slots).

    The flags (weight 0) are written to the h5parm, so that the visibilities are flagged when the solutions are applied.

    Parameters
    ----------
    h5parm : str
        Phase solutions without a smoothness constraint, for one direction.
    minutes : float
        Shorter bad periods are left to flag_noisy_solutions.
    plotdir : str, optional
        Existing directory for the result in JSON format, for the HTML report.

    Returns
    -------
    dict or None
        Flagged fraction of the time per antenna; None if the antennas cannot be judged.
    """
    data = _read(h5parm, 'phase000')
    if data is None or data[0].shape[0] < MIN_TIMES or data[0].shape[1] < MIN_FREQS:
        return None
    phase, valid, times, _, ants = data
    step = np.median(np.diff(times))
    window = max(3, int(np.rint(minutes * 60. / step)))
    flags = np.zeros((len(times), len(ants)), dtype=bool)
    present = valid.any(axis=(1, 3))
    judged = False
    for block in time_blocks(times, present.any(axis=1)):
        if len(block) < MIN_TIMES:
            continue
        found = []
        for pol in range(phase.shape[3]):
            ph, ok = phase[block][..., pol], valid[block][..., pol]
            noise = find_noisy_solutions(ph, ok, jumps=_jumps(times[block], step))[2]
            found.append(dead_antenna_slots(noise, ok.any(axis=1), window))
        if any(f is None for f in found):
            continue
        judged = True
        flags[block] = np.any(found, axis=0)
    if not judged:
        terminal_print(f'{h5parm}: the solutions are too poor for a check on dead antennas')
        return None
    dead = {a: round(float((flags & present)[:, k].sum() / present[:, k].sum()), 2) for k, a in enumerate(ants)
            if (flags & present)[:, k].any()}
    if dead:
        with tables.open_file(h5parm, 'r+') as H:
            soltab = H.root.sol000.phase000
            weight = soltab.weight[:]
            shape = {'time': len(times), 'ant': len(ants)}
            axes = _axes(soltab)
            bad = flags if axes.index('time') < axes.index('ant') else flags.T
            weight[np.broadcast_to(bad.reshape([shape.get(a, 1) for a in axes]), weight.shape)] = 0
            soltab.weight[:] = weight
        message = f'Antennas without signal in {h5parm} (part of the time): ' + \
            ', '.join(f'{a} ({100 * f:.0f}%)' for a, f in dead.items()) + ': flagged'
        terminal_print(message)
        get_logger().info(message)
        _write_result(plotdir, h5parm, dict(test='antennas without signal', antennas=[a for a, f in dead.items() if f >= 1.],
                                            antennas_partly={a: f for a, f in dead.items() if f < 1.}))
    return dead


def flag_noisy_solutions(h5parms, plotdir=None, maxflag=0.5):
    """
    Flag the noisy solutions of one Measurement Set (see find_noisy_solutions).

    The flags (weight 0) are written to the h5parm with the phase solutions, so that the visibilities are flagged
    when the solutions are applied.

    Parameters
    ----------
    h5parms : list of str
        Solution files of the solves of one calibration cycle, for one direction.
    plotdir : str, optional
        Existing directory for a plot of the noise and the flags, and the result in JSON format for the HTML report.
    maxflag : float
        Do not flag anything in a part of the observation (see time_blocks) if more than this fraction of its good
        solutions would be lost.

    Returns
    -------
    dict or None
        Flagged fractions, antennas and frequency ranges; None if the solutions cannot be tested.
    """
    phasefile, found = None, None
    for h5parm in h5parms:  # the solve with most time slots
        data = _read(h5parm, 'phase000')
        if data is not None and data[0].shape[0] >= MIN_TIMES and data[0].shape[1] >= MIN_FREQS \
                and (found is None or data[0].shape[0] > found[0].shape[0]):
            phasefile, found = h5parm, data
    if found is None:
        terminal_print('Noisy solutions are not flagged: there are no phase solutions with at least', MIN_FREQS,
                       'frequencies and', MIN_TIMES, 'time slots in', h5parms)
        return None
    phase, valid, times, freqs, ants = found
    gainvalid = np.ones(valid.shape[:3], dtype=bool)
    cell = [np.median(np.diff(times)), np.median(np.diff(freqs))]  # largest solution intervals
    for h5parm in h5parms:
        data = _read(h5parm, 'amplitude000')
        if data is None:
            continue
        for k in (0, 1):
            if len(data[2 + k]) > 1:
                cell[k] = max(cell[k], np.median(np.diff(data[2 + k])))
        good, index = np.all(data[1], axis=3), [data[4].index(a) if a in data[4] else -1 for a in ants]
        for k, ant in enumerate(index):
            if ant >= 0:
                gainvalid[:, :, k] &= good[:, :, ant][_nearest(times, data[2])][:, _nearest(freqs, data[3])]

    step = np.median(np.diff(times))
    mingood = max(2, int(np.rint(90. / step)))
    half = [int(np.rint(3 * size / np.median(np.diff(grid)))) for size, grid in zip(cell, (times, freqs))]
    good = np.all(valid, axis=3) & gainvalid
    flags = np.zeros((len(times), len(ants)), dtype=bool)
    badfreqs, noise = np.zeros((len(times), len(freqs)), dtype=bool), np.full(flags.shape, np.nan)
    isolated = np.zeros(good.shape, dtype=bool)
    unjudged = []
    for block in time_blocks(times, good.any(axis=(1, 2))):
        if len(block) < MIN_TIMES:
            continue
        blockflags, blockfreqs = np.zeros((len(block), len(ants)), dtype=bool), np.zeros(len(freqs), dtype=bool)
        for pol in range(phase.shape[3]):
            slots, chans, polnoise = find_noisy_solutions(phase[block][..., pol], valid[block][..., pol], gainvalid[block],
                                                          mingood=mingood, jumps=_jumps(times[block], step))
            blockflags |= slots
            blockfreqs |= chans
            noise[block] = np.fmax(noise[block], polnoise)
        blockbad = blockflags[:, None, :] | blockfreqs[None, :, None]
        alone = isolated_solutions(good[block] & ~blockbad, half)
        if (good[block] & (blockbad | alone)).sum() > maxflag * max(good[block].sum(), 1):
            unjudged.append((good[block] & (blockbad | alone)).sum() / max(good[block].sum(), 1))
            continue
        flags[block], badfreqs[block], isolated[block] = blockflags, blockfreqs, alone
    bad = flags[:, None, :] | badfreqs[:, :, None] | isolated
    observed = good.any(axis=(1, 2))
    new = good & bad
    present = good.any(axis=(0, 1))
    lost = ~(good & ~bad).any(axis=(0, 1))
    stats = dict(h5parm=phasefile, flagged_before=float(np.mean(~good)), new=float(np.mean(new)),
                 isolated=float(np.mean(isolated)),
                 antennas=[a for a, gone, here in zip(ants, lost, present) if here and gone],
                 antennas_partly={a: round(float(flags[observed, k].mean()), 2) for k, a in enumerate(ants)
                                  if flags[:, k].any() and not lost[k]},
                 freqs=freq_ranges(freqs, badfreqs.any(axis=0)),
                 applied=bool(new.any() or not unjudged))
    if unjudged:
        part = '' if len(unjudged) == 1 and not new.any() else f' in {len(unjudged)} part(s) of the observation'
        message = (f'WARNING: {phasefile}: {100 * max(unjudged):.0f}% of the solutions are noisy{part}. Nothing is flagged '
                   'there: check the solutions and the solution intervals')
        terminal_print(message)
        get_logger().warning(message)
    if stats['applied']:
        with tables.open_file(phasefile, 'r+') as H:
            soltab = H.root.sol000.phase000
            axes = _axes(soltab)
            weight = soltab.weight[:]
            shape = {'time': len(times), 'freq': len(freqs), 'ant': len(ants)}
            bad = np.transpose(bad, [('time', 'freq', 'ant').index(a) for a in axes if a in shape])
            weight[np.broadcast_to(bad.reshape([shape.get(a, 1) for a in axes]), weight.shape)] = 0
            soltab.weight[:] = weight
        partly = ', '.join(f'{a} ({100 * f:.0f}%)' for a, f in stats['antennas_partly'].items())
        message = (f'Noisy solutions in {phasefile}: flagged another {100 * stats["new"]:.1f}% of all solutions; '
                   f'antennas: {", ".join(stats["antennas"]) or "none"}; part of the time: {partly or "none"}; MHz, all '
                   f'antennas: {", ".join(f"{a:.1f}-{b:.1f}" for a, b in stats["freqs"]) or "none"}; '
                   f'isolated solutions: {100 * stats["isolated"]:.2f}%')
        terminal_print(message)
        get_logger().info(message)
    if plotdir is not None and os.path.isdir(plotdir):
        name = os.path.basename(phasefile)
        _plot(os.path.join(plotdir, 'noisy_solutions_' + name[:-3] + '.png'), noise, (flags | lost) & present, times, ants, name)
    _write_result(plotdir, phasefile, dict(stats, test='noisy solutions'))
    return stats
