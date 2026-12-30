#!/usr/bin/env python3
"""
Find and flag interference that is constant in time, from the residuals of a self-calibration.

The fringes of a signal from the ground move with a rate that is proportional to u. On baselines with u close to 0
constant interference therefore does not average out and gives stripes in the image. It is often weaker than the noise
of one visibility, so that flagging software does not see it.

The residuals (corrected data minus model) are averaged per baseline over blocks of a few minutes and a small range in
frequency, because this interference is often narrower than 0.2 MHz. The power of a block near u=0 is compared with that
of blocks at larger u, with the same projected baseline length and frequency. Those contain the same noise, calibration
errors and emission missing in the model, but no constant interference. Blocks are only flagged if strong ones are
clearly more common near u=0 than at larger u, so that data without interference stay as they are. If interference is
found, blocks near u=0 with too few data left for the comparison are flagged as well.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

LIGHT = 299792458.0
EARTH_ROTATION = 7.2921e-5  # radian per second
BLOCK_SECONDS = 300.
BLOCK_HZ = 0.2e6
TURNS = 2.2           # fringes of constant interference per block up to which a baseline is near u=0
UV_MIN = 500.         # wavelengths: shorter baselines can have extended emission that is missing in the model
RING = 1.5            # ratio of the largest and smallest baseline length that are compared
RANGE_HZ = 25e6       # frequency range in which blocks are compared
MIN_REFERENCE = 100   # blocks at larger u that are needed for a comparison
MIN_FILL = 0.1        # part of the visibilities of a full block that has to be there
THRESHOLDS = np.array([5., 6., 8., 10., 15., 20., 30., 50., 100., 200., 500., 1000.])  # times the typical power
CONTRAST = 3.         # strong blocks have to be this many times as common near u=0 as at larger u
MIN_STRONG = 20       # number of strong blocks from which there is something to flag
MAX_FLAG = 0.5        # never flag more than this part of the data near u=0 in one pass: use a higher threshold


def u_limit(declination, seconds=BLOCK_SECONDS):
    """Largest |u| (wavelengths) at which constant interference stays coherent enough within a block."""
    return TURNS / (EARTH_ROTATION * max(np.cos(declination), 1. / 3.) * seconds)


def _layout(ms):
    """Blocks in time, baseline and frequency of an MS."""
    from casacore.tables import table
    with table(ms, ack=False) as t:
        ant1, ant2, time = (t.getcol(c) for c in ('ANTENNA1', 'ANTENNA2', 'TIME'))
        interval = float(np.median(t.getcol('INTERVAL')))
        uvw = t.getcol('UVW')
        if len(np.unique(t.getcol('DATA_DESC_ID'))) != 1:
            raise ValueError('more than one spectral window')
    with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
        freqs = t.getcell('CHAN_FREQ', 0)
    with table(ms + '::FIELD', ack=False) as t:
        declination = float(np.ravel(t.getcell('PHASE_DIR', 0))[1])
    if len(time) == 0 or np.any(np.diff(time) < 0):
        raise ValueError('the rows are not in time order')
    width = abs(freqs[-1] - freqs[0]) / max(len(freqs) - 1, 1)
    step = max(1, int(round(BLOCK_HZ / width))) if width > 0 else 1
    number = int(max(ant1.max(), ant2.max())) + 1
    pairs, baseline = np.unique(ant1.astype(np.int64) * number + ant2, return_inverse=True)
    slot = ((time - time[0]) // BLOCK_SECONDS).astype(np.int64)
    return dict(ant1=pairs // number, ant2=pairs % number, freqs=freqs, start=np.arange(0, len(freqs), step), uvw=uvw,
                key=slot * len(pairs) + baseline, slot=slot, nblock=(int(slot[-1]) + 1) * len(pairs), time=time,
                declination=declination, full=2. * max(1., BLOCK_SECONDS / interval) * step)


def block_sums(ms, column, output, rows=20000):
    """Weighted sums of a column over the blocks, for the parallel hands; written to an npz file."""
    from casacore.tables import table
    grid = _layout(ms)
    nfreq = len(grid['start'])
    total = np.zeros((grid['nblock'], nfreq, 2), dtype=np.complex64)
    weight = np.zeros((grid['nblock'], nfreq, 2), dtype=np.float32)
    count = np.zeros((grid['nblock'], nfreq, 2), dtype=np.float32)
    bad = np.zeros((grid['nblock'], nfreq), dtype=bool)
    with table(ms, ack=False) as t:
        for first in range(0, t.nrows(), rows):
            number = min(rows, t.nrows() - first)
            data = t.getcol(column, first, number)[..., [0, -1]]
            use = ~t.getcol('FLAG', first, number)[..., [0, -1]]
            if 'FLAG_ROW' in t.colnames():
                use &= ~t.getcol('FLAG_ROW', first, number)[:, None, None]
            w = np.where(use, t.getcol('WEIGHT_SPECTRUM', first, number)[..., [0, -1]], 0.)
            missing = use & ~np.isfinite(data)
            w[~np.isfinite(w) | missing] = 0.
            data = np.where(w > 0, data, 0.) * w
            blocks, index = np.unique(grid['key'][first:first + number], return_inverse=True)
            order = np.argsort(index, kind='stable')
            starts = np.searchsorted(index[order], np.arange(len(blocks)))
            for source, target in ((data, total), (w, weight), ((w > 0).astype(np.float32), count)):
                part = np.add.reduceat(source, grid['start'], axis=1)
                target[blocks] += np.add.reduceat(part[order], starts, axis=0)
            if missing.any():
                part = np.logical_or.reduceat(missing.any(-1), grid['start'], axis=1)
                bad[blocks] |= np.logical_or.reduceat(part[order], starts, axis=0)
    np.savez(output, total=total, weight=weight, count=count, bad=bad)


def _load(filename):
    """All arrays of an npz file; the file is closed again, which is needed to remove it on a network disk."""
    with np.load(filename) as data:
        return {name: data[name] for name in data.files}


def find_interference(power, u, uv, freqs, umax):
    """
    Blocks near u=0 with constant interference.

    Parameters
    ----------
    power : ndarray
        Power of the averaged residuals per block and frequency, NaN without enough data.
    u, uv : ndarray
        |u| and projected baseline length in wavelengths, with the shape of power.
    freqs : ndarray
        Frequency (Hz) of the second axis of power.
    umax : float
        Largest |u| that counts as near 0.

    Returns
    -------
    flags : ndarray of bool
        Blocks to flag, with the shape of power.
    result : dict
        Numbers for the log and the report.
    ratio : ndarray
        Power divided by the typical power at larger u; NaN where it is not known.
    """
    valid = np.isfinite(power) & (uv >= UV_MIN)
    away = valid & (u > 3. * umax)
    near = valid & (u <= umax)
    ring = np.full(power.shape, -1)
    ring[valid] = np.floor(np.log(uv[valid] / UV_MIN) / np.log(RING)).astype(int)
    part = np.broadcast_to(((freqs - freqs.min()) // RANGE_HZ).astype(int), power.shape)
    group = np.where(valid, ring * (part.max() + 1) + part, -1)
    ratio = np.full(power.shape, np.nan)
    for number in np.unique(group[near]):
        inside = group == number
        reference = power[inside & away]
        if len(reference) >= MIN_REFERENCE and np.median(reference) > 0:
            ratio[inside] = power[inside] / np.median(reference)
    known = np.isfinite(ratio)
    near, away = near & known, away & known
    flags = np.zeros(power.shape, dtype=bool)
    result = dict(near=int(near.sum()), threshold=None, strong_near=0., strong_away=0., found=0., applied=False)
    if not near.any():
        return flags, result, ratio
    for threshold in THRESHOLDS:
        strong = near & (ratio > threshold)
        fractions = strong.sum() / near.sum(), max((ratio[away] > threshold).mean(), 1. / away.sum())
        if strong.sum() >= MIN_STRONG and fractions[0] >= CONTRAST * fractions[1]:
            result.update(threshold=float(threshold), strong_near=float(fractions[0]), strong_away=float(fractions[1]),
                          found=float(fractions[0]), applied=bool(fractions[0] <= MAX_FLAG))
            if result['applied']:
                flags = strong
                break
    return flags, result, ratio


def _plot(filename, u, ratio, flags, umax, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    show = np.isfinite(ratio) & (ratio > 0)
    fig, ax = plt.subplots(figsize=(8, 5))
    rest = np.flatnonzero((show & ~flags).ravel())
    if len(rest) > 50000:
        rest = np.random.default_rng(0).choice(rest, 50000, replace=False)
    ax.scatter(u.ravel()[rest], ratio.ravel()[rest], s=2, color='0.5', rasterized=True, label='kept')
    ax.scatter(u[flags], ratio[flags], s=3, color='tab:red', rasterized=True, label='flagged')
    ax.axvline(umax, color='k', ls='--', lw=0.8)
    ax.set(xscale='symlog', yscale='log', xlabel='|u| (wavelengths)', title=title,
           ylabel='power of the averaged residuals / typical power')
    ax.set_xlim(left=0)
    ax.legend(loc='upper right', markerscale=4)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.close(fig)


def _write_flags(ms, grid, flags):
    """Add the flags of the blocks to FLAG; returns the part of the data in the MS that is newly flagged."""
    from casacore.tables import table
    channels = np.repeat(np.arange(len(grid['start'])), np.diff(np.append(grid['start'], len(grid['freqs']))))
    new = 0
    with table(ms, readonly=False, ack=False) as t:
        shape = t.getcell('FLAG', 0).shape
        slots = np.flatnonzero(flags.any(1).reshape(-1, len(grid['ant1'])).any(1))
        for slot in slots:
            first, last = np.searchsorted(grid['slot'], [slot, slot + 1])
            for start in range(first, last, 20000):
                number = min(20000, last - start)
                add = flags[grid['key'][start:start + number]][:, channels]
                column = t.getcol('FLAG', start, number)
                new += int((add[..., None] & ~column).sum())
                t.putcol('FLAG', column | add[..., None], start, number)
        return new / (t.nrows() * float(np.prod(shape)))


def flag_constant_interference(ms, cycle, plotdir=None, column='CORRECTED_DATA', model='MODEL_DATA', write=True,
                               final=False):
    """
    Flag constant interference near u=0 in one MS, found in the difference of two columns.

    Parameters
    ----------
    ms : str
        Measurement Set in time order.
    cycle : int
        Selfcal cycle, for the names of the plot and the result file.
    plotdir : str, optional
        Directory for a plot and a json file with the result.
    column, model : str
        Calibrated data and model. Without a model (None) the column has the residuals.
    write : bool
        False to only report what would be flagged.
    final : bool
        Search at the end of the run, after the last cycle; only used to label the result.

    Returns
    -------
    dict
        Result, with the newly flagged part of the data in 'new'.
    """
    from casacore.tables import table
    with table(ms + '::ANTENNA', ack=False) as t:
        names = t.getcol('NAME')
    grid = _layout(ms)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(ms)), prefix='interference_',
                                     ignore_cleanup_errors=True) as tmp:
        # one process per column: the sums of the residuals are the difference of the sums
        files = [os.path.join(tmp, f'{k}.npz') for k in range(2)]
        jobs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), '--sums', ms, name, output])
                for name, output in zip((column, model), files) if name]
        if any([job.wait() for job in jobs]):
            raise RuntimeError(f'reading {column} or {model} of {ms} failed')
        data = _load(files[0])
        total, good = data['total'], (data['count'].sum(-1) >= MIN_FILL * grid['full']) & ~data['bad']
        if model:
            pred = _load(files[1])
            total = total - pred['total']
            # the sums only belong together if they are of the same visibilities
            good &= ~pred['bad'] & (data['count'] == pred['count']).all(-1)
        weight = data['weight']
    power = np.divide(np.abs(total) ** 2, weight, out=np.zeros(weight.shape), where=weight > 0).max(-1)
    power[~good] = np.nan
    rows = np.bincount(grid['key'], minlength=grid['nblock']).clip(1)
    mean = [np.bincount(grid['key'], weights=grid['uvw'][:, k], minlength=grid['nblock']) / rows for k in (0, 1)]
    ends = np.append(grid['start'], len(grid['freqs']))
    freqs = np.array([grid['freqs'][a:b].mean() for a, b in zip(ends[:-1], ends[1:])])
    u, v = (np.abs(m)[:, None] * freqs / LIGHT for m in mean)
    umax = u_limit(grid['declination'])
    flags, result, ratio = find_interference(power, u, np.hypot(u, v), freqs, umax)
    result.update(cycle=cycle, umax=float(umax), new=0., sparse=0, final=final)
    if flags.any():
        excess = np.where(flags, np.nan_to_num(ratio), 0.)
        share = excess.sum(1).reshape(-1, len(grid['ant1'])).sum(0)
        top = np.argsort(share)[::-1][:6]
        result['baselines'] = [[f"{names[grid['ant1'][k]]}-{names[grid['ant2'][k]]}", float(share[k] / share.sum())]
                               for k in top if share[k] > 0]
        # what is left of blocks that are mostly flagged is too little to compare, and is often interference as well
        sparse = ~good & (data['count'].sum(-1) > 0) & (u <= umax) & (np.hypot(u, v) >= UV_MIN)
        result['sparse'] = int(sparse.sum())
        if write:
            result['new'] = _write_flags(ms, grid, flags | sparse)
    label = os.path.basename(ms.rstrip('/'))
    moment = 'end of the run' if final else f'cycle {cycle}'
    if plotdir is not None:
        os.makedirs(plotdir, exist_ok=True)
        base = os.path.join(plotdir, f'interference_selfcalcycle{cycle:03d}')
        with open(base + '.json', 'w') as f:
            json.dump(result, f, indent=1)
        _plot(base + '.png', u, ratio, flags, umax, f'{label}, {moment}')
    if result['threshold'] is None:
        message = 'none found'
    elif not result['applied']:
        message = (f"WARNING: strong residuals in {100 * result['found']:.0f}% of the data near u=0: too many to be "
                   'interference that can be flagged, nothing is flagged')
    else:
        done = f"flagged {100 * result['new']:.2f}% of all data" if write else 'found, not flagged'
        message = (f"{done} ({100 * result['found']:.0f}% of the data near u=0, "
                   f"more than {result['threshold']:g} times the typical power); strongest on "
                   + ', '.join(f'{name} ({100 * f:.0f}%)' for name, f in result['baselines']))
    if __name__ != '__main__':
        from submods.runtime_utils import get_logger
        get_logger().info('Constant interference in %s (|u| < %.0f wavelengths): %s', label, umax, message)
    print(f'Constant interference in {label} (|u| < {umax:.0f} wavelengths): {message}')
    return result


if __name__ == '__main__':
    if sys.argv[1] == '--sums':
        block_sums(*sys.argv[2:5])
    else:  # constant_interference.py MS PLOTDIR [RESIDUAL_COLUMN]: only show what would be flagged
        columns = dict(column=sys.argv[3], model=None) if len(sys.argv) > 3 else {}
        print(json.dumps(flag_constant_interference(sys.argv[1], 0, sys.argv[2], write=False, **columns)))
