"""
Flagged data and weights of the Measurement Sets at the start and at the end of a self-calibration.

The flagged part is stored per baseline length and frequency, and the average weight of the unflagged data per antenna
and frequency, in misc/data_quality.json. The HTML report shows them on the page with the Measurement Sets. A sample of
the time slots is read, which is enough for these averages and takes little time.
"""
import json
import os

import numpy as np

from submods.runtime_utils import get_logger

STATE_FILE = os.path.join('misc', 'data_quality.json')
LIGHT = 299792458.0
SLOTS = 300           # time slots that are read
MAX_ROWS = 400000     # rows that are read at most
LENGTH_BINS = 12
FREQUENCY_BINS = 200


def _ratio(part, total):
    """part / total as a list, None where total is 0."""
    return [float(p / t) if t > 0 else None for p, t in zip(part, total)]


def measure(ms, edges=None):
    """
    Flagged part and average weight of a sample of one MS (parallel hands, cross-correlations).

    Parameters
    ----------
    ms : str
        Measurement Set.
    edges : list of float, optional
        Limits of the baseline length ranges in wavelengths, to use the same ones as in an earlier measurement.

    Returns
    -------
    dict
        flagged (total), edges, flagged_length, freqs (MHz), flagged_freq, antennas, flagged_antenna, weight_antenna
        and weight_freq (average weight of unflagged data).
    """
    from casacore.tables import table
    with table(ms + '::ANTENNA', ack=False) as t:
        names = [str(name) for name in t.getcol('NAME')]
    with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
        freqs = np.asarray(t.getcell('CHAN_FREQ', 0), dtype=float)
    with table(ms, ack=False) as t:
        ant1, ant2, uvw = (t.getcol(name) for name in ('ANTENNA1', 'ANTENNA2', 'UVW'))
        nrows = len(ant1)
        length = np.hypot(uvw[:, 0], uvw[:, 1]) * freqs.mean() / LIGHT
        cross = ant1 != ant2
        if not cross.any():
            raise ValueError('no cross-correlations')
        if edges is None:
            low, high = np.percentile(length[cross & (length > 0)], [0.5, 100.])
            edges = np.geomspace(low, high * 1.001, LENGTH_BINS + 1).tolist()
        slot = max(1, int(round(nrows / len(np.unique(t.getcol('TIME'))))))
        number = max(1, min(SLOTS, nrows // slot, MAX_ROWS // slot))
        # the middle of equal parts of the MS: the first and last time slots are often flagged
        starts = np.unique(((np.arange(number) + 0.5) * (nrows // slot) / number).astype(int)) * slot
        nbin = min(FREQUENCY_BINS, len(freqs))
        first = np.linspace(0, len(freqs), nbin, endpoint=False).astype(int)
        size = np.diff(np.append(first, len(freqs)))
        count, flagged = (np.zeros((len(starts) * slot, nbin)) for _ in range(2))
        weight, used = (np.zeros((len(starts) * slot, nbin)) for _ in range(2))
        rows = (starts[:, None] + np.arange(slot)).ravel()
        has_weights = 'WEIGHT_SPECTRUM' in t.colnames()
        for k, start in enumerate(starts):
            part = slice(k * slot, (k + 1) * slot)
            flag = t.getcol('FLAG', int(start), slot)[..., [0, -1]]
            if 'FLAG_ROW' in t.colnames():
                flag = flag | t.getcol('FLAG_ROW', int(start), slot)[:, None, None]
            count[part] = 2. * size
            flagged[part] = np.add.reduceat(flag.sum(-1), first, axis=1)
            if has_weights:
                w = t.getcol('WEIGHT_SPECTRUM', int(start), slot)[..., [0, -1]]
                good = ~flag & np.isfinite(w) & (w > 0)
                weight[part] = np.add.reduceat(np.where(good, w, 0.).sum(-1), first, axis=1)
                used[part] = np.add.reduceat(good.sum(-1), first, axis=1)
    use = cross[rows]
    rows, count, flagged, weight, used = (array[use] for array in (rows, count, flagged, weight, used))
    bins = np.digitize(length[rows], edges) - 1
    inside = (bins >= 0) & (bins < len(edges) - 1)

    def per_length(values):
        return np.bincount(bins[inside], weights=values.sum(1)[inside], minlength=len(edges) - 1)

    def per_antenna(values):
        return sum(np.bincount(ant[rows], weights=values.sum(1), minlength=len(names)) for ant in (ant1, ant2))
    present = per_antenna(count) > 0

    def antennas(part, total):
        return [v for v, keep in zip(_ratio(per_antenna(part), per_antenna(total)), present) if keep]
    return dict(flagged=float(flagged.sum() / count.sum()), slots=len(starts), edges=[float(e) for e in edges],
                flagged_length=_ratio(per_length(flagged), per_length(count)),
                freqs=[float(freqs[a:a + n].mean() / 1e6) for a, n in zip(first, size)],
                flagged_freq=_ratio(flagged.sum(0), count.sum(0)),
                antennas=[name for name, keep in zip(names, present) if keep],
                flagged_antenna=antennas(flagged, count), weight_antenna=antennas(weight, used),
                weight_freq=_ratio(weight.sum(0), used.sum(0)))


def read_state(filename=STATE_FILE):
    try:
        with open(filename) as f:
            state = json.load(f)
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def record(mslist, stage, filename=STATE_FILE):
    """
    Measure the MSs and store the result; problems are logged and do not stop the run.

    Parameters
    ----------
    mslist : list of str
        Measurement Sets.
    stage : str
        'start' (removes earlier results) or 'end'.
    """
    state = {} if stage == 'start' else read_state(filename)
    for ms in mslist:
        entry = state.setdefault(str(ms), {})
        try:
            entry[stage] = measure(ms, edges=(entry.get('start') or {}).get('edges'))
        except Exception:
            entry.pop(stage, None)
            get_logger().warning('Could not measure the flagged data and weights of %s', ms, exc_info=True)
            continue
        get_logger().info('Flagged data of %s at the %s: %.1f%% (sample of %d time slots)', ms, stage,
                    100. * entry[stage]['flagged'], entry[stage]['slots'])
    try:
        os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
        with open(filename + '.tmp', 'w') as f:
            json.dump(state, f)
        os.replace(filename + '.tmp', filename)  # the live report can read the file during the run
    except OSError:
        get_logger().warning('Could not write %s', filename, exc_info=True)
    return state
