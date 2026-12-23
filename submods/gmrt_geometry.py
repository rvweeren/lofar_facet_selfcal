"""Antenna positions and UVW geometry of GMRT Measurement Sets.

In an MS made with CASA importgmrt from a gvfits UVFITS file the array position is right, but the
offsets of the antennas from it are in a frame rotated by the longitude of the array instead of in
ITRF. The UVW column comes from the correlator and is right. UVWs computed from such positions (by
DP3 for time slots it inserts, or with mscal.UVWJ2000) are wrong. A rotation of the antenna offsets
around the Earth axis is equivalent to a time offset, so the time offset for which the computed UVWs
match the stored ones shows whether the positions have to be rotated.

TIME is used in the reference frame given by its column keywords, as mscal does. importgmrt labels it
TAI; in MSs where that label was lost, the measured offset contains the difference with UTC.
"""

import numpy as np
from casacore.measures import measures
from casacore.quanta import quantity
from casacore.tables import table  # type: ignore

SIDEREAL_DAY = 86164.0905  # s
# time offset (s) used when it cannot be measured: the longitude of the GMRT in sidereal time
GMRT_LONGITUDE_OFFSET = 17723.0
REFERENCE_ANTENNA = 'C02'  # antenna at the array position


def _column_ref(tab, column, default):
    """Measure reference code of a column."""
    keywords = tab.getcolkeywords(column)
    return str(keywords.get('MEASINFO', {}).get('Ref', default))


def _array_position(ms):
    """Array position (ITRF, m): the importuvfits keyword, else the reference antenna, else the mean."""
    with table(ms + '::ANTENNA', ack=False) as t:
        positions = t.getcol('POSITION')
        names = list(t.getcol('NAME'))
        keywords = t.getcolkeywords('POSITION')
    if 'ARRAY_POSITION' in keywords:
        position = np.asarray(keywords['ARRAY_POSITION'], dtype=float)
        if position.shape == (3,) and np.linalg.norm(position) > 6e6:
            return position
    if REFERENCE_ANTENNA in names:
        return positions[names.index(REFERENCE_ANTENNA)]
    return np.mean(positions, axis=0)


def longitude_offset(ms):
    """East longitude of the array expressed in sidereal time (s)."""
    x, y, _ = _array_position(ms)
    return np.arctan2(y, x) / (2 * np.pi) * SIDEREAL_DAY


def _sample_rows(ms, nsample):
    """Times, fields, antennas and UVWs of rows on long baselines with unflagged data, spread in time."""
    with table(ms, ack=False) as t:
        if t.nrows() == 0:
            return None
        rows = np.unique(np.linspace(0, t.nrows() - 1, min(t.nrows(), 20000)).astype(np.int64))
        sel = t.selectrows(rows)
        ant1, ant2 = sel.getcol('ANTENNA1'), sel.getcol('ANTENNA2')
        uvw = sel.getcol('UVW')
        time, field = sel.getcol('TIME'), sel.getcol('FIELD_ID')
        sel.close()
        length = np.linalg.norm(uvw, axis=1)
        cross = (ant1 != ant2) & (length > 0)
        if not np.any(cross):
            return None
        candidates = np.flatnonzero(cross & (length >= np.median(length[cross])))
        # rows without any unflagged data can be time slots inserted by DP3, which have computed UVWs;
        # draw evenly in time, and more often if many rows are flagged
        chosen = []
        for step in (1, 5, 25):
            picks = candidates[np.linspace(0, len(candidates) - 1, min(len(candidates), nsample * step)).astype(int)]
            chosen = [i for i in np.unique(picks)
                      if not t.getcell('FLAG_ROW', int(rows[i])) and not np.all(t.getcell('FLAG', int(rows[i])))]
            if len(chosen) >= nsample // 2:
                break
        if len(chosen) < 3:
            return None
        chosen = np.asarray(chosen)[np.unique(np.linspace(0, len(chosen) - 1, min(len(chosen), nsample)).astype(int))]
    return time[chosen], field[chosen], ant1[chosen], ant2[chosen], uvw[chosen]


def _compute_uvw(sample, positions, directions, time_ref, dir_ref, offset):
    """UVWs (m, J2000) of the sampled rows from the antenna positions, with an offset (s) added to TIME."""
    times, fields, ant1, ant2, _ = sample
    out = np.empty((len(times), 3))
    for i, (time, field, a1, a2) in enumerate(zip(times, fields, ant1, ant2)):
        dm = measures()
        dm.do_frame(dm.epoch(time_ref, quantity(float(time + offset), 's')))
        dm.do_frame(dm.position('ITRF', *(quantity(float(x), 'm') for x in positions[a1])))
        ra, dec = directions[field]
        dm.do_frame(dm.direction(dir_ref, quantity(float(ra), 'rad'), quantity(float(dec), 'rad')))
        baseline = dm.baseline('ITRF', *(quantity(float(x), 'm') for x in positions[a2] - positions[a1]))
        out[i] = dm.to_uvw(dm.measure(baseline, 'J2000'))['xyz'].get_value('m')
    return out


def measure_uvw_time_offset(ms, nsample=40, tolerance=2e-3, max_shift=120.):
    """
    Time offset for which UVWs computed from the antenna positions match the stored UVWs.

    Parameters
    ----------
    ms : str
        Measurement Set (not modified).
    nsample : int, optional
        Number of rows compared.
    tolerance : float, optional
        Largest accepted median difference, relative to the baseline length.
    max_shift : float, optional
        Largest accepted deviation (s) from 0 or from the array longitude in sidereal time.

    Returns
    -------
    tuple or None
        (offset in s to add to TIME, median relative difference, True if the antenna offsets are
        rotated by the longitude). None if no offset reproduces the stored UVWs or the MS has too
        few unflagged rows.
    """
    sample = _sample_rows(ms, nsample)
    if sample is None:
        return None
    with table(ms + '::ANTENNA', ack=False) as t:
        positions = t.getcol('POSITION')
    with table(ms + '::FIELD', ack=False) as t:
        directions = [np.ravel(t.getcell('PHASE_DIR', row))[:2] for row in range(t.nrows())]
        dir_ref = _column_ref(t, 'PHASE_DIR', 'J2000')
    with table(ms, ack=False) as t:
        time_ref = _column_ref(t, 'TIME', 'UTC')
    stored = sample[-1]
    length = np.linalg.norm(stored, axis=1)

    def difference(offset):
        return stored - _compute_uvw(sample, positions, directions, time_ref, dir_ref, offset)

    best = None
    for start, rotated in ((0., False), (longitude_offset(ms), True)):
        offset, step = start, 5.
        for _ in range(3):  # the UVWs are nearly linear in time over a few minutes
            diff = difference(offset)
            slope = (diff - difference(offset + step)) / step
            # normalised to the baseline length, so that all baselines count equally
            change = np.sum(slope * diff / length[:, None]**2) / np.sum((slope / length[:, None])**2)
            offset += float(np.clip(change, -max_shift, max_shift))
        if abs(offset - start) > max_shift:
            continue
        residual = float(np.median(np.linalg.norm(difference(offset), axis=1) / length))
        if residual < tolerance and (best is None or residual < best[1]):
            best = (offset, residual, rotated)
    return best


def uvw_time_offset(ms):
    """Time offset (s) for UVWs computed from the antenna positions of a GMRT MS, measured if possible."""
    result = measure_uvw_time_offset(ms)
    if result is None:
        print(f'WARNING: {ms}: no time offset reproduces the stored UVWs (or too few unflagged data), '
              f'using {GMRT_LONGITUDE_OFFSET:.1f} s')
        return GMRT_LONGITUDE_OFFSET
    return result[0]


def rotate_antenna_offsets(positions, centre):
    """Rotate antenna offsets around the Earth axis by the longitude of the array position."""
    longitude = np.arctan2(centre[1], centre[0])
    c, s = np.cos(longitude), np.sin(longitude)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return centre + (positions - centre) @ rotation.T


def fix_antenna_positions(ms):
    """
    Put the antenna positions of a GMRT MS in ITRF, if the stored UVWs show that they are not.

    The ANTENNA table is modified in place. An MS with correct positions (including one repaired
    before) is not changed.

    Parameters
    ----------
    ms : str
        Measurement Set.

    Returns
    -------
    str
        'fixed', 'correct', or 'unknown' (the stored UVWs match neither case; not changed).
    """
    result = measure_uvw_time_offset(ms)
    if result is None:
        return 'unknown'
    if not result[2]:
        return 'correct'
    centre = _array_position(ms)
    with table(ms + '::ANTENNA', ack=False, readonly=False) as t:
        original = t.getcol('POSITION')
        t.putcol('POSITION', rotate_antenna_offsets(original, centre))
    check = measure_uvw_time_offset(ms)
    if check is None or check[2]:
        with table(ms + '::ANTENNA', ack=False, readonly=False) as t:
            t.putcol('POSITION', original)
        return 'unknown'
    return 'fixed'
