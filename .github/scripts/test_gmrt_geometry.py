"""GMRT antenna positions and the UVW time offset (submods/gmrt_geometry.py)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip('casacore')
from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods import gmrt_geometry as geom  # noqa: E402
from submods.ms_fixes import fix_antenna_positions_gmrt  # noqa: E402
from submods.shadow_flag import detect_shadowed_antennas  # noqa: E402

CENTRE = np.array([1657004.629, 5797894.3801, 2073303.1705])
# offsets (m) from the array position in the local meridian frame, as importgmrt writes them
LOCAL = np.array([[0., 0., 0.], [50., 25., 30.], [-347., 2814., 953.], [-1349., 10200., 3343.],
                  [943., 633., -2806.], [-2705., -8103., 7817.]])
NAMES = ['C02', 'C05', 'E02', 'E05', 'S01', 'W05']
TIME0 = 5.0734e9
DIRECTION = (np.radians(44.68), np.radians(13.41))


def make_ms(path, rotated_positions, telescope='GMRT', time_ref='UTC', shift=0., flag_first=0, ntime=20):
    """MS with UVWs from the ITRF positions (at TIME + shift) and positions in either frame."""
    itrf = geom.rotate_antenna_offsets(CENTRE + LOCAL, CENTRE)
    nant = len(NAMES)
    pairs = [(i, j) for i in range(nant) for j in range(i + 1, nant)]
    times = np.repeat(TIME0 + 1200. * np.arange(ntime), len(pairs))
    ant1, ant2 = (np.tile([p[k] for p in pairs], ntime).astype(np.int32) for k in (0, 1))
    nrow = len(times)
    ms = default_ms(path, maketabdesc([makearrcoldesc('DATA', 0j, ndim=2)]))
    ms.addrows(nrow)
    ms.putcol('TIME', times)
    ms.putcolkeyword('TIME', 'MEASINFO', {'type': 'epoch', 'Ref': time_ref})
    ms.putcol('INTERVAL', np.full(nrow, 1200.))
    ms.putcol('ANTENNA1', ant1)
    ms.putcol('ANTENNA2', ant2)
    ms.putcol('DATA', np.ones((nrow, 2, 4), dtype=np.complex64))
    flag = np.zeros((nrow, 2, 4), dtype=bool)
    flag[:flag_first] = True
    ms.putcol('FLAG', flag)
    sample = (times, np.zeros(nrow, dtype=int), ant1, ant2, None)
    uvw = geom._compute_uvw(sample, itrf, [DIRECTION], time_ref, 'J2000', shift)
    uvw[:flag_first] = 1234.  # rows inserted with wrong coordinates
    ms.putcol('UVW', uvw)
    ms.close()
    with table(path + '::ANTENNA', readonly=False, ack=False) as t:
        t.addrows(nant)
        t.putcol('NAME', NAMES)
        t.putcol('POSITION', CENTRE + LOCAL if rotated_positions else itrf)
        t.putcol('DISH_DIAMETER', np.full(nant, 45.))
    with table(path + '::FIELD', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('PHASE_DIR', 0, np.array([DIRECTION]))
    with table(path + '::OBSERVATION', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('TELESCOPE_NAME', 0, telescope)
    return itrf


def positions(path):
    with table(path + '::ANTENNA', ack=False) as t:
        return t.getcol('POSITION')


def test_rotated_positions_are_fixed_once(tmp_path):
    ms = str(tmp_path / 'a.ms')
    itrf = make_ms(ms, rotated_positions=True)
    offset, residual, rotated = geom.measure_uvw_time_offset(ms)
    assert rotated and residual < 1e-4
    assert offset == pytest.approx(geom.longitude_offset(ms), abs=2.)
    assert geom.fix_antenna_positions(ms) == 'fixed'
    np.testing.assert_allclose(positions(ms), itrf, atol=1e-3)
    assert geom.fix_antenna_positions(ms) == 'correct'
    np.testing.assert_allclose(positions(ms), itrf, atol=1e-3)
    assert geom.uvw_time_offset(ms) == pytest.approx(0., abs=0.5)


def test_correct_positions_unchanged(tmp_path):
    ms = str(tmp_path / 'a.ms')
    itrf = make_ms(ms, rotated_positions=False)
    assert geom.fix_antenna_positions(ms) == 'correct'
    np.testing.assert_array_equal(positions(ms), itrf)


@pytest.mark.parametrize('rotated', [True, False])
def test_time_scale_difference_is_measured(tmp_path, rotated):
    # UVWs that belong to TIME - 37 s (TAI values in a column labelled UTC)
    ms = str(tmp_path / 'a.ms')
    make_ms(ms, rotated_positions=rotated, shift=-37.)
    expected = (geom.longitude_offset(ms) if rotated else 0.) - 37.
    assert geom.uvw_time_offset(ms) == pytest.approx(expected, abs=2.)


def test_time_reference_of_the_column_is_used(tmp_path):
    ms = str(tmp_path / 'a.ms')
    make_ms(ms, rotated_positions=False, time_ref='TAI')
    assert geom.uvw_time_offset(ms) == pytest.approx(0., abs=0.5)


def test_flagged_rows_are_not_used(tmp_path):
    # 12 of 20 time slots flagged, with wrong UVWs
    ms = str(tmp_path / 'a.ms')
    make_ms(ms, rotated_positions=True, flag_first=12 * 15)
    assert geom.fix_antenna_positions(ms) == 'fixed'


def test_unknown_geometry_is_left_alone(tmp_path):
    ms = str(tmp_path / 'a.ms')
    make_ms(ms, rotated_positions=True)
    with table(ms, readonly=False, ack=False) as t:
        t.putcol('UVW', -t.getcol('UVW')[::-1])
    before = positions(ms)
    assert geom.fix_antenna_positions(ms) == 'unknown'
    np.testing.assert_array_equal(positions(ms), before)
    assert geom.uvw_time_offset(ms) == geom.GMRT_LONGITUDE_OFFSET


def test_all_flagged(tmp_path):
    ms = str(tmp_path / 'a.ms')
    make_ms(ms, rotated_positions=True, flag_first=20 * 15)
    assert geom.measure_uvw_time_offset(ms) is None
    assert geom.fix_antenna_positions(ms) == 'unknown'


def test_other_telescopes_unchanged(tmp_path):
    ms = str(tmp_path / 'a.ms')
    make_ms(ms, rotated_positions=True, telescope='WSRT')
    before = positions(ms)
    fix_antenna_positions_gmrt([ms])
    np.testing.assert_array_equal(positions(ms), before)


def test_shadowing_same_before_and_after(tmp_path):
    ms = str(tmp_path / 'a.ms')
    make_ms(ms, rotated_positions=True, ntime=30)
    before = detect_shadowed_antennas(ms)
    fix_antenna_positions_gmrt([ms])
    after = detect_shadowed_antennas(ms)
    assert before  # C02 and C05 are close together
    assert before == after
