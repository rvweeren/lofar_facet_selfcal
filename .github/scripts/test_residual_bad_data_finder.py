"""Tests of the uv selection and coherent averaging of submods/residual_bad_data_finder.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('casacore.tables')
from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submods import residual_bad_data_finder as rb  # noqa: E402

NANT, NTIME, NCHAN = 6, 40, 32
FREQS = 400e6 + 1e6 * np.arange(NCHAN)
BAD = (1, 4)


@pytest.fixture(scope='module')
def ms(tmp_path_factory):
    """Unit noise per visibility; baseline 1-4 lies at u=0 and has a constant signal below the noise."""
    path = str(tmp_path_factory.mktemp('ms') / 'test.ms')
    desc = maketabdesc([makearrcoldesc('RESIDUAL_DATA', 0j, ndim=2), makearrcoldesc('WEIGHT_SPECTRUM', 0., ndim=2)])
    default_ms(path, desc).close()
    pairs = [(i, j) for i in range(NANT) for j in range(i, NANT)]
    nrow = len(pairs) * NTIME
    ant1, ant2 = np.tile(np.array(pairs), (NTIME, 1)).T
    rng = np.random.default_rng(1)
    noise = (rng.normal(size=(nrow, NCHAN, 2)) + 1j * rng.normal(size=(nrow, NCHAN, 2))) / np.sqrt(2)
    bad = (ant1 == BAD[0]) & (ant2 == BAD[1])
    noise[bad] += 0.4
    uvw = np.zeros((nrow, 3))
    uvw[:, 0] = np.where(bad, 0., 1000. * (ant2 - ant1))
    uvw[:, 1] = 1500. * (ant2 != ant1)
    with table(path, readonly=False, ack=False) as t:
        t.addrows(nrow)
        t.putcol('TIME', np.repeat(5e9 + 10. * np.arange(NTIME), len(pairs)))
        t.putcol('INTERVAL', np.full(nrow, 10.))
        t.putcol('ANTENNA1', ant1.astype(np.int32))
        t.putcol('ANTENNA2', ant2.astype(np.int32))
        t.putcol('UVW', uvw)
        t.putcol('RESIDUAL_DATA', noise * 0.5)
        t.putcol('WEIGHT_SPECTRUM', np.full((nrow, NCHAN, 2), 4.))
        t.putcol('FLAG', np.zeros((nrow, NCHAN, 2), dtype=bool))
    with table(path + '/ANTENNA', readonly=False, ack=False) as t:
        t.addrows(NANT)
        t.putcol('NAME', [f'A{i}' for i in range(NANT)])
    with table(path + '/DATA_DESCRIPTION', readonly=False, ack=False) as t:
        t.addrows(1)
    with table(path + '/POLARIZATION', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('CORR_TYPE', 0, np.array([5, 8], dtype=np.int32))
    with table(path + '/SPECTRAL_WINDOW', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('CHAN_FREQ', 0, FREQS)
        t.putcell('CHAN_WIDTH', 0, np.full(NCHAN, 1e6))
    return path


def run(path, **kwargs):
    return rb.calculate_diagnostic(Path(path), 'RESIDUAL_DATA', 'auto', kwargs.pop('seconds', 100.), 8, 1, 0., 70,
                                   **kwargs)


def antenna_score(result):
    total = np.nansum(result.scores * result.sample_counts, axis=(0, 1))
    return total / np.maximum(result.sample_counts.sum(axis=(0, 1)), 1)


def test_default_is_unselected(ms):
    result = run(ms)
    assert result.selected_cross_samples == result.total_cross_samples == result.valid_cross_samples
    assert result.selection == ''
    assert np.allclose(antenna_score(result), 1., atol=0.1)


def test_u_selection_keeps_only_the_baseline_near_zero(ms):
    result = run(ms, u_max=100.)
    counts = result.sample_counts.sum(axis=(0, 1))
    assert np.flatnonzero(counts).tolist() == list(BAD)
    assert counts[BAD[0]] == NTIME * NCHAN * 2 == result.selected_cross_samples


def test_uv_limits_are_applied_per_channel():
    uvw = np.array([[0., 3000., 0.], [0., -3000., 50.]])
    wavenumbers = np.array([1., 2.])
    assert rb.select_uv_samples(uvw, wavenumbers, None, 4000., None).tolist() == [[False, True]] * 2
    assert rb.select_uv_samples(uvw, wavenumbers, None, None, 3000.).tolist() == [[True, False]] * 2


def test_coherent_average_shows_a_signal_below_the_noise(ms):
    # the averages have 10 times x 8 channels, so 0.4^2 x 80 is added to the unit noise power
    plain, coherent = (antenna_score(run(ms, u_max=100., coherent=c))[BAD[0]] for c in (False, True))
    assert plain == pytest.approx(1.16, abs=0.05)
    assert coherent == pytest.approx(1 + 0.16 * 80, rel=0.15)
    everything = antenna_score(run(ms, coherent=True))
    assert everything[BAD[0]] > 2. * everything[0]
    assert everything[0] == pytest.approx(1., abs=0.25)


def test_coherent_average_of_single_samples_equals_the_plain_power(ms):
    plain, coherent = (rb.calculate_diagnostic(Path(ms), 'RESIDUAL_DATA', 'auto', None, 1, 1, 0., 1000, coherent=c)
                       for c in (False, True))
    assert np.allclose(plain.scores, coherent.scores, equal_nan=True)


def test_swapped_antennas_add_up(ms, tmp_path):
    """Rows with the antennas the other way around have the conjugate visibility."""
    path = str(tmp_path / 'swap.ms')
    with table(ms, ack=False) as t:
        t.copy(path, deep=True).close()
    with table(path, readonly=False, ack=False) as t:
        a1, a2, data = t.getcol('ANTENNA1'), t.getcol('ANTENNA2'), t.getcol('RESIDUAL_DATA')
        odd = np.arange(len(a1)) % 2 == 1
        a1[odd], a2[odd] = a2[odd], a1[odd].copy()
        data[odd] = data[odd].conj()
        t.putcol('ANTENNA1', a1)
        t.putcol('ANTENNA2', a2)
        t.putcol('RESIDUAL_DATA', data)
    assert np.allclose(run(ms, coherent=True).scores, run(path, coherent=True).scores, equal_nan=True)


@pytest.mark.parametrize('arguments', [['--coherent'], ['--uv-min', '500', '--uv-max', '400']])
def test_bad_combinations_are_refused(ms, arguments):
    with pytest.raises(SystemExit):
        rb.main([ms] + arguments)


def test_command_line_writes_the_plots(ms, tmp_path):
    output = tmp_path / 'power.png'
    assert rb.main([ms, '--u-max', '100', '--coherent', '--time-bin-seconds', '100', '--channels-per-bin', '8',
                    '--output', str(output)]) == 0
    assert all((tmp_path / name).is_file() for name in ('power.png', 'power_time.png', 'power_freq.png'))
