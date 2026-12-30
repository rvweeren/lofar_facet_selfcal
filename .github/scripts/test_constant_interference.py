"""Tests of --flag-constant-interference (submods/constant_interference.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('casacore.tables')
from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submods import constant_interference as ci  # noqa: E402

NANT, NTIME, NCHAN, STEP = 14, 180, 48, 40.
FREQS = 400e6 + 0.75e6 * np.arange(NCHAN)
UMAX = ci.u_limit(np.radians(60.))


def make_ms(path, interference=0., sky=0., seed=1, corrupt=None, channels=np.s_[:]):
    """Two-hour observation with unit noise on top of a model; amplitudes in units of the noise."""
    names = ('CORRECTED_DATA', 'MODEL_DATA')
    default_ms(path, maketabdesc([makearrcoldesc(c, 0j, ndim=2) for c in names] +
                                 [makearrcoldesc('WEIGHT_SPECTRUM', 0., ndim=2)])).close()
    pairs = [(i, j) for i in range(NANT) for j in range(i, NANT)]
    rng = np.random.default_rng(seed)
    x, y = np.random.default_rng(3).uniform(-1200., 1200., (2, NANT))
    ant1, ant2 = np.tile(np.array(pairs), (NTIME, 1)).T
    time = np.repeat(STEP * np.arange(NTIME), len(pairs))
    angle = ci.EARTH_ROTATION * time - 0.25
    dx, dy = x[ant2] - x[ant1], y[ant2] - y[ant1]
    uvw = np.stack([dx * np.cos(angle) - dy * np.sin(angle), dx * np.sin(angle) + dy * np.cos(angle), 0. * dx], 1)
    shape = (len(ant1), NCHAN, 2)

    def noise():
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
    u = uvw[:, :1] * FREQS / ci.LIGHT
    v = uvw[:, 1:2] * FREQS / ci.LIGHT
    # fringes of a signal from the ground (smeared within an integration), and of a source 0.2 degree from the phase centre
    rate = u * 0.5 * ci.EARTH_ROTATION
    fringe = (np.sinc(rate * STEP) * np.exp(2j * np.pi * rate * time[:, None]))[..., None]
    source = np.exp(2j * np.pi * (u * 0.0025 + v * 0.0025))[..., None]
    model = 5. * np.exp(2j * np.pi * u * 0.001)[..., None] * np.ones(2)
    data = model + noise() + sky * source
    data[:, channels] += interference * fringe[:, channels]
    with table(path, readonly=False, ack=False) as t:
        t.addrows(shape[0])
        for name, values in dict(TIME=5e9 + time, INTERVAL=np.full(shape[0], STEP), UVW=uvw,
                                 ANTENNA1=ant1.astype(np.int32), ANTENNA2=ant2.astype(np.int32)).items():
            t.putcol(name, values)
        t.putcol('MODEL_DATA', model.astype(np.complex64))
        if corrupt is not None:
            data[corrupt] = np.nan
        t.putcol('CORRECTED_DATA', data.astype(np.complex64))
        t.putcol('WEIGHT_SPECTRUM', np.ones(shape))
        t.putcol('FLAG', np.zeros(shape, dtype=bool))
    with table(path + '::ANTENNA', readonly=False, ack=False) as t:
        t.addrows(NANT)
        t.putcol('NAME', [f'A{k:02d}' for k in range(NANT)])
    with table(path + '::SPECTRAL_WINDOW', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('CHAN_FREQ', 0, FREQS)
    with table(path + '::FIELD', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('PHASE_DIR', 0, np.array([[1., np.radians(60.)]]))
    return path


def flags_of(path):
    with table(path, ack=False) as t:
        u = np.abs(t.getcol('UVW')[:, :1] * FREQS / ci.LIGHT)
        return t.getcol('FLAG'), u


def test_interference_near_zero_is_flagged(tmp_path):
    path = make_ms(str(tmp_path / 'a.ms'), interference=1.6)
    result = ci.flag_constant_interference(path, 3, plotdir=str(tmp_path / 'plots'))
    flags, u = flags_of(path)
    assert result['applied'] and result['new'] == pytest.approx(flags.mean())
    assert 0.1 < result['strong_near'] <= ci.MAX_FLAG
    assert not flags[u > 1.2 * UMAX].any()
    assert (flags == flags[..., :1]).all()
    written = json.loads((tmp_path / 'plots' / 'interference_selfcalcycle003.json').read_text())
    assert written['cycle'] == 3 and written['baselines']
    assert (tmp_path / 'plots' / 'interference_selfcalcycle003.png').is_file()
    # what is flagged is not counted again
    again = ci.flag_constant_interference(path, 5)
    assert again['new'] < 0.3 * result['new']


@pytest.mark.parametrize('kwargs', [dict(), dict(sky=0.4), dict(sky=3.)], ids=['noise', 'weak source', 'strong source'])
def test_data_without_interference_stay_as_they_are(tmp_path, kwargs):
    path = make_ms(str(tmp_path / 'a.ms'), **kwargs)
    result = ci.flag_constant_interference(path, 3)
    assert result['near'] > 500 and result['threshold'] is None and result['new'] == 0.
    assert not flags_of(path)[0].any()


def test_at_most_half_is_flagged_if_nearly_everything_is_strong():
    rng = np.random.default_rng(1)
    u = np.where(np.arange(4000) % 4, 1000., 50.)[:, None]
    power = rng.exponential(size=u.shape) * np.where(u < 200., 100., 1.)
    flags, result, ratio = ci.find_interference(power, u, np.full(u.shape, 2000.), np.array([4e8]), 200.)
    near = u < 200.
    assert (ratio[near] > ci.THRESHOLDS[0]).mean() > 0.9
    assert result['applied'] and 0.2 < flags[near].mean() <= ci.MAX_FLAG and not flags[~near].any()
    assert ratio[flags].min() > ratio[near & ~flags].max()


def test_nothing_is_flagged_if_all_blocks_exceed_all_thresholds():
    u = np.where(np.arange(4000) % 4, 1000., 50.)[:, None]
    power = np.where(u < 200., 1e6, 1.)
    flags, result, _ = ci.find_interference(power, u, np.full(u.shape, 2000.), np.array([4e8]), 200.)
    assert not flags.any() and result['found'] > ci.MAX_FLAG and not result['applied']


def test_narrow_interference_is_found(tmp_path):
    path = make_ms(str(tmp_path / 'a.ms'), interference=3., channels=np.s_[::8])
    assert ci.flag_constant_interference(path, 3)['applied']
    flags = flags_of(path)[0].mean((0, 2))
    assert flags[::8].min() > 5 * flags[4::8].max()


@pytest.mark.parametrize('interference', [0., 1.5])
def test_rest_of_mostly_flagged_blocks_is_only_flagged_with_interference(tmp_path, interference):
    path = make_ms(str(tmp_path / 'a.ms'), interference=interference)
    before, u = flags_of(path)
    before[np.arange(len(before)) % 11 != 0, :8] = True
    before[:, :8, 1] = True  # leaves less than MIN_FILL in these channels
    with table(path, readonly=False, ack=False) as t:
        uv = np.hypot(*t.getcol('UVW')[:, :2].T)[:, None] * FREQS / ci.LIGHT
        t.putcol('FLAG', before)
    result = ci.flag_constant_interference(path, 1)
    after, _ = flags_of(path)
    rest = (u < 0.8 * UMAX) & (uv > 1.2 * ci.UV_MIN)
    rest[:, 8:] = False
    rest = rest[..., None] & ~before
    assert rest.any() and result['applied'] == (interference > 0)
    assert after[rest].mean() == (1. if interference else 0.)
    assert not (after & ~before)[u > 1.5 * UMAX].any()


def test_invalid_visibilities_do_not_matter(tmp_path):
    corrupt = np.s_[::997, 5, 0]
    result = ci.flag_constant_interference(make_ms(str(tmp_path / 'a.ms'), interference=1.6, corrupt=corrupt), 3)
    assert result['applied']


def test_only_report(tmp_path):
    path = make_ms(str(tmp_path / 'a.ms'), interference=1.6)
    assert ci.flag_constant_interference(path, 3, write=False)['applied']
    assert not flags_of(path)[0].any()


def test_residual_column_gives_the_same_result(tmp_path):
    path = make_ms(str(tmp_path / 'a.ms'), interference=1.6)
    first = ci.flag_constant_interference(path, 3, write=False)
    with table(path, readonly=False, ack=False) as t:
        t.putcol('CORRECTED_DATA', t.getcol('CORRECTED_DATA') - t.getcol('MODEL_DATA'))
    second = ci.flag_constant_interference(path, 3, column='CORRECTED_DATA', model=None, write=False)
    assert second['found'] == pytest.approx(first['found'], rel=0.02)


def test_few_blocks_give_no_flags():
    power, u = np.full((30, 2), 100.), np.zeros((30, 2))
    flags, result, _ = ci.find_interference(power, u, np.full((30, 2), 2000.), np.array([4e8, 4.03e8]), 200.)
    assert not flags.any() and result['threshold'] is None


def test_u_limit_follows_the_fringe_rate():
    assert ci.u_limit(0.) == pytest.approx(ci.u_limit(np.radians(60.)) / 2)
    assert ci.u_limit(np.radians(89.9)) == pytest.approx(3 * ci.u_limit(0.))
