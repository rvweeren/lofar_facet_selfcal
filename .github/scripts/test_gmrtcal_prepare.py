"""Band selection, antennas without signal and interference ranges of --gmrtcal (submods/gmrt_cal)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip('casacore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods.gmrt_cal import prepare as prep  # noqa: E402
from submods.gmrt_cal.rfi import noisy_bins  # noqa: E402
from submods.h5_helpers.solution_qa import flag_isolated_solutions, isolated_channels  # noqa: E402

FREQS = np.linspace(300e6, 500e6, 2048)


def band():
    """Band shape that falls off at both ends, with narrow interference at 470 and 499 MHz."""
    f = FREQS / 1e6
    amp = 10. / (1 + np.exp(-(f - 312) / 4)) / (1 + np.exp((f - 488) / 2))
    amp[(np.abs(f - 470) < 0.3) | (np.abs(f - 499.5) < 0.2)] = 300.
    return np.stack([amp, 0.9 * amp], axis=1)


def test_usable_channels():
    start, n = prep.usable_channels(FREQS, [band()])
    lo, hi = FREQS[start] / 1e6, FREQS[start + n - 1] / 1e6
    assert 306 <= lo <= 311 and 484 <= hi <= 492
    assert n % prep.CHANNEL_MULTIPLE == 0


def test_usable_channels_flagged_hole_is_kept_inside():
    amp = band()
    amp[(FREQS > 360e6) & (FREQS < 380e6)] = np.nan
    assert prep.usable_channels(FREQS, [amp])[1] > 1700


@pytest.mark.parametrize('nchan', [2048, 4096, 8192])
@pytest.mark.parametrize('start, edges', [(300., (307.421875, 482.421875)), (550., (558.0078125, 723.6328125))])
def test_standard_range(nchan, start, edges, monkeypatch):
    """The same edges for every number of channels, also if the receiver band differs a little."""
    monkeypatch.setattr(prep, 'warn', lambda message: pytest.fail(message))
    width = 200e6 / nchan
    freqs = start * 1e6 + width * (np.arange(nchan) + 0.5)
    for low, high in ((0, 10), (6.7, 25), (7., 15.2)):  # MHz without signal at the edges
        amp = np.where((freqs > (start + low) * 1e6) & (freqs < (start + 200. - high) * 1e6), 1., 0.01)
        if start == 300. and high > 17:
            continue
        first, n = prep.usable_channels(freqs, [np.stack([amp, amp], axis=1)])
        assert n % prep.CHANNEL_MULTIPLE == 0
        assert ((freqs[first] - width / 2) / 1e6, (freqs[first + n - 1] + width / 2) / 1e6) == pytest.approx(edges, abs=1e-6)


def test_bad_edge_of_the_standard_range(monkeypatch):
    warnings = []
    monkeypatch.setattr(prep, 'warn', warnings.append)
    amp = band()
    amp[FREQS > 460e6] *= 0.01
    start, n = prep.usable_channels(FREQS, [amp])
    assert 455e6 < FREQS[start + n - 1] < 463e6 and n % prep.CHANNEL_MULTIPLE == 0 and len(warnings) == 1
    # a part of the band: no standard range and no warning
    part = FREQS < 400e6
    start, n = prep.usable_channels(FREQS[part], [band()[part]])
    assert n > 800 and len(warnings) == 1


def test_freqrange_option():
    start, n = prep.usable_channels(FREQS, [], [320, 460])
    assert FREQS[start] >= 320e6 and FREQS[start + n - 1] <= 460e6 and n > 1400
    for wrong in ([460, 320], [320], [600, 700]):
        with pytest.raises(ValueError, match='gmrtcal-freqrange'):
            prep.usable_channels(FREQS, [], wrong)


def stats(coh, amp):
    pair = lambda x: np.array([[v, v] if np.isscalar(v) else v for v in x], dtype=float)  # noqa: E731
    return dict(antennas=[f'A{i}' for i in range(len(coh))], coherence=pair(coh), antenna_amplitude=pair(amp))


def test_dead_antennas():
    dead = prep.dead_antennas(stats([.99, .98, .97, 0., .96, [.99, .02], .99], [1., 1., 1.1, 0., .05, [1., .9], .5]))
    assert set(dead) == {'A3', 'A4', 'A5'}
    assert 'one hand' in dead['A5'] and 'both hands' in dead['A3']


def test_weak_source_flags_no_antennas():
    assert prep.dead_antennas(stats([.1, .05, 0., .12], [1., 1., .1, 1.])) == {}


def test_isolated_channels():
    occupancy = np.ones(2048)
    f = FREQS / 1e6
    occupancy[(f > 340) & (f < 380)] = 0
    island = (f > 354) & (f < 355)
    occupancy[island] = 0.7
    occupancy[(f > 390) & (f < 391)] = 0        # narrow flagged range: both sides are kept
    occupancy[f < 320] = 0.35                   # partly flagged band edge is kept
    assert np.array_equal(isolated_channels(FREQS, occupancy), island)
    assert np.array_equal(isolated_channels(FREQS[::-1], occupancy[::-1]), island[::-1])


@pytest.mark.parametrize('width, kept', [(1., False), (2., False), (3., True), (4., True), (6., True)])
def test_block_is_kept_or_isolated_as_a_whole(width, kept):
    f = FREQS / 1e6
    block = (f > 400) & (f < 400 + width)
    isolated = isolated_channels(FREQS, block | (f < 380))
    assert not isolated[f < 380].any() and np.all(isolated[block] != kept)


def test_isolated_channels_edge_cases():
    assert not isolated_channels(FREQS, np.zeros(2048)).any()
    assert not isolated_channels(np.arange(4) * 50e6, np.array([1., 0, 1, 0])).any()


def test_flag_isolated_solutions_per_antenna(tmp_path):
    tables = pytest.importorskip('tables')
    h5 = str(tmp_path / 'bandpass.h5')
    f = FREQS / 1e6
    good = np.ones((1, 2, len(f), 2), dtype=bool)      # time, ant, freq, pol
    gap, island = (f > 340) & (f < 380), (f > 354) & (f < 355)
    good[:, 0, gap & ~island] = False                  # antenna A has an island, B only the gap
    good[:, 1, gap] = False
    with tables.open_file(h5, 'w') as H:
        sol = H.create_group('/', 'sol000')
        for name in ('amplitude000', 'phase000'):
            st = H.create_group(sol, name)
            for axis, values in (('time', [0.]), ('ant', np.array([b'A', b'B'])), ('freq', FREQS),
                                 ('pol', np.array([b'RR', b'LL']))):
                H.create_array(st, axis, values)
            for column, values in (('val', np.where(good, 1., np.nan)), ('weight', good.astype(float))):
                H.create_array(st, column, values).attrs['AXES'] = b'time,ant,freq,pol'
    result = flag_isolated_solutions(h5)
    assert list(result) == ['A'] and result['A'][0] == pytest.approx((354, 355), abs=0.2)
    with tables.open_file(h5) as H:
        for name in ('amplitude000', 'phase000'):
            weight = H.root.sol000._v_children[name].weight[:]
            assert not weight[0, 0][island].any()
            assert np.array_equal(weight[0, 0][~island] > 0, good[0, 0][~island])
            assert np.array_equal(weight[0, 1] > 0, good[0, 1])
    assert flag_isolated_solutions(h5) == {}


def noise(nbl=60, nchan=175, seed=1):
    """Noise that rises towards low frequencies and differs per baseline: 1 MHz channels from 307 MHz."""
    rng = np.random.default_rng(seed)
    shape = np.linspace(2.2, 0.6, nchan)[None, None, :, None] * np.linspace(0.5, 3, nbl)[None, :, None, None]
    return np.abs(rng.normal(size=(8, nbl, nchan, 2)) + 1j * rng.normal(size=(8, nbl, nchan, 2))) * shape


def test_noisy_bins_clean_data():
    bad, array = noisy_bins(noise(), 1)
    assert not bad.any() and not array.any()


def test_noisy_bins_per_baseline_and_for_all():
    diff = noise()
    diff[:, :, 53:73] *= 30.       # all baselines
    diff[:, :10, 100:105] *= 50.   # some baselines
    diff[:, 5] *= 100.             # a baseline that is only noisier is no interference
    diff[2, :, 150] *= 100.        # one time slot is left to AOFlagger
    bad, array = noisy_bins(diff, 1)
    assert np.array_equal(np.flatnonzero(array), np.arange(53, 73))
    assert bad[:10, 100:105].all() and not bad[10:, 74:].any() and not bad[:, 150].any()


def test_noisy_bins_with_flagged_data():
    diff = noise()
    diff[:, 3] = np.nan
    diff[:, :, 20:30] = np.nan
    diff[:, :, 53:73] *= 30.
    bad, array = noisy_bins(diff, 5)
    assert array.any() and not array[:10].any() and not array[16:].any()


def test_noisy_bins_grow_to_affected_neighbours():
    diff = noise()
    diff[:, :40, 60:64] *= 50.     # two thirds of the baselines
    diff[:, :18, 64:67] *= 50.     # 30 per cent, next to it
    diff[:, :18, 120:123] *= 50.   # 30 per cent, on its own
    array = noisy_bins(diff, 1)[1]
    assert np.array_equal(np.flatnonzero(array), np.arange(60, 67))
