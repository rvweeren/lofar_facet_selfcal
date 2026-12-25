"""Flagging of noisy solutions (--flag-noisy-solutions)."""
import os
import sys

import numpy as np
import tables

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from submods.h5_helpers.solution_flagging import (find_noisy_solutions, flag_dead_antennas,  # noqa: E402
                                                  flag_noisy_solutions, isolated_solutions, time_blocks,
                                                  typical_noise)

NT, NF, NA = 70, 60, 12


def phases(noise=0.05, seed=1):
    """Smooth phases (delay and drift per antenna) with noise; axes time, freq, ant."""
    rng = np.random.default_rng(seed)
    t, f = np.linspace(0, 1, NT)[:, None, None], np.linspace(-1, 1, NF)[None, :, None]
    phase = rng.normal(0, 3, NA) + rng.normal(0, 6, NA) * t + rng.normal(0, 1, NA) * f * (1 + t)
    phase = phase + rng.normal(0, 20, (NT, 1, 1))  # jumps of the reference antenna
    return phase + rng.normal(0, noise, (NT, NF, NA)), rng


def test_good_solutions_are_kept():
    for noise in (0.02, 0.2, 1.2):  # also with little signal on all antennas
        phase, _ = phases(noise)
        slots, freqs, _ = find_noisy_solutions(phase, np.ones(phase.shape, bool))
        assert slots.mean() < 0.01 and not freqs.any()


def test_bad_antenna_time_range_and_frequencies():
    phase, rng = phases()
    phase[:, :, 3] = rng.uniform(-np.pi, np.pi, (NT, NF))
    phase[20:30, :, 5] = rng.uniform(-np.pi, np.pi, (10, NF))
    phase[33:35, :, 5] = rng.uniform(-np.pi, np.pi, (2, NF))
    phase[:, 40:43] += rng.normal(0, 0.8, (NT, 3, NA))
    valid = np.ones(phase.shape, bool)
    valid[50, :25, 7] = False  # partly flagged by another test
    valid[:, 10:15] = False  # no data
    slots, freqs, _ = find_noisy_solutions(phase, valid)
    assert slots[:, 3].all()
    assert np.array_equal(np.flatnonzero(slots[:, 5]), np.arange(19, 36))  # margin of 1, and the short good range
    assert np.array_equal(np.flatnonzero(slots[:, 7]), [49, 50, 51])
    assert np.array_equal(np.flatnonzero(freqs), [40, 41, 42])
    assert not slots[:, [0, 1, 2, 4, 6, 8, 9, 10, 11]].any()


def write(name, tab, values, freqs, times):
    with tables.open_file(name, 'w') as H:
        group = H.create_group(H.create_group('/', 'sol000'), tab)
        val = H.create_array(group, 'val', values.transpose(0, 1, 2)[..., None])
        val.attrs['AXES'] = b'time,freq,ant,dir'
        weight = H.create_array(group, 'weight', np.ones(values.shape + (1,)))
        weight.attrs['AXES'] = b'time,freq,ant,dir'
        H.create_array(group, 'time', times)
        H.create_array(group, 'freq', freqs)
        H.create_array(group, 'ant', np.array([f'A{k:02d}'.encode() for k in range(NA)]))


def test_isolated_solutions():
    good = np.ones((60, 50, 6), bool)
    good[:, 20:24] = False  # a gap for all antennas does not count
    good[20:, 24:, 1] = False  # a large flagged block: the corners around it are kept
    good[:, :, 2] = False
    good[30:33, 5:8, 2] = good[10:40, 30:50, 2] = True  # a small island is flagged, a large area is kept
    good[:, :, 3] = np.random.default_rng(1).random((60, 50)) < 0.2  # mostly holes
    good[:, :, 4] = np.random.default_rng(1).random((60, 50)) < 0.9  # some holes
    good[:, 20:24] = False
    bad = isolated_solutions(good, (3, 3))
    assert not bad[:, :, [0, 1, 4, 5]].any() and not (bad & ~good).any()
    assert bad[30:33, 5:8, 2].all() and not bad[10:40, 30:50, 2].any()
    assert (bad[:, :, 3] == good[:, :, 3]).all()


def test_typical_noise(tmp_path):
    times, freqs, name = 16. * np.arange(NT), 3e8 + 2e6 * np.arange(NF), str(tmp_path / 'phase.h5')
    for noise in (0.05, 0.3):
        write(name, 'phase000', phases(noise)[0], freqs, times)
        found = typical_noise(name)
        assert abs(found[0] / noise ** 2 - 1) < 0.15 and found[1:] == (16., 2e6)


def test_h5parms(tmp_path):
    phase, rng = phases()
    phase[:, :, 3] = rng.uniform(-np.pi, np.pi, (NT, NF))
    times, freqs = 16. * np.arange(NT), 3e8 + 2e6 * np.arange(NF)
    p, a = str(tmp_path / 'phase.h5'), str(tmp_path / 'amp.h5')
    write(p, 'phase000', phase, freqs, times)
    write(a, 'amplitude000', np.ones((NT, NF, NA)), freqs, times)
    stats = flag_noisy_solutions([p, a], plotdir=str(tmp_path))
    assert stats['antennas'] == ['A03'] and not stats['freqs'] and (tmp_path / 'noisy_solutions_phase.png').exists()
    with tables.open_file(p) as H:
        weight = H.root.sol000.phase000.weight[:]
        assert (weight[:, :, 3] == 0).all() and np.delete(weight, 3, axis=2).min() == 1
        assert np.allclose(H.root.sol000.phase000.val[..., 0], phase)
    # nothing is flagged if most solutions would be lost, and nothing can be tested with few frequencies
    phase[:, :, :7] = rng.uniform(-np.pi, np.pi, (NT, NF, 7))
    write(p, 'phase000', phase, freqs, times)
    stats = flag_noisy_solutions([p])
    with tables.open_file(p) as H:
        assert stats['new'] < 0.1 or not stats['applied'] or H.root.sol000.phase000.weight[:].mean() > 0.4
    write(p, 'phase000', phase[:, :4], freqs[:4], times)
    assert flag_noisy_solutions([p]) is None


def dead_flags(tmp_path, phase):
    name = str(tmp_path / 'p.h5')
    write(name, 'phase000', phase, np.linspace(3e8, 4.8e8, NF), 5e9 + 16. * np.arange(NT))
    result = flag_dead_antennas(name)
    with tables.open_file(name) as H:
        return result, H.root.sol000.phase000.weight[..., 0] == 0


def test_dead_antennas(tmp_path):
    phase, rng = phases()
    phase[:, :, 3] = rng.uniform(-np.pi, np.pi, (NT, NF))
    phase[35:, :, 5] = rng.uniform(-np.pi, np.pi, (35, NF))     # fails during the scan
    phase[20:25, :, 7] = rng.uniform(-np.pi, np.pi, (5, NF))    # short: not for this test
    result, flags = dead_flags(tmp_path, phase)
    assert set(result) == {'A03', 'A05'} and result['A03'] == 1. and flags[:, :, 3].all()
    assert flags[36:, :, 5].all() and not flags[:33, :, 5].any()
    assert not flags[:, :, [0, 1, 2, 4, 6, 7, 8, 9, 10, 11]].any()


def test_no_dead_antennas_in_poor_solutions(tmp_path):
    phase, rng = phases(1.2)                                    # little signal on all antennas
    phase[:, :, 3] = rng.uniform(-np.pi, np.pi, (NT, NF))
    result, flags = dead_flags(tmp_path, phase)
    assert result is None and not flags.any()
    phase, rng = phases()
    phase[:, :, :5] = rng.uniform(-np.pi, np.pi, (NT, NF, 5))   # too many for dead antennas
    result, flags = dead_flags(tmp_path, phase)
    assert result is None and not flags.any()


def test_time_blocks():
    times = 16. * np.arange(1000)
    observed = np.ones(1000, bool)
    assert [len(b) for b in time_blocks(times, observed[:100])] == [100]
    assert [len(b) for b in time_blocks(times, observed)] == [200] * 5   # at most one hour
    observed[[*range(100, 130), *range(230, 300), *range(310, 1000)]] = False
    blocks = time_blocks(times, observed)
    assert [(b[0], b[-1]) for b in blocks] == [(0, 99), (130, 309)]      # the last scan is too short for a block
    assert not time_blocks(times, np.zeros(1000, bool))


def with_gaps(phase, gap):
    """Three scans in one Measurement Set, the gaps filled with flagged data."""
    empty = np.full((gap, NF, NA), np.nan)
    return np.concatenate([phase[0], empty, phase[1], empty, phase[2]])


def test_scans_with_flagged_gaps_in_one_ms(tmp_path):
    """The flags do not depend on whether an observation is divided into a Measurement Set per scan."""
    scans = []
    for k in range(3):
        phase, rng = phases(seed=k)
        if k == 1:
            phase[:, :, 3] = rng.uniform(-np.pi, np.pi, (NT, NF))
            phase[30:42, :, 5] = rng.uniform(-np.pi, np.pi, (12, NF))
        scans.append(phase)
    freqs, name = np.linspace(3e8, 4.8e8, NF), str(tmp_path / 'p.h5')

    def flagged(phase, function):
        write(name, 'phase000', phase, freqs, 5e9 + 16. * np.arange(len(phase)))
        function([name] if function is flag_noisy_solutions else name)
        with tables.open_file(name) as H:
            return H.root.sol000.phase000.weight[..., 0] == 0
    for function in (flag_noisy_solutions, flag_dead_antennas):
        expected = [flagged(phase, function) for phase in scans]
        assert expected[1][:, :, 3].all() and not expected[0].any() and not expected[2].any()
        for gap in (5, 100):  # also with more gap than data
            flags = flagged(with_gaps(scans, gap), function)
            for k in range(3):
                start = k * (NT + gap)
                assert np.array_equal(flags[start:start + NT], expected[k])

