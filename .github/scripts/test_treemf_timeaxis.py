"""Tests for the time-axis tracker of the treeMF solver (submods/treemf/timeaxis.py): the station
spectra, the track of a station from synthetic spectra at high and low S/N, the path through a
false peak, the slow offset, the soft tracks of the joint start, the detection per time range,
the slow rotation measure, and the treemf.timetrack keys of the solver."""
import unittest

import numpy as np

from submods.treemf import timeaxis as ta
from submods.treemf.fitter import C_LIGHT, K_TEC

NU = np.linspace(42e6, 68e6, 48)
DT = 8.0


def truth(nt, seed=0):
    """A smooth TEC (TECU) and a slow offset (rad) per time slot."""
    t = np.arange(nt) * DT
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi, 3)
    tec = 0.08 * np.sin(2 * np.pi * t / 900 + ph[0]) + 0.03 * np.sin(2 * np.pi * t / 240 + ph[1]) + 0.1
    off = 0.7 + 0.3 * np.sin(2 * np.pi * t / 4000 + ph[2])
    return t, tec, off


def spectra(tec, off, sigma, seed=1):
    """Station spectra (nt, nf) with unit weights: e^{i (-F tec + off)} plus noise of rms sigma."""
    rng = np.random.default_rng(seed)
    F = K_TEC / NU
    z = np.exp(1j * (-tec[:, None] * F[None, :] + off[:, None]))
    z = z + sigma * (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape)) / np.sqrt(2)
    return z, np.ones(z.shape), F[None, :]


def phase_error(r, tec, off):
    """rms over the band of the phase error of a track per time slot (the mean removed)."""
    F = K_TEC / NU
    d = -(r["tec"] - tec)[:, None] * F[None, :] + (r["off"] - off)[:, None]
    return np.sqrt(np.mean(np.angle(np.exp(1j * d)) ** 2, axis=1))


def track(z, n, F, **kw):
    nt = len(z)
    return ta.track_station(z, n, F, np.zeros(nt, int), np.arange(len(NU)), np.arange(nt) * DT,
                            ta.options(dt=DT, **kw))


class TestHelpers(unittest.TestCase):
    def test_window_ladder(self):
        self.assertEqual(ta.window_ladder(24), [1, 2, 3, 4, 6, 8, 12, 16, 24])
        self.assertEqual(ta.window_ladder(1), [1, 2])
        self.assertEqual(ta.window_ladder(100)[-3:], [48, 64, 96])

    def test_options_reject_unknown(self):
        with self.assertRaises(ValueError):
            ta.options(nonsense=1)

    def test_phases(self):
        ph = ta.phases(NU, [0.0, 1.0], [0.2, 0.0], [0.0, 1e-9], 0.0)
        self.assertEqual(ph.shape, (2, 1, len(NU)))
        np.testing.assert_allclose(ph[0, 0], 0.2)
        np.testing.assert_allclose(ph[1, 0], -K_TEC / NU + 2 * np.pi * 1e-9 * NU)
        ph2 = ta.phases(NU, [1.0], [0.0], [0.0], 0.0, [0.05])
        self.assertEqual(ph2.shape, (1, 2, len(NU)))
        np.testing.assert_allclose(ph2[0, 0] - ph2[0, 1], 2 * 0.05 * (C_LIGHT / NU) ** 2)
        # third-order term: -K tec c3 / nu^3
        ph3 = ta.phases(NU, [1.0], [0.0], [0.0], 100e12)
        np.testing.assert_allclose(ph3[0, 0], -K_TEC * (1 / NU + 100e12 / NU ** 3))

    def test_smooth_series(self):
        t = np.arange(300) * DT
        v = (0.001 * t)[:, None] * np.ones((1, 2))
        ok = np.ones(v.shape, bool)
        v2 = v.copy()
        v2[::7, 0] += 5.0                      # outliers
        ok[:, 1] = False                       # a column without valid samples
        s = ta.smooth_series(v2, ok, t, 300.0)
        self.assertLess(np.max(np.abs(s[30:-30, 0] - v[30:-30, 0])), 0.1)
        self.assertFalse(np.any(s[:, 1]))


class TestDelayProjection(unittest.TestCase):
    def test_delay_is_close_to_tec_and_offset(self):
        nu = np.linspace(120e6, 168e6, 64)
        a_tec, a_off = ta.delay_as_tec_offset(nu)
        d = 2e-9
        res = 2 * np.pi * d * nu - (-K_TEC * a_tec * d / nu + a_off * d)
        # 2 ns is 0.6 rad across this band and 1.8 rad at its centre; what TEC and offset
        # cannot take over is far smaller
        self.assertLess(np.sqrt(np.mean(res ** 2)), 0.02)
        self.assertGreater(a_tec, 0)


class TestStationSums(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.nant = 5
        a1, a2 = np.triu_indices(self.nant, 1)
        self.tec = rng.uniform(-0.3, 0.3, self.nant)
        self.off = rng.uniform(-1, 1, self.nant)
        self.gain = np.exp(1j * ta.phases(NU, self.tec, self.off, 0.0, 0.0))    # (nant, 1, nchan)
        m = rng.uniform(0.5, 2.0, (len(a1), len(NU))) * np.exp(1j * rng.uniform(0, 6, (len(a1), len(NU))))
        d = self.gain[a1, 0] * np.conj(self.gain[a2, 0]) * m
        self.sl = dict(a1=a1, a2=a2, d=d, m=m)
        self.starts = np.arange(0, len(NU), 4)

    def test_recovers_the_gain(self):
        dem = np.ones_like(self.gain)
        z, n = ta.station_sums(self.sl, self.gain, dem, np.arange(self.nant), self.nant, self.starts)
        self.assertEqual(z.shape, (self.nant, 1, len(self.starts)))
        # blocks of one channel: z / n is the station's gain
        z, n = ta.station_sums(self.sl, self.gain, dem, np.arange(self.nant), self.nant,
                               np.arange(len(NU)))
        np.testing.assert_allclose(z[:, 0] / n[:, 0], self.gain[:, 0], atol=1e-10)

    def test_known_part_is_taken_out(self):
        z, n = ta.station_sums(self.sl, self.gain, np.conj(self.gain), np.arange(self.nant), self.nant,
                               self.starts)
        np.testing.assert_allclose(z / n, 1.0, atol=1e-10)

    def test_tied_antennas_and_missing_partners(self):
        unit = np.array([0, 0, 1, 2, 3])
        z, n = ta.station_sums(self.sl, self.gain, np.conj(self.gain), unit, 4, self.starts)
        a1, a2 = self.sl["a1"], self.sl["a2"]
        m2 = np.add.reduceat(np.abs(self.sl["m"]) ** 2, self.starts, axis=1)
        # unit 0: all baselines of antennas 0 and 1 but the one between them
        sel = (np.isin(a1, [0, 1]) | np.isin(a2, [0, 1])) & ~(np.isin(a1, [0, 1]) & np.isin(a2, [0, 1]))
        np.testing.assert_allclose(n[0, 0], m2[sel].sum(axis=0))
        # a partner with gain 0 is not counted
        g0 = self.gain.copy()
        g0[4] = 0.0
        z0, n0 = ta.station_sums(self.sl, g0, np.conj(self.gain), np.arange(self.nant), self.nant, self.starts)
        sel = ((a1 == 2) | (a2 == 2)) & (a1 != 4) & (a2 != 4)
        np.testing.assert_allclose(n0[2, 0], m2[sel].sum(axis=0))
        np.testing.assert_allclose((z0 / n0)[:4], 1.0, atol=1e-10)


    def test_partner_with_a_weight(self):
        # a partner whose gain has modulus w counts with w in the sum and with w^2 in the weight
        g = self.gain.copy()
        g[4] *= 0.5
        z, n = ta.station_sums(self.sl, g, np.conj(self.gain), np.arange(self.nant), self.nant, self.starts)
        a1, a2 = self.sl["a1"], self.sl["a2"]
        m2 = np.add.reduceat(np.abs(self.sl["m"]) ** 2, self.starts, axis=1)
        rest = ((a1 == 2) | (a2 == 2)) & (a1 != 4) & (a2 != 4)
        b24 = (a1 == 2) & (a2 == 4)
        np.testing.assert_allclose(n[2, 0], m2[rest].sum(axis=0) + 0.25 * m2[b24].sum(axis=0))
        np.testing.assert_allclose(z[2, 0].real, m2[rest].sum(axis=0) + 0.5 * m2[b24].sum(axis=0))


class TestPartners(unittest.TestCase):
    def test_continuity_of_solutions(self):
        t, tec, off = truth(400)
        rng = np.random.default_rng(5)
        F = K_TEC / NU[::4]
        tecs = np.column_stack([tec, rng.uniform(-1, 1, 400)])
        offs = np.column_stack([off, rng.uniform(-3, 3, 400)])
        c = ta.solution_continuity(tecs, offs, np.ones((400, 2), bool), F)
        self.assertGreater(c[0], 0.9)       # solutions that follow a smooth ionosphere
        self.assertLess(c[1], 0.2)          # solutions that are noise
        # a solution that covers several slots counts once
        c3 = ta.solution_continuity(np.repeat(tecs, 3, axis=0), np.repeat(offs, 3, axis=0),
                                    np.ones((1200, 2), bool), F)
        np.testing.assert_allclose(c3, c)
        # too few solutions to tell: 1
        same = ta.solution_continuity(np.zeros((400, 1)), np.zeros((400, 1)), np.ones((400, 1), bool), F)
        self.assertEqual(same[0], 1.0)

    def test_cross_validated_amplitude(self):
        t, tec, off = truth(300)
        z, n, F = spectra(tec, off, 1.0)
        r = track(z, n, F)
        self.assertGreater(r["cvamp"], 0.9)
        self.assertLess(r["cvamp"], 1.1)
        # a partner gain that is half right gives half the amplitude
        r = track(0.5 * z, n, F)
        self.assertLess(abs(r["cvamp"] - 0.5), 0.1)


class TestCandidates(unittest.TestCase):
    def test_weak_windows_keep_more_candidates(self):
        t_, tec, off = truth(240)
        nt = 240
        fi, tsec = np.zeros(nt, int), np.arange(nt) * DT
        z, n, F = spectra(tec, off, 12.0)                 # S/N of a 16-slot window: about 4
        c = ta.noise_scale(z, n, F, fi)
        seen = {}
        orig = ta._candidates

        def spy(P, tecs, rates, ncand, scale):
            seen.setdefault(ncand, 0)
            seen[ncand] += 1
            return orig(P, tecs, rates, ncand, scale)

        ta._candidates = spy
        try:
            ta.track_round(z, n, F, fi, tsec, ta.options(dt=DT), 16, c)
            weak = dict(seen)
            seen.clear()
            z2, n2, F2 = spectra(tec, off, 1.0)
            ta.track_round(z2, n2, F2, fi, tsec, ta.options(dt=DT), 16, ta.noise_scale(z2, n2, F2, fi))
            strong = dict(seen)
            seen.clear()
            ta.track_round(z, n, F, fi, tsec, ta.options(dt=DT, ncandmax=16), 16, c)
            capped = dict(seen)
        finally:
            ta._candidates = orig
        self.assertEqual(list(weak), [64])
        self.assertEqual(list(strong), [16])
        self.assertEqual(list(capped), [16])


class TestWindowSearch(unittest.TestCase):
    def test_steps_give_the_search_in_one_go(self):
        t, tec, off = truth(300)
        z, n, F = spectra(tec, off, 4.0)
        nt = len(z)
        fi, blk, tsec = np.zeros(nt, int), np.arange(len(NU)), np.arange(nt) * DT
        o = ta.options(dt=DT)
        zp, n_, Fp, blkp, c = ta.prepare(z, n, F, fi, blk)
        L, sc = ta.choose_window(zp, n_, Fp, fi, blkp, tsec, o, c)
        s = ta.WindowSearch(n_, nt, o, c)
        rounds = 0
        while s.need():
            for length in s.need():
                s.add(length, ta.cv_sum([ta.cv_fold(zp, n_, Fp, fi, blkp, tsec, o, length, c, f)
                                         for f in range(o.folds)]))
            s.step()
            rounds += 1
        L2, sc2 = s.result()
        self.assertEqual(L, L2)
        self.assertEqual(sorted(sc), sorted(sc2))
        for k in sc:
            np.testing.assert_array_equal(sc[k], sc2[k])
        self.assertLess(rounds, 10)
        # the track with the search done before is the track with the search inside
        qs = ta.cv_sum([ta.cv_fold(zp, n_, Fp, fi, blkp, tsec, o, L, c, f, slow=True) for f in range(o.folds)])
        r1 = ta.track_station(z, n, F, fi, blk, tsec, o)
        r2 = ta.track_station(z, n, F, fi, blk, tsec, o, chosen=(L2, sc2, qs))
        np.testing.assert_array_equal(r1["tec"], r2["tec"])
        np.testing.assert_array_equal(r1["off"], r2["off"])
        self.assertEqual((r1["L"], r1["slow"], r1["cvsnr"]), (r2["L"], r2["slow"], r2["cvsnr"]))

    def test_no_track_possible(self):
        o = ta.options(dt=DT)
        s = ta.WindowSearch(np.ones((40, 8)), 40, o, 1.0)
        for length in s.need():
            s.add(length, None)
        s.step()
        self.assertEqual(s.need(), [])
        self.assertEqual(s.result()[1], {})


class TestTrack(unittest.TestCase):
    def test_high_snr_short_window(self):
        t, tec, off = truth(300)
        z, n, F = spectra(tec, off, 0.5)
        r = track(z, n, F)
        self.assertLessEqual(r["L"], 4)
        self.assertLess(np.median(phase_error(r, tec, off)), 0.05)
        self.assertGreater(r["cvsnr"], 50)
        self.assertGreater(r["amp"], 0.95)

    def test_one_slot_window_for_a_fast_strong_station(self):
        # a TEC that jumps from slot to slot: no window of several slots follows it
        nt = 200
        rng = np.random.default_rng(5)
        tec = 0.1 + 0.02 * rng.standard_normal(nt)
        off = np.full(nt, 0.4)
        z, n, F = spectra(tec, off, 0.3)
        r = track(z, n, F, slow=0)
        self.assertEqual(r["L"], 1)
        self.assertLess(np.median(phase_error(r, tec, off)), 0.05)
        r2 = track(z, n, F, slow=0, window=2)
        self.assertGreater(np.median(phase_error(r2, tec, off)), 2 * np.median(phase_error(r, tec, off)))

    def test_noise_scale_without_the_signal(self):
        t, tec, off = truth(200)
        sigma = 0.2
        z, n, F = spectra(tec, off, sigma)
        fi = np.zeros(len(t), int)
        # E|noise|^2 = sigma^2; the strong signal dominates |z|^2
        self.assertGreater(ta.noise_scale(z, n, F, fi), 10 * sigma ** 2)
        c = ta.noise_scale(z, n, F, fi, (tec, off))
        self.assertLess(abs(c / sigma ** 2 - 1), 0.1)
        # a wrong solution does not lower the scale below that of the data
        c0 = ta.noise_scale(z, n, F, fi)
        self.assertLessEqual(ta.noise_scale(z, n, F, fi, (tec + 0.5 * np.sin(t / 30.0), off)), c0)

    def test_reference_with_kinks(self):
        # spectra relative to a reference TEC that is piecewise linear with kinks of a few mTECU
        # (as a smoothed earlier solution): the windows fit the TEC itself as a straight line
        nt = 400
        t = np.arange(nt) * DT
        tec = 0.1 + 0.05 * np.sin(2 * np.pi * t / 6000.0)
        off = np.full(nt, 0.3)
        rng = np.random.default_rng(11)
        knots = np.arange(0, nt + 40, 40)
        ref = tec + np.interp(np.arange(nt), knots, 0.008 * rng.standard_normal(len(knots)))
        z, n, F = spectra(tec - ref, off, 5.0)
        fi, blk = np.zeros(nt, int), np.arange(len(NU))
        o = ta.options(dt=DT, window=64, slow=0.0)
        r1 = ta.track_station(z, n, F, fi, blk, t, o, ref=ref)
        r0 = ta.track_station(z, n, F, fi, blk, t, o)
        e1 = np.sqrt(np.mean(phase_error(r1, tec - ref, off) ** 2))
        e0 = np.sqrt(np.mean(phase_error(r0, tec - ref, off) ** 2))
        self.assertLess(e1, 0.15)
        self.assertGreater(e0, 2 * e1)

    def test_low_snr_long_window(self):
        # per-slot S/N 1.4: a slot alone is not detected, a window with a TEC rate is
        t, tec, off = truth(450)
        z, n, F = spectra(tec, off, 5.0)
        r = track(z, n, F)
        self.assertGreaterEqual(r["L"], 6)
        err = phase_error(r, tec, off)
        self.assertLess(np.median(err), 0.3)
        self.assertLess(np.mean(err > 1.0), 0.03)
        self.assertGreater(r["cvsnr"], ta.MIN_CVSNR)
        # a short fixed window fails on the same spectra
        r2 = track(z, n, F, window=2, slow=0.0)
        self.assertGreater(np.mean(phase_error(r2, tec, off) > 1.0), 0.2)

    def test_noise_is_not_detected(self):
        t, tec, off = truth(300)
        z, n, F = spectra(tec, off, 1.0)
        rng = np.random.default_rng(5)
        z = (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape)) / np.sqrt(2)
        r = track(z, n, F)
        self.assertLess(r["cvsnr"], ta.MIN_CVSNR)

    def test_path_passes_false_peaks(self):
        # at low S/N the highest peak of a window is often a noise peak: the continuous path
        # through the candidates is right where the highest peak per window is not
        t, tec, off = truth(450)
        z, n, F = spectra(tec, off, 5.0)
        r = track(z, n, F, window=8, slow=0.0)
        self.assertGreater(r["switched"], 0.03)
        self.assertLess(np.mean(phase_error(r, tec, off) > 1.0), 0.03)
        r0 = track(z, n, F, window=8, slow=0.0, lam=0.0, ratesig=1e9)   # no continuity
        self.assertEqual(r0["switched"], 0.0)
        self.assertGreater(np.mean(phase_error(r0, tec, off) > 1.0), 0.1)

    def test_window_without_signal_is_left_out(self):
        # slots with full weight but no signal (e.g. data that do not belong to the observation):
        # with one-slot windows they get no solution, with longer windows the track of the
        # windows around them, never a random peak
        nt = 200
        t, tec, off = truth(nt)
        z, n, F = spectra(tec, off, 0.3)
        rng = np.random.default_rng(7)
        for k in (0, 100):
            z[k] = 0.3 * (rng.standard_normal(z.shape[1]) + 1j * rng.standard_normal(z.shape[1])) / np.sqrt(2)
        r1 = track(z, n, F, window=1, slow=0)
        self.assertFalse(r1["good"][0])
        self.assertFalse(r1["good"][100])
        self.assertEqual(int(r1["good"].sum()), nt - 2)
        err1 = phase_error(r1, tec, off)
        self.assertLess(np.median(err1[r1["good"]]), 0.1)
        r4 = track(z, n, F, window=4, slow=0)
        self.assertTrue(r4["good"].all())
        self.assertLess(phase_error(r4, tec, off)[100], 0.5)

    def test_slot_with_negligible_weight(self):
        nt = 200
        t, tec, off = truth(nt)
        z, n, F = spectra(tec, off, 0.3)
        rng = np.random.default_rng(8)
        n[50] = 1e-6
        z[50] = 1e-3 * 0.3 * (rng.standard_normal(z.shape[1]) + 1j * rng.standard_normal(z.shape[1])) / np.sqrt(2)
        r = track(z, n, F, window=1, slow=0)
        self.assertFalse(r["good"][50])
        self.assertEqual(int(r["good"].sum()), nt - 1)

    def test_weak_station_keeps_its_windows(self):
        # a low signal level throughout (e.g. a poor model) is no reason to leave windows out
        nt = 300
        t, tec, off = truth(nt)
        z, n, F = spectra(tec, off, 3.0)
        z = 0.3 * z + (1 - 0.3) * (z - np.exp(1j * (-tec[:, None] * F + off[:, None])))   # signal x 0.3
        for L in (1, 8):
            r = track(z, n, F, window=L, slow=0)
            self.assertTrue(r["good"].all())

    def test_gap_without_data(self):
        t, tec, off = truth(300)
        z, n, F = spectra(tec, off, 1.0)
        z[120:160], n[120:160] = 0.0, 0.0
        r = track(z, n, F, window=4)
        err = phase_error(r, tec, off)
        self.assertLess(np.median(err[:118]), 0.15)
        self.assertLess(np.median(err[162:]), 0.15)

    def test_slow_offset_lowers_the_error(self):
        t, tec, off = truth(450, seed=2)
        z, n, F = spectra(tec, off, 3.0, seed=4)
        e0 = phase_error(track(z, n, F, window=6, slow=0.0), tec, off)
        e1 = phase_error(track(z, n, F, window=6, slow=300.0), tec, off)
        self.assertLess(np.mean(e1 > 1.0), 0.02)
        self.assertLess(np.sqrt(np.mean(e1 ** 2)), np.sqrt(np.mean(e0 ** 2)))
        # with the window by cross-validation, the same test decides on the slow offset
        self.assertTrue(track(z, n, F, slow=300.0)["slow"])

    def test_fast_offset_keeps_the_offset_per_window(self):
        # a strong station whose offset changes within the slow time scale
        t, tec, _ = truth(300)
        off = 0.8 * np.sin(2 * np.pi * t / 120.0)
        z, n, F = spectra(tec, off, 0.5)
        r = track(z, n, F, slow=600.0)
        self.assertFalse(r["slow"])
        self.assertLess(np.median(phase_error(r, tec, off)), 0.1)

    def test_two_polarisations_with_a_tie(self):
        # phase per TECU K/nu -+ kappa lambda^2 for the two polarisations, both as channels
        t, tec, off = truth(200)
        lam2 = (C_LIGHT / NU) ** 2
        F = np.concatenate([K_TEC / NU - 0.08 * lam2, K_TEC / NU + 0.08 * lam2])[None, :]
        rng = np.random.default_rng(7)
        z = np.exp(1j * (-tec[:, None] * F + off[:, None]))
        z = z + 1.5 * (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape)) / np.sqrt(2)
        nt = len(z)
        r = ta.track_station(z, np.ones(z.shape), F, np.zeros(nt, int), np.tile(np.arange(len(NU)), 2),
                             np.arange(nt) * DT, ta.options(dt=DT))
        self.assertLess(np.median(np.abs(r["tec"] - tec)), 0.002)

    def test_no_data(self):
        z = np.zeros((50, len(NU)), complex)
        self.assertIsNone(track(z, np.zeros(z.shape), (K_TEC / NU)[None, :]))


class TestSoftTrack(unittest.TestCase):
    def setUp(self):
        self.nt = 240
        self.t, self.tec, self.off = truth(self.nt, seed=3)
        self.o = ta.options(dt=DT, foldmap=np.arange(len(NU)) % 4)
        self.fi, self.blk = np.zeros(self.nt, int), np.arange(len(NU))

    def gain(self, S, F):
        tec, off, w = ta.soft_mixture(S, self.t, self.o)
        return (w[:, :, None] * np.exp(1j * (-tec[:, :, None] * F[0][None, None, :] + off[:, :, None]))).sum(axis=1)

    def test_strong_signal_gives_a_certain_gain(self):
        z, n, F = spectra(self.tec, self.off, 1.0, seed=5)
        S = ta.soft_track(z, n, F, self.fi, self.blk, self.t, self.o, 8, 1.0)
        g = self.gain(S, F)
        true = np.exp(1j * (-self.tec[:, None] * F[0][None, :] + self.off[:, None]))
        self.assertGreater(S["pmax"], 0.9)
        self.assertGreater(np.real(g * np.conj(true)).mean(), 0.9)
        self.assertLess(np.abs(g).max(), 1.0 + 1e-9)

    def test_noise_gives_a_gain_near_zero(self):
        z, n, F = spectra(self.tec, self.off, 1.0, seed=6)
        rng = np.random.default_rng(7)
        z = (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape)) / np.sqrt(2)
        S = ta.soft_track(z, n, F, self.fi, self.blk, self.t, self.o, 8, 1.0)
        self.assertLess((np.abs(self.gain(S, F)) ** 2).mean(), 0.3)

    def test_fold_is_left_out(self):
        z, n, F = spectra(self.tec, self.off, 2.0, seed=8)
        S1 = ta.soft_track(z, n, F, self.fi, self.blk, self.t, self.o, 8, 4.0, fold=1)
        z2 = z.copy()
        z2[:, ta.fold_of(self.blk, self.o) == 1] = 99.0
        S2 = ta.soft_track(z2, n, F, self.fi, self.blk, self.t, self.o, 8, 4.0, fold=1)
        for c1, c2 in zip(S1["comp"], S2["comp"]):
            np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(ta.fold_of(np.array([0, 2, 5, 9]), self.o), [0, 2, 1, 1])
        np.testing.assert_array_equal(ta.fold_of(np.array([0, 2, 5, 9]), ta.options()), [0, 1, 2, 3])

    def test_station_without_data_in_a_fold(self):
        # folds that are the same for all stations: a fold without data of this station adds nothing
        z, n, F = spectra(self.tec, self.off, 1.0, seed=5)
        keep = ta.fold_of(self.blk, self.o) != 2
        q = ta.cv_score(z[:, keep], n[:, keep], F[:, keep], self.fi, self.blk[keep], self.t, self.o, 8, 1.0)
        self.assertIsNotNone(q)
        self.assertGreater(q.sum() / n[:, keep].sum(), 0.8)

    def test_marginals_sum_to_one_and_follow_the_path(self):
        z, n, F = spectra(self.tec, self.off, 3.0, seed=9)
        W = ta.window_candidates(z, n, F, self.fi, self.t, self.o, 12, 9.0)
        post = ta.path_marginals(W, F, self.o)
        for p in post:
            self.assertAlmostEqual(p.sum(), 1.0, places=9)
        r = ta._track_path(z, n, F, self.t, self.o, 9.0, None, W)
        # the most probable candidate of a window is the one on the best path in nearly all windows
        best = np.array([W["cands"][k][np.argmax(post[k]), 0] for k in range(len(post))])
        self.assertGreater(np.mean(np.abs(best - r["sel"][:, 0]) < 0.02), 0.9)


class TestTimeRanges(unittest.TestCase):
    def test_lost_range_is_found(self):
        nt = 600
        t, tec, off = truth(nt, seed=4)
        tec2 = tec.copy()
        z, n, F = spectra(tec2, off, 3.0, seed=11)
        rng = np.random.default_rng(12)
        bad = slice(250, 400)
        z[bad] = 3.0 * (rng.standard_normal(z[bad].shape) + 1j * rng.standard_normal(z[bad].shape)) / np.sqrt(2)
        r = track(z, n, F, flagtime=400.0)
        self.assertGreater(r["lost"][270:380].mean(), 0.9)
        self.assertLess(np.r_[r["lost"][:200], r["lost"][450:]].mean(), 0.05)
        r0 = track(z, n, F)
        self.assertIsNone(r0["lost"])

    def test_no_signal_where_none_is_expected(self):
        # a weak station is not flagged where its sum is low but as expected for its amplitude
        rng = np.random.default_rng(3)
        n = np.full(600, 48.0)
        q = 0.02 * n + np.sqrt(9.0 * n / 2) * rng.standard_normal(600)
        lost, S = ta.lost_ranges(q, n, 9.0, np.arange(600) * DT, 400.0)
        self.assertLess(lost.mean(), 0.05)


class TestSlowRotationMeasure(unittest.TestCase):
    def test_rotation_measure_error_is_found(self):
        # the two polarisations with a rotation measure that was not taken out: the product of
        # their sums gives it, also when it is large and the track follows one polarisation
        nt = 300
        t, tec, off = truth(nt, seed=5)
        lam2 = (C_LIGHT / NU) ** 2
        blk, pol = np.tile(np.arange(len(NU)), 2), np.repeat([0, 1], len(NU))
        o = ta.options(dt=DT, window=12)
        xs = np.arange(-125, 126) * 0.004
        for x0 in (0.21, 0.0):
            z1, n, F = spectra(tec, off, 2.0, seed=13)
            z2, _, _ = spectra(tec, off, 2.0, seed=14)
            z = np.concatenate([z1 * np.exp(1j * x0 * lam2), z2 * np.exp(-1j * x0 * lam2)], axis=1)
            n2, F2 = np.concatenate([n, n], axis=1), np.concatenate([F, F], axis=1)
            r = ta.track_round(z, n2, F2, np.zeros(nt, int), t, o, 12, 4.0)
            got = ta.slow_rm(z, n2, F2, np.zeros(nt, int), blk, t, o, r, pol, np.tile(lam2, 2), xs, 600.0)
            self.assertLess(np.abs(np.median(got) - x0), 0.004, msg=str(x0))

    def test_noise_gives_no_change(self):
        nt = 300
        t, tec, off = truth(nt, seed=5)
        rng = np.random.default_rng(15)
        z = (rng.standard_normal((nt, 2 * len(NU))) + 1j * rng.standard_normal((nt, 2 * len(NU)))) / np.sqrt(2)
        n2 = np.ones(z.shape)
        F2 = np.tile(K_TEC / NU, 2)[None, :]
        blk, pol = np.tile(np.arange(len(NU)), 2), np.repeat([0, 1], len(NU))
        o = ta.options(dt=DT, window=12)
        r = ta.track_round(z, n2, F2, np.zeros(nt, int), t, o, 12, 1.0)
        got = ta.slow_rm(z, n2, F2, np.zeros(nt, int), blk, t, o, r, pol, np.tile((C_LIGHT / NU) ** 2, 2),
                         np.arange(-125, 126) * 0.004, 600.0)
        self.assertLess(np.mean(got != 0), 0.05)


class TestKeys(unittest.TestCase):
    def configure(self, **tm):
        from submods.treemf.DP3_Python_treeMF import configure
        kv = {"msin": "x.ms", "steps": "[ddecal]", "ddecal.mode": "tec+phase+delay",
              "ddecal.modeldatacolumns": "[MODEL_DATA]", "ddecal.h5parm": "x.h5", "numthreads": "1"}
        kv.update({f"ddecal.treemf.{k}": str(v) for k, v in tm.items()})
        return configure(kv)["treemf"]

    def test_defaults(self):
        tm = self.configure()
        self.assertIs(tm["timetrack"], False)
        tm = self.configure(timetrack=True, timetrack_slow=120, timetrack_nchan=3)
        self.assertIs(tm["timetrack"], True)
        self.assertEqual((tm["timetrack_iter"], tm["timetrack_slow"], tm["timetrack_nchan"]), (3, 120.0, 3))
        tm = self.configure(timetrack=True)
        self.assertEqual((tm["timetrack_partnerweight"], tm["timetrack_ncand"], tm["timetrack_maxiter"],
                          tm["timetrack_tol"]), (True, 64, 6, 0.1))
        tm = self.configure(timetrack=True, timetrack_partnerweight=False, timetrack_ncand=16,
                            timetrack_maxiter=3, timetrack_tol=0.02)
        self.assertEqual((tm["timetrack_partnerweight"], tm["timetrack_ncand"], tm["timetrack_maxiter"],
                          tm["timetrack_tol"]), (False, 16, 3, 0.02))
        tm = self.configure(timetrack=True)
        self.assertEqual((tm["timetrack_joint"], tm["timetrack_flagtime"], tm["timetrack_undetected"],
                          tm["timetrack_rmfit"]), (True, 0.0, "solve", True))
        tm = self.configure(timetrack=True, timetrack_joint=False, timetrack_flagtime=10, timetrack_undetected="flag",
                            timetrack_rmfit=False)
        self.assertEqual((tm["timetrack_joint"], tm["timetrack_flagtime"], tm["timetrack_undetected"],
                          tm["timetrack_rmfit"]), (False, 10.0, "flag", False))
        with self.assertRaises(ValueError):
            self.configure(timetrack=True, timetrack_undetected="keep")

    def test_rejected_combinations(self):
        for kw in (dict(model="tec"), dict(model="delay+phase"), dict(fr="free"), dict(timetrack_iter=0),
                   dict(timetrack_window=-1), dict(timetrack_tecrange=0), dict(timetrack_nchan=0),
                   dict(timetrack_look=0)):
            with self.assertRaises(ValueError, msg=str(kw)):
                self.configure(timetrack=True, **kw)
        kv = {"msin": "x.ms", "steps": "[ddecal]", "ddecal.mode": "tec+phase+delay",
              "ddecal.modeldatacolumns": "[M1,M2]", "ddecal.h5parm": "x.h5",
              "ddecal.treemf.timetrack": "True"}
        from submods.treemf.DP3_Python_treeMF import configure
        with self.assertRaises(ValueError):
            configure(kv)


class TestFacetselfcalOptions(unittest.TestCase):
    """The --treemf-timetrack options: parsing, checks and the solver keys."""
    THREE = ['treemf', 'scalarcomplexgain', 'treemf']

    def args(self, **kw):
        from submods.treemf.command import TREEMF_PER_SOLVE
        a = dict(TREEMF_PER_SOLVE, soltype_list=self.THREE, treemf_fr='none', DDE=False)
        a.update(kw)
        return a

    @staticmethod
    def keys(cmd):
        return dict(t.split('=', 1) for t in cmd.split() if t.startswith('ddecal.treemf.'))

    def test_parser(self):
        from facetselfcal.arguments import option_parser
        a = vars(option_parser(['--treemf-timetrack', 'x.ms']))
        self.assertIs(a['treemf_timetrack'], True)
        self.assertEqual(a['ms'], ['x.ms'])
        a = vars(option_parser(['x.ms']))
        self.assertEqual((a['treemf_timetrack'], a['treemf_timetrack_iter'], a['treemf_timetrack_slow'],
                          a['treemf_timetrack_maxwindow'], a['treemf_timetrack_delaywin'],
                          a['treemf_timetrack_flagtime']),
                         (False, 3, 300.0, 1800.0, 10.0, 0.0))
        a = vars(option_parser(['--treemf-timetrack=[True,None,False]', '--treemf-timetrack-slow=[120,None,0]',
                                'x.ms']))
        self.assertEqual(a['treemf_timetrack'], [True, None, False])
        self.assertEqual(a['treemf_timetrack_slow'], [120.0, None, 0.0])
        for bad in (['--treemf-timetrack', '[True,None,False]', 'x.ms'], ['--treemf-timetrack-iter=1.5', 'x.ms']):
            with self.assertRaises(SystemExit, msg=str(bad)):
                option_parser(bad)

    def test_solver_keys(self):
        from submods.treemf.command import treemf_command
        a = self.args(treemf_timetrack=[True, None, False], treemf_model=['tec+phase', None, 'tec'],
                      treemf_timetrack_slow=120.0)
        k0 = self.keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=0))
        k2 = self.keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=2))
        self.assertEqual((k0['ddecal.treemf.timetrack'], k0['ddecal.treemf.timetrack_slow'],
                          k0['ddecal.treemf.timetrack_iter'], k0['ddecal.treemf.timetrack_maxwindow']),
                         ('True', '120.0', '3', '1800.0'))
        self.assertNotIn('ddecal.treemf.timetrack_delaywin', k0)        # the model has no delay
        self.assertNotIn('ddecal.treemf.timetrack_flagtime', k0)        # off: the solver default
        a10 = self.args(treemf_timetrack=True, treemf_timetrack_flagtime=[10.0, None, None])
        self.assertEqual(self.keys(treemf_command('DP3 msin=x.ms', a10, soltypenumber=0))
                         ['ddecal.treemf.timetrack_flagtime'], '10.0')
        self.assertFalse([k for k in k2 if 'timetrack' in k])
        a = self.args(treemf_timetrack=True, treemf_timetrack_delaywin=5.0)
        self.assertEqual(self.keys(treemf_command('DP3 msin=x.ms', a))['ddecal.treemf.timetrack_delaywin'], '5.0')
        with self.assertRaises(ValueError):
            treemf_command('DP3 msin=x.ms', a, dirs=[[0.1, 0.2], [0.2, 0.3]])

    def test_checks(self):
        from submods.input_checks import check_treemf_per_solve
        check_treemf_per_solve(self.args(treemf_timetrack=True))
        check_treemf_per_solve(self.args(treemf_timetrack=[True, None, False], treemf_model=['tec+phase', None, 'tec']))
        check_treemf_per_solve(self.args(treemf_timetrack=True, treemf_fr=['tied', None, None]))
        for kw in (dict(treemf_model='tec'), dict(treemf_model=['tec+phase', None, 'tec+delay']), dict(DDE=True),
                   dict(treemf_fr=['free', None, None]), dict(treemf_timetrack_iter=0),
                   dict(treemf_timetrack_iter=1.5), dict(treemf_timetrack_maxwindow=0.0),
                   dict(treemf_timetrack_slow=-1.0), dict(treemf_timetrack_delaywin=-1.0),
                   dict(treemf_timetrack_flagtime=-1.0)):
            with self.assertRaises(Exception, msg=str(kw)):
                check_treemf_per_solve(self.args(treemf_timetrack=True, **kw))
        with self.assertRaises(Exception):
            check_treemf_per_solve(self.args(treemf_timetrack=[True, None, 'maybe']))


if __name__ == '__main__':
    unittest.main()
