"""Tests for the clock model of the treeMF delay (submods/treemf/clockmodel.py): a continuous
piecewise-linear delay with a bounded rate and few rate changes, fitted to block profiles or to
solved delays, and the permutation test that decides whether a station's model is used."""
import unittest

import numpy as np

from submods.treemf import clockmodel as cm

NS = 1e-9
HOUR = 3600.0


def clock(t):
    """A clock (s) with rate changes at 2 h and 5 h: +12, -8 and +5 ns/h, starting at 20 ns."""
    return NS * (20 + np.interp(t / HOUR, [0, 2, 5, 8], [0, 24, 0, 15]))


def profiles(amp, seed=0, nblock=96, width=12 * NS, noise=1.0, tau_of=clock):
    """Block profiles (nblock, ntau) every 5 min over 8 h on a 3-ns grid: a peak of height amp
    and Gaussian width `width` at the clock, plus noise correlated over about the same width."""
    rng = np.random.default_rng(seed)
    taus = NS * np.arange(-150, 151, 3.0)
    tb = 300.0 * (np.arange(nblock) + 0.5)
    S = amp * np.exp(-0.5 * ((taus[None, :] - tau_of(tb)[:, None]) / width) ** 2)
    n = rng.standard_normal((nblock, len(taus) + 8))
    kern = np.exp(-0.5 * (np.arange(-4, 5) * 3 * NS / width) ** 2)
    n = np.stack([np.convolve(r, kern / np.sqrt((kern ** 2).sum()), mode="valid") for r in n])
    return S + noise * n, taus, tb


class TestFitProfiles(unittest.TestCase):
    def test_recovers_a_clock_with_rate_changes(self):
        S, taus, tb = profiles(6.0)
        fit = cm.fit_profiles(S, taus, tb, 60 * NS / HOUR, minseg=1800.0, kink=8.0)
        self.assertLess(np.sqrt(np.mean((fit["model"] - clock(tb)) ** 2)), 1.0 * NS)
        self.assertLessEqual(fit["nkink"], 4)
        self.assertGreaterEqual(fit["nkink"], 2)

    def test_better_than_the_block_peaks(self):
        # at low signal a block's own peak is often a noise peak; the model over all blocks is not
        S, taus, tb = profiles(2.0, seed=3)
        peaks = taus[np.argmax(S, axis=1)]
        fit = cm.fit_profiles(S, taus, tb, 60 * NS / HOUR)
        err_fit = np.sqrt(np.mean((fit["model"] - clock(tb)) ** 2))
        err_peak = np.sqrt(np.mean((peaks - clock(tb)) ** 2))
        self.assertLess(err_fit, 4 * NS)
        self.assertGreater(err_peak, 5 * err_fit)

    def test_rate_limit(self):
        # a delay that moves at 100 ns/h cannot be followed with a limit of 20 ns/h
        fast = lambda t: NS * (-100 + 100 * t / HOUR)
        S, taus, tb = profiles(6.0, nblock=24, tau_of=fast)
        fit = cm.fit_profiles(S, taus, tb, 20 * NS / HOUR)
        self.assertLessEqual(np.abs(fit["rate"]).max(), 20 * NS / HOUR * 1.0001)
        free = cm.fit_profiles(S, taus, tb, 150 * NS / HOUR)
        self.assertLess(np.sqrt(np.mean((free["model"] - fast(tb)) ** 2)), 1.5 * NS)

    def test_no_rate_change_without_reason(self):
        line = lambda t: NS * (10 + 6 * t / HOUR)
        S, taus, tb = profiles(4.0, seed=5, tau_of=line)
        fit = cm.fit_profiles(S, taus, tb, 60 * NS / HOUR, kink=8.0)
        self.assertEqual(fit["nkink"], 0)
        self.assertLess(np.abs(fit["rate"] - 6 * NS / HOUR).max(), 1.0 * NS / HOUR)

    def test_blocks_without_data(self):
        S, taus, tb = profiles(6.0)
        S[30:50] = 0.0
        fit = cm.fit_profiles(S, taus, tb, 60 * NS / HOUR)
        self.assertLess(np.sqrt(np.mean((fit["model"] - clock(tb)) ** 2)), 2.0 * NS)

    def test_short_observation(self):
        S, taus, tb = profiles(20.0, nblock=3)
        fit = cm.fit_profiles(S, taus, tb, 60 * NS / HOUR)
        self.assertEqual(len(fit["knots"]), 2)
        self.assertLess(np.abs(fit["model"] - clock(tb)).max(), 3 * NS)

    def test_evaluate(self):
        S, taus, tb = profiles(6.0)
        fit = cm.fit_profiles(S, taus, tb, 60 * NS / HOUR)
        np.testing.assert_allclose(cm.evaluate(fit, tb), fit["model"])


class TestDetect(unittest.TestCase):
    @staticmethod
    def stack(amp, seed=7, nperm=10):
        """The data profiles and nperm sets in which every block is shifted circularly by a
        random delay (as the permutation test of the delay track)."""
        S, taus, tb = profiles(amp, seed=seed)
        rng = np.random.default_rng(100 + seed)
        sets = [S] + [np.stack([np.roll(r, k) for r, k in zip(S, rng.integers(0, S.shape[1], len(S)))])
                      for _ in range(nperm)]
        return np.stack(sets), taus, tb

    def test_station_with_signal_is_used(self):
        # a peak below the noise of a single block: found from all blocks together
        for seed in range(5):
            Sall, taus, tb = self.stack(1.0, seed)
            fit = cm.detect(Sall, taus, tb, 60 * NS / HOUR)
            self.assertTrue(fit["used"])
            self.assertLess(np.sqrt(np.mean((fit["model"] - clock(tb)) ** 2)), 15 * NS)

    def test_station_without_signal_is_not_used(self):
        # the false-alarm rate of the test is 1 / (nperm + 1)
        used = [cm.detect(*self.stack(0.0, seed), 60 * NS / HOUR)["used"] for seed in range(12)]
        self.assertLessEqual(sum(used), 3)


class TestFitPoints(unittest.TestCase):
    def test_solved_delays_with_outliers(self):
        rng = np.random.default_rng(2)
        t = 32.0 * np.arange(900)
        d = clock(t) + 3 * NS * rng.standard_normal(len(t))
        bad = rng.random(len(t)) < 0.3  # solutions fitted to noise: anywhere in the window
        d[bad] = rng.uniform(-70 * NS, 70 * NS, bad.sum())
        fit = cm.fit_points(d, np.ones(len(t)), t, 60 * NS / HOUR)
        self.assertLess(np.sqrt(np.mean((cm.evaluate(fit, t) - clock(t)) ** 2)), 1.5 * NS)

    def test_error_estimate_follows_the_noise(self):
        rng = np.random.default_rng(4)
        t = 32.0 * np.arange(900)
        errs = []
        for sig, frac in ((2.0, 0.1), (6.0, 0.6)):
            d = clock(t) + sig * NS * rng.standard_normal(len(t))
            bad = rng.random(len(t)) < frac
            d[bad] = rng.uniform(-70 * NS, 70 * NS, bad.sum())
            fit = cm.fit_points(d, np.ones(len(t)), t, 60 * NS / HOUR, window=140 * NS)
            true = np.sqrt(np.mean((cm.evaluate(fit, t) - clock(t)) ** 2))
            self.assertLess(true, 4 * fit["err"] + 0.5 * NS)
            errs.append(fit["err"])
            self.assertAlmostEqual(fit["outside"], frac, delta=0.15)
        self.assertGreater(errs[1], errs[0])

    def test_weights_and_too_few(self):
        t = 32.0 * np.arange(50)
        d = clock(t)
        w = np.zeros(len(t))
        w[:2] = 1
        self.assertIsNone(cm.fit_points(d, w, t, 60 * NS / HOUR))
        w[:] = 1
        d2 = d.copy()
        d2[10:20] = 1e-6  # no weight there: must not matter
        w[10:20] = 0
        fit = cm.fit_points(d2, w, t, 60 * NS / HOUR)
        self.assertLess(np.abs(cm.evaluate(fit, t) - d).max(), 1.0 * NS)


if __name__ == "__main__":
    unittest.main()
