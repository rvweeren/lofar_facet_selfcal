"""Tests for the kernel factors and the bound handling of the treeMF fitter
(submods/treemf/fitter.py), and for the default search grid of the driver."""
import unittest
from unittest import mock

import numpy as np

from submods.treemf import DP3_Python_treeMF as drv
from submods.treemf import fitter as fm
from submods.treemf.fitter import FftFitter, grid_kernel, thin


def track_fitter():
    """The fitter of a delay track over a wide search range on many narrow LBA channels."""
    nu = 34.5e6 + 48.828125e3 * np.arange(648)
    return FftFitter(nu, tec_range=4.0, tec_step=0.02, nfft=int(2 ** np.ceil(np.log2(2 * 648))),
                     delay_max=3000e-9)


class ThinFactors(unittest.TestCase):
    def check(self, M, f):
        self.assertIsNotNone(f)
        self.assertLess(f[0].shape[1], min(M.shape))
        self.assertLess(np.abs(f[0] @ f[1] - M).max(), 2e-6)

    def test_factors_reproduce_kernel(self):
        M = grid_kernel(np.linspace(-20.0, 20.0, 400), np.linspace(1.0, 1.6, 150))
        self.check(M, thin(M))

    def test_full_rank_kernel_is_not_factorised(self):
        M = grid_kernel(np.linspace(-2000.0, 2000.0, 400), np.linspace(1.0, 1.6, 150))
        self.assertIsNone(thin(M))

    def test_wide_delay_track_kernel(self):
        """601 delay bins over +-3000 ns on 648 channels: the fitter is built and the delay
        kernel, factorised or not, is the exact one."""
        f = track_fitter()
        self.assertEqual(f.Wk.shape[0], 648)
        W = f.WA if f.WB is None else f.WA @ f.WB
        self.assertLess(np.abs(W - f.Wk).max(), 2e-6)
        # coherence of a pure delay peaks in the right bin
        k = len(f.taus) // 3
        z = np.exp(2j * np.pi * (f.nu - f.nu[0]) * f.taus[k])
        F = np.abs(f.coherence64(z))
        self.assertEqual(int(np.argmax(F.max(axis=0))), k)

    def test_fallback_when_svd_does_not_converge(self):
        M = grid_kernel(np.linspace(-20.0, 20.0, 400), np.linspace(1.0, 1.6, 150))
        with mock.patch.object(fm.np.linalg, "svd", side_effect=np.linalg.LinAlgError("no convergence")):
            self.check(M, thin(M))

    def test_no_factors_when_every_svd_fails(self):
        import scipy.linalg
        M = grid_kernel(np.linspace(-20.0, 20.0, 400), np.linspace(1.0, 1.6, 150))
        with mock.patch.object(fm.np.linalg, "svd", side_effect=np.linalg.LinAlgError("no convergence")), \
                mock.patch.object(scipy.linalg, "svd", side_effect=np.linalg.LinAlgError("no convergence")):
            self.assertIsNone(thin(M))

    def test_fitter_same_result_without_factors(self):
        """A fit with the full kernels equals the fit with the thin factors."""
        nu = np.linspace(120e6, 168e6, 96)
        rng = np.random.default_rng(3)
        ph = -fm.K_TEC * 0.137 / nu + 0.7 + 2 * np.pi * 11e-9 * nu
        z = np.exp(1j * ph) + 0.3 * (rng.standard_normal(96) + 1j * rng.standard_normal(96))
        a = FftFitter(nu, delay_max=70e-9).fit(z, None, None, None)
        with mock.patch.object(fm, "thin", return_value=None):
            b = FftFitter(nu, delay_max=70e-9).fit(z, None, None, None)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)


class BoundLimitedFit(unittest.TestCase):
    """A station whose delay lies outside the delay bound is fitted on the bound."""

    def data(self, seed, delay, sigma=0.4):
        nu = np.linspace(120.6e6, 169.0e6, 125)
        rng = np.random.default_rng(seed)
        ph = -fm.K_TEC * rng.uniform(-0.3, 0.3) / nu + rng.uniform(-3, 3) + 2 * np.pi * delay * nu
        return nu, np.exp(1j * ph) + sigma * (rng.standard_normal(125) + 1j * rng.standard_normal(125))

    @staticmethod
    def cost(f, z, p):
        return -np.sum(np.abs(z) * np.cos(np.angle(z) - fm.design(f.x, f.p, f.eps3) @ p))

    def test_fit_ends_on_the_bound_and_not_on_a_grid_point(self):
        for seed, delay in ((1, 21e-9), (2, -21.5e-9), (3, 20.7e-9)):
            nu, z = self.data(seed, delay, sigma=0.05)
            f = FftFitter(nu, delay_max=20e-9)
            p = f.fit(z, None, None, None)
            self.assertAlmostEqual(f.physical(p)[2][0] * 1e9, np.sign(delay) * 20.0, places=5)

    def test_no_grid_point_fits_better(self):
        for seed, delay in ((1, 23e-9), (2, -25e-9), (3, 21.5e-9), (7, 12e-9)):
            nu, z = self.data(seed, delay)
            f = FftFitter(nu, delay_max=20e-9)
            p = f.fit(z, None, None, None)
            self.assertLessEqual(abs(f.physical(p)[2][0]), 20e-9 * (1 + 1e-6))
            F = np.abs(f.coherence64(z))
            self.assertLessEqual(self.cost(f, z, p), -F.max() * (1 - 1e-5))

    def test_bound_limited_fit_does_not_depend_on_the_grid(self):
        for seed, delay in ((4, 24e-9), (5, -22e-9)):
            nu, z = self.data(seed, delay)
            fits = []
            for kw in (dict(), dict(tec_step=0.01, nfft=1024)):
                f = FftFitter(nu, delay_max=20e-9, **kw)
                fits.append(fm.design(f.x, f.p, f.eps3) @ f.fit(z, None, None, None))
            d = np.angle(np.exp(1j * (fits[0] - fits[1])))
            self.assertLess(np.sqrt(np.mean(d ** 2)), 1e-6)

    def test_fit_inside_the_bounds_is_unchanged(self):
        nu, z = self.data(6, 11e-9)
        f = FftFitter(nu, delay_max=20e-9)
        p = f.fit(z, None, None, None)
        self.assertLess(abs(f.physical(p)[2][0] - 11e-9), 3e-9)
        # an interior optimum: the gradient of the objective vanishes
        J = fm.design(f.x, f.p, f.eps3)
        g = (np.abs(z) * np.sin(np.angle(z) - J @ p)) @ J
        self.assertLess(np.max(np.abs(g)), 1e-4)


class DefaultGrid(unittest.TestCase):
    """The TEC step and FFT length that the driver uses where the keys are not set."""

    @staticmethod
    def grid(nu, **kw):
        return drv.default_grid(dict(dict(fr="none", kind="tec"), **kw), nu)

    def test_high_band(self):
        step, nfft = self.grid(np.linspace(120.6e6, 169.0e6, 125))
        self.assertEqual((step, nfft), (0.01, 1024))

    def test_low_band_keeps_half_a_radian_per_cell_and_the_long_fft(self):
        nu = 39.6e6 + 97.65625e3 * np.arange(320)
        step, nfft = self.grid(nu)
        self.assertLess(step, 0.006)
        self.assertAlmostEqual(step * fm.K_TEC * (1 / nu[0] - 1 / nu[-1]), 0.5)
        self.assertEqual(nfft, 2048)

    def test_many_channel_blocks_keep_the_long_fft(self):
        for nblk, nfft in ((170, 1024), (171, 2048), (648, 2048)):
            self.assertEqual(self.grid(120e6 + 48.828125e3 * np.arange(nblk))[1], nfft)
        # channel blocks with gaps: the span counts, not the number of blocks
        nu = 120e6 + 195.3125e3 * np.concatenate([np.arange(50), 150 + np.arange(50)])
        self.assertEqual(self.grid(nu)[1], 2048)

    def test_tied_faraday_rotation_and_polalign_keep_the_fine_grid(self):
        nu = np.linspace(120.6e6, 169.0e6, 125)
        self.assertEqual(self.grid(nu, fr="tied"), (0.005, 2048))
        self.assertEqual(self.grid(nu, fr="free"), (0.01, 1024))
        self.assertEqual(self.grid(nu, kind="polalign"), (0.005, 2048))

    def test_single_channel_block(self):
        self.assertEqual(self.grid(np.array([150e6])), (0.01, 1024))


if __name__ == "__main__":
    unittest.main()


class CompiledRefinement(unittest.TestCase):
    """fitter.refine_batch with the compiled kernel (refine_nb, numba) against the numpy loop."""

    @classmethod
    def setUpClass(cls):
        fm._REFINE_NB = None
        if not fm.refine_compiled():
            raise unittest.SkipTest("numba not available")

    def problems(self, npar=3):
        rng = np.random.default_rng(5)
        nu = np.linspace(14.4e6, 30.2e6, 324)
        x = nu / nu[0]
        J = np.column_stack([np.concatenate([1 / x + 0.3 / x ** 2, 1 / x - 0.3 / x ** 2]),
                             np.ones(2 * len(x)), np.concatenate([x, x])])
        if npar == 4:
            lam2 = (2.998e8 / nu) ** 2
            J = np.column_stack([J, np.concatenate([lam2, -lam2])])
        for snr in (0.3, 1.0, 5.0):
            for _ in range(12):
                p = np.r_[rng.uniform(-100, 100), rng.uniform(-3, 3), rng.uniform(-20, 20),
                          rng.uniform(-0.01, 0.01)][:npar]
                z = snr * np.exp(1j * (J @ p)) + (rng.standard_normal(len(J))
                                                  + 1j * rng.standard_normal(len(J))) / np.sqrt(2)
                starts = p + rng.normal(0, 0.2, (3, npar))
                yield J, np.angle(z), np.abs(z), starts, p

    def numpy_result(self, J, y, w, P0, pen, free):
        n = J.shape[1]
        fr = np.ones(n, bool) if free is None else np.asarray(free, bool)
        pm, pp = np.zeros(n), np.zeros(n)
        if pen is not None:
            m = min(n, len(pen[0]))
            pm[:m], pp[:m] = pen[0][:m], pen[1][:m]
        return fm._refine_numpy(J, y, w, np.array(P0, float, ndmin=2), fr, pm, pp, pen is not None, 50)

    def test_same_as_numpy_loop(self):
        worst = 0.0
        for npar, frees in ((3, [None, (True, True, False), (True, False, False), (False, True, True)]),
                            (4, [None, (True, True, False, True)])):
            for J, y, w, starts, p in self.problems(npar):
                for free in frees:
                    for pen in (None, (p[:3] + 1.0, np.array([1e-3, 0.0, 1e-2]))):
                        a = fm.refine_batch(J, y, w, starts, pen, free)
                        b = self.numpy_result(J, y, w, starts, pen, free)
                        worst = max(worst, float(np.max(np.abs(a - b))))
        self.assertLess(worst, 1e-8)

    def test_singular_system_uses_least_squares(self):
        J = np.column_stack([np.ones(6), np.ones(6), np.linspace(1, 2, 6)])  # two equal columns
        y, w = np.linspace(-0.3, 0.4, 6), np.ones(6)
        a = fm.refine_batch(J, y, w, [[0.1, 0.0, 0.2]], None, (True, True, False))
        b = self.numpy_result(J, y, w, [[0.1, 0.0, 0.2]], None, (True, True, False))
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_switched_off(self):
        J, y, w, starts, p = next(self.problems())
        with mock.patch.object(fm, "_REFINE_NB", False):
            a = fm.refine_batch(J, y, w, starts)
        np.testing.assert_array_equal(a, self.numpy_result(J, y, w, starts, None, None))
