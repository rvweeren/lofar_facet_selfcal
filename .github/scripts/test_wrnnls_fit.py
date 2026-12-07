"""Tests for the WR-NNLS fit (submods/wrnnls.py): the convolution operators, the three fits, the restore and
the parallel helpers, each against a direct (slow) calculation."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.signal
from astropy.io import fits

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from submods import wrnnls  # noqa: E402


def linear_convolution(x, kernel):
    """kernel (*) x on the grid of x, zero outside it (kernel centred, odd size)."""
    return scipy.signal.convolve2d(x, kernel, mode='same')


def symmetric_psf(size, rng):
    """A PSF-like kernel: peak 1 at size // 2, point symmetric, with sidelobes."""
    y, x = np.mgrid[:size, :size] - size // 2
    r2 = x * x + 1.7 * y * y + 0.4 * x * y
    psf = np.exp(-0.5 * r2 / 2.0 ** 2) + 0.05 * np.cos(0.31 * x + 0.12 * y) * np.exp(-0.5 * r2 / 9.0 ** 2)
    noise = rng.standard_normal((size, size)) * 1e-3
    c = size // 2
    k = min(c, size - c - 1)
    sym = noise[c - k:c + k + 1, c - k:c + k + 1]
    noise[c - k:c + k + 1, c - k:c + k + 1] = 0.5 * (sym + sym[::-1, ::-1])
    psf += noise
    return psf / psf[c, c]


class OperatorTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_fft_shape_is_enough_and_fast(self):
        for box, half in (((37, 52), (36, 51)), ((120, 9), (11, 8)), ((5, 5), (0, 0))):
            ny, nx = wrnnls.conv_fft_shape(box, half)
            self.assertGreaterEqual(ny, box[0] + half[0])
            self.assertGreaterEqual(nx, box[1] + half[1])
            self.assertLess(ny, 1.3 * (box[0] + half[0]) + 8)
            self.assertLess(nx, 1.3 * (box[1] + half[1]) + 8)

    def test_psf_operator_is_the_linear_convolution(self):
        # boxes smaller than, comparable to and larger than half the PSF image (even and odd PSF sizes)
        for size, box in ((64, (9, 13)), (64, (31, 40)), (65, (33, 20)), (40, (38, 39))):
            psf = symmetric_psf(size, self.rng)
            x = self.rng.standard_normal(box)
            c = size // 2
            ky, kx = min(box[0] - 1, c, size - c - 1), min(box[1] - 1, c, size - c - 1)
            ref = linear_convolution(x, psf[c - ky:c + ky + 1, c - kx:c + kx + 1])
            out = wrnnls._PSFOperator(psf, box)(x)
            self.assertEqual(out.shape, box)
            np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12 * np.abs(ref).max())

    def test_kernel_operator_with_a_kernel_larger_than_the_box(self):
        x = self.rng.standard_normal((12, 30))
        for fwhm in (2.0, 9.0, 40.0):
            kernel = wrnnls.gaussian_kernel(fwhm)
            ref = linear_convolution(x, kernel)
            out = wrnnls._KernelOperator(kernel, x.shape)(x)
            np.testing.assert_allclose(out, ref, rtol=0, atol=1e-13)

    def test_scale_operator(self):
        box = (26, 41)
        for scales in ([0.0, 3.0, 6.5, 13.0], [0.0], [4.0, 30.0]):
            op = wrnnls._ScaleOperator(scales, box)
            a = self.rng.standard_normal((len(scales),) + box)
            r = self.rng.standard_normal(box)
            kernels = [wrnnls.gaussian_kernel(s) for s in scales]
            synth = sum(linear_convolution(a[k], kernels[k]) for k in range(len(scales)))
            np.testing.assert_allclose(op.synth(a), synth, rtol=0, atol=1e-12)
            adjoint = np.array([linear_convolution(r, kernel) for kernel in kernels])
            np.testing.assert_allclose(op.adjoint(r), adjoint, rtol=0, atol=1e-12)
            # <synth(a), r> = <a, adjoint(r)>
            self.assertAlmostEqual(np.sum(op.synth(a) * r), np.sum(a * op.adjoint(r)), places=9)


class FitTest(unittest.TestCase):
    """The fits against a projected-gradient reference with the dense matrix of the problem."""

    def setUp(self):
        rng = np.random.default_rng(5)
        self.size = 48
        self.psf = symmetric_psf(self.size, rng)
        y, x = np.mgrid[:self.size, :self.size]
        self.region = (y - 22) ** 2 + 1.5 * (x - 25) ** 2 < 30
        truth = np.zeros((self.size, self.size))
        truth[22, 25], truth[24, 23], truth[20, 26] = 1.0, 0.4, 0.2
        self.truth = truth * self.region
        self.dirty = scipy.signal.fftconvolve(self.truth, self.psf[1:, 1:], mode='same') \
            + rng.standard_normal(truth.shape) * 2e-3
        ys, xs = np.nonzero(self.region)
        c = self.size // 2
        # dense matrix of the PSF between the region pixels
        self.matrix = self.psf[c + ys[:, None] - ys[None, :], c + xs[:, None] - xs[None, :]]
        self.h = self.dirty[self.region]

    def reference(self, prox, x, niter=20000):
        lip = np.linalg.eigvalsh(self.matrix)[-1]
        for _ in range(niter):
            x = prox(x - (self.matrix @ x - self.h) / lip, lip)
        return x

    def cost(self, x):
        return 0.5 * x @ self.matrix @ x - self.h @ x

    def test_pixel_model(self):
        out, info = wrnnls.fit_positive_channel(self.dirty, self.psf, np.zeros_like(self.dirty), None, self.region,
                                                tol=1e-13)
        ref = self.reference(lambda v, lip: np.maximum(v, 0.0), np.zeros(self.h.size))
        self.assertFalse(np.any(out[~self.region]))
        self.assertGreaterEqual(out.min(), 0.0)
        # the same minimum of the cost (the model itself is not unique in the directions the PSF does not measure)
        self.assertAlmostEqual(self.cost(out[self.region]) / self.cost(ref), 1.0, places=6)
        self.assertAlmostEqual(info['flux'], self.truth.sum(), delta=0.05)
        self.assertLess(info['cost'], info['cost_start'])

    def test_anchored_model(self):
        prior = np.where(self.region, 0.02, 0.0)
        lam = 5e-3
        out, info = wrnnls._fit_anchored_channel(self.dirty, self.psf, prior, self.region, lam, tol=1e-13)
        p = prior[self.region]

        def prox(v, lip):
            d = v - p
            return np.maximum(p + np.sign(d) * np.maximum(np.abs(d) - lam / lip, 0.0), 0.0)

        ref = self.reference(prox, p.copy())

        def cost(x):
            return self.cost(x) + lam * np.abs(x - p).sum()

        self.assertAlmostEqual(cost(out[self.region]) / cost(ref), 1.0, places=6)
        self.assertAlmostEqual(info['prior_flux'], p.sum())
        self.assertAlmostEqual(info['change'], info['flux'] - info['prior_flux'])

    def test_multiscale_model(self):
        scales = [0.0, 3.0, 6.0]
        lam = np.array([2e-2, 1e-2, 5e-3])
        out, info = wrnnls.fit_positive_channel(self.dirty, self.psf, None, None, self.region, scales=scales,
                                                lam=lam, tol=1e-13)
        self.assertFalse(np.any(out[~self.region]))
        self.assertEqual(len(info['scale_flux']), 3)
        # reference: the same problem with dense matrices, a = amplitudes of the three scales on the region
        ys, xs = np.nonzero(self.region)
        n = ys.size
        dy, dx = ys[:, None] - ys[None, :], xs[:, None] - xs[None, :]
        synth = []
        for s in scales:
            kernel = wrnnls.gaussian_kernel(s)
            half = kernel.shape[0] // 2
            inside = (np.abs(dy) <= half) & (np.abs(dx) <= half)
            synth.append(np.where(inside, kernel[np.clip(dy, -half, half) + half, np.clip(dx, -half, half) + half], 0.0))
        synth = np.hstack(synth)  # model on the region = synth @ a
        normal = synth.T @ self.matrix @ synth
        gh = synth.T @ self.h
        weights = np.repeat(lam, n)
        lip = np.linalg.eigvalsh(normal)[-1]
        a = np.zeros(3 * n)
        for _ in range(40000):
            a = np.maximum(a - (normal @ a - gh + weights) / lip, 0.0)

        def cost(x, amplitudes_cost):
            return self.cost(x) + amplitudes_cost

        ref = cost(synth @ a, weights @ a)
        got = cost(out[self.region], float(np.dot(lam, info['scale_flux'])))
        self.assertAlmostEqual(got / ref, 1.0, places=6)

    def test_empty_channel(self):
        out, info = wrnnls.fit_positive_channel(self.dirty, np.zeros_like(self.psf), None, None, self.region)
        self.assertTrue(info['empty'])
        self.assertFalse(np.any(out))


class FistaStopTest(unittest.TestCase):
    """The stopping rule of _fista, with a scripted cost per check."""

    def run_fista(self, costs, tol=1e-3, maxiter=2000):
        values = iter(costs)
        calls = []

        def cost(x):
            calls.append(float(x[0]))
            return next(values)

        # each step adds 1, so x[0] is the iteration number (momentum makes it grow faster; only the order matters)
        x, niter, f_start = wrnnls._fista(np.zeros(1), lambda z: z + 1.0, cost, maxiter, tol)
        return x, niter, calls

    def test_stops_when_the_cost_goes_down_by_less_than_the_tolerance(self):
        x, niter, calls = self.run_fista([-1.0, -2.0, -2.0005])
        self.assertEqual(niter, 2 * wrnnls.FIT_CHECK_EVERY)
        self.assertEqual(float(x[0]), calls[-1])  # the last iterate

    def test_stops_when_the_cost_goes_up_by_less_than_the_tolerance(self):
        # a rise below the tolerance is no progress either: the best iterate (second check) is returned
        x, niter, calls = self.run_fista([-1.0, -1.5, -2.0, -1.9995])
        self.assertEqual(niter, 3 * wrnnls.FIT_CHECK_EVERY)
        self.assertEqual(float(x[0]), calls[2])

    def test_restarts_after_a_real_rise_and_continues(self):
        # rise above the tolerance: restart; then real progress; then converged
        x, niter, calls = self.run_fista([-1.0, -2.0, -1.5, -2.5, -2.5001])
        self.assertEqual(niter, 4 * wrnnls.FIT_CHECK_EVERY)
        self.assertEqual(float(x[0]), calls[-1])

    def test_stops_when_the_cost_creeps_after_a_restart(self):
        # after a restart the cost stays above the best one and changes by less than the tolerance per check
        x, niter, calls = self.run_fista([-1.0, -2.0, -1.5, -1.5001])
        self.assertEqual(niter, 3 * wrnnls.FIT_CHECK_EVERY)
        self.assertEqual(float(x[0]), calls[1])

    def test_maxiter_returns_the_best_iterate_if_the_last_one_is_worse(self):
        x, niter, calls = self.run_fista([-1.0, -2.0, -1.5, -1.2, -1.0, -0.9], maxiter=4 * wrnnls.FIT_CHECK_EVERY + 7)
        self.assertEqual(niter, 4 * wrnnls.FIT_CHECK_EVERY + 7)
        self.assertEqual(float(x[0]), calls[1])


class RestoreTest(unittest.TestCase):
    HEADER = {'CDELT2': 1e-3, 'BMAJ': 4e-3, 'BMIN': 2.5e-3, 'BPA': 30.0}

    def test_restore_equals_the_full_image_convolution(self):
        rng = np.random.default_rng(2)
        kernel = wrnnls.gaussian_beam_kernel(self.HEADER)
        for corner in ((40, 50), (0, 0), (115, 3)):  # also a model at the image edge
            x = np.zeros((120, 96))
            x[corner[0]:corner[0] + 5, corner[1]:corner[1] + 7] = rng.random((5, 7))[:x.shape[0] - corner[0]]
            ref = scipy.signal.fftconvolve(x, kernel, mode='same')
            np.testing.assert_allclose(wrnnls.restore(x, self.HEADER), ref, rtol=0, atol=1e-13)
        self.assertFalse(np.any(wrnnls.restore(np.zeros((30, 30)), self.HEADER)))

    def test_add2d_keeps_blanked_pixels(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            data = np.arange(12, dtype=np.float32).reshape(3, 4)
            data[0, 0], data[2, 3] = np.nan, np.inf
            name = str(tmp / 'image-pb.fits')
            fits.PrimaryHDU(data[None, None]).writeto(name)
            wrnnls.add2d(name, np.ones((3, 4)))
            out = fits.getdata(name)
            self.assertEqual(out.shape, (1, 1, 3, 4))
            self.assertEqual(out.dtype.kind, 'f')
            self.assertTrue(np.isnan(out[0, 0, 0, 0]) and np.isinf(out[0, 0, 2, 3]))
            finite = np.isfinite(data)
            np.testing.assert_array_equal(out[0, 0][finite], data[finite] + 1.0)
        finally:
            shutil.rmtree(tmp)


class ChannelProcessTest(unittest.TestCase):
    def test_run_channel_fits_in_processes_and_serial(self):
        offset = 10

        def func(c):
            return c * c + offset

        for nproc in (1, 3):
            results = {}
            wrnnls.run_channel_fits(func, [0, 1, 2, 3, 4], nproc, 1, results.__setitem__)
            self.assertEqual(results, {c: c * c + offset for c in range(5)})

    def test_an_error_in_a_channel_is_raised(self):
        def func(c):
            if c == 1:
                raise ValueError('channel 1')
            return c

        for nproc in (1, 2):
            with self.assertRaises(ValueError):
                wrnnls.run_channel_fits(func, [0, 1, 2], nproc, 1, lambda c, result: None)


if __name__ == '__main__':
    unittest.main()
