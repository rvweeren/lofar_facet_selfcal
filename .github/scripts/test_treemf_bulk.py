"""Tests for the compiled kernels of the several-direction treeMF solve (submods/treemf/bulk_nb.py)
against the numpy code they replace: the same numbers, bit for bit
(where numpy's loops use fused multiply-add)."""
import functools
import types
import unittest
from unittest import mock

import numpy as np

from submods.treemf import msio
from submods.treemf import solver as sv
from submods.treemf.directions import DDSolve, model_powers
from submods.treemf.fitter import FftFitter

NANT, NCH = 7, 24


def setUpModule():
    sv._BULK = None
    if sv.bulk_kernels() is None:
        raise unittest.SkipTest("numba not available")


@functools.lru_cache
def numpy_uses_fma():
    """Whether numpy's product loop is the one the kernels reproduce bit for bit (x86 with FMA)."""
    from submods.treemf.bulk_nb import cmul
    a, b = (cplx(np.random.default_rng(k), 1001) for k in (1, 2))
    re, im = np.array([cmul(x.real, x.imag, y.real, y.imag) for x, y in zip(a, b)]).T
    return np.array_equal(re + 1j * im, a * b)


def assert_same(x, y):
    if numpy_uses_fma():
        np.testing.assert_array_equal(x, y)
    else:
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def cplx(rng, shape, dtype=complex):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def make_slots(rng, nslot, ndir, pol, mtype=np.complex64, gap=True):
    """Random slots (RR/LL axis with pol); with gap one slot is missing and one lacks baselines."""
    a1, a2 = np.triu_indices(NANT, 1)
    out = []
    for t in range(nslot):
        if gap and t == 2:
            out.append(None)
            continue
        sel = np.arange(len(a1)) != 4 if gap and t == 1 else np.ones(len(a1), bool)
        n = int(sel.sum())
        w = rng.uniform(0.5, 2.0, (n, NCH)) * (rng.uniform(size=(n, NCH)) > 0.1)
        sw = np.sqrt(w)
        hand = (2,) if pol else ()
        m = (cplx(rng, (ndir,) + hand + (n, NCH)) * sw).astype(mtype)
        out.append(dict(a1=a1[sel], a2=a2[sel], d=(cplx(rng, hand + (n, NCH)) * sw).astype(np.complex64),
                        m=m, w=w))
    return out


class Fitter(FftFitter):
    """FftFitter with the same phase for RR and LL (a hands axis) when pol is set."""
    pol = False

    def phase(self, params, nu, ants=None):
        ph = super().phase(params, nu)
        return np.stack([ph, 0.9 * ph], axis=1) if self.pol else ph


def make_solve(slots, pol, blocks, compiled, group_of=None, nsubs=(4, 2, 1)):
    fit = Fitter(np.linspace(30e6, 40e6, NCH), tec_range=1.0, delay_max=20e-9)
    fit.pol = pol
    with mock.patch.object(sv, "_BULK", sv._BULK if compiled else False):
        s = DDSolve(slots, len(nsubs), NANT, 4, list(nsubs), np.array([4, 4, 4, 1, 1, 1, 1]),
                    np.arange(NANT) if group_of is None else group_of, blocks, fit.nu, fit, None, 0,
                    lambda d, sig2, sh: None, delayshare=False)
    assert bool(s.kern) == compiled
    return s


class Conversion(unittest.TestCase):
    def test_same_numbers(self):
        rng = np.random.default_rng(1)
        a1, a2 = np.triu_indices(NANT)
        nbl, nslot = len(a1), 3
        info = types.SimpleNamespace(corr_type=[9, 10, 11, 12], nu=np.linspace(30e6, 40e6, NCH),
                                     slot=np.repeat(np.arange(nslot), nbl))
        n = nbl * nslot
        rows = np.arange(n)
        data = cplx(rng, (n, NCH, 4), np.complex64)
        models = [cplx(rng, (n, NCH, 4), np.complex64) * 10.0 ** k for k in range(3)]
        models = [m.astype(np.complex64) for m in models]
        models[1][5, 3, 2] = np.nan
        models[2][7, 4, 0] = np.inf
        wspec = rng.uniform(0, 3, (n, NCH, 4)).astype(np.float32)
        wspec[11] = 0.0
        bad = rng.uniform(size=(n, NCH)) < 0.05
        uvw = rng.uniform(-3000, 3000, (n, 3))

        def run():
            return msio._slots_fr_multi(info, rows, 0, np.tile(a1, nslot), np.tile(a2, nslot), uvw, data,
                                        list(models), wspec, bad.copy(), 25.0, np.inf, 0.0, np.inf,
                                        [None] * nslot)
        new = run()
        with mock.patch.object(sv, "_BULK", False):
            ref = run()
        for a, b in zip(new, ref):
            self.assertEqual(a["m"].dtype, np.complex64)
            for k in ("a1", "a2", "d", "m", "w"):
                np.testing.assert_array_equal(a[k], b[k])
        self.assertTrue(any(np.any(b["w"] == 0) for b in ref) and any(np.any(b["w"] > 0) for b in ref))


class Sums(unittest.TestCase):
    def compare(self, slots, pol, blocks, group_of=None):
        s, r = (make_solve(slots, pol, blocks, k, group_of) for k in (True, False))
        self.assertEqual(s.sig2, r.sig2)
        rng = np.random.default_rng(3)
        for d in (0, 1, 2, 0, 1):
            for absw in (True, False):
                a, b = s.build(d, 1, absw=absw), r.build(d, 1, absw=absw)
                for x, y in zip(a["nodes"], b["nodes"]):
                    self.assertEqual(set(x), set(y))
                    for k in ("sens", "nblk", "ant"):
                        self.assertEqual(x[k], y[k])
                    for k in ("pc", "link", "members"):
                        np.testing.assert_array_equal(x[k], y[k])
                    assert_same(x["Yc"], y["Yc"])
                    if absw:
                        assert_same(x["Ya"], y["Ya"])
                    h = cplx(rng, (s.solint * NANT,) + x["Yc"].shape[1:])
                    with mock.patch.object(sv, "_BULK", False):
                        z = sv._z(x, h)
                    assert_same(sv._z(x, h), z)
            par = rng.normal(0, 0.3, (len(a["nodes"]), 3))
            for t, prob in ((s, a), (r, b)):
                t.update(d, prob, par)
            for x, y in zip(s.resid, r.resid):
                self.assertEqual(x is None, y is None)
                if x is not None:
                    assert_same(x, y)
        return s

    def test_builds_and_updates(self):
        for mtype in (np.complex64, complex):
            for blocks in (np.arange(NCH), np.array([0, 5, 12, 20])):  # the second: numpy sums
                with self.subTest(nblk=len(blocks), mtype=mtype):
                    s = self.compare(make_slots(np.random.default_rng(2), 4, 3, True, mtype), True, blocks)
                    self.assertTrue(all(lay["unique"] for lay in s.layouts))

    def test_without_hands_axis_numpy(self):
        s = DDSolve(make_slots(np.random.default_rng(2), 4, 3, False), 3, NANT, 4, [4, 2, 1],
                    np.ones(NANT, int), np.arange(NANT), np.arange(NCH), np.linspace(30e6, 40e6, NCH),
                    Fitter(np.linspace(30e6, 40e6, NCH)), None, 0, lambda d, sig2, sh: None, False)
        self.assertIsNone(s.kern)

    def test_tied_antennas_use_numpy_sums(self):
        group = np.array([0, 0, 0, 3, 4, 5, 6])  # several baselines of a slot per pair of nodes
        s = self.compare(make_slots(np.random.default_rng(2), 4, 3, True), True, np.arange(NCH), group)
        self.assertFalse(s.layouts[0]["unique"])

    def test_rows(self):
        """The terms per (slot, antenna) after compiled updates."""
        slots = make_slots(np.random.default_rng(4), 4, 3, True)
        s, r = (make_solve(slots, True, np.arange(NCH), k) for k in (True, False))
        for t in (s, r):
            prob = t.build(1, 1)
            t.update(1, prob, np.linspace(-0.5, 0.5, 3 * len(prob["nodes"])).reshape(-1, 3))
        for x, y in zip(s.build(1, 1, rows=True)["nodes"], r.build(1, 1, rows=True)["nodes"]):
            assert_same(x["Y"], y["Y"])

    def test_power(self):
        for pol in (True, False):
            slots = make_slots(np.random.default_rng(6), 4, 3, pol, complex)
            pa, ba = model_powers(slots, 3)
            with mock.patch.object(sv, "_BULK", False):
                pb, bb = model_powers(slots, 3)
            np.testing.assert_allclose(pa, pb, rtol=1e-12)
            for x, y in zip(ba, bb):
                if y is not None:
                    np.testing.assert_allclose(x, y, rtol=1e-12)


class Snapshot(unittest.TestCase):
    def test_restore_twice(self):
        """update changes the residual in place: the snapshot must keep its own copy."""
        for compiled in (True, False):
            slots = make_slots(np.random.default_rng(7), 4, 3, True)
            s = make_solve(slots, True, np.arange(NCH), compiled)
            rng = np.random.default_rng(8)
            for d in range(3):
                prob = s.build(d, 1)
                s.update(d, prob, rng.normal(0, 0.3, (len(prob["nodes"]), 3)))
            ref = [None if r is None else r.copy() for r in s.resid]
            snap = s.snapshot()
            for _ in range(2):
                prob = s.build(1, 1)
                s.update(1, prob, rng.normal(0, 0.3, (len(prob["nodes"]), 3)))
                self.assertGreater(np.max(np.abs(s.resid[0] - ref[0])), 0.1)
                s.restore(snap)
                for a, b in zip(s.resid, ref):
                    if b is not None:
                        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
