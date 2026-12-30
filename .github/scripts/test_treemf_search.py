"""Tests for submods.treemf.search: the start-up search at low S/N without a strong baseline."""
import unittest

import numpy as np

from submods.treemf import search as srch
from submods.treemf.faraday import FrFitter
from submods.treemf.fitter import FftFitter
from submods.treemf.prior import Prior
from submods.treemf.solver import build_nodes, treemf

NU = np.linspace(120e6, 168e6, 60)
NANT, S100 = 14, 0.25


def problem(snr, seed, centre=None):
    """One slot of a point source seen by NANT equal stations; snr per baseline over the band."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-300, 300, (NANT, 2))
    x[0] = 0
    cov = srch.tec_covariance(x, 0, S100, 0.02)
    tec = np.r_[0, np.linalg.cholesky(cov[1:, 1:]) @ rng.standard_normal(NANT - 1)]
    delay = np.r_[0, rng.uniform(-18e-9, 18e-9, NANT - 1)]
    off = np.r_[0, rng.uniform(-np.pi, np.pi, NANT - 1)]
    cen = np.zeros(NANT) if centre is None else centre
    fitter = FftFitter(NU, tec_range=2.5, tec_step=0.01, nfft=1024, delay_max=20e-9)
    params = np.stack([fitter.scale * tec, off, 2 * np.pi * NU[0] * (delay + cen)], 1)
    fitter.set_centre(cen)
    g = fitter.gains(params)
    a1, a2 = np.triu_indices(NANT, 1)
    m = np.ones((len(a1), len(NU)), complex)
    sig = np.sqrt(len(NU)) / snr
    d = g[a1] * np.conj(g[a2]) + sig * (rng.standard_normal(m.shape) + 1j * rng.standard_normal(m.shape))
    prob = build_nodes([dict(a1=a1, a2=a2, d=d, m=m)], NANT, 1, 1, np.ones(NANT, int), np.arange(NANT),
                       np.arange(len(NU)))
    prior = Prior(NANT, 0, sig ** 2, NU[0], tec_sigma=np.sqrt(np.diag(cov)), delay_mean=cen)
    return prob, fitter, prior, sig ** 2, cov, g


def variant(seed, snr=2.6, delay=True, tied=False, c3=0.0, factors=None, nslot=1):
    """As problem, for the other models: tec+phase, RR and LL with the tied rotation, a third-order term,
    and solutions of different lengths (factors per station, in slots) with a TEC that changes in time."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-300, 300, (NANT, 2))
    x[0] = 0
    ants, times = np.tile(np.arange(NANT), nslot), np.eye(nslot, dtype=bool).repeat(NANT, 0)
    full = srch.tec_covariance(x, 0, S100, 0.02, ants, times, 1.0)
    act = np.flatnonzero(ants > 0)
    tec = np.zeros(NANT * nslot)
    tec[act] = np.linalg.cholesky(full[np.ix_(act, act)]) @ rng.standard_normal(len(act))
    factors = np.ones(NANT, int) if factors is None else np.asarray(factors)
    kw = dict(tec_range=2.5, tec_step=0.01, nfft=1024, delay_max=20e-9 if delay else 0.0, fit_delay=delay)
    fitter = FrFitter(NU, mode="tied", **kw) if tied else FftFitter(NU, **kw)
    if tied:
        fitter.set_fr(fitter.eta_from_kappa(np.r_[0, rng.uniform(0.5, 2.0, NANT - 1)]),
                      np.r_[0, rng.uniform(-0.3, 0.3, NANT - 1)])
    fitter.set_c3(c3)
    a1, a2 = np.triu_indices(NANT, 1)
    params = np.zeros((nslot * NANT, fitter.npar))
    params[:, 0] = fitter.scale * tec
    params[:, 1] = np.tile(np.r_[0, rng.uniform(-np.pi, np.pi, NANT - 1)], nslot)
    if delay:
        params[:, 2] = 2 * np.pi * NU[0] * np.tile(np.r_[0, rng.uniform(-18e-9, 18e-9, NANT - 1)], nslot)
    g = fitter.gains(params, ants).reshape((nslot, NANT) + fitter.gshape)
    sig = np.sqrt(len(NU) * nslot * (2 if tied else 1)) / snr
    slots = []
    for t in range(nslot):
        m = np.ones(fitter.gshape[:-1] + (len(a1), len(NU)), complex)
        h = np.moveaxis(g[t], 0, -2)
        d = h[..., a1, :] * np.conj(h[..., a2, :])
        d = d + sig * (rng.standard_normal(m.shape) + 1j * rng.standard_normal(m.shape))
        slots.append(dict(a1=a1, a2=a2, d=d, m=m))
    prob = build_nodes(slots, NANT, nslot, nslot, factors, np.arange(NANT), np.arange(len(NU)))
    blocks = np.zeros((len(prob["nodes"]), nslot), bool)
    for k, nd in enumerate(prob["nodes"]):
        blocks[k, nd["members"] // NANT] = True
    cov = srch.tec_covariance(x, 0, S100, 0.02, [nd["ant"] for nd in prob["nodes"]], blocks, 1.0)
    prior = Prior(NANT, 0, sig ** 2, NU[0], tec_sigma=np.sqrt(np.diag(srch.tec_covariance(x, 0, S100, 0.02))))
    return prob, fitter, prior, sig ** 2, cov, g


def ncorrect(fitter, params, g):
    return int(np.sum(np.mean(1 - np.real(fitter.gains(params) * np.conj(g)), axis=1)[1:] < 0.15))


@unittest.skipIf(srch.kernels() is None, "numba is not installed")
class Search(unittest.TestCase):
    def setUp(self):
        # smaller populations than the defaults, for the run time
        self.saved = srch.NSETS, srch.COMPLETE, srch.NKEEP
        srch.NSETS, srch.COMPLETE, srch.NKEEP = 2, 0.1, 3

    def tearDown(self):
        srch.NSETS, srch.COMPLETE, srch.NKEEP = self.saved

    def test_functions(self):
        from scipy.special import i0e, i1e
        kern = srch.kernels()
        x = np.linspace(-90, 5, 5001).astype(np.float32)
        out = np.empty_like(x)
        kern.fexp(x, out, out.view(np.int32))
        ok = x > -86
        self.assertLess(np.abs(out[ok] / np.exp(x[ok].astype(float)) - 1).max(), 1e-5)
        k = np.r_[np.linspace(0, 20, 4001), np.linspace(20, 500, 500)].astype(np.float32)
        a, r = np.empty_like(k), np.empty_like(k)
        kern.bessel(k, np.exp(-2 * k), a, r)
        self.assertLess(np.abs(a / i0e(k) - 1).max(), 7e-3)
        self.assertLess(np.abs(r - i1e(k) / i0e(k)).max(), 7e-3)

    def test_posterior_mean(self):
        """MEAN against the direct sum over the cells"""
        from scipy.special import i0e, i1e
        prob, fitter, prior, sig2, cov, g = problem(2.4, 3)
        s = srch.Search(prob, 0, fitter, sig2, prior, cov)
        h, t = g.astype(np.complex64), np.zeros(NANT)
        s.kern.coherent_sum(s.Y[4], s.pk[4], h, s.solved, s.z)
        w, prec = s.conditional(4, None)
        F = np.einsum("in,n,nq->iq", s.E[4], s.z, s.Wg[s.grp])
        k = np.abs(F) * s.isig
        L = np.log(i0e(k)) + k - 0.5 * prec * (s.tecs[4] - w @ t)[:, None] ** 2
        P = np.exp(L - L.max())
        P /= P.sum()
        want = np.conj(np.einsum("in,nq,iq->n", s.E[4], s.Wg[s.grp],
                                 np.conj(P * i1e(k) / i0e(k) * np.exp(1j * np.angle(F)))))
        s.update(h, t, 4, None, s.kern.MEAN)
        self.assertLess(np.abs(h[4] - want).max(), 1e-2)
        self.assertAlmostEqual(t[4], P.sum(1) @ s.tecs[4], 3)

    def test_covariance(self):
        x = np.random.default_rng(1).uniform(-500, 500, (8, 2))
        C = srch.tec_covariance(x, 2, S100, 0.02)
        r = np.linalg.norm(x - x[2], axis=1)
        self.assertTrue(np.allclose(np.sqrt(np.diag(C) - 0.02 ** 2), S100 * (r / 100) ** (5 / 6)))
        self.assertGreater(np.linalg.eigvalsh(C).min(), 0)

    def test_start_snr(self):
        prob, _, _, sig2, _, _ = problem(2.5, 0)
        bl, st = srch.start_snr(prob, [0], sig2)
        self.assertAlmostEqual(bl, 2.5, 6)
        self.assertAlmostEqual(st, 2.5 * np.sqrt(NANT - 1), 6)

    def test_likelihood_excess(self):
        z = []
        for i in range(12):
            prob, fitter, _, sig2, _, g = problem(2.4, 100 + i)
            p = np.array([fitter.fit(g[a]) for a in range(NANT)])
            p[0] = 0
            z.append(srch.likelihood_excess(prob, p, fitter, sig2, [0]))
        self.assertLess(abs(np.mean(z)), 1.0)
        self.assertLess(np.std(z), 2.0)
        p[1:, 0] += fitter.scale * 0.5
        self.assertLess(srch.likelihood_excess(prob, p * [1, 0, 0], fitter, sig2, [0]), min(z))

    def test_never_worse_and_reproducible(self):
        gained = right = before = 0
        for s in range(4):
            prob, fitter, prior, sig2, cov, g = problem(2.4, s)
            p0, _ = treemf(prob, [0], fitter, sig2, prior)
            mu, sig = prior.mu.copy(), prior.sig.copy()
            p1, gain = srch.search(prob, [0], fitter, sig2, prior, cov, p0, npart=64, seed=s)
            self.assertGreaterEqual(gain, 0)
            self.assertTrue(np.array_equal(mu, prior.mu) and np.array_equal(sig, prior.sig))
            if s == 0:
                p2, _ = srch.search(prob, [0], fitter, sig2, prior, cov, p0, npart=64, seed=s)
                self.assertTrue(np.array_equal(p1, p2))
            before += ncorrect(fitter, p0, g)
            right += ncorrect(fitter, p1, g)
        self.assertGreaterEqual(right, before)
        self.assertGreater(right, 0.8 * 4 * (NANT - 1))

    def recovers(self, npart=64, nseed=3, **kw):
        right = before = total = 0
        for s in range(nseed):
            prob, fitter, prior, sig2, cov, g = variant(s, **kw)
            refs = sorted(set(prob["node_of"][:, 0]))
            ants = [nd["ant"] for nd in prob["nodes"]]
            truth = np.array([g[nd["members"] // NANT, nd["ant"]].mean(axis=0) for nd in prob["nodes"]])
            p0, _ = treemf(prob, refs, fitter, sig2, prior)
            p1, gain = srch.search(prob, refs, fitter, sig2, prior, cov, p0, npart=npart, seed=s)
            self.assertGreaterEqual(gain, 0)
            for p, first in ((p0, True), (p1, False)):
                q = np.real(fitter.gains(p, ants) * np.conj(truth))
                n = int(np.sum(np.delete(q.reshape(len(q), -1).mean(axis=1), refs) > 0.8))
                before, right = before + n * first, right + n * (not first)
            total += len(ants) - len(refs)
        self.assertGreaterEqual(right, before)
        self.assertGreater(right, 0.8 * total, str((before, right, total)))

    def test_tec_phase(self):
        self.recovers(delay=False)

    def test_third_order(self):
        self.recovers(c3=(40e6) ** 2)

    def test_tied_rotation(self):
        self.recovers(tied=True)

    def test_several_solutions_per_station(self):
        factors = np.where(np.arange(NANT) % 3 == 0, 1, np.where(np.arange(NANT) % 3 == 1, 2, 4))
        self.recovers(snr=5.0, factors=factors, nslot=4)

    def test_tied_with_several_solutions(self):
        self.recovers(snr=5.0, tied=True, factors=np.where(np.arange(NANT) % 2, 2, 1), nslot=2)

    def test_group_move(self):
        """Two neighbours displaced together, which moves of one node cannot undo"""
        prob, fitter, prior, sig2, cov, g = problem(6.0, 1)
        s = srch.Search(prob, 0, fitter, sig2, prior, cov)
        self.assertEqual(len(s.groups()), NANT - 2)
        self.assertEqual(sorted(s.groups()[-1]), list(range(1, NANT)))
        p, _ = s.polish(g.astype(complex))
        h, t = (fitter.gains(p) * np.conj(s.rot)).astype(np.complex64), p[:, 0] / fitter.scale
        h[0] = 1
        best = s.settle(h, t)[0]
        pair = s.groups()[0]
        h[pair] *= np.exp(1j * fitter.scale * 0.8 / fitter.x).astype(np.complex64)
        t[pair] += 0.8
        s.move_group(h, t, pair)
        self.assertAlmostEqual(s.harden(h, t)[0], best, delta=1.0)

    def test_summary(self):
        from submods.treemf import DP3_Python_treeMF as drv
        saved = drv.G.get("c")
        try:
            drv.G["c"] = dict(treemf=dict(search="none"))
            self.assertEqual(drv.search_summary([None]), "")
            drv.G["c"]["treemf"]["search"] = "auto"
            self.assertNotIn("WARNING", drv.search_summary([None, 0.0, 2.0]))
            self.assertIn("2 of 3 intervals searched, 1 improved", drv.search_summary([None, 0.0, 2.0]))
            self.assertIn("WARNING: 1 intervals not searched", drv.search_summary(["few", 0.0]))
        finally:
            drv.G["c"] = saved

    def test_covariance_in_time(self):
        x = np.random.default_rng(1).uniform(-500, 500, (5, 2))
        one = srch.tec_covariance(x, 0, S100, 0.02)
        ants, blocks = np.repeat(np.arange(5), 3), np.tile(np.eye(3, dtype=bool), (5, 1))
        C = srch.tec_covariance(x, 0, S100, 0.02, ants, blocks, 8.0)
        self.assertGreater(np.linalg.eigvalsh(C).min(), 0)
        i = ants > 0
        self.assertTrue(np.allclose(C[::3, ::3], one + srch.SMIN_TIME ** 2 * np.eye(5)))
        # the TEC of a station changes less over 8 s than over 16 s
        v = [C[3, 3] + C[3 + k, 3 + k] - 2 * C[3, 3 + k] for k in (1, 2)]
        self.assertTrue(0 < v[0] < v[1] < C[3, 3] and np.all(np.diag(C)[i] > 0))
        # whole-interval nodes: the average over the times
        A = srch.tec_covariance(x, 0, S100, 0.02, np.arange(5), np.ones((5, 3), bool), 8.0)
        P = np.kron(np.eye(5), np.ones(3) / 3)
        self.assertTrue(np.allclose(A - srch.SMIN_TIME ** 2 * np.eye(5),
                                    P @ (C - srch.SMIN_TIME ** 2 * np.eye(15)) @ P.T))

    def test_high_snr_with_delay_centres(self):
        cen = np.r_[0, np.linspace(-150e-9, 150e-9, NANT - 1)]
        prob, fitter, prior, sig2, cov, g = problem(8.0, 5, cen)
        p, _ = srch.search(prob, [0], fitter, sig2, prior, cov, np.zeros((NANT, 3)), npart=16, seed=1)
        self.assertEqual(ncorrect(fitter, p, g), NANT - 1)


if __name__ == "__main__":
    unittest.main()
