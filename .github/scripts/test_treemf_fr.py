"""Tests for the joint TEC + Faraday rotation fit of treeMF (submods/treemf/faraday.py)."""
import os
import tempfile
import unittest

import numpy as np

from submods.treemf import DP3_Python_treeMF as drv
from submods.treemf.DP3_Python_treeMF import fr_dd_sums, fr_slow_sums
from submods.treemf.directions import solve_dd
from submods.treemf.faraday import (FrFitter, factor_select, kappa_profile, kappa_profile_dd,
                                    read_applied_rm, rm_grid_fit, slow_rm_blocks, joint_rm_step)
from submods.treemf.fitter import K_TEC, FftFitter, wrap
from submods.treemf.msio import circular, circular_weights
from submods.treemf.solver import build_nodes, treemf

C = 299792458.0


def simulate(seed=1, nant=10, nslot=2, sigma=0.2, rm_scale=0.05, kappa=None, centre=None,
             nu=None, tecmax=0.3, same_pol=False, c3=0.0):
    """
    A point source (with structure: a random position) on random long baselines, corrupted per
    station with TEC, offset, delay and a differential RM (rad/m^2, RR gets +RM lambda^2), relative
    to antenna 0. With kappa (per antenna) the RM is kappa TEC + centre (the tie). same_pol: RR and
    LL identical (RM 0, same noise). c3: third-order coefficient (Hz^2) of the TEC phase.
    Returns the slots (d, m with the RR/LL axis), nu and the truth.
    """
    rng = np.random.default_rng(seed)
    nu = np.linspace(40e6, 70e6, 64) if nu is None else nu
    lam2 = (C / nu) ** 2
    pos = rng.uniform(-200e3, 200e3, (nant, 2))
    lm = rng.uniform(-0.01, 0.01, 2)
    tec = rng.uniform(-tecmax, tecmax, nant)
    off = rng.uniform(-np.pi, np.pi, nant)
    dl = rng.uniform(-12e-9, 12e-9, nant)
    tec[0] = off[0] = dl[0] = 0.0
    if kappa is not None:
        rm = kappa * tec + (np.zeros(nant) if centre is None else centre)
    else:
        rm = rng.uniform(-rm_scale, rm_scale, nant)
    if same_pol:
        rm = np.zeros(nant)
    rm = rm - rm[0]
    base = (-K_TEC * tec[:, None] * (1 / nu + c3 / nu ** 3) + off[:, None]
            + 2 * np.pi * dl[:, None] * nu)
    th = rm[:, None] * lam2
    g = np.stack([np.exp(1j * (base + th)), np.exp(1j * (base - th))])  # (2, nant, nch)
    a1, a2 = np.triu_indices(nant, 1)
    slots = []
    for t in range(nslot):
        ang = 0.05 * t
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        uv = (pos[a1] - pos[a2]) @ rot.T
        m1 = np.exp(-2j * np.pi * (uv @ lm)[:, None] * nu[None, :] / C)
        m = np.stack([m1, m1])
        d = g[:, a1] * np.conj(g[:, a2]) * m
        nz = sigma * (rng.standard_normal(d.shape) + 1j * rng.standard_normal(d.shape))
        if same_pol:
            nz[1] = nz[0]
        slots.append(dict(a1=a1, a2=a2, d=d + nz, m=m, w=np.ones(d.shape[1:])))
    return slots, nu, dict(tec=tec, off=off, dl=dl, rm=rm, base=base, th=th)


def fr_fitter(nu, mode="free"):
    return FrFitter(nu, mode=mode, rmmax=0.5, tec_range=1.0, tec_step=0.005, delay_max=20e-9)


def solve(slots, nu, fitter, nant=10, solint=2, prior=None):
    prob = build_nodes(slots, nant, solint, 1, np.ones(nant, int), np.arange(nant),
                       np.arange(len(nu)))
    ref_nodes = sorted(set(prob["node_of"][:, 0]))
    params, _ = treemf(prob, ref_nodes, fitter, 0.04, prior)
    return prob, params


class TestFree(unittest.TestCase):
    def test_free_recovers_phases_and_rm(self):
        slots, nu, tr = simulate(seed=3)
        f = fr_fitter(nu)
        prob, par = solve(slots, nu, f)
        ants = [nd["ant"] for nd in prob["nodes"]]
        k = prob["node_of"][0]
        ph = f.phase(par[k], nu, [ants[i] for i in k])  # (nant, 2, nch)
        true = np.stack([tr["base"] + tr["th"], tr["base"] - tr["th"]], axis=1)
        true = true - true[:1]
        err = np.sqrt(np.mean(wrap(ph - true) ** 2, axis=(1, 2)))
        self.assertLess(err.max(), 0.05, err)
        rm = f.rm_of(par[k], [ants[i] for i in k])
        self.assertLess(np.max(np.abs(rm - tr["rm"])), 2e-3, rm - tr["rm"])

    def test_identical_polarisations_match_plain_treemf(self):
        """RR = LL (no Faraday rotation): the joint fit gives the plain treeMF solution on
        (RR + LL) / 2 and an RM of about 0."""
        slots, nu, tr = simulate(seed=5, same_pol=True)
        f = fr_fitter(nu)
        prob, par = solve(slots, nu, f)
        plain = [dict(a1=s["a1"], a2=s["a2"], d=s["d"][0], m=s["m"][0], w=s["w"]) for s in slots]
        f0 = FftFitter(nu, tec_range=1.0, tec_step=0.005, delay_max=20e-9)
        prob0, par0 = solve(plain, nu, f0)
        tec, off, dl = f.physical(par)
        tec0, off0, dl0 = f0.physical(par0)
        self.assertLess(np.max(np.abs(tec - tec0)), 2e-3)
        self.assertLess(np.max(np.abs(1e9 * (dl - dl0))), 0.2)
        self.assertLess(np.max(np.abs(par[:, 3])), 1e-3)


class TestTied(unittest.TestCase):
    def test_tied_recovers_tec_and_rm(self):
        nant = 10
        rng = np.random.default_rng(7)
        kappa = rng.uniform(0.06, 0.12, nant)
        centre = rng.uniform(-0.02, 0.02, nant)
        centre -= centre[0]
        slots, nu, tr = simulate(seed=7, kappa=kappa, centre=centre)
        f = fr_fitter(nu, "tied")
        f.set_fr(f.eta_from_kappa(kappa), centre)
        prob, par = solve(slots, nu, f)
        ants = [nd["ant"] for nd in prob["nodes"]]
        k = prob["node_of"][0]
        tec = f.physical(par[k])[0]
        self.assertLess(np.max(np.abs(tec - tr["tec"])), 3e-3)
        self.assertTrue(np.all(par[:, 3] == 0.0))
        rm = f.rm_of(par[k], [ants[i] for i in k])
        # RM of the tie relative to antenna 0: kappa_a TEC_a + centre_a (TEC_0 = 0)
        self.assertLess(np.max(np.abs(rm - tr["rm"])), 5e-4)

    def test_slow_rm_from_residual_sums(self):
        """A tied solve without the slow RM in its centre: the residual sums of several intervals
        give it back (slow_rm_blocks)."""
        nant = 10
        rng = np.random.default_rng(11)
        kappa = rng.uniform(0.06, 0.12, nant)
        slow = rng.uniform(-0.03, 0.03, nant)
        slow -= slow[0]
        nint = 3
        data = [simulate(seed=20 + i, kappa=kappa, centre=slow, sigma=0.3)[:2] for i in range(nint)]
        S = np.zeros((1, nant))  # slow RM unknown at the start
        errs = [np.median(np.abs(slow[1:]))]
        for it in range(3):
            sums, refs = [], []
            for slots, nu in data:
                f = fr_fitter(nu, "tied")
                f.set_fr(f.eta_from_kappa(kappa), S[0])
                prob, par = solve(slots, nu, f)
                ref_nodes = sorted(set(prob["node_of"][:, 0]))
                sums.append(fr_slow_sums(prob, par, f, ref_nodes, np.zeros(nant), nant))
                refs.append(0)
            S, bref = slow_rm_blocks(sums, np.zeros(nint, int), np.array(refs), nant, f.lam2,
                                     S_cur=S)
            self.assertEqual(bref[0], 0)
            errs.append(np.median(np.abs(S[0, 1:] - slow[1:])))
        # the joint step (not a per-antenna Jacobi step, which shrinks the error only by about
        # 1 - 1/(nant - 1) per pass) gets close in one update and converges
        self.assertLess(errs[1], 0.4 * errs[0], errs)
        self.assertLess(errs[-1], 0.1 * errs[0], errs)


class TestHelpers(unittest.TestCase):
    def test_slow_rm_prior(self):
        """joint_rm_step with a prior (sums in log-likelihood units): a well-constrained antenna
        keeps its RM, a weak one is shrunk by H / (H + prec), and the prior picks the likelihood
        peak near zero over a higher noise peak far away; without a prior that far peak wins."""
        nu = np.linspace(30e6, 78e6, 96)
        lam2 = (C / nu) ** 2
        nant, ref = 3, 0
        uR, uL = np.zeros((nant, len(nu)), complex), np.zeros((nant, len(nu)), complex)
        uR[1], uL[1] = 50 * np.exp(1j * 0.015 * lam2), 50 * np.exp(-1j * 0.015 * lam2)
        # antenna 2: a weak peak at 0.005 and a higher one at 0.4
        uR[2] = 0.02 * np.exp(1j * 0.005 * lam2) + 0.03 * np.exp(1j * 0.4 * lam2)
        uL[2] = np.conj(uR[2])
        W = np.zeros((nant, nant))
        W[1, 0] = W[2, 0] = 1.0  # baselines to the reference only: no partner coupling
        s = np.zeros(nant)
        free = joint_rm_step(uR, uL, W, s, ref, lam2, rmax=1.0, step=0.001)
        self.assertAlmostEqual(free[1], 0.015, places=4)
        self.assertAlmostEqual(free[2], 0.4, places=2)
        prec = 0.02 ** -2
        pri = joint_rm_step(uR, uL, W, s, ref, lam2, rmax=1.0, step=0.001, prec=prec)
        self.assertAlmostEqual(pri[1], 0.015, places=4)
        m2, H2 = rm_grid_fit(uR[2], uL[2], lam2, 1.0, 0.001, r0=0.005, halfwidth=0.001, curv=True)
        self.assertLess(abs(pri[2]), 0.006)
        self.assertAlmostEqual(pri[2], H2 * m2 / (H2 + prec), places=6)
        self.assertEqual(pri[0], 0.0)

    def test_rm_grid_fit(self):
        nu = np.linspace(40e6, 70e6, 64)
        lam2 = (C / nu) ** 2
        r = 0.123
        uR, uL = np.exp(1j * r * lam2), np.exp(-1j * r * lam2)
        self.assertAlmostEqual(rm_grid_fit(uR, uL, lam2), r, places=6)

    def test_linear_rotation_gives_positive_rr_phase(self):
        """A rotation R(theta) = [[cos, -sin], [sin, cos]] of the linear basis (the rotationmeasure
        convention of DP3 and the h5parm merger) on an unpolarised source: RR has the phase +theta
        and LL -theta after the conversion to circular."""
        th = 0.37
        c, s = np.cos(th), np.sin(th)
        v = np.array([[c, -s, s, c]], complex)  # R(th) I R(0)^T, I = 1
        rr, ll = circular(v, [9, 10, 11, 12])
        self.assertAlmostEqual(float(np.angle(rr[0])), th, places=12)
        self.assertAlmostEqual(float(np.angle(ll[0])), -th, places=12)
        wr, wl = circular_weights(np.array([[1.0, 2.0, 2.0, 1.0]]), [9, 10, 11, 12])
        self.assertAlmostEqual(float(wr[0]), 4 / 3.0)

    def test_read_applied_rm(self):
        import h5py
        names = ["ST001", "RS106", "DE601"]
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, "rm.h5")
            with h5py.File(fn, "w") as f:
                st = f.create_group("sol000/rotationmeasure000")
                st["time"] = np.array([0.0, 100.0])
                st["ant"] = np.array([b"DE601", b"ST001"])
                v = st.create_dataset("val", data=np.array([[1.0, 0.0], [3.0, 0.5]]))
                v.attrs["AXES"] = b"time,ant"
            out = read_applied_rm([fn], names, np.array([50.0]), log=lambda s: None)
        np.testing.assert_allclose(out[0], [0.25, 0.0, 2.0])


class TestOutput(unittest.TestCase):
    def test_rotationmeasure_soltab(self):
        import h5py
        from submods.treemf.h5out import add_rotationmeasure, write_h5parm
        names, pos = ["A", "B"], np.zeros((2, 3))
        z = np.zeros((3, 2, 1))
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, "x.h5")
            write_h5parm(fn, names, pos, [0, 1], ["[MODEL_DATA]"], [[0.0, 0.0]], np.arange(3.0),
                         50e6, z, z, z, z + 1, "")
            add_rotationmeasure(fn, names, [0, 1], ["[MODEL_DATA]"], np.arange(3.0), 50e6,
                                z + 0.01, z + 1, "")
            with h5py.File(fn, "r") as f:
                st = f["sol000/rotationmeasure000"]
                # DP3's faradayrotation layout: no freq axis, so mergers evaluate RM lambda^2 per
                # channel of the MS
                self.assertEqual(st["val"].attrs["AXES"], b"time,ant,dir")
                self.assertEqual(st["val"].shape, (3, 2, 1))
                self.assertEqual(st["weight"].shape, (3, 2, 1))
                self.assertEqual(st.attrs["TITLE"], b"rotationmeasure")
                self.assertIn("tec000", f["sol000"])


def simulate_dd(seed=1, nant=10, nslot=2, amps=(1.0, 0.6, 0.4), sigma=0.15, kappa=None,
                centre=None, rm_scale=0.05, tecmax=0.3):
    """
    Point sources in len(amps) directions, corrupted per direction with TEC and offset, one delay
    per station for all directions, and an RM per direction and station: with kappa (ndir, nant)
    the tie kappa_d TEC_d + centre (one centre per station for all directions), else random.
    Antenna 0 is the reference (all its terms zero). Slots with the RR/LL axis: d (2, nbl, nch),
    m (ndir, 2, nbl, nch).
    """
    rng = np.random.default_rng(seed)
    nu = np.linspace(40e6, 70e6, 64)
    lam2 = (C / nu) ** 2
    ndir = len(amps)
    pos = rng.uniform(-200e3, 200e3, (nant, 2))
    lm = rng.uniform(-0.03, 0.03, (ndir, 2))
    tec = rng.uniform(-tecmax, tecmax, (ndir, nant))
    off = rng.uniform(-np.pi, np.pi, (ndir, nant))
    dl = rng.uniform(-12e-9, 12e-9, nant)
    tec[:, 0] = off[:, 0] = dl[0] = 0.0
    if kappa is not None:
        rm = kappa * tec + (np.zeros(nant) if centre is None else centre)[None, :]
    else:
        rm = rng.uniform(-rm_scale, rm_scale, (ndir, nant))
    rm = rm - rm[:, :1]
    base = -K_TEC * tec[..., None] / nu + off[..., None] + 2 * np.pi * dl[None, :, None] * nu
    th = rm[..., None] * lam2
    g = np.stack([np.exp(1j * (base + th)), np.exp(1j * (base - th))], axis=1)  # (ndir, 2, nant, nch)
    a1, a2 = np.triu_indices(nant, 1)
    slots = []
    for t in range(nslot):
        ang = 0.05 * t
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        uv = (pos[a1] - pos[a2]) @ rot.T
        m1 = np.stack([amps[k] * np.exp(-2j * np.pi * (uv @ lm[k])[:, None] * nu[None, :] / C)
                       for k in range(ndir)])
        m = np.stack([m1, m1], axis=1)
        d = np.sum(g[:, :, a1] * np.conj(g[:, :, a2]) * m, axis=0)
        d = d + sigma * (rng.standard_normal(d.shape) + 1j * rng.standard_normal(d.shape))
        slots.append(dict(a1=a1, a2=a2, d=d, m=m, w=np.ones(d.shape[1:])))
    return slots, nu, dict(tec=tec, off=off, dl=dl, rm=rm)


def dd_fitters(nu):
    kw = dict(rmmax=0.5, tec_range=1.0, tec_step=0.005)
    return (FrFitter(nu, delay_max=20e-9, **kw),
            FrFitter(nu, delay_max=0.0, fit_delay=False, **kw))


def tied_hook(fitters, kappa, centre):
    def use(d, s):
        for f in fitters:
            f.set_mode("tied")
            f.set_fr(f.eta_from_kappa(kappa[d]), centre)
    return use


def solve_dd_fr(slots, nu, use, nant=10, solint=2, fits=None, pass_start=None):
    fitter, fitter_sh = use.fitters if fits is None else fits
    ndir = slots[0]["m"].shape[0]
    res = solve_dd(slots, ndir, nant, solint, [1] * ndir, np.ones(nant, int), np.arange(nant),
                   np.arange(len(nu)), nu, fitter, fitter_sh, 0, lambda d, s, sh: None,
                   delayshare=True, npass=4, use=use, pass_start=pass_start)
    return res, fitter


def dd_rm(res, fitter):
    """RM per direction and antenna (sub-solution 0) with each direction's terms set."""
    s = res["solve"]
    out = []
    for d in range(len(res["params"])):
        s.use(d)
        prob = res["probs"][d]
        k = prob["node_of"][0]
        ants = [nd["ant"] for nd in prob["nodes"]]
        out.append(fitter.rm_of(res["params"][d][k], [ants[i] for i in k]))
    return np.array(out)


class TestDirectionsFr(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.nant = 10
        self.kappa = rng.uniform(0.06, 0.12, (3, self.nant))  # per direction and station
        self.centre = rng.uniform(-0.02, 0.02, self.nant)
        self.centre -= self.centre[0]

    def hook(self, nu, centre):
        fits = dd_fitters(nu)
        use = tied_hook(fits, self.kappa, centre)
        use.fitters = fits
        return use

    def test_tied_per_direction(self):
        """kappa per direction: TEC and the direction-dependent RM of the tie come back for
        every direction, the faint ones included."""
        slots, nu, tr = simulate_dd(seed=33, kappa=self.kappa, centre=self.centre)
        res, f = solve_dd_fr(slots, nu, self.hook(nu, self.centre))
        rm = dd_rm(res, f)
        for d in range(3):
            prob = res["probs"][d]
            tec = f.physical(res["params"][d][prob["node_of"][0]])[0]
            self.assertLess(np.max(np.abs(tec - tr["tec"][d])), 5e-3, (d, tec - tr["tec"][d]))
            self.assertLess(np.max(np.abs(rm[d] - tr["rm"][d])), 1e-3, (d, rm[d] - tr["rm"][d]))
        # the RM differs between the directions (through TEC and kappa)
        self.assertGreater(np.max(np.abs(tr["rm"][0] - tr["rm"][2])), 0.01)

    def test_shared_slow_rm(self):
        """A tied solve with the slow RM unknown: the residual sums of all directions
        (fr_dd_sums) give back the one slow RM per station."""
        nint = 2
        data = [simulate_dd(seed=40 + i, kappa=self.kappa, centre=self.centre, sigma=0.2)[:2]
                for i in range(nint)]
        S = np.zeros((1, self.nant))
        errs = [np.median(np.abs(self.centre[1:]))]
        for it in range(3):
            sums = []
            for slots, nu in data:
                use = self.hook(nu, S[0])
                res, f = solve_dd_fr(slots, nu, use)
                sums.append(fr_dd_sums(res["solve"], f, lambda d: np.zeros(self.nant), self.nant))
            S, _ = slow_rm_blocks(sums, np.zeros(nint, int), np.zeros(nint, int), self.nant, f.lam2,
                                  S_cur=S)
            errs.append(np.median(np.abs(S[0, 1:] - self.centre[1:])))
        # the wrong centre of the first solve also biases each direction's TEC through the tie,
        # so the first update gets less far than with one direction
        self.assertLess(errs[1], 0.5 * errs[0], errs)
        self.assertLess(errs[-1], 0.1 * errs[0], errs)

    def test_free_shared_rm(self):
        """fr=free with fr_ddfree=shared (the driver's FrDDTerms): one RM per station for all
        directions, started from the brightest direction and updated from the residuals of all
        of them; with one RM for all directions it comes back."""
        nant = self.nant
        rng = np.random.default_rng(51)
        rm1 = rng.uniform(-0.05, 0.05, nant)
        slots, nu, tr = simulate_dd(seed=52, kappa=np.zeros((3, nant)), centre=rm1)
        fits = dd_fitters(nu)
        drv.G.update(c=dict(treemf=dict(fr_ddfree="shared")),
                     S=dict(nant=nant, fitter=fits[0], fitter_sh=fits[1]), fr_mode="free", fr_S=None)
        try:
            terms = drv.FrDDTerms(0, 0)
            res, f = solve_dd_fr(slots, nu, terms.use, fits=fits, pass_start=terms.pass_start)
        finally:
            for k in ("c", "S", "fr_mode", "fr_S"):
                drv.G.pop(k, None)
        rm = dd_rm(res, f)
        for d in range(3):
            self.assertLess(np.max(np.abs(rm[d] - tr["rm"][0])), 2e-3, (d, rm[d] - tr["rm"][0]))
        np.testing.assert_allclose(rm[1], rm[0], atol=1e-12)
        self.assertIsNotNone(terms.r_sh)  # the joint update ran


class TestDelayTrack(unittest.TestCase):
    def test_rrll_maps_peak_at_delay(self):
        """delaycentre=track on RR/LL data: with the RM taken out (faraday.rrll_coherent) the maps
        peak at each station's delay despite a large RM and an R - L phase."""
        from submods.treemf.delaytrack import interval_maps
        nant = 10
        slots, nu, tr = simulate(seed=61, nant=nant, rm_scale=0.1, sigma=0.1)
        psi = np.random.default_rng(62).uniform(-np.pi, np.pi, nant)  # an R - L phase per station
        for sl in slots:
            sl["d"][0] *= np.exp(0.5j * (psi[sl["a1"]] - psi[sl["a2"]]))[:, None]
            sl["d"][1] *= np.exp(-0.5j * (psi[sl["a1"]] - psi[sl["a2"]]))[:, None]
        prob = build_nodes(slots, nant, 2, 1, np.ones(nant, int), np.arange(nant), np.arange(len(nu)))
        wide = FftFitter(nu, tec_range=1.0, tec_step=0.005, delay_max=50e-9)
        ref_nodes = sorted(set(prob["node_of"][:, 0]))
        maps, _ = interval_maps(prob, ref_nodes, wide, 0.01, None, nant,
                                fr=((C / nu) ** 2, 0.5, 0.002))
        step = abs(wide.taus[1] - wide.taus[0])
        for a in range(1, nant):
            it, ik = np.unravel_index(np.nanargmax(maps[a]), maps[a].shape)
            self.assertLess(abs(wide.taus[ik] - tr["dl"][a]), 2 * step, (a, wide.taus[ik], tr["dl"][a]))


class TestKappaAuto(unittest.TestCase):
    """fr_kappa=auto: the profile over the kappa factor (and C3) and the selection per block."""

    def setUp(self):
        rng = np.random.default_rng(81)
        self.nant = 10
        self.kappa = rng.uniform(0.06, 0.12, self.nant)
        self.centre = rng.uniform(-0.02, 0.02, self.nant)
        self.centre -= self.centre[0]
        self.base = 0.85 * self.kappa  # the spinifex kappa 15 % too low: true factor 1 / 0.85
        self.fgrid = np.arange(0.8, 1.5001, 0.05)

    def test_factor_select(self):
        fg = np.arange(0.6, 1.4001, 0.05)
        bprof = np.array([-50.0 * (fg - 1.13) ** 2, np.zeros(len(fg)), -0.5 * (fg - 1.3) ** 2])
        f, lo, hi = factor_select(bprof, fg, 0.1)
        # block 0: posterior -50 (f - 1.13)^2 - 50 (f - 1)^2 -> 1.065
        self.assertAlmostEqual(f[0], 1.065, delta=0.01)
        self.assertEqual(f[1], 1.0)  # no data
        self.assertLess(abs(f[2] - 1.0), 0.06)  # weak data: the prior
        # posterior -100 (f - 1.065)^2 + const: within 0.5 of the peak for |f - 1.065| < 0.0707
        _, lo, hi = factor_select(bprof, fg, 0.1)
        self.assertAlmostEqual(lo[0], 1.065 - 0.0707, delta=0.01)
        self.assertAlmostEqual(hi[0], 1.065 + 0.0707, delta=0.01)
        f, _, _ = factor_select(bprof, fg, None)
        self.assertAlmostEqual(f[0], 1.13, delta=0.01)
        # narrower than a grid step: the range around the refined peak, not the grid point
        f, lo, hi = factor_select(np.array([-2e4 * (fg - 1.176) ** 2]), fg, None)
        self.assertAlmostEqual(f[0], 1.176, delta=1e-3)
        self.assertTrue(lo[0] < 1.176 < hi[0] and hi[0] - lo[0] < 0.02, (lo, hi))
        # NaN outside a window: the maximum within it, at the window edge without refinement
        bw = -50.0 * (fg - 1.3) ** 2
        bw[(fg < 0.8) | (fg > 1.2 + 1e-9)] = np.nan
        f, lo, hi = factor_select(np.array([bw]), fg, None)
        self.assertAlmostEqual(f[0], 1.2, delta=1e-9)
        self.assertTrue(np.isfinite(lo[0]) and hi[0] <= 1.2 + 1e-9)

    def test_profile_blocks_with_compensation(self):
        """Several intervals of one block, solved at factor 1 with the slow RM a fit would give
        there; the summed profiles with the centre compensation (f_cur - f) M peak at the true
        factor."""
        nint = 4
        data = [simulate(seed=90 + i, kappa=self.kappa, centre=self.centre, tecmax=0.5, sigma=0.1)
                for i in range(nint)]
        tecs = np.array([tr["tec"] for _, _, tr in data])
        # the slow RM at factor 1 absorbs the mean of the missing kappa TEC
        s_est = self.centre + (self.kappa - self.base) * tecs.mean(axis=0)
        sols = []
        for slots, nu, _ in data:
            f = fr_fitter(nu, "tied")
            f.set_fr(f.eta_from_kappa(self.base), s_est)
            prob, par = solve(slots, nu, f)
            sols.append((prob, par, f))
        M = np.mean([self.base * f.physical(par[prob["node_of"][0]])[0] for prob, par, f in sols], axis=0)
        tot = np.zeros(len(self.fgrid))
        k0 = int(np.argmin(np.abs(self.fgrid - 1.0)))
        for prob, par, f in sols:
            ref_nodes = sorted(set(prob["node_of"][:, 0]))

            def set_terms(fac, f=f):
                f.set_fr(f.eta_from_kappa(fac * self.base), s_est + (1.0 - fac) * M)

            p = kappa_profile(prob, par, f, 0.01, None, ref_nodes, set_terms, self.fgrid, k0)[0]
            tot += p - p.max()
        fac, _, _ = factor_select(tot[None, :], self.fgrid, None)
        self.assertLess(abs(fac[0] - 1 / 0.85), 0.03, fac)

    def test_profile_dd(self):
        """Several directions (kappa per direction, all 15 % too low): the profile from all
        directions (kappa_profile_dd) peaks at the true factor."""
        rng = np.random.default_rng(83)
        kd = rng.uniform(0.06, 0.12, (3, self.nant))
        slots, nu, tr = simulate_dd(seed=84, kappa=kd, centre=self.centre, tecmax=0.5, sigma=0.1)
        fits = dd_fitters(nu)
        state = {"f": 1.0}

        def use(d, s):
            for f in fits:
                f.set_mode("tied")
                f.set_fr(f.eta_from_kappa(state["f"] * 0.85 * kd[d]), self.centre)

        res, f = solve_dd_fr(slots, nu, use, fits=fits)
        s = res["solve"]

        def set_factor(fac):
            state["f"] = 1.0 if fac is None else fac

        k0 = int(np.argmin(np.abs(self.fgrid - 1.0)))
        p = kappa_profile_dd(s, set_factor, self.fgrid, k0, s.sig2)
        fac, _, _ = factor_select((p - p.max())[None, :], self.fgrid, None)
        self.assertLess(abs(fac[0] - 1 / 0.85), 0.04, (fac, p))

    def test_profile_2d_c3_kappa(self):
        """A third-order term and a wrong kappa: the 2-D profile peaks at the true C3 and the true
        factor (decameter band, where C3 is measurable)."""
        c3 = 20e12
        slots, nu, tr = simulate(seed=95, kappa=self.kappa, centre=self.centre, tecmax=0.1,
                                 sigma=0.1, c3=c3, nu=np.linspace(15e6, 30e6, 60))
        f = FrFitter(nu, mode="tied", rmmax=0.5, tec_range=0.3, tec_step=0.002, delay_max=20e-9,
                     c3=10e12)
        f.set_fr(f.eta_from_kappa(self.base), self.centre)
        prob, par = solve(slots, nu, f)
        ref_nodes = sorted(set(prob["node_of"][:, 0]))
        cg = 1e12 * np.arange(0.0, 40.01, 2.5)

        def set_terms(fac):
            f.set_fr(f.eta_from_kappa(fac * self.base), self.centre)

        k0 = int(np.argmin(np.abs(self.fgrid - 1.0)))
        P = kappa_profile(prob, par, f, 0.01, None, ref_nodes, set_terms, self.fgrid, k0, cg, 4)
        j, k = np.unravel_index(np.nanargmax(P), P.shape)
        self.assertLessEqual(abs(cg[j] - c3), 2.5e12, (cg[j], self.fgrid[k]))
        self.assertLess(abs(self.fgrid[k] - 1 / 0.85), 0.05 + 1e-9, (cg[j], self.fgrid[k]))
        self.assertEqual(f.c3, 10e12)  # restored


def fs_args(**kw):
    """facetselfcal options of a treemf solve (the subset treemf_command and check_treemf_fr read)."""
    a = dict(treemf_model="tec+phase+delay", treemf_delaymax=20.0, treemf_tecmax=4.0,
             treemf_tecprior="geometric", treemf_tecsig100=0.25, treemf_delaysigma=None,
             treemf_propagate=False, treemf_propagate_tecsigma=0.1, treemf_propagate_delaysigma=5.0,
             treemf_tiecore=True, treemf_fr="tied", treemf_fr_kappa="spinifex", treemf_fr_kappasigma=0.1,
             treemf_fr_applied=None, treemf_fr_slowblock=30.0, treemf_fr_term2="spinifex",
             treemf_fr_npass=3, treemf_fr_rmmax=0.5,
             treemf_fr_ionexdir="IONEXdata", soltype_list=["treemf", "scalarcomplexgain"],
             preapplyH5_list=[None], preapplybandpassH5_list=[None])
    a.update(kw)
    return a


class TestFacetselfcalOptions(unittest.TestCase):
    """--treemf-fr*: the solver keys facetselfcal passes and the input checks."""

    def keys(self, cmd):
        return dict(t.split("=", 1) for t in cmd.split() if t.startswith("ddecal.treemf."))

    def test_slowsigma_default(self):
        """fr_slowsigma=auto: 0.02 with fr_term2=spinifex, no prior with fr_term2=none; a number or
        'none' as given; <= 0 refused."""
        from submods.treemf.DP3_Python_treeMF import FR_SLOWSIGMA_AUTO, TREEMF_DEFAULTS, configure_fr

        def sig(**kw):
            tm = dict(TREEMF_DEFAULTS, fr="tied", kind="tec")
            tm.update(kw)
            configure_fr(tm, 1)
            return tm["fr_slowsigma"]
        self.assertEqual(TREEMF_DEFAULTS["fr_slowsigma"], "auto")
        self.assertEqual(sig(), FR_SLOWSIGMA_AUTO)
        self.assertEqual(FR_SLOWSIGMA_AUTO, 0.02)
        self.assertIsNone(sig(fr_term2="none"))
        self.assertIsNone(sig(fr_slowsigma="none"))
        self.assertEqual(sig(fr_slowsigma="0.05"), 0.05)
        self.assertEqual(sig(fr_slowsigma=0.01, fr_term2="none"), 0.01)
        with self.assertRaises(ValueError):
            sig(fr_slowsigma=0)

    def test_command_keys_known_to_the_solver(self):
        from submods.treemf.DP3_Python_treeMF import TREEMF_DEFAULTS
        from submods.treemf.command import treemf_command
        with tempfile.TemporaryDirectory() as tmp:
            h5 = os.path.join(tmp, "rm.h5")
            cmd = treemf_command("DP3 msin=x.ms ddecal.mode=tec+phase+delay", fs_args(treemf_fr_applied=h5 + ",b.h5"),
                                 dirs=[[1.0, 0.5], [1.01, 0.5]])
        k = self.keys(cmd)
        for key in k:
            self.assertIn(key[len("ddecal.treemf."):], TREEMF_DEFAULTS, key)
        self.assertEqual(k["ddecal.treemf.fr"], "tied")
        self.assertEqual(k["ddecal.treemf.fr_applied"], "[" + h5 + "," + os.path.abspath("b.h5") + "]")
        self.assertTrue(k["ddecal.treemf.fr_ionexdir"].startswith("/"))
        plain = self.keys(treemf_command("DP3 msin=x.ms", fs_args(treemf_fr="none")))
        self.assertFalse(any(key.startswith("ddecal.treemf.fr") for key in plain))
        free = self.keys(treemf_command("DP3 msin=x.ms", fs_args(treemf_fr="free")))
        self.assertNotIn("ddecal.treemf.fr_kappa", free)
        self.assertNotIn("ddecal.treemf.fr_applied", free)
        self.assertNotIn("ddecal.treemf.fr_slowsigma", free)
        # --treemf-fr-slowsigma: 'auto' unless given, passed as given
        self.assertEqual(k["ddecal.treemf.fr_slowsigma"], "auto")
        given = self.keys(treemf_command("DP3 msin=x.ms", fs_args(treemf_fr_slowsigma="0.001",
                                                                   treemf_fr_term2="none")))
        self.assertEqual(given["ddecal.treemf.fr_slowsigma"], "0.001")
        self.assertEqual(given["ddecal.treemf.fr_term2"], "none")

    def test_fr_per_solve(self):
        """--treemf-fr and --treemf-model per --soltype-list entry."""
        from submods.input_checks import check_treemf_fr
        from submods.treemf.command import treemf_command, treemf_fr_any, treemf_fr_list, treemf_model_list
        three = ["treemf", "scalarcomplexgain", "treemf"]
        # a single value: the first treemf solve only
        self.assertEqual(treemf_fr_list("tied", three), ["tied", "none", "none"])
        self.assertEqual(treemf_fr_list("free", ["scalarphase", "treemf", "treemf"]), ["none", "free", "none"])
        self.assertEqual(treemf_fr_list("['tied',None,'free']", three), ["tied", "none", "free"])
        with self.assertRaises(ValueError):
            treemf_fr_list("['tied']", three)
        self.assertTrue(treemf_fr_any(fs_args(soltype_list=three)))
        self.assertFalse(treemf_fr_any(fs_args(treemf_fr="none", soltype_list=three)))
        self.assertFalse(treemf_fr_any(fs_args(treemf_fr="[None,None,'none']", soltype_list=three)))
        # the command of each solve
        a = fs_args(treemf_fr="['tied',None,'free']", treemf_model="['tec+phase+delay',None,'tec']",
                    soltype_list=three)
        k0 = self.keys(treemf_command("DP3 msin=x.ms", a, soltypenumber=0))
        k2 = self.keys(treemf_command("DP3 msin=x.ms", a, soltypenumber=2))
        self.assertEqual((k0["ddecal.treemf.fr"], k0["ddecal.treemf.model"]), ("tied", "tec+phase+delay"))
        self.assertEqual((k2["ddecal.treemf.fr"], k2["ddecal.treemf.model"]), ("free", "tec"))
        self.assertNotIn("ddecal.treemf.fr_applied", k2)
        k2 = self.keys(treemf_command("DP3 msin=x.ms", fs_args(soltype_list=three), soltypenumber=2))
        self.assertFalse(any(key.startswith("ddecal.treemf.fr") for key in k2))
        self.assertEqual(treemf_model_list("tec", 3), ["tec"] * 3)
        # input checks
        for ok in ("['tied',None,'free']", "[None,None,'tied']", "['free',None,'free']", "tied"):
            check_treemf_fr(fs_args(treemf_fr=ok, soltype_list=three), [])
        for bad in ("['tied',None,'tied']", "['free',None,'tied']", "['tied','free','none']",
                    "['tied',None]", "['banana',None,None]", "[1"):
            with self.assertRaises(Exception, msg=bad):
                check_treemf_fr(fs_args(treemf_fr=bad, soltype_list=three), [])

    def test_fr_applied_value(self):
        from submods.treemf.command import fr_applied_value
        self.assertIsNone(fr_applied_value(None))
        self.assertEqual(fr_applied_value("None"), "none")
        self.assertEqual(fr_applied_value("spinifex"), "spinifex")
        self.assertEqual(fr_applied_value("[a.h5, 'b.h5']"), [os.path.abspath("a.h5"), os.path.abspath("b.h5")])

    def test_input_checks(self):
        from submods.input_checks import check_treemf_fr
        check_treemf_fr(fs_args(), [])
        check_treemf_fr(fs_args(treemf_fr="none", soltype_list=["scalarphase"]), [])
        check_treemf_fr(fs_args(treemf_fr="free", soltype_list=["scalarphasediff", "treemf"]), [])
        bad = [dict(soltype_list=["scalarphase"]),
               dict(soltype_list=["treemfphasediff", "treemf"]),
               dict(treemf_fr_kappa="banana"),
               dict(treemf_fr_kappa="auto", treemf_fr_npass=1),
               dict(treemf_fr_applied="missing_rm.h5"),
               dict(treemf_fr_rmmax=0.0),
               dict(treemf_fr_slowsigma="0"),
               dict(treemf_fr_slowsigma="-0.01"),
               dict(treemf_fr_slowsigma="wide")]
        for kw in bad:
            with self.assertRaises(Exception, msg=str(kw)):
                check_treemf_fr(fs_args(**kw), [])
        check_treemf_fr(fs_args(treemf_fr_kappa="0.09"), [])
        for v in ("auto", "none", "None", "0.001"):
            check_treemf_fr(fs_args(treemf_fr_slowsigma=v, treemf_fr_term2="none"), [])
        check_treemf_fr(fs_args(DDE=True), [])

    def test_dde_circular_needs_beam_off(self):
        """--DDE on circular LOFAR data (or --docircular) needs --disable-primary-beam."""
        from casacore.tables import default_ms, table
        from submods.input_checks import check_dde_circular_beam
        with tempfile.TemporaryDirectory() as d:
            mss = {}
            for name, corr, tel in (("lin", [9, 10, 11, 12], "LOFAR"), ("circ", [5, 6, 7, 8], "LOFAR"),
                                    ("circ_other", [5, 6, 7, 8], "MeerKAT")):
                ms = os.path.join(d, name + ".ms")
                default_ms(ms).close()
                with table(ms + "::POLARIZATION", readonly=False, ack=False) as t:
                    t.addrows(1)
                    t.putcell("CORR_TYPE", 0, np.array(corr, dtype=np.int32))
                    t.putcell("NUM_CORR", 0, 4)
                with table(ms + "::OBSERVATION", readonly=False, ack=False) as t:
                    t.addrows(1)
                    t.putcell("TELESCOPE_NAME", 0, tel)
                mss[name] = ms
            base = dict(DDE=True, disable_primary_beam=False, docircular=False, dolinear=False)
            check_dde_circular_beam(dict(base), [mss["lin"], mss["circ_other"]])
            check_dde_circular_beam(dict(base, disable_primary_beam=True), [mss["circ"]])
            check_dde_circular_beam(dict(base, dolinear=True), [mss["circ"]])
            check_dde_circular_beam(dict(base, DDE=False), [mss["circ"]])
            for args, ms in ((dict(base), mss["circ"]), (dict(base, docircular=True), mss["lin"])):
                with self.assertRaises(Exception):
                    check_dde_circular_beam(args, [ms])


class TestAppliedSolve(unittest.TestCase):
    """fr_appliedsolve: a tied solve on data corrected by an earlier tied solve towards another
    direction (applied_solve_rm, read_applied_solve, the checks)."""

    def sky(self, seed=3, nant=9):
        rng = np.random.default_rng(seed)
        s0 = 10 + rng.normal(0, 0.3, nant)            # absolute slant TEC towards the earlier direction
        sd = s0 + rng.normal(0, 0.05, nant)           # ... and towards direction d
        k0 = 0.1 * (1 + rng.normal(0, 0.01, nant))    # kappa per station
        kd = k0 * (1 + 0.03 + rng.normal(0, 0.002, nant))
        return s0, sd, k0, kd

    def test_residual_rotation_is_reproduced(self):
        """kappa_d TEC_res + applied_solve_rm = the true residual rotation (the RM of each station is
        kappa STEC), for any reference of the earlier TEC and of this solve."""
        from submods.treemf.faraday import applied_solve_rm
        s0, sd, k0, kd = self.sky()
        for r0, ref in [(0, 0), (2, 5), (7, 1)]:
            tec0 = s0 - s0[r0]                                    # the earlier solve's TEC (its reference r0)
            applied = k0 * s0 - k0[r0] * s0[r0]                   # what it applied (its tie, relative to r0)
            true = kd * sd - kd[ref] * sd[ref]                    # rotation of direction d (relative to ref)
            resid = (true - applied) - (true - applied)[ref]      # left in the data, relative to ref
            tec_res = (sd - sd[ref]) - (s0 - s0[ref])
            model = kd * tec_res + applied_solve_rm(kd, sd, k0, s0, tec0, ref)
            np.testing.assert_allclose(model, resid, atol=1e-12)
            # without the term the tie misses (kappa_d - kappa_0) TEC_0 + the term-2 difference
            self.assertGreater(np.max(np.abs(kd * tec_res - resid)), 1e-3)

    def test_same_direction_adds_nothing(self):
        from submods.treemf.faraday import applied_solve_rm
        s0, _, k0, _ = self.sky()
        np.testing.assert_allclose(applied_solve_rm(k0, s0, k0, s0, s0 - s0[4], 1), 0, atol=1e-13)

    def write_npz(self, fn, names, t, tec, w):
        ti = np.array([t[0] + 2, t[-1] - 2])
        np.savez(fn, times=t, ant=np.array(names), tec=tec, weight=w, mode="tied",
                 kappa=np.array([[0.1, 0.2], [0.3, 0.4]]), stec=np.array([[5.0, 6.0], [7.0, 8.0]]),
                 interval_time=ti, kappa_factor=np.array([1.0, 2.0]))

    def test_read_npz(self):
        from submods.treemf.faraday import read_applied_solve
        t = 5e9 + 4.0 * np.arange(8)
        tec = np.vstack([np.arange(8.0), 10 + np.arange(8.0)]).T
        w = np.ones_like(tec)
        w[1, 0] = 0
        tec[1, 0] = 99.0                                          # weight 0: interpolated over
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, "s.h5.fr.npz")
            self.write_npz(fn, ["A", "B"], t, tec, w)
            tmid = np.array([t[0] + 2, t[-1] - 2])
            k0, s0, tec0, direction = read_applied_solve(fn, ["B", "X", "A"], t, 4, tmid, log=lambda *a: None)
        self.assertIsNone(direction)
        np.testing.assert_allclose(tec0[:, 2], [1.5, 5.5])        # A: slots 0-3 (99 replaced by 1), 4-7
        np.testing.assert_allclose(tec0[:, 0], [11.5, 15.5])
        self.assertTrue(np.all(np.isnan(tec0[:, 1])))
        np.testing.assert_allclose(k0[:, 2], [0.1, 0.6])          # kappa times the kappa factor
        np.testing.assert_allclose(s0[:, 0], [6.0, 8.0])

    def test_read_split_h5(self):
        import h5py
        from submods.treemf.faraday import read_applied_solve
        t = 5e9 + 4.0 * np.arange(6)
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, "s.h5.split.h5")
            with h5py.File(fn, "w") as f:
                ss = f.create_group("sol000")
                src = np.zeros(1, dtype=[("name", "S128"), ("dir", "<f4", (2,))])
                src[0] = (b"[MODEL_DATA]", (2.15, 0.84))
                ss.create_dataset("source", data=src)
                st = ss.create_group("tec000")
                v = np.vstack([np.arange(6.0), -np.arange(6.0)])  # (ant, time)
                st.create_dataset("val", data=v).attrs["AXES"] = np.bytes_("ant,time")
                st.create_dataset("weight", data=np.ones_like(v))
                st.create_dataset("time", data=t)
                st.create_dataset("ant", data=np.array([b"A", b"B"]))
            k0, s0, tec0, direction = read_applied_solve(fn, ["A", "B"], t, 3, np.array([t[1], t[4]]))
        self.assertIsNone(k0)
        self.assertIsNone(s0)
        np.testing.assert_allclose(direction, (2.15, 0.84), rtol=1e-6)
        np.testing.assert_allclose(tec0, [[1.0, -1.0], [4.0, -4.0]])

    def test_kappa_factor_table(self):
        """The kappa factor of the earlier solve from sol000/treemf_kappa of a .terms.h5 (nearest
        interval), factor 1 without the table or with kappa not from spinifex."""
        import h5py
        from submods.treemf.faraday import applied_solve_kappa_factor
        from submods.treemf.h5out import read_kappa_table, write_h5parm_terms
        t = 5e9 + 8.0 * np.arange(6)
        tec = np.zeros((6, 2))
        ti = t[1::2]                                              # interval centres of the earlier solve

        def write(fn, kappa):
            write_h5parm_terms(fn, ["A", "B"], np.zeros((2, 3)), [0, 1], ["[M]"], [(0.1, 0.2)], t,
                               dict(tec=tec), np.ones_like(tec), "", kappa=kappa)

        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, "s.h5.terms.h5")
            write(fn, dict(time=ti, factor=np.array([0.9, 1.0, 1.1]), source="spinifex", auto=True))
            with h5py.File(fn, "r") as f:
                self.assertEqual([k for k, v in f["sol000"].items() if isinstance(v, h5py.Group)], ["tec000"])
            rec = read_kappa_table(fn)
            self.assertTrue(rec["auto"])
            self.assertEqual(rec["source"], "spinifex")
            msgs = []
            f = applied_solve_kappa_factor(fn, np.array([t[0], t[3], t[5] + 1]), msgs.append)
            np.testing.assert_allclose(f, [0.9, 1.0, 1.1])        # nearest interval of the earlier solve
            self.assertIn("fitted", msgs[-1])
            msgs = []
            f = applied_solve_kappa_factor(fn, np.array([t[0] - 100.0]), msgs.append)
            np.testing.assert_allclose(f, [0.9])
            self.assertIn("outside the time range", msgs[0])
            # no table (older files): factor 1
            fn2 = os.path.join(tmp, "old.h5.terms.h5")
            write(fn2, None)
            self.assertIsNone(read_kappa_table(fn2))
            msgs = []
            np.testing.assert_allclose(applied_solve_kappa_factor(fn2, ti, msgs.append), 1.0)
            self.assertIn("no kappa table", msgs[0])
            # kappa from a file: factor 1 with a warning
            fn3 = os.path.join(tmp, "file.h5.terms.h5")
            write(fn3, dict(time=ti, factor=np.full(3, 1.3), source="kappa.npz", auto=False))
            msgs = []
            np.testing.assert_allclose(applied_solve_kappa_factor(fn3, ti, msgs.append), 1.0)
            self.assertIn("WARNING", msgs[0])

    def test_solver_and_facetselfcal_checks(self):
        from submods.input_checks import check_treemf_fr
        from submods.treemf.DP3_Python_treeMF import TREEMF_DEFAULTS, configure_fr
        from submods.treemf.command import treemf_command
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, "s.h5.fr.npz")
            self.write_npz(fn, ["A"], np.arange(4.0), np.zeros((4, 1)), np.ones((4, 1)))
            tm = dict(TREEMF_DEFAULTS, fr="tied", kind="tec", fr_appliedsolve=fn, fr_term2="none")
            configure_fr(tm, 2)
            self.assertEqual(tm["fr_appliedsolve"], fn)
            for bad in (dict(fr_term2="spinifex"), dict(fr_applied="spinifex"),
                        dict(fr_appliedsolve=fn + ".missing")):
                tm = dict(TREEMF_DEFAULTS, fr="tied", kind="tec", fr_appliedsolve=fn, fr_term2="none")
                tm.update(bad)
                with self.assertRaises(ValueError, msg=str(bad)):
                    configure_fr(tm, 2)
            # facetselfcal: the key is passed (absolute path) for tied solves only
            a = fs_args(treemf_fr_applied_solve=fn, treemf_fr_term2="none", treemf_fr_applied="none")
            cmd = treemf_command("DP3 msin=x.ms", a)
            keys = dict(x.split("=", 1) for x in cmd.split() if x.startswith("ddecal.treemf."))
            self.assertEqual(keys["ddecal.treemf.fr_appliedsolve"], fn)
            self.assertIn("fr_appliedsolve", TREEMF_DEFAULTS)
            free = treemf_command("DP3 msin=x.ms", dict(a, treemf_fr="free"))
            self.assertNotIn("fr_appliedsolve", free)
            check_treemf_fr(a, [])
            for bad in (dict(treemf_fr_term2="spinifex"), dict(treemf_fr_applied="spinifex"),
                        dict(treemf_fr_applied_solve=fn + ".missing")):
                with self.assertRaises(Exception, msg=str(bad)):
                    check_treemf_fr(dict(a, **bad), [])


class TestTermsH5(unittest.TestCase):
    """<h5parm>.terms.h5 of a tied solve: the solved terms as separate soltabs, which add up to the
    per-channel phases of the h5parm, and which fr_appliedsolve of a later solve reads."""

    @classmethod
    def setUpClass(cls):
        import shutil
        from test_treemf_readahead import make_ms
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.ms = os.path.join(cls.tmp, "terms.ms")
        make_ms(cls.ms)

    def solve(self, tag, columns, extra=()):
        import contextlib
        import io
        h5 = os.path.join(self.tmp, f"{tag}.h5")
        args = [f"msin={self.ms}", "msin.datacolumn=DATA", "steps=[ddecal]", "ddecal.type=ddecal",
                "ddecal.mode=tec+phase+delay", f"ddecal.modeldatacolumns=[{','.join(columns)}]",
                "ddecal.solint=4", f"ddecal.solutions_per_direction=[{','.join(['1'] * len(columns))}]",
                "ddecal.nchan=1", "ddecal.treemf.tecmax=0.5", "ddecal.treemf.fr=tied",
                "ddecal.treemf.fr_kappa=0.1", "ddecal.treemf.fr_term2=none", f"ddecal.h5parm={h5}",
                "numthreads=2"] + list(extra)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                drv.main(args)
        finally:
            drv.G.clear()
        return h5, out.getvalue()

    @staticmethod
    def soltab(f, name, order):
        """values and weights of a soltab with the axes in the given order (missing axes added)."""
        st = f["sol000/" + name]
        axes = st["val"].attrs["AXES"]
        axes = (axes.decode() if isinstance(axes, bytes) else str(axes)).split(",")
        v, w = st["val"][()], st["weight"][()]
        for ax in order:
            if ax not in axes:
                v, w = v[..., None], w[..., None]
                axes.append(ax)
        idx = [axes.index(ax) for ax in order]
        return np.transpose(v, idx), np.transpose(w, idx)

    def check_terms(self, h5, ndir, c3=0.0):
        import h5py
        from submods.treemf.msio import MsInfo
        nu = MsInfo(self.ms).nu
        with h5py.File(h5 + ".terms.h5", "r") as f:
            # soltabs as DP3, LoSoTo and h5_merger see them: the groups of the solset
            names = sorted(k for k, v in f["sol000"].items() if isinstance(v, h5py.Group))
            # the kappa table is a dataset next to antenna and source, so none of them takes it as a soltab
            self.assertEqual(sorted(k for k, v in f["sol000"].items() if isinstance(v, h5py.Dataset)),
                             ["antenna", "source", "treemf_kappa"])
            self.assertEqual(names, sorted(["tec000", "phase000", "delay000", "rotationmeasure000"]
                                           + (["tec3rd000"] if c3 else [])))
            t = {k[:-3]: self.soltab(f, k, ("time", "ant", "dir")) for k in names}
            self.assertEqual(f["sol000/tec000/val"].attrs["AXES"], b"time,ant,dir")
            self.assertEqual(len(f["sol000/source"]), ndir)
        with h5py.File(h5, "r") as f:
            ph, _ = self.soltab(f, "phase000", ("time", "freq", "ant", "dir"))
            rm, wrm = self.soltab(f, "rotationmeasure000", ("time", "ant", "dir"))
        tec, w = t["tec"]
        self.assertEqual(tec.shape[2], ndir)
        self.assertGreater(np.sum(w > 0), 0)
        for k, (_, wk) in t.items():
            np.testing.assert_array_equal(wk, w, err_msg=k)
        np.testing.assert_array_equal(wrm, w)
        np.testing.assert_allclose(t["rotationmeasure"][0], rm, rtol=0, atol=1e-12)
        nn = nu[None, :, None, None]
        total = (-K_TEC * tec[:, None] / nn + t["phase"][0][:, None]
                 + 2 * np.pi * t["delay"][0][:, None] * nn)
        if c3:
            tec3rd = t["tec3rd"][0]
            np.testing.assert_allclose(tec3rd, K_TEC * tec * c3 * 1e12 / 1e21, rtol=1e-12, atol=1e-15)
            total += -1e21 * tec3rd[:, None] / nn ** 3
        diff = np.angle(np.exp(1j * (total - ph)))
        ok = np.broadcast_to(w[:, None] > 0, diff.shape)
        self.assertLess(np.abs(diff[ok]).max(), 1e-4)
        self.assertGreater(np.abs(t["tec"][0][w > 0]).max(), 1e-3)  # not all zero

    def test_direction_independent_with_third_order_term(self):
        h5, log = self.solve("di", ["MODEL_A"], ["ddecal.treemf.model=tec+phase+delay", "ddecal.treemf.tec3=10",
                                                 "ddecal.treemf.fr_kappafactor=1.2"])
        self.assertIn("terms of the phase: wrote", log)
        self.check_terms(h5, 1, c3=10.0)
        # the kappa table: one factor per solution interval at the interval centres of the .fr.npz
        from submods.treemf.h5out import read_kappa_table
        rec = read_kappa_table(h5 + ".terms.h5")
        z = np.load(h5 + ".fr.npz")
        np.testing.assert_allclose(rec["time"], z["interval_time"])
        np.testing.assert_allclose(rec["factor"], 1.2)
        self.assertEqual(rec["source"], "0.1")
        self.assertFalse(rec["auto"])
        # kappa from a number, not spinifex: factor 1 with a warning (its .fr.npz has the kappa it used)
        from submods.treemf.faraday import applied_solve_kappa_factor
        msgs = []
        np.testing.assert_allclose(applied_solve_kappa_factor(h5 + ".terms.h5", z["interval_time"], msgs.append), 1.0)
        self.assertIn("not from spinifex", msgs[0])
        # read as fr_appliedsolve: the same TEC as from the .fr.npz
        from submods.treemf.faraday import read_applied_solve
        from submods.treemf.msio import MsInfo
        info = MsInfo(self.ms)
        st = info.t0 + np.arange(info.nslot) * info.dt
        tmid = st[2::4]
        a = read_applied_solve(h5 + ".terms.h5", info.names, st, 4, tmid, log=lambda *x: None)
        self.assertIsNone(a[0])
        np.testing.assert_allclose(a[3], info.pdir, rtol=1e-6)
        from submods.treemf.faraday import interval_means
        z = np.load(h5 + ".fr.npz")
        names = [str(n) for n in z["ant"]]
        for j, n in enumerate(names):
            v = np.where(z["weight"][:, j] > 0, z["tec"][:, j], np.nan)
            want = interval_means(st, z["times"], v, 4)[:len(tmid)]
            np.testing.assert_allclose(a[2][:, info.names.index(n)], want, rtol=0, atol=1e-9, err_msg=n)
        # without slant TEC in the .fr.npz (fr_kappa a number, fr_term2 none) it is refused
        with self.assertRaisesRegex(ValueError, "no slant TEC"):
            read_applied_solve(h5 + ".fr.npz", info.names, st, 4, tmid)

    def test_several_directions(self):
        h5, log = self.solve("dd", ["MODEL_A", "MODEL_B"], ["ddecal.treemf.model=tec+phase"])
        self.check_terms(h5, 2)
        from submods.treemf.faraday import read_applied_solve
        from submods.treemf.msio import MsInfo
        info = MsInfo(self.ms)
        st = info.t0 + np.arange(info.nslot) * info.dt
        with self.assertRaisesRegex(ValueError, "one direction"):
            read_applied_solve(h5 + ".terms.h5", info.names, st, 4, st[2::4])

    def test_no_terms_without_tie(self):
        h5, log = self.solve("free", ["MODEL_A"], ["ddecal.treemf.model=tec+phase", "ddecal.treemf.fr=free"])
        self.assertFalse(os.path.exists(h5 + ".terms.h5"))


if __name__ == "__main__":
    unittest.main()
