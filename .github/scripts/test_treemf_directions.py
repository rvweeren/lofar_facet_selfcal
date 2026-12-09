"""Tests for treeMF with several directions (submods/treemf/directions.py) on synthetic data."""
import unittest

import numpy as np

from submods.treemf.directions import (DDSolve, c3_profile_all, c3_profile_bright, model_power,
                                       noise_var_resid, solve_dd)
from submods.treemf.fitter import K_TEC, FftFitter, wrap
from submods.treemf.solver import noise_var, noise_var_scaled

C = 299792458.0


def simulate(seed=1, nant=10, nslot=2, amps=(1.0, 0.5, 0.3), sigma=0.3, ddelay=0.0,
             shared_offset=False, nu=None, c3=0.0, tecmax=0.3):
    """
    Point sources in len(amps) directions on random long baselines, corrupted per direction with
    TEC and offset, and with one delay per station shared by the directions (plus ddelay times a
    random per-direction part). The delays relative to antenna 0 lie within +-12 ns (inside the
    20 ns bound of the fits). The offsets differ per direction, or with shared_offset are the
    same for all directions. nu: channel frequencies (default 48 channels 120-168 MHz); c3: the
    third-order coefficient (Hz^2) of the TEC phase; TEC uniform within +-tecmax.
    """
    rng = np.random.default_rng(seed)
    nu = np.linspace(120e6, 168e6, 48) if nu is None else nu
    ndir = len(amps)
    pos = rng.uniform(-150e3, 150e3, (nant, 2))
    lm = rng.uniform(-0.03, 0.03, (ndir, 2))
    tec = rng.uniform(-tecmax, tecmax, (ndir, nant))
    off = rng.uniform(-np.pi, np.pi, (ndir, nant))
    if shared_offset:
        off[:] = off[0]
    dl = rng.uniform(-12e-9, 12e-9, nant)
    dl[0] = 0.0
    dl = dl + ddelay * rng.standard_normal((ndir, nant))
    phase = (-K_TEC * tec[:, :, None] * (1 / nu + c3 / nu ** 3) + off[:, :, None]
             + 2 * np.pi * np.broadcast_to(dl, (ndir, nant))[:, :, None] * nu)  # (ndir, nant, nch)
    a1, a2 = np.triu_indices(nant, 1)
    slots = []
    for t in range(nslot):
        # the baselines rotate a little between the slots
        ang = 0.05 * t
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        uv = (pos[a1] - pos[a2]) @ rot.T
        m = np.stack([amps[d] * np.exp(-2j * np.pi * (uv @ lm[d])[:, None] * nu[None, :] / C)
                      for d in range(ndir)])
        g = np.exp(1j * phase)
        d = np.sum(g[:, a1] * np.conj(g[:, a2]) * m, axis=0)
        d = d + sigma * (rng.standard_normal(d.shape) + 1j * rng.standard_normal(d.shape))
        slots.append(dict(a1=a1, a2=a2, d=d, m=m, w=np.ones(d.shape)))
    return slots, nu, phase, dl


def fitters(nu, delayshare, offsetshare=False, c3=0.0, tec_range=1.0, tec_step=0.005):
    fitter = FftFitter(nu, tec_range=tec_range, tec_step=tec_step, delay_max=20e-9, c3=c3)
    fitter_sh = FftFitter(nu, tec_range=tec_range, tec_step=tec_step,
                          delay_max=0.0 if delayshare else 20e-9, fit_delay=not delayshare,
                          fit_offset=not offsetshare, c3=c3)
    return fitter, fitter_sh


def solve(slots, nu, nsubs, delayshare, offsetshare=False, nant=10, solint=2):
    ndir = len(nsubs)
    fitter, fitter_sh = fitters(nu, delayshare, offsetshare)
    return solve_dd(slots, ndir, nant, solint, nsubs, np.ones(nant, int), np.arange(nant),
                    np.arange(len(nu)), nu, fitter, fitter_sh, 0, lambda d, s, sh: None,
                    delayshare=delayshare, offsetshare=offsetshare, npass=4), fitter


def phase_errors(res, fitter, nu, phase, solint=2):
    """rms over the band of the evaluated phase error per direction and antenna (vs antenna 0)."""
    ndir, nant = phase.shape[:2]
    err = np.zeros((ndir, nant))
    for d in range(ndir):
        prob, par = res["probs"][d], res["params"][d]
        for t in range(solint):
            est = fitter.phase(par[prob["node_of"][t]], nu)
            true = phase[d] - phase[d, 0]
            err[d] = np.maximum(err[d], np.sqrt(np.mean(wrap(est - true) ** 2, axis=1)))
    return err


class TestDirections(unittest.TestCase):

    def test_order_by_power(self):
        slots, _, _, _ = simulate(amps=(0.3, 1.0, 0.5))
        self.assertEqual(list(np.argsort(-model_power(slots, 3))), [1, 2, 0])

    def test_independent_recovers_phases(self):
        slots, nu, phase, dl = simulate()
        res, fitter = solve(slots, nu, [1, 2, 1], delayshare=False)
        self.assertEqual(res["order"], [0, 1, 2])
        self.assertFalse(res["shared"])
        err = phase_errors(res, fitter, nu, phase)
        self.assertLess(err.max(), 0.15, err)

    def test_shared_delay_recovers_phases_and_delay(self):
        slots, nu, phase, dl = simulate()
        res, fitter = solve(slots, nu, [1, 1, 1], delayshare=True)
        self.assertTrue(res["shared"])
        self.assertGreaterEqual(res["passes"], 2)
        err = phase_errors(res, fitter, nu, phase)
        self.assertLess(err.max(), 0.15, err)
        # the shared delay against the truth (antenna 0 is the reference)
        self.assertLess(np.max(np.abs(res["delay"] - dl)), 2e-9)

    def test_shared_offset(self):
        slots, nu, phase, dl = simulate(shared_offset=True)
        res, fitter = solve(slots, nu, [1, 1, 1], delayshare=True, offsetshare=True)
        self.assertTrue(res["shared"])
        err = phase_errors(res, fitter, nu, phase)
        self.assertLess(err.max(), 0.15, err)
        # the offset is the same in all directions
        offs = np.array([fitter.physical(res["params"][d][res["probs"][d]["node_of"][0]])[1]
                         for d in range(3)])
        self.assertLess(np.max(np.abs(np.angle(np.exp(1j * (offs - offs[0]))))), 1e-9)

    def test_residual_is_noise(self):
        slots, nu, phase, dl = simulate(sigma=0.3)
        res, fitter = solve(slots, nu, [1, 1, 1], delayshare=True)
        # sigma^2 of the last pass from the residual of all directions: near the true 0.09
        self.assertLess(abs(res["sig2"][-1] / 0.09 - 1), 0.15)
        resid = [sl["d"] for sl in slots]
        self.assertGreater(noise_var_resid(slots, resid), 0.09)  # unsubtracted: signal + noise

    def test_noise_independent_of_model_scale(self):
        # data in other units than the model, or without a bandpass applied: the noise from the
        # residual after a fitted scale and slope per baseline and channel block stays the true 0.09
        slots, nu, phase, dl = simulate(sigma=0.3)
        g = np.exp(1j * phase)
        mvis = [np.sum(g[:, sl["a1"]] * np.conj(g[:, sl["a2"]]) * sl["m"], axis=0) for sl in slots]
        bp = 0.2 + np.linspace(0, 1, len(nu)) ** 2  # a bandpass-like amplitude across the band
        for scale in (0.1, 1.0, 10.0):
            sc = [dict(sl, d=(sl["d"] - mv) + scale * bp * mv) for sl, mv in zip(slots, mvis)]
            self.assertLess(abs(noise_var_scaled(sc, mvis) / 0.09 - 1), 0.05, scale)
        # the |d|^2 - |m|^2 estimate is not
        sc = [dict(sl, d=(sl["d"] - mv) + 0.1 * mv, m=mv) for sl, mv in zip(slots, mvis)]
        self.assertLess(noise_var(sc) / 0.09, 0.5)  # here it underestimates



# decameter band: the third-order term matters on long baselines
NU_DECA = np.linspace(15e6, 30e6, 60)
C3_TRUE = 20e12  # Hz^2


def dd_state(slots, nu, c3, ndir=3, nant=10, solint=2):
    """A DDSolve with a shared delay at C3 c3 (Hz^2), on the decameter TEC grid."""
    fitter, fitter_sh = fitters(nu, True, c3=c3, tec_range=0.3, tec_step=0.002)
    return DDSolve(slots, ndir, nant, solint, [1] * ndir, np.ones(nant, int), np.arange(nant),
                   np.arange(len(nu)), nu, fitter, fitter_sh, 0, lambda d, s, sh: None,
                   delayshare=True), fitter


class TestDirectionsC3(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sim = simulate(seed=3, nu=NU_DECA, c3=C3_TRUE, tecmax=0.1, sigma=0.1)

    def test_fixed_c3_recovers_phases(self):
        slots, nu, phase, dl = self.sim
        errs = {}
        for c3 in (C3_TRUE, 0.0):
            s, fitter = dd_state(slots, nu, c3)
            s.run(4, 1e-3)
            self.assertEqual(s.fitter_sh.c3, c3)
            errs[c3] = phase_errors(s.result(), fitter, nu, phase).max()
        self.assertLess(errs[C3_TRUE], 0.15, errs)
        # without the term the fit is clearly worse (so the test exercises it)
        self.assertGreater(errs[0.0], 2 * errs[C3_TRUE], errs)

    def test_c3_profiles_peak_at_truth(self):
        slots, nu, phase, dl = self.sim
        grid = 1e12 * np.arange(0.0, 40.1, 2.5)
        j0 = 4  # start at 10 MHz^2, as tec3_start
        for prof_fn in (c3_profile_bright, c3_profile_all):
            s, fitter = dd_state(slots, nu, grid[j0])
            s.run(4, 1e-3)
            snap = (list(s.params), s.tau.copy(), len(s.changes))
            prof = prof_fn(s, grid, j0)
            best = grid[int(np.argmax(prof))]
            self.assertLessEqual(abs(best - C3_TRUE), 2.5e12, (prof_fn.__name__, best / 1e12, prof))
            # the solve is left as it was, at its C3
            self.assertEqual(fitter.c3, grid[j0])
            self.assertEqual(len(s.changes), snap[2])
            self.assertTrue(all(a is b for a, b in zip(s.params, snap[0])))
            self.assertIsNone(s.fitter_sh.centre)


if __name__ == "__main__":
    unittest.main()
