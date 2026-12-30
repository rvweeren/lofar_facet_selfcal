"""Tests for the C3 profiles of treeMF with one direction (tec3=auto) on long baselines."""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submods.treemf import DP3_Python_treeMF as drv  # noqa: E402
from submods.treemf.faraday import FrFitter, kappa_profile  # noqa: E402
from submods.treemf.fitter import FftFitter  # noqa: E402
from submods.treemf.solver import build_nodes, treemf  # noqa: E402
from test_treemf_fr import simulate  # noqa: E402

NU = np.linspace(15e6, 30e6, 128)
NANT, C3_START = 12, 10.0
FIT = dict(tec_range=4.0, tec_step=0.002, delay_max=100e-9)
TM = dict(tec3_start=C3_START, tec3_max=40.0, tec3_step=2.5, nsweep=30, T0=3.0)


def problem(slots):
    prob = build_nodes(slots, NANT, 2, 1, np.ones(NANT, int), np.arange(NANT), np.arange(len(NU)))
    return prob, sorted(set(prob["node_of"][:, 0]))


class TestC3Profile(unittest.TestCase):
    """TEC differences of up to about 1 TECU: a step of C3 moves the optimum of TEC, offset and delay far
    from that at the neighbouring grid value, so refinements alone favour the start value of C3."""

    def test_profile_leaves_the_start_value(self):
        """The profiles of a block of intervals peak at the true C3, below and above the
        start value."""
        grid = drv.c3_grid(TM)
        for c3 in (5.0, 15.0):
            fitter, total = FftFitter(NU, **FIT), np.zeros(len(grid))
            for seed in range(6):
                slots, _, _ = simulate(seed=seed, nant=NANT, nu=NU, tecmax=0.6, c3=1e12 * c3,
                                       sigma=1.0)
                slots = [dict(s, d=s["d"][0], m=s["m"][0]) for s in slots]  # one phase per station
                prob, _ = problem(slots)
                state = dict(c=dict(treemf=dict(TM, profile_fits="local"), ndir=1), S=dict(fitter=fitter))
                P = dict(ref=0, prob=prob, sig2=1.0)
                with mock.patch.object(drv, "G", state), \
                        mock.patch.object(drv, "prepare", lambda i: P), \
                        mock.patch.object(drv, "interval_prior", lambda i, P, x: (None, None)):
                    prof = drv.c3_profile_interval(0)[1]
                total += prof - prof.max()
            self.assertEqual(grid[np.argmax(total)], c3, total - total.max())

    def test_profile_with_the_faraday_tie(self):
        """The 2-D profile (C3 and the kappa factor) with local fits along the factor."""
        kappa = np.random.default_rng(5).uniform(0.01, 0.02, NANT)
        slots, _, _ = simulate(seed=4, nant=NANT, nu=NU, tecmax=1.5, c3=5e12, kappa=kappa)
        prob, refs = problem(slots)
        fitter = FrFitter(NU, mode="tied", rmmax=0.5, c3=1e13, **FIT)

        def set_terms(f):
            fitter.set_fr(fitter.eta_from_kappa(f * kappa), np.zeros(NANT))

        set_terms(1.0)
        params, _ = treemf(prob, refs, fitter, 0.04, None)
        cgrid, fgrid = 1e12 * np.array([5.0, 7.5, 10.0, 12.5]), np.array([0.9, 0.95, 1.0, 1.05, 1.1])
        P = kappa_profile(prob, params, fitter, 0.04, None, refs, set_terms, fgrid, 2, cgrid, 2,
                          local=True)
        j, k = np.unravel_index(np.argmax(P), P.shape)
        self.assertEqual((cgrid[j], fgrid[k]), (5e12, 1.0), P - P.max())


if __name__ == "__main__":
    unittest.main()
