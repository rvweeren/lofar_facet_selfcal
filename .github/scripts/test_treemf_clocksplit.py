"""Tests for the clock split of treeMF solutions (submods/treemf/clocksplit.py): simulated tec+phase+delay solutions of
phases with a third-order ionospheric term, a clock and an offset, as a solve without that term returns them."""
import os
import tempfile
import unittest

import h5py
import numpy as np

from submods.treemf import clocksplit as cs
from submods.treemf.h5out import write_h5parm_terms

NU = np.linspace(35e6, 66e6, 160)
NS = 1e-9
NAMES = ["REF", "RS1", "RS2", "RS3", "IS1", "IS2", "IS3", "CS2"]


def solutions(c3=lambda h: 35 + 5 * h, noise=1.0, seed=1, nt=1440, dt=10.0, slow=0.0):
    """Solutions (tec, offset, delay, weight) and the true clocks (nt, nant; s). CS2 is tied to REF."""
    rng = np.random.default_rng(seed)
    t = dt * np.arange(nt)
    h = t / 3600
    m = cs.Metric(NU)
    size = [0, 0.1, 0.2, 0.3, 1.5, 2.5, 3.0, 0]
    clock = np.zeros((nt, len(NAMES)))
    tec, off, dly = (np.zeros((nt, len(NAMES))) for _ in range(3))
    for a, s in enumerate(size):
        if s == 0:
            continue
        T = s * (0.6 + 0.4 * h / 4 + 0.5 * np.sin(2 * np.pi * h / 0.7 + a) + 0.2 * np.sin(2 * np.pi * h / 0.23 + 2 * a))
        T = T * (-1) ** a
        clock[:, a] = (30 * rng.uniform(-3, 3) + np.interp(h, [0, 1.5, 4], [0, rng.uniform(-12, 12), rng.uniform(-25, 25)]))
        p = (T[:, None] * (np.array([1.0, 0, 0]) + c3(h)[:, None] * m.u3) + slow * s * (h / 4 - 0.5)[:, None] * m.u3)
        p[:, 1] += rng.uniform(-np.pi, np.pi)
        p[:, 2] += clock[:, a]
        # noise of a fit: along the badly determined direction (a delay and what compensates it)
        e = noise * (0.3 + 0.5 * s) * rng.standard_normal(nt)
        comp = m.project(2 * np.pi * NU * NS)
        lin = np.linalg.lstsq((m.B / m.scale)[:, :2], m.B[:, 2], rcond=None)[0] / m.scale[:2]
        p += e[:, None] * (comp - np.array([lin[0], lin[1], 0.0]))
        tec[:, a], off[:, a], dly[:, a] = p[:, 0], (p[:, 1] + np.pi) % (2 * np.pi) - np.pi, p[:, 2] * NS
    return t + 5e9, tec, off, dly, np.ones_like(tec), clock * NS


class TestClockSplit(unittest.TestCase):
    def test_true_clock_and_c3(self):
        t, tec, off, dly, w, clock = solutions()
        r = cs.split(NU, t, tec, off, dly, w, NAMES, 0, log=None)
        np.testing.assert_allclose(r["c3_at_knots"] / 1e12, 35 + 5 * np.arange(5), atol=5)
        err = (r["clock"] - clock) / NS
        naive = (dly - clock) / NS
        for a in range(1, 7):
            self.assertLess(np.sqrt(np.mean(err[:, a] ** 2)), 1.0 if a < 4 else 8.0, NAMES[a])
        self.assertGreater(np.sqrt(np.mean(naive[:, 6] ** 2)), 60)
        self.assertLess(np.sqrt(np.mean(err[:, 4:7] ** 2)), 0.12 * np.sqrt(np.mean(naive[:, 4:7] ** 2)))

    def test_c3_of_the_solve_is_accounted_for(self):
        t, tec, off, dly, w, clock = solutions()
        m = cs.Metric(NU)
        c3 = np.full(len(t), 20e12)  # the same phases, solved with C3 = 20 MHz^2 in the model
        u = np.array([1.0, 0, 0]) + 20 * m.u3
        T = tec / u[0]
        r0 = cs.split(NU, t, tec, off, dly, w, NAMES, 0, log=None)
        r1 = cs.split(NU, t, T, off - u[1] * T, dly - u[2] * T * NS, w, NAMES, 0, c3=c3, log=None)
        np.testing.assert_allclose(r1["clock"], r0["clock"], atol=3 * NS)

    def test_tied_core_and_missing_data(self):
        t, tec, off, dly, w, clock = solutions()
        w[:, 2] = 0
        w[300:500, :] = 0
        r = cs.split(NU, t, tec, off, dly, w, NAMES, 0, log=None)
        self.assertTrue(r["used"][7])
        self.assertFalse(r["used"][2])
        self.assertFalse(np.any(r["clock"][:, [0, 2, 7]]))
        self.assertLess(np.abs(r["clock"][:, 3] - clock[:, 3]).max(), 3 * NS)

    def test_terms_add_up_to_the_phase(self):
        """TEC with C3, offset and clock of the split give the phase of the solutions back."""
        t, tec, off, dly, w, clock = solutions(noise=0.0)
        r = cs.split(NU, t, tec, off, dly, w, NAMES, 0, log=None)
        nu = NU[None, :]
        for a, lim in ((2, 0.03), (6, 0.25)):
            solve = -cs.K_TEC * tec[:, [a]] / nu + off[:, [a]] + 2 * np.pi * dly[:, [a]] * nu
            split = (-cs.K_TEC * r["tec"][:, [a]] * (1 / nu + r["c3"][:, None] / nu ** 3) + r["offset"][a]
                     + 2 * np.pi * r["clock"][:, [a]] * nu)
            d = np.angle(np.exp(1j * (solve - split)))
            self.assertLess(np.sqrt(np.mean(d ** 2)), lim)
            # the same number as the residual it reports, up to the part a solve cannot hold
            self.assertLess(abs(np.sqrt(np.mean(d ** 2)) - np.sqrt(np.mean(r["residual"][:, a] ** 2))), 0.2 * lim + 0.1)
        self.assertGreater(np.polyfit(r["tec"][:, 6], tec[:, 6], 1)[0], 1.05)  # the TEC of the solve is too large

    def test_write_terms(self):
        t = np.arange(4.0)
        clock = np.arange(8.0).reshape(4, 2) * NS
        tec = np.ones((4, 2))
        tec[1, 1] = np.nan
        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "c.h5")
            write_h5parm_terms(fn, ["A", "B", "C"], np.zeros((3, 3)), [0, 2], ["[M]"], [(0.1, 0.2)], t,
                               dict(clock=clock, tec=tec), np.ones((4, 2)), "a=b\n")
            with h5py.File(fn) as f:
                g = f["sol000/clock000"]
                self.assertEqual(g["val"].attrs["AXES"], b"time,ant")
                self.assertEqual(list(g["ant"][:]), [b"A", b"C"])
                np.testing.assert_array_equal(g["val"][()], clock)
                self.assertEqual(f["sol000/tec000/weight"][1, 1], 0)


if __name__ == "__main__":
    unittest.main()
