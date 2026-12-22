"""Tests for the treeMF amplitude template (submods/treemf/bandpass.py, treemf.bandpass=measure
or a template file)."""
import os
import tempfile
import unittest

import numpy as np

from submods.treemf import bandpass as bp


def simulate(seed=3, nant=16, nweak=6, nslot=60, amp=0.3, sigma=1.0, nhand=1, ndir=1, weakfac=1.0):
    """
    Sqrt(w)-scaled slots (msio.read_slots layout) of a point source with V = g_p g_q M + noise:
    g_p(nu) = level_p x shape(nu) x tilt_p(nu); the last nweak antennas have twice the level (as
    international stations) and their own tilt; the model amplitude of their baselines is weakfac
    times that of the others (a source resolved on the long baselines). Every antenna has a delay and TEC phase (up to
    100 ns and 0.3 TECU), so the phases change across the band. 256 channels of 48.8 kHz from
    40 MHz. Returns the slots, the channel frequencies and the true g (nchan, nant).
    """
    rng = np.random.default_rng(seed)
    nu = 40e6 + 48.828125e3 * np.arange(256)
    x = (nu - nu.mean()) / (nu.max() - nu.min())
    shape = 1.0 + 0.8 * x - 1.2 * x ** 2
    level = rng.uniform(0.8, 1.2, nant)
    level[-nweak:] *= 2.0
    tilt = np.ones(nant)[:, None] + 0.3 * rng.uniform(-1, 1, nant)[:, None] * x[None, :]
    g = (level[:, None] * shape[None, :] * tilt).T  # (nchan, nant)
    p, q = np.triu_indices(nant, 1)
    tau = rng.uniform(-100e-9, 100e-9, nant)
    tec = rng.uniform(-0.3, 0.3, nant)
    slots = []
    for _ in range(nslot):
        ph = 2 * np.pi * np.outer(tau, nu) - 8.448e9 * np.outer(tec, 1 / nu)
        ph += rng.uniform(-np.pi, np.pi, nant)[:, None]
        gain = g.T * np.exp(1j * ph)
        mb = np.where((p >= nant - nweak) | (q >= nant - nweak), weakfac, 1.0)
        mdir = amp * rng.uniform(0.5, 1.5, (ndir, 1, 1)) * mb[None, :, None] * np.ones((ndir, len(p), len(nu)))
        mtot = mdir.sum(axis=0)
        d = gain[p] * np.conj(gain[q]) * mtot
        if nhand == 2:
            d = np.stack([d, d])
            mdir = np.stack([mdir, mdir], axis=1)
        d = d + sigma * (rng.standard_normal(d.shape) + 1j * rng.standard_normal(d.shape))
        m = mdir[0] if ndir == 1 else mdir
        slots.append(dict(a1=p, a2=q, d=d, m=m, w=np.ones((len(p), len(nu)))))
    return slots, nu, g


def measure(slots, nu, nant):
    lay = bp.layout(nu, nant)
    nh = 1 if slots[0]["d"].ndim == 2 else slots[0]["d"].shape[0]
    acc = None
    for k in range(0, len(slots), 7):  # in parts, as the worker processes
        acc = bp.merge(acc, bp.add_slots(bp.empty(lay, nh), slots[k:k + 7], lay))
    return bp.fit(acc, lay, nu)


class TestBandpass(unittest.TestCase):
    def check(self, gfit, g, tol_level, tol_shape, weak):
        nant = g.shape[1]
        for k in range(nant):
            r = gfit[:, k] / g[:, k]
            # level within tol_level; frequency dependence within tol_shape rms, weighted by g^2
            # (the channel's signal power: an error where the signal is weak hardly changes the fit)
            # for all but the weak stations
            self.assertLess(abs(np.median(r) - 1), tol_level, f"antenna {k} level")
            if k < nant - weak:
                w = g[:, k] ** 2
                rms = np.sqrt(np.sum(w * (r / np.median(r) - 1) ** 2) / np.sum(w))
                self.assertLess(rms, tol_shape, f"antenna {k} shape")

    def test_layout(self):
        nu = 40e6 + 48.828125e3 * np.arange(256)
        lay = bp.layout(nu, 10)
        self.assertEqual(lay["cb"], 4)  # about 200 kHz
        self.assertEqual(lay["nbin"], bp.NBIN_MAX)
        self.assertEqual(bp.layout(120e6 + 195e3 * np.arange(20), 10)["cb"], 2)  # at least 2
        p, q = np.triu_indices(7, 1)
        self.assertTrue(np.array_equal(bp.pair_index(p, q, 7), np.arange(len(p))))
        self.assertTrue(np.array_equal(bp.pair_index(q, p, 7), np.arange(len(p))))

    def test_recovers_template(self):
        slots, nu, g = simulate()
        gfit, inf = measure(slots, nu, g.shape[1])
        self.check(gfit, g, 0.05, 0.05, weak=0)
        self.assertTrue(np.all(inf["deg"] >= 1))

    def test_weak_unbiased(self):
        # low S/N: most bins of the weak stations below SNR_GOOD, levels still unbiased
        slots, nu, g = simulate(seed=5, amp=0.6, nslot=40, weakfac=0.1)
        gfit, inf = measure(slots, nu, g.shape[1])
        snr = np.median(inf["x"] / inf["xe"], axis=0)
        self.assertTrue(np.all(snr[-6:] < bp.SNR_GOOD))  # weak in most bins
        self.check(gfit, g, 0.15, 0.1, weak=6)
        # no level bias over the weak stations together
        r = np.median(gfit[:, -6:] / g[:, -6:], axis=0)
        self.assertLess(abs(np.mean(r) - 1), 0.06)

    def test_hands_and_directions(self):
        slots, nu, g = simulate(seed=7, nhand=2, ndir=3, nslot=30)
        gfit, _ = measure(slots, nu, g.shape[1])
        self.check(gfit, g, 0.05, 0.05, weak=0)

    def test_single_precision_model(self):
        """The template does not depend on the scale of the weights, also with a complex64 model (the
        form in which msio stores the model visibilities) whose P^4 is beyond single precision."""
        for nhand, ndir in ((2, 3), (1, 3), (2, 1), (1, 1)):
            slots, nu, g = simulate(seed=11, nhand=nhand, ndir=ndir, nslot=10)
            for sl in slots:
                sl["d"], sl["m"] = sl["d"].astype(np.complex64), sl["m"].astype(np.complex64)
            ref, _ = measure([dict(sl, m=sl["m"].astype(complex)) for sl in slots], nu, g.shape[1])
            for scale in (1.0, 2.0 ** -20, 2.0 ** 20):  # of d and m: a power of 2 is exact
                scaled = [dict(sl, d=sl["d"] * np.float32(scale), m=sl["m"] * np.float32(scale))
                          for sl in slots]
                self.assertEqual(scaled[0]["m"].dtype, np.complex64)
                with self.subTest(nhand=nhand, ndir=ndir, scale=scale):
                    gfit, _ = measure(scaled, nu, g.shape[1])
                    np.testing.assert_allclose(gfit, ref, rtol=1e-6)

    def test_apply(self):
        slots, nu, g = simulate(seed=9, nslot=2)
        m0 = slots[0]["m"].copy()
        bp.apply(slots, g)
        sl = slots[0]
        np.testing.assert_allclose(sl["m"], m0 * (g[:, sl["a1"]] * g[:, sl["a2"]]).T)
        slots, nu, g = simulate(seed=9, nslot=1, nhand=2, ndir=2)
        m0 = slots[0]["m"].copy()
        bp.apply(slots, g)
        np.testing.assert_allclose(slots[0]["m"], m0 * (g[:, slots[0]["a1"]] * g[:, slots[0]["a2"]]).T)


class TestTemplateFile(unittest.TestCase):
    NAMES = ["CS001LBA", "RS106LBA", "DE601LBA", "PL610LBA"]

    def test_npz(self):
        """Stations by name in any order, log-linear in frequency, a missing station gets the median."""
        fnu = np.linspace(40e6, 60e6, 5)
        fant = ["PL610LBA", "CS001LBA", "RS106LBA", "XX999LBA"]  # DE601LBA missing, one extra
        lev = np.array([2.5, 1.0, 0.8, 3.0])
        fg = lev[None, :] * np.exp(0.5 * (fnu[:, None] - 50e6) / 10e6)
        nu = np.linspace(38e6, 62e6, 25)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.bandpass.npz")
            np.savez(path, nu=fnu, ant=np.array(fant), g=fg)
            g, inf = bp.load_template(path, nu, self.NAMES)
            with self.assertRaises(ValueError):
                bp.load_template(path, nu, self.NAMES, intl=2.0)
            with self.assertRaises(ValueError):
                bp.load_template(path, nu, ["DE601LBA"])
        self.assertEqual(inf["kind"], "npz")
        self.assertEqual(inf["missing"], ["DE601LBA"])
        inner = (nu >= 40e6) & (nu <= 60e6)
        self.assertAlmostEqual(inf["beyond"], 1 - inner.mean())
        shape = np.exp(0.5 * (np.clip(nu, 40e6, 60e6) - 50e6) / 10e6)  # held at the ends
        for n, lv in (("CS001LBA", 1.0), ("RS106LBA", 0.8), ("PL610LBA", 2.5)):
            np.testing.assert_allclose(g[:, self.NAMES.index(n)], lv * shape, rtol=1e-12)
        np.testing.assert_allclose(g[:, 2], 1.0 * shape, rtol=1e-12)  # median of 1, 0.8, 2.5

    def test_text(self):
        """One curve for all stations (frequencies in Hz), international stations times intl."""
        fnu = np.array([30e6, 50e6, 70e6])
        fa = np.array([0.2, 1.0, 0.5])
        nu = np.array([40e6, 50e6, 60e6])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bandpass_lba.txt")
            np.savetxt(path, np.c_[fnu, fa], header="Frequency, Amplitude")
            g, inf = bp.load_template(path, nu, self.NAMES, intl=2.0)
            with self.assertRaises(ValueError):  # MHz instead of Hz: no overlap
                np.savetxt(path, np.c_[fnu / 1e6, fa])
                bp.load_template(path, nu, self.NAMES)
            with self.assertRaises(ValueError):
                np.savetxt(path, np.c_[fnu, -fa])
                bp.load_template(path, nu, self.NAMES)
        self.assertEqual((inf["kind"], inf["missing"], inf["beyond"]), ("text", [], 0.0))
        curve = np.exp(np.interp(nu, fnu, np.log(fa)))
        np.testing.assert_allclose(g, curve[:, None] * np.array([1.0, 1.0, 2.0, 2.0])[None, :], rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
