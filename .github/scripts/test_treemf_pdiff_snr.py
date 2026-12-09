"""Tests for the treeMF phase-difference weights (pdiffamp snr, the S/N table, pdifflag)."""
import os
import shutil
import tempfile
import unittest

import numpy as np

from submods.treemf import msio

C = 299792458.0


class TestHelpers(unittest.TestCase):
    def test_pq_conversions(self):
        rng = np.random.default_rng(1)
        v = rng.standard_normal((5, 7, 4)) + 1j * rng.standard_normal((5, 7, 4))
        xx, xy, yx, yy = (v[..., k] for k in range(4))
        rr, ll = msio._pq(v, [9, 10, 11, 12], "rrll")
        np.testing.assert_allclose(rr, 0.5 * (xx - 1j * xy + 1j * yx + yy))
        np.testing.assert_allclose(ll, 0.5 * (xx + 1j * xy - 1j * yx + yy))
        r, rl, lr, l_ = (v[..., k] for k in range(4))
        x, y = msio._pq(v, [5, 6, 7, 8], "xxyy")
        np.testing.assert_allclose(x, 0.5 * (r + rl + lr + l_))
        np.testing.assert_allclose(y, 0.5 * (r - rl - lr + l_))

    def test_vonmises(self):
        k = np.array([0.01, 0.1, 1.0, 5.0])
        a1 = msio.vonmises_a1(k)
        self.assertAlmostEqual(a1[0], 0.005, places=5)          # kappa / 2 at low kappa
        self.assertLess(abs(a1[3] - (1 - 1 / 10 - 1 / 200)), 0.01)  # 1 - 1/(2k) - 1/(8k^2)
        np.testing.assert_allclose(msio.vonmises_kappa(a1[:3]), k[:3], rtol=0.1)
        self.assertEqual(msio.vonmises_kappa(0.0), 0.0)

    def test_lag_partner(self):
        ls = np.array([0, 1, 2, 0, 2])
        bid = np.array([5, 5, 5, 7, 7])
        part = msio._lag_partner(ls, bid, 3)
        # slots 0 and 1 paired; the last slot of an odd interval pairs with the one before it;
        # baseline 7 has no slot 1
        self.assertEqual(part.tolist(), [1, 0, 1, -1, -1])


def make_ms(path, rm, sens, nslot=30, nchan=256, seed=7, amp=1.0, bandpass=10.0):
    """
    A circular-polarisation MS of an unpolarised point source (flux amp) with a differential
    Faraday rotation (RR gets +RM lambda^2, LL -RM lambda^2) and random station phases common to
    both hands. Station p has noise scale sens[p] (correlation noise variance sens[p] sens[q])
    and an uncalibrated bandpass that scales signal and noise alike and varies by a factor
    `bandpass` across the band; WEIGHT_SPECTRUM is the inverse noise variance (it follows the
    bandpass). Returns the per-hand S/N g of each baseline (bandpass-free) and nu.
    """
    from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table
    rng = np.random.default_rng(seed)
    nant = len(rm)
    nu = np.linspace(35e6, 65e6, nchan)
    lam2 = (C / nu) ** 2
    names = [f"CS{k + 1:03d}LBA" for k in range(3)] + [f"DE{k + 601:03d}LBA" for k in range(nant - 3)]
    core = np.array([3826577.1, 461022.9, 5064892.7])
    pos = core + np.vstack([rng.uniform(-2e3, 2e3, (3, 3)), rng.uniform(-300e3, 300e3, (nant - 3, 3))])
    a1, a2 = np.triu_indices(nant, 1)
    nbl = len(a1)
    bp = np.exp(np.log(bandpass) * (0.5 + 0.5 * np.cos(2 * np.pi * (nu[None, :] - 35e6) / 30e6
                                                          + rng.uniform(0, 1, (nant, 1)))))
    ph = rng.uniform(-np.pi, np.pi, (nant, 1)) + 2 * np.pi * rng.uniform(-50e-9, 50e-9, (nant, 1)) * nu
    gain = bp * np.exp(1j * ph)
    beta = rm[:, None] * lam2[None, :]
    rr = amp * gain[a1] * np.conj(gain[a2]) * np.exp(1j * (beta[a1] - beta[a2]))
    ll = amp * gain[a1] * np.conj(gain[a2]) * np.exp(-1j * (beta[a1] - beta[a2]))
    sig2 = (sens[a1] * sens[a2])[:, None] * (bp[a1] * bp[a2]) ** 2  # complex noise variance
    data = np.zeros((nslot, nbl, nchan, 4), complex)
    data[..., 0], data[..., 3] = rr, ll
    data += np.sqrt(sig2 / 2)[None, ..., None] * (rng.standard_normal(data.shape)
                                                   + 1j * rng.standard_normal(data.shape))
    cols = [makearrcoldesc("DATA", 0j, 2, shape=[nchan, 4], valuetype="complex"),
            makearrcoldesc("WEIGHT_SPECTRUM", 0.0, 2, shape=[nchan, 4], valuetype="float")]
    t = default_ms(path, maketabdesc(cols))
    t.addrows(nbl * nslot)
    t.putcol("TIME", np.repeat(5.0e9 + 2.0 * np.arange(nslot), nbl))
    t.putcol("INTERVAL", np.full(nbl * nslot, 2.0))
    t.putcol("ANTENNA1", np.tile(a1, nslot))
    t.putcol("ANTENNA2", np.tile(a2, nslot))
    t.putcol("UVW", np.tile(pos[a1] - pos[a2], (nslot, 1)))
    t.putcol("DATA", data.reshape(-1, nchan, 4).astype(np.complex64))
    t.putcol("FLAG", np.zeros((nbl * nslot, nchan, 4), bool))
    w = np.repeat((1.0 / sig2)[..., None], 4, axis=2)
    t.putcol("WEIGHT_SPECTRUM", np.tile(w, (nslot, 1, 1)).astype(np.float32))
    t.close()
    for sub, col, val in (("ANTENNA", "NAME", names), ("ANTENNA", "POSITION", pos)):
        st = table(f"{path}/{sub}", readonly=False, ack=False)
        if st.nrows() == 0:
            st.addrows(nant)
        st.putcol(col, val)
        st.close()
    for sub, col, val in (("SPECTRAL_WINDOW", "CHAN_FREQ", nu),
                          ("POLARIZATION", "CORR_TYPE", np.array([5, 6, 7, 8], np.int32)),
                          ("FIELD", "PHASE_DIR", np.array([[-1.44, 0.85]]))):
        st = table(f"{path}/{sub}", readonly=False, ack=False)
        st.addrows(1)
        st.putcell(col, 0, val)
        st.close()
    return amp ** 2 / (sens[a1] * sens[a2]), nu


class TestSnr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.ms = os.path.join(cls.tmp, "snr.ms")
        rng = np.random.default_rng(3)
        cls.nant = 10
        cls.rm = np.r_[0.0, 0.0, 0.0, rng.uniform(-0.3, 0.3, cls.nant - 3)]
        # core stations at S/N 1 per visibility and hand; the others 4 to 15 times noisier
        cls.sens = np.r_[1.0, 1.0, 1.0, np.linspace(4.0, 15.0, cls.nant - 3)]
        cls.g, cls.nu = make_ms(cls.ms, cls.rm, cls.sens)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def table(self, nproc=1):
        info = msio.MsInfo(self.ms)
        return msio.SnrTable(info, "DATA", log=lambda *a: None, nproc=nproc)

    def test_table_recovers_snr(self):
        tab = self.table()
        a1, a2 = np.triu_indices(self.nant, 1)
        for k in range(2):
            est = tab.g[k, 0, a1 * self.nant + a2].mean(axis=1)
            strong = self.g > 0.2
            # the bandpass cancels: the measured S/N is the source's
            np.testing.assert_allclose(est[strong], self.g[strong], rtol=0.15)
            # weaker baselines: positive and within a factor 3 (near the detection limit a
            # measured value is selected for an upward fluctuation)
            self.assertTrue(np.all(est > 0))
            self.assertTrue(np.all(np.abs(np.log(est / self.g)) < np.log(3)))

    def test_parallel_equals_serial(self):
        a, b = self.table(1), self.table(2)
        np.testing.assert_allclose(a.g, b.g, rtol=1e-5)
        np.testing.assert_allclose(a.c, b.c, rtol=1e-5)

    def solve(self, amp, extra=()):
        from submods.treemf.DP3_Python_treeMF import main
        h5 = os.path.join(self.tmp, f"rm_{amp}{len(extra)}.h5")
        args = [f"msin={self.ms}", "msin.datacolumn=DATA", "steps=[ddecal]", "ddecal.type=ddecal",
                "ddecal.mode=phaseonly", "ddecal.treemf.model=rm", "ddecal.treemf.tiecore=False",
                "ddecal.treemf.minsnr=0", "ddecal.solint=4", "ddecal.nchan=1", f"ddecal.h5parm={h5}",
                "numthreads=2"] + list(extra)
        if amp != "default":
            args.append(f"ddecal.treemf.pdiffamp={amp}")
        main(args)
        z = np.load(h5 + ".rm.npz")
        return z["rm"] - z["rm"][:, :1]

    def test_snr_default_and_better_than_unit_with_bandpass_weights(self):
        def err(r):  # worst station, median over the solution intervals
            return np.max(np.abs(np.median(r, axis=0) - self.rm))
        r_def, r_snr, r_unit = self.solve("default"), self.solve("snr"), self.solve("unit")
        # snr is the default; not bit-identical: threaded BLAS in the worker processes can change
        # the summation order between two solves (differences ~1e-8 relative seen in CI)
        np.testing.assert_allclose(r_def, r_snr, rtol=1e-6, atol=1e-9)
        # the weight column follows the bandpass, the S/N does not: unit fails on the noisiest
        # stations, snr recovers all
        self.assertLess(err(r_snr), 0.01)
        self.assertGreater(err(r_unit), 0.1)

    def test_defaults(self):
        from submods.treemf.DP3_Python_treeMF import configure

        def amp(**kw):
            kv = {"msin": self.ms, "steps": "[ddecal]", "ddecal.type": "ddecal", "ddecal.mode": "phaseonly",
                  "ddecal.h5parm": "x.h5", "ddecal.treemf.model": "rm"}
            kv.update({f"ddecal.treemf.{k}": v for k, v in kw.items()})
            return configure(kv)["treemf"]["pdiffamp"]
        self.assertEqual(amp(), "snr")
        self.assertEqual(amp(pdiffsource="column"), "unit")   # only the phase-difference column
        self.assertEqual(amp(model="polalign"), "product")
        self.assertEqual(amp(pdiffamp="product"), "product")
        with self.assertRaises(ValueError):
            amp(pdiffamp="snr", pdiffsource="column")
        from facetselfcal.arguments import build_parser
        self.assertEqual(build_parser().parse_args(["x.ms"]).treemfphasediff_amp, "snr")


if __name__ == "__main__":
    unittest.main()
