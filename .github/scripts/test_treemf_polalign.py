"""Tests for the treeMF polalign models (XX conj(YY) phase-difference fit) on synthetic data."""
import os
import shutil
import tempfile
import unittest

import h5py
import numpy as np

from submods.treemf.msio import phasediff

C = 299792458.0
K_TEC = 8.44797245e9


def lin2circ(v):
    """(..., 4) linear correlations -> circular, as submods/polconv.py lin2circ."""
    xx, xy, yx, yy = (v[..., k] for k in range(4))
    return np.stack([0.5 * (xx - 1j * xy + 1j * yx + yy), 0.5 * (xx + 1j * xy + 1j * yx - yy),
                     0.5 * (xx - 1j * xy - 1j * yx - yy), 0.5 * (xx + 1j * xy - 1j * yx + yy)], -1)


def jones(scalar, phi, beta):
    """(nant, nchan, 2, 2): scalar phase x diag(1, exp(i phi)) x rotation(beta)."""
    c, s = np.cos(beta), np.sin(beta)
    rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    p = np.zeros(phi.shape + (2, 2), complex)
    p[..., 0, 0] = 1.0
    p[..., 1, 1] = np.exp(1j * phi)
    return np.exp(1j * scalar)[..., None, None] * (p @ rot)


def corrupt(rng, nant, nu, a1, a2, tau, off, model, psi=None):
    """
    Linear visibilities (nbl, nchan, 4) of an unpolarised source (model (nbl, nchan)) with
    polalign (tau, off per station), random TEC + clock, and random Faraday rotation. psi
    (nant, nchan): an extra Y phase per station (a stand-in for the beam's X/Y phase).
    """
    tec = rng.uniform(-0.5, 0.5, nant)
    clock = rng.uniform(-20e-9, 20e-9, nant)
    rm = rng.uniform(-0.5, 0.5, nant)
    scalar = -K_TEC * tec[:, None] / nu + 2 * np.pi * clock[:, None] * nu
    phi = 2 * np.pi * tau[:, None] * nu + off[:, None] + (0.0 if psi is None else psi)
    beta = rm[:, None] * (C / nu) ** 2
    J = jones(scalar, phi, beta)
    V = J[a1] @ np.conj(np.swapaxes(J[a2], -1, -2)) * model[..., None, None]
    return V.reshape(V.shape[:2] + (4,))


class TestXXYY(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.nant = 6
        self.nu = np.linspace(40e6, 60e6, 32)
        self.a1, self.a2 = np.triu_indices(self.nant, 1)
        self.tau = self.rng.uniform(-3e-9, 3e-9, self.nant)
        self.off = self.rng.uniform(-0.5, 0.5, self.nant)
        model = 1.0 + 0.6 * np.exp(2j * np.pi * self.rng.uniform(0, 1, (len(self.a1), 1))
                                   * self.nu / 50e6)
        self.V = corrupt(self.rng, self.nant, self.nu, self.a1, self.a2, self.tau, self.off, model)
        phi = 2 * np.pi * self.tau[:, None] * self.nu + self.off[:, None]
        # XX conj(YY) carries the X - Y gain phase difference: -(phi_p - phi_q)
        self.expect = np.exp(-1j * (phi[self.a1] - phi[self.a2]))

    def test_linear(self):
        y = phasediff(self.V, [9, 10, 11, 12], amp="unit", source="xxyy")
        self.assertLess(np.abs(y - self.expect).max(), 1e-9)

    def test_circular_converted_back(self):
        y = phasediff(lin2circ(self.V), [5, 6, 7, 8], amp="unit", source="xxyy")
        self.assertLess(np.abs(y - self.expect).max(), 1e-9)

    def test_rrll_unchanged(self):
        # the RR conj(LL) source still gives the same as before for linear and circular input
        y1 = phasediff(self.V, [9, 10, 11, 12], amp="product", source="rrll")
        y2 = phasediff(lin2circ(self.V), [5, 6, 7, 8], amp="product", source="rrll")
        self.assertLess(np.abs(y1 - y2).max(), 1e-9)


def make_ms(path, nant=8, nslot=4, nchan=48, seed=5, sigma=0.1, offsets=True, beam=False):
    """
    With beam, the Y data also carry a smooth per-station phase psi(nu) (a stand-in for the
    beam's X/Y phase difference), and MODEL_DATA holds the source with only that term.
    A small linear-polarisation MS (cross-correlations only) of an unpolarised two-component
    source with polalign, TEC, clock and Faraday rotation. Returns the polalign delays and
    offsets (relative to station 0, which is the most sensitive core station).
    """
    from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table
    rng = np.random.default_rng(seed)
    nu = np.linspace(35e6, 65e6, nchan)
    names = [f"CS{k + 1:03d}LBA" for k in range(3)] + [f"RS{k + 1:03d}LBA" for k in range(nant - 3)]
    core = np.array([3826577.1, 461022.9, 5064892.7])
    pos = core + np.vstack([rng.uniform(-2e3, 2e3, (3, 3)), rng.uniform(-60e3, 60e3, (nant - 3, 3))])
    a1, a2 = np.triu_indices(nant, 1)
    nbl = len(a1)
    tau = rng.uniform(-3e-9, 3e-9, nant)
    off = rng.uniform(-0.4, 0.4, nant) * offsets
    tau[0] = off[0] = 0.0
    psi = 0.4 * np.sin(2 * np.pi * nu[None, :] / 25e6 + rng.uniform(0, 2 * np.pi, (nant, 1))) \
        if beam else None
    cols = [makearrcoldesc("DATA", 0j, 2, shape=[nchan, 4], valuetype="complex"),
            makearrcoldesc("WEIGHT_SPECTRUM", 0.0, 2, shape=[nchan, 4], valuetype="float")]
    if beam:
        cols.append(makearrcoldesc("MODEL_DATA", 0j, 2, shape=[nchan, 4], valuetype="complex"))
    desc = maketabdesc(cols)
    t = default_ms(path, desc)
    t.addrows(nbl * nslot)
    data = np.zeros((nslot, nbl, nchan, 4), complex)
    mdata = np.zeros_like(data)
    phase = 2 * np.pi * rng.uniform(0, 1, (nbl, 1))
    for s in range(nslot):
        model = 1.0 + 0.5 * np.exp(1j * (phase + 0.05 * s) * nu / 50e6)
        data[s] = corrupt(rng, nant, nu, a1, a2, tau, off, model, psi)
        if beam:
            mdata[s, ..., 0] = model
            mdata[s, ..., 3] = model * np.exp(1j * (psi[a1] - psi[a2]))
    data += sigma * (rng.standard_normal(data.shape) + 1j * rng.standard_normal(data.shape))
    t0 = 5.0e9
    t.putcol("TIME", np.repeat(t0 + 2.0 * np.arange(nslot), nbl))
    t.putcol("INTERVAL", np.full(nbl * nslot, 2.0))
    t.putcol("ANTENNA1", np.tile(a1, nslot))
    t.putcol("ANTENNA2", np.tile(a2, nslot))
    t.putcol("UVW", np.tile(pos[a1] - pos[a2], (nslot, 1)))
    t.putcol("DATA", data.reshape(-1, nchan, 4).astype(np.complex64))
    t.putcol("FLAG", np.zeros((nbl * nslot, nchan, 4), bool))
    t.putcol("WEIGHT_SPECTRUM", np.ones((nbl * nslot, nchan, 4), np.float32))
    if beam:
        t.putcol("MODEL_DATA", mdata.reshape(-1, nchan, 4).astype(np.complex64))
    t.close()
    ant = table(path + "/ANTENNA", readonly=False, ack=False)
    ant.addrows(nant)
    ant.putcol("NAME", names)
    ant.putcol("POSITION", pos)
    ant.close()
    spw = table(path + "/SPECTRAL_WINDOW", readonly=False, ack=False)
    spw.addrows(1)
    spw.putcell("CHAN_FREQ", 0, nu)
    spw.close()
    pol = table(path + "/POLARIZATION", readonly=False, ack=False)
    pol.addrows(1)
    pol.putcell("CORR_TYPE", 0, np.array([9, 10, 11, 12], np.int32))
    pol.close()
    fld = table(path + "/FIELD", readonly=False, ack=False)
    fld.addrows(1)
    fld.putcell("PHASE_DIR", 0, np.array([[-1.44, 0.85]]))
    fld.close()
    return nu, tau, off


class TestPolalignSolve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.ms = os.path.join(cls.tmp, "pa.ms")
        cls.nu, cls.tau, cls.off = make_ms(cls.ms)
        cls.ms0 = os.path.join(cls.tmp, "pa0.ms")
        _, cls.tau0, _ = make_ms(cls.ms0, offsets=False)
        cls.msb = os.path.join(cls.tmp, "pab.ms")
        _, cls.taub, cls.offb = make_ms(cls.msb, beam=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_solve(self, model, ms=None, extra=()):
        from submods.treemf.DP3_Python_treeMF import main
        h5 = os.path.join(self.tmp, f"{model}{len(extra)}.h5")
        main([f"msin={ms or self.ms}", "msin.datacolumn=DATA", "steps=[ddecal]", "ddecal.type=ddecal",
              "ddecal.mode=diagonalphase", f"ddecal.treemf.model={model}", "ddecal.solint=0",
              "ddecal.nchan=1", f"ddecal.h5parm={h5}", "numthreads=1"] + list(extra))
        return h5, np.load(h5 + ".polalign.npz")

    def test_polalign_phase(self):
        h5, r = self.run_solve("polalign+phase")
        self.assertEqual(list(r["ant"])[0], "CS001LBA")
        dl, off = r["delay"][0], r["offset"][0]
        # gain phases X - Y = -(polalign phase on Y); the reference is station 0. The errors are
        # noise (Faraday rotation nulls in XX conj(YY)): exact without noise
        self.assertLess(np.abs(dl + self.tau).max(), 0.25e-9)
        self.assertLess(np.abs(np.angle(np.exp(1j * (off + self.off)))).max(), 0.1)
        with h5py.File(h5) as f:
            val = f["sol000/phase000/val"][:]
            self.assertEqual(f["sol000/phase000/pol"][:].tolist(), [b"XX", b"YY"])
        self.assertEqual(val.shape, (1, len(self.nu), len(self.tau), 1, 2))
        self.assertTrue(np.all(val[..., 0] == 0))
        # YY = the polalign phase that corrects Y onto X: here the simulated phi itself
        phi = 2 * np.pi * self.tau[None, :] * self.nu[:, None] + self.off[None, :]
        err = np.angle(np.exp(1j * (val[0, :, :, 0, 1] - phi)))
        self.assertLess(np.abs(err).max(), 0.2)

    def test_polalign_delay_only(self):
        # data without offsets (a delay-only fit cannot absorb them)
        _, r = self.run_solve("polalign", self.ms0)
        self.assertTrue(np.all(r["offset"] == 0))
        self.assertLess(np.abs(r["delay"][0] + self.tau0).max(), 0.25e-9)

    def test_pdiffmodel_removes_beam_phase(self):
        # without the model the beam term ends up in the fit; with it, the polalign alone
        nu = self.nu
        truth = 2 * np.pi * self.taub[None, :] * nu[:, None] + self.offb[None, :]

        def err(r):
            # relative to station 0 (the reference the fit picks among the core stations may differ)
            fit = -(2 * np.pi * r["delay"][0][None, :] * nu[:, None] + r["offset"][0][None, :])
            fit = fit - fit[:, :1]
            return np.sqrt(np.mean(np.angle(np.exp(1j * (fit - truth))) ** 2, axis=0)).max()
        _, r0 = self.run_solve("polalign+phase", self.msb)
        _, r1 = self.run_solve("polalign+phase", self.msb,
                               ["ddecal.modeldatacolumns=[MODEL_DATA]", "ddecal.treemf.pdiffmodel=True"])
        self.assertGreater(err(r0), 0.2)
        self.assertLess(err(r1), 0.1)

    def test_polalignref_coremean(self):
        # same fit, written relative to the core mean (stations 0-2 are CS*): the core delays and
        # offsets average to 0, the differences between stations are unchanged
        h5s, rs = self.run_solve("polalign+phase")
        h5c, rc = self.run_solve("polalign+phase", extra=["ddecal.treemf.polalignref=coremean"])
        core = np.array([a.startswith("CS") for a in rc["ant"]])
        ok = rc["detected"][0] & (rc["weight"][0] > 0)
        self.assertTrue(ok[core].all())
        self.assertLess(abs(np.mean(rc["delay"][0][core])), 1e-15)
        self.assertLess(abs(np.angle(np.mean(np.exp(1j * rc["offset"][0][core])))), 1e-12)
        d = rs["delay"][0] - rc["delay"][0]
        o = np.angle(np.exp(1j * (rs["offset"][0] - rc["offset"][0])))
        self.assertLess(np.ptp(d[ok]), 1e-15)
        self.assertLess(np.ptp(o[ok]), 1e-12)
        # the h5parm follows the npz: YY = -(2 pi tau nu + offset)
        with h5py.File(h5c) as f:
            val = f["sol000/phase000/val"][0, :, :, 0, 1]
        ph = -(2 * np.pi * rc["delay"][0][None, :] * self.nu[:, None] + rc["offset"][0][None, :])
        self.assertLess(np.abs(np.angle(np.exp(1j * (val - ph)))).max(), 1e-5)
        with self.assertRaises(ValueError):
            self.run_solve("polalign+phase", extra=["ddecal.treemf.polalignref=sens"])


def write_fit(fn, names, dl, off, det, nu):
    """A polalign h5parm + .polalign.npz as treeMF writes them (one solution)."""
    from submods.treemf.h5out import write_h5parm_phase
    ph = np.zeros((1, len(nu), len(names), 1, 2))
    ph[0, :, :, 0, 1] = -(2 * np.pi * dl[None, :] * nu[:, None] + off[None, :])
    write_h5parm_phase(fn, names, np.zeros((len(names), 3)), list(range(len(names))), ["[MODEL_DATA]"],
                       [[0.0, 0.0]], [1.0], nu, ph, np.ones(ph.shape, np.float32), "", pols=["XX", "YY"])
    np.savez(fn + ".polalign.npz", times=np.array([1.0]), ant=np.array(names), delay=dl[None, :],
             offset=off[None, :], weight=np.ones((1, len(names))), detected=np.asarray(det)[None, :])


class TestPolalignMerge(unittest.TestCase):
    """polalign_merge: core stations from the raw fit, the others from the phased-up fit, on the
    core-mean reference, whichever reference the core-station corrections before the phase-up had."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_merge(self):
        from submods.treemf.polalign_merge import main
        rng = np.random.default_rng(3)
        nu = np.linspace(30e6, 70e6, 40)
        names = ["CS001LBA", "CS002LBA", "CS003LBA", "RS001LBA", "RS002LBA", "DE601LBA", "DE602LBA"]
        tau = rng.uniform(-3e-9, 3e-9, len(names))       # true X - Y gain phases (npz convention)
        off = rng.uniform(-0.3, 0.3, len(names))
        cs = np.array([n.startswith("CS") for n in names])
        cmean = lambda x: np.angle(np.mean(np.exp(1j * x)))  # noqa: E731  (offsets: circular mean)
        tcm, ocm = tau[cs].mean(), cmean(off[cs])
        # raw fit: reference CS002, DE601/DE602 not detected
        r_t, r_o = tau - tau[1], off - off[1]
        det_raw = np.array([True] * 5 + [False, False])
        r_t[~det_raw], r_o[~det_raw] = 0, 0
        core = os.path.join(self.tmp, "core.h5")
        write_fit(core, names, r_t, r_o, det_raw, nu)
        pnames = ["ST001", "RS001LBA", "RS002LBA", "DE601LBA", "DE602LBA"]
        pidx = [names.index(n) for n in pnames[1:]]
        for case in ("station", "coremean"):
            if case == "station":       # the raw fit applied as is: ST001 = the reference CS002
                applied, st_t, st_o = core, tau[1], off[1]
            else:                       # written relative to the core mean: ST001 = the core mean
                applied = os.path.join(self.tmp, "cm.h5")
                write_fit(applied, names, r_t - r_t[cs].mean(), r_o - cmean(r_o[cs]), det_raw, nu)
                st_t, st_o = tcm, ocm
            # phased-up fit, reference RS001 (not ST001), DE602 not detected
            p_t = np.r_[st_t, tau[pidx]] - tau[3]
            p_o = np.r_[st_o, off[pidx]] - off[3]
            det_p = np.array([True, True, True, True, False])
            p_t[~det_p], p_o[~det_p] = 0, 0
            phased = os.path.join(self.tmp, f"phased_{case}.h5")
            write_fit(phased, pnames, p_t, p_o, det_p, nu)
            out = os.path.join(self.tmp, f"merged_{case}.h5")
            main(["--core", core, "--phased", phased, "--applied", applied, "-o", out])
            r = np.load(out + ".polalign.npz")
            self.assertEqual(list(r["ant"]), names)
            self.assertEqual(list(r["source"]), ["core"] * 3 + ["phased"] * 3 + ["none"])
            ok = r["source"] != "none"
            np.testing.assert_allclose(r["delay"][0][ok], (tau - tcm)[ok], atol=1e-18)
            np.testing.assert_allclose(r["offset"][0][ok], (off - ocm)[ok], atol=1e-12)
            self.assertEqual(r["delay"][0][~ok].tolist(), [0.0])
            with h5py.File(out) as f:
                val = f["sol000/phase000/val"][0, :, :, 0, 1]
                self.assertTrue(np.all(f["sol000/phase000/val"][..., 0] == 0))
            ph = -(2 * np.pi * r["delay"][0][None, :] * nu[:, None] + r["offset"][0][None, :])
            self.assertLess(np.abs(np.angle(np.exp(1j * (val - ph)))).max(), 1e-9)

    def test_fallback_to_core(self):
        # a station the phased-up fit did not detect takes the raw fit (relative to the core mean)
        from submods.treemf.polalign_merge import main
        nu = np.linspace(30e6, 70e6, 20)
        names = ["CS001LBA", "CS002LBA", "RS001LBA"]
        core = os.path.join(self.tmp, "core.h5")
        write_fit(core, names, np.array([0.0, 2e-9, 1e-9]), np.array([0.0, 0.2, 0.1]), [True] * 3, nu)
        phased = os.path.join(self.tmp, "phased.h5")
        write_fit(phased, ["ST001", "RS001LBA"], np.zeros(2), np.zeros(2), [True, False], nu)
        out = os.path.join(self.tmp, "merged.h5")
        main(["--core", core, "--phased", phased, "-o", out])
        r = np.load(out + ".polalign.npz")
        self.assertEqual(list(r["source"]), ["core", "core", "core (fallback)"])
        np.testing.assert_allclose(r["delay"][0], [-1e-9, 1e-9, 0.0], atol=1e-18)
        np.testing.assert_allclose(r["offset"][0], [-0.1, 0.1, 0.0], atol=1e-12)

    def test_pooled_fits(self):
        # several fits (time chunks) per input: median delay, circular mean phase at the band centre
        from submods.treemf.polalign_merge import main
        nu = np.linspace(30e6, 70e6, 20)
        nu_c = nu.mean()
        names = ["CS001LBA", "CS002LBA", "RS001LBA"]
        tau, off = np.array([0.0, 2e-9, 1e-9]), np.array([0.0, 0.2, 0.1])
        cores, phased = [], []
        for i, dd in enumerate((-1e-9, 0.0, 2e-9)):    # delay errors along the delay-offset ridge
            d = np.where(np.arange(3) == 2, dd, 0.0)
            fn = os.path.join(self.tmp, f"core{i}.h5")
            write_fit(fn, names, tau + d, off - 2 * np.pi * nu_c * d, [True] * 3, nu)
            cores.append(fn)
            fn = os.path.join(self.tmp, f"phased{i}.h5")
            pn = ["ST001", "RS001LBA", "DE601LBA"] if i else ["ST001", "RS001LBA"]   # DE601 only in 2
            pd = np.array([0.0, 0.5e-9 + dd, 3e-9])[:len(pn)]
            po = np.array([0.0, 0.05 - 2 * np.pi * nu_c * dd, 0.3])[:len(pn)]
            write_fit(fn, pn, pd, po, [True] * len(pn), nu)
            phased.append(fn)
        out = os.path.join(self.tmp, "merged.h5")
        main(["--core"] + cores + ["--phased"] + phased + ["-o", out])
        r = np.load(out + ".polalign.npz")
        self.assertEqual(list(r["ant"]), names + ["DE601LBA"])
        self.assertEqual(list(r["source"]), ["core", "core", "phased", "phased"])
        # core mean (1 ns, 0.1 rad) removed; RS001 from the phased fits, pooled to its truth
        np.testing.assert_allclose(r["delay"][0], [-1e-9, 1e-9, 0.5e-9 - 1e-9, 3e-9 - 1e-9], atol=1e-18)
        np.testing.assert_allclose(r["offset"][0], [-0.1, 0.1, 0.05 - 0.1, 0.3 - 0.1], atol=1e-9)
        # one file in a list = the single-file result
        out1, out2 = os.path.join(self.tmp, "m1.h5"), os.path.join(self.tmp, "m2.h5")
        main(["--core", cores[1], "--phased", phased[1], "-o", out1])
        main(["--core", cores[1], "--phased", phased[1], "--applied", cores[1], "-o", out2])
        np.testing.assert_array_equal(np.load(out1 + ".polalign.npz")["delay"],
                                      np.load(out2 + ".polalign.npz")["delay"])

    def test_dutch_core_fit(self):
        # the raw fit on a Dutch-only copy: the international stations come from the phased-up fit
        from submods.treemf.polalign_merge import main
        nu = np.linspace(30e6, 70e6, 20)
        core = os.path.join(self.tmp, "core.h5")
        write_fit(core, ["CS001LBA", "CS002LBA", "RS001LBA"], np.array([0.0, 2e-9, 1e-9]),
                  np.zeros(3), [True] * 3, nu)
        phased = os.path.join(self.tmp, "phased.h5")
        write_fit(phased, ["ST001", "RS001LBA", "DE601LBA", "DE602LBA"], np.array([0.0, 0.0, 3e-9, 0.0]),
                  np.zeros(4), [True, True, True, False], nu)
        out = os.path.join(self.tmp, "merged.h5")
        main(["--core", core, "--phased", phased, "-o", out])
        r = np.load(out + ".polalign.npz")
        self.assertEqual(list(r["ant"]), ["CS001LBA", "CS002LBA", "RS001LBA", "DE601LBA", "DE602LBA"])
        self.assertEqual(list(r["source"]), ["core", "core", "phased", "phased", "none"])
        # the applied core-station solutions (= --core) have core mean 1 ns: ST001 sits 1 ns off it
        np.testing.assert_allclose(r["delay"][0], [-1e-9, 1e-9, -1e-9, 2e-9, 0.0], atol=1e-18)
        with h5py.File(out) as f:
            self.assertEqual([a.decode() for a in f["sol000/phase000/ant"][:]], list(r["ant"]))
            self.assertEqual(len(f["sol000/antenna"]), 5)


if __name__ == "__main__":
    unittest.main()
