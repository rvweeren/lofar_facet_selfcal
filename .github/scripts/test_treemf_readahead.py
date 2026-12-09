"""Tests for the treeMF MS reader (msio.read_main, read_model, read_slots) and the read-ahead of
the MS columns (feed.SlotFeed, treemf.readahead)."""
import contextlib
import io
import os
import shutil
import tempfile
import unittest

import numpy as np

from submods.treemf import feed, msio

C = 299792458.0
K_TEC = 8.44797245e9


def make_ms(path, nant=8, nslot=24, nchan=48, seed=5):
    """
    A linear-polarisation MS of two point sources (model columns MODEL_A, MODEL_B) seen through a
    TEC per station and direction, with noise, some flags and a few non-finite samples. Returns
    the TEC (nant, 2) relative to station 0.
    """
    from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table
    rng = np.random.default_rng(seed)
    nu = np.linspace(120e6, 168e6, nchan)
    names = [f"CS{k + 1:03d}HBA0" for k in range(3)] + [f"RS{k + 106:03d}HBA" for k in range(nant - 3)]
    core = np.array([3826577.1, 461022.9, 5064892.7])
    pos = core + np.vstack([rng.uniform(-2e3, 2e3, (3, 3)), rng.uniform(-60e3, 60e3, (nant - 3, 3))])
    a1, a2 = np.triu_indices(nant, 1)
    nbl = len(a1)
    uvw = pos[a1] - pos[a2]
    tec = np.zeros((nant, 2))
    tec[3:] = rng.uniform(-0.05, 0.05, (nant - 3, 2))
    data = np.zeros((nbl, nchan), complex)
    models = []
    for d, (lm, flux) in enumerate((((2e-4, -1e-4), 3.0), ((-3e-4, 2e-4), 2.0))):
        m = flux * np.exp(2j * np.pi * (uvw[:, 0:1] * lm[0] + uvw[:, 1:2] * lm[1]) * nu[None, :] / C)
        g = np.exp(-1j * K_TEC * tec[:, d:d + 1] / nu[None, :])
        data += g[a1] * np.conj(g[a2]) * m
        models.append(m)
    vis = np.zeros((nslot, nbl, nchan, 4), complex)
    vis[..., 0] = vis[..., 3] = data
    vis += 0.3 * (rng.standard_normal(vis.shape) + 1j * rng.standard_normal(vis.shape))
    vis[2, 5, 7, 0] = np.nan
    flag = np.zeros((nslot, nbl, nchan, 4), bool)
    flag[:, :, 11] = True
    flag[3, 4, 20:24, 3] = True
    wgt = rng.uniform(0.5, 1.5, (nslot, nbl, nchan, 4))
    cols = [makearrcoldesc(name, 0j, 2, shape=[nchan, 4], valuetype="complex")
            for name in ("DATA", "MODEL_A", "MODEL_B")]
    cols.append(makearrcoldesc("WEIGHT_SPECTRUM", 0.0, 2, shape=[nchan, 4], valuetype="float"))
    t = default_ms(path, maketabdesc(cols))
    n = nbl * nslot
    t.addrows(n)
    t.putcol("TIME", np.repeat(5.0e9 + 8.0 * np.arange(nslot), nbl))
    t.putcol("INTERVAL", np.full(n, 8.0))
    t.putcol("ANTENNA1", np.tile(a1, nslot))
    t.putcol("ANTENNA2", np.tile(a2, nslot))
    t.putcol("UVW", np.tile(uvw, (nslot, 1)))
    t.putcol("DATA", vis.reshape(n, nchan, 4).astype(np.complex64))
    t.putcol("FLAG", flag.reshape(n, nchan, 4))
    t.putcol("WEIGHT_SPECTRUM", wgt.reshape(n, nchan, 4).astype(np.float32))
    for name, m in zip(("MODEL_A", "MODEL_B"), models):
        mm = np.zeros((nslot, nbl, nchan, 4), np.complex64)
        mm[..., 0] = mm[..., 3] = m
        if name == "MODEL_B":
            mm[6, 2, 30, 3] = np.inf
        t.putcol(name, mm.reshape(n, nchan, 4))
    t.close()
    for sub, col, val in (("ANTENNA", "NAME", names), ("ANTENNA", "POSITION", pos)):
        st = table(f"{path}/{sub}", readonly=False, ack=False)
        if st.nrows() == 0:
            st.addrows(nant)
        st.putcol(col, val)
        st.close()
    for sub, col, val in (("SPECTRAL_WINDOW", "CHAN_FREQ", nu),
                          ("POLARIZATION", "CORR_TYPE", np.array([9, 10, 11, 12], np.int32)),
                          ("FIELD", "PHASE_DIR", np.array([[4.7, 1.14]]))):
        st = table(f"{path}/{sub}", readonly=False, ack=False)
        st.addrows(1)
        st.putcell(col, 0, val)
        st.close()
    return tec


class TestReadAhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.ms = os.path.join(cls.tmp, "dd.ms")
        cls.tec = make_ms(cls.ms)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_read_slots_against_the_columns(self):
        """d, m and w of read_slots from the columns themselves (datause=single semantics)."""
        from casacore.tables import table
        info = msio.MsInfo(self.ms)
        self.assertTrue(info.sorted)
        self.assertIn("MODEL_A", info.stman)
        cols = ["MODEL_A", "MODEL_B"]
        slots = msio.read_slots(info, 4, 8, "DATA", cols, "WEIGHT_SPECTRUM", uvlmin=300.0)
        t = table(self.ms, ack=False)
        rows = info.rows(4, 8)
        sel = t.selectrows(rows)
        data, flag, w4 = sel.getcol("DATA"), sel.getcol("FLAG"), sel.getcol("WEIGHT_SPECTRUM")
        model = np.stack([sel.getcol(c) for c in cols])
        uvw, slot = sel.getcol("UVW"), info.slot[rows]
        t.close()
        bad = flag.any(axis=2) | ~np.isfinite(data).all(axis=2) | ~np.isfinite(model).all(axis=(0, 3))
        w = np.where(bad, 0.0, w4[..., 0] + w4[..., 3])
        uvl = np.hypot(uvw[:, 0], uvw[:, 1])[:, None] * info.nu[None, :] / C
        w[~(uvl >= 300.0)] = 0.0
        ok = w > 0
        self.assertTrue(0 < ok.sum() < ok.size)
        d = np.where(ok, 0.5 * (data[..., 0] + data[..., 3]), 0) * np.sqrt(w)
        m = np.where(ok, 0.5 * (model[..., 0] + model[..., 3]), 0) * np.sqrt(w)
        for k, sl in enumerate(slots):
            r = slot == 4 + k
            np.testing.assert_allclose(sl["w"], w[r], rtol=1e-6)
            np.testing.assert_allclose(sl["d"], d[r], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(sl["m"], m[:, r], rtol=1e-5, atol=1e-6)

    def test_raw_columns_give_the_same_slots(self):
        """read_slots on columns handed to it (raw) equals its own read, reduced and not."""
        info = msio.MsInfo(self.ms)
        cols = ["MODEL_A", "MODEL_B"]
        rows = info.rows(8, 12)
        for fr in (False, True):
            reduce = msio.raw_reduced(None, fr)
            raw = msio.read_raw(info, rows, "DATA", cols, "WEIGHT_SPECTRUM", reduce)
            for fl, part in [(msio.main_fields(info, reduce), raw)] + [
                    (msio.model_fields(info, reduce), mr) for mr in raw["models"]]:
                for name, dt, sh in fl:  # the shapes and types the read-ahead ring is built for
                    self.assertEqual(part[name].dtype, np.dtype(dt), name)
                    self.assertEqual(part[name].shape, (len(rows),) + tuple(sh), name)
            a = msio.read_slots(info, 8, 12, "DATA", cols, "WEIGHT_SPECTRUM", fr=fr)
            b = msio.read_slots(info, 8, 12, "DATA", cols, "WEIGHT_SPECTRUM", fr=fr, raw=raw)
            for sa, sb in zip(a, b):
                for key in ("a1", "a2", "d", "m", "w"):
                    np.testing.assert_array_equal(sa[key], sb[key])

    def run_driver(self, args, patch=None, fresh=True):
        """
        The driver with args; returns its log. fresh: every interval in a process of its own, also
        without the read-ahead (as for intervals that need much memory), so that the solutions
        with and without the read-ahead can be compared bit for bit: a process that solves several
        intervals gives solutions that differ in the last digits.
        """
        from submods.treemf import DP3_Python_treeMF as drv
        orig, limit = feed.read_model, drv.MEM_FRESH_BYTES
        if patch is not None:
            feed.read_model = patch
        if fresh:
            drv.MEM_FRESH_BYTES = 0
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                drv.main(args)
        finally:
            feed.read_model, drv.MEM_FRESH_BYTES = orig, limit
            drv.G.clear()
        return out.getvalue()

    def solve(self, tag, extra=(), patch=None, fresh=True):
        """A two-direction solve; returns (tec, phase, weight, log)."""
        import h5py
        h5 = os.path.join(self.tmp, f"{tag}.h5")
        args = [f"msin={self.ms}", "msin.datacolumn=DATA", "steps=[ddecal]", "ddecal.type=ddecal",
                "ddecal.mode=tec+phase+delay", "ddecal.modeldatacolumns=[MODEL_A,MODEL_B]",
                "ddecal.solint=4", "ddecal.solutions_per_direction=[2,2]", "ddecal.nchan=1",
                "ddecal.treemf.model=tec+phase", "ddecal.treemf.tecmax=0.5", f"ddecal.h5parm={h5}",
                "numthreads=3"] + list(extra)
        log = self.run_driver(args, patch, fresh)
        with h5py.File(h5, "r") as f:
            ss = f["sol000"]
            return ss["tec000/val"][:], ss["phase000/val"][:], ss["tec000/weight"][:], log

    def test_solutions_do_not_depend_on_the_read_ahead(self):
        tec_d, ph_d, w_d, log_d = self.solve("direct", ["ddecal.treemf.readahead=False"])
        tec_f, ph_f, w_f, log_f = self.solve("feed", ["ddecal.treemf.readahead=True"])
        tec_a, _, _, log_a = self.solve("auto", fresh=False)
        self.assertNotIn("read-ahead (solve)", log_d)
        self.assertIn("read-ahead (solve): 3 reader processes", log_f)
        self.assertNotIn("read-ahead (solve)", log_a)  # auto: no column without random access
        np.testing.assert_array_equal(w_d, w_f)
        np.testing.assert_array_equal(tec_f, tec_d)
        np.testing.assert_array_equal(ph_f, ph_d)
        # worker processes that solve several intervals each: the same to the solver's precision
        np.testing.assert_allclose(tec_a, tec_d, rtol=0, atol=1e-5)
        # and the solve itself is right: the TEC of the remote stations in both directions
        est = np.median(tec_f[..., 0], axis=0) if tec_f.ndim == 4 else np.median(tec_f, axis=0)
        np.testing.assert_allclose(est[3:], self.tec[3:], atol=5e-3)

    def test_table_of_the_parent_is_closed_before_the_worker_processes(self):
        """A process that has read the MS itself closes its table before it starts processes that
        read the MS: they would otherwise get that table, with file positions they all share."""
        info = msio.MsInfo(self.ms)
        msio.read_slots(info, 0, 4, "DATA", ["MODEL_A", "MODEL_B"], "WEIGHT_SPECTRUM")
        self.assertIn((os.getpid(), self.ms), msio._TABLES)
        tec_p, _, _, _ = self.solve("parent", ["ddecal.treemf.readahead=False"])
        self.assertNotIn((os.getpid(), self.ms), msio._TABLES)
        tec_d, _, _, _ = self.solve("direct3", ["ddecal.treemf.readahead=False"])
        np.testing.assert_array_equal(tec_p, tec_d)

    def test_reader_failure_falls_back(self):
        calls = [0]
        orig = feed.read_model

        def failing(sel, r0, nr, info, column, reduce):
            if column == "MODEL_B":
                calls[0] += 1
                if calls[0] == 3:
                    raise RuntimeError("test: reader failure")
            return orig(sel, r0, nr, info, column, reduce)

        tec_d, _, w_d, _ = self.solve("direct2", ["ddecal.treemf.readahead=False"])
        tec_f, _, w_f, log = self.solve("failing", ["ddecal.treemf.readahead=True"], patch=failing)
        self.assertIn("WARNING: read-ahead of the MS columns failed", log)
        self.assertIn("test: reader failure", log)
        np.testing.assert_array_equal(w_d, w_f)
        np.testing.assert_array_equal(tec_f, tec_d)

    def test_several_passes_and_single_direction(self):
        """One direction with the delay track (two passes, the first in order with chunks of two
        intervals), with and without the read-ahead."""
        import h5py
        res = []
        for tag, ra in (("t_off", "False"), ("t_on", "True")):
            h5 = os.path.join(self.tmp, f"{tag}.h5")
            log = self.run_driver([
                f"msin={self.ms}", "msin.datacolumn=DATA", "steps=[ddecal]", "ddecal.type=ddecal",
                "ddecal.mode=tec+phase+delay", "ddecal.modeldatacolumns=[MODEL_A]", "ddecal.solint=4",
                "ddecal.solutions_per_direction=[1]", "ddecal.nchan=1", "ddecal.treemf.tecmax=0.5",
                "ddecal.treemf.delaycentre=track", "ddecal.treemf.delaytrack_search=100",
                f"ddecal.treemf.readahead={ra}", f"ddecal.h5parm={h5}", "numthreads=2"])
            with h5py.File(h5, "r") as f:
                res.append((f["sol000/tec000/val"][:], f["sol000/delay000/val"][:], log))
        self.assertIn("read-ahead (delay track)", res[1][2])
        self.assertIn("read-ahead (solve)", res[1][2])
        self.assertNotIn("read-ahead", res[0][2])
        np.testing.assert_array_equal(res[1][0], res[0][0])
        np.testing.assert_array_equal(res[1][1], res[0][1])


if __name__ == "__main__":
    unittest.main()
