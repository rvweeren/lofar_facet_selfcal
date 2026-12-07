"""Merging h5parms with a rotationmeasure soltab (h5_merger.split_rotation, is_scalar_array_for_wsclean),
and the direction fill and time concatenation of facet solutions with a rotation."""
import os
import tempfile
import unittest

import numpy as np
import tables

from submods.h5_helpers.h5_info import is_scalar_array_for_wsclean
from submods.h5_helpers.multidir_merge import fill_skipped_directions
from submods.h5_merger import merge_h5
from submods.ms_operations import concat_h5_time
from submods.treemf.h5out import add_rotationmeasure, write_h5parm, write_h5parm_phase

C = 299792458.0
K_TEC = 8.44797245e9
NAMES = ["CS001HBA0", "CS002HBA0", "RS106HBA", "DE601HBA"]
POS = np.array([[3826896.0, 460979.0, 5064658.0], [3826577.0, 461022.0, 5064892.0],
                [3829205.0, 469142.0, 5062181.0], [4034038.0, 487026.0, 4900280.0]])
FREQS = np.linspace(40e6, 70e6, 12)
TIMES = 4.9e9 + 16.0 * np.arange(3)
DIRS = ["[MODEL_DATA]"]
RADEC = [[2.4, 0.9]]


def jones(fn):
    """Merged solutions as complex (time, freq, ant, pol), weights and pol labels."""
    with tables.open_file(fn) as H:
        ph, am = H.root.sol000.phase000, H.root.sol000.amplitude000
        assert ph.val.attrs["AXES"].decode() == "time,freq,ant,dir,pol"
        J = am.val[:, :, :, 0, :] * np.exp(1j * ph.val[:, :, :, 0, :])
        return J, ph.weight[:, :, :, 0, :], [p.decode() for p in ph.pol[:]], ph.freq[:]


class TestRotationMerge(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        rng = np.random.default_rng(5)
        n, nf, na = len(TIMES), len(FREQS), len(NAMES)
        self.phase = rng.uniform(-np.pi, np.pi, (n, nf, na, 1))
        self.rm = rng.uniform(-0.05, 0.05, (n, na, 1))
        self.wrm = np.ones((n, na, 1))
        self.wrm[1, 2, 0] = 0.0  # one flagged RM solution
        # treemf --treemf-fr layout: per-channel scalar phase000 + rotationmeasure000 (time,ant,dir)
        self.fr = os.path.join(self.dir, "fr.h5")
        write_h5parm_phase(self.fr, NAMES, POS, list(range(na)), DIRS, RADEC, TIMES, FREQS, self.phase,
                           np.ones_like(self.phase), "")
        add_rotationmeasure(self.fr, NAMES, list(range(na)), DIRS, TIMES, float(FREQS.mean()), self.rm,
                            self.wrm, "")

    def tearDown(self):
        self.tmp.cleanup()

    def expected(self, scalar_phase, freqs=FREQS):
        th = self.rm[:, None, :, 0] * (C / freqs[None, :, None]) ** 2  # (time, freq, ant)
        R = np.stack([np.cos(th), -np.sin(th), np.sin(th), np.cos(th)], axis=-1)
        return np.exp(1j * scalar_phase)[..., None] * R

    def test_rotation_is_not_scalar(self):
        self.assertFalse(is_scalar_array_for_wsclean([self.fr]))
        ph = os.path.join(self.dir, "ph.h5")
        write_h5parm_phase(ph, NAMES, POS, list(range(len(NAMES))), DIRS, RADEC, TIMES, FREQS, self.phase,
                           np.ones_like(self.phase), "")
        self.assertTrue(is_scalar_array_for_wsclean([ph]))

    def test_fulljones_per_channel_with_flags(self):
        out = os.path.join(self.dir, "merged.h5")
        merge_h5(h5_out=out, h5_tables=[self.fr], convert_tec=True, merge_all_in_one=True,
                 propagate_weights=True, single_pol=is_scalar_array_for_wsclean([self.fr]))
        J, w, pols, f = jones(out)
        self.assertEqual(pols, ["XX", "XY", "YX", "YY"])
        np.testing.assert_allclose(f, FREQS)
        # the rotation angle RM lambda^2 per channel (rotationmeasure000 has no freq axis)
        np.testing.assert_allclose(J, self.expected(self.phase[..., 0]), atol=1e-6)
        self.assertFalse(is_scalar_array_for_wsclean([out]))
        # the flagged RM solution is flagged on all channels and correlations, nothing else
        self.assertTrue(np.all(w[1, :, 2, :] == 0))
        self.assertEqual(int((w == 0).sum()), len(FREQS) * 4)

    def test_rotation_several_directions(self):
        """Every direction of a multi-direction rotation table gets its own rotation (also a zero one)."""
        n, nf, na = len(TIMES), len(FREQS), len(NAMES)
        rng = np.random.default_rng(10)
        dirs, radec = ["[MODEL_DATA_DIR00]", "[MODEL_DATA_DIR01]"], [[2.4, 0.9], [2.41, 0.9]]
        phase = rng.uniform(-np.pi, np.pi, (n, nf, na, 2))
        rm = np.stack([rng.uniform(-0.05, 0.05, (n, na)), np.zeros((n, na))], axis=-1)
        fn = os.path.join(self.dir, "fr2.h5")
        write_h5parm_phase(fn, NAMES, POS, list(range(na)), dirs, radec, TIMES, FREQS, phase, np.ones_like(phase), "")
        add_rotationmeasure(fn, NAMES, list(range(na)), dirs, TIMES, float(FREQS.mean()), rm, np.ones_like(rm), "")
        out = os.path.join(self.dir, "merged2.h5")
        merge_h5(h5_out=out, h5_tables=[fn], convert_tec=True, merge_all_in_one=False, propagate_weights=True,
                 single_pol=False)
        with tables.open_file(out) as H:
            ph, am = H.root.sol000.phase000, H.root.sol000.amplitude000
            self.assertEqual(ph.val.attrs["AXES"].decode(), "time,freq,ant,dir,pol")
            J = am.val[:] * np.exp(1j * ph.val[:])
        for d in range(2):
            th = rm[:, None, :, d] * (C / FREQS[None, :, None]) ** 2
            R = np.stack([np.cos(th), -np.sin(th), np.sin(th), np.cos(th)], axis=-1)
            np.testing.assert_allclose(J[:, :, :, d, :], np.exp(1j * phase[..., d])[..., None] * R, atol=1e-6,
                                       err_msg="dir %d" % d)

    def test_tec_delay_next_to_rotation_counted_once(self):
        """tec000/delay000 in the same h5parm as the rotation: their phase enters once."""
        n, na = len(TIMES), len(NAMES)
        rng = np.random.default_rng(6)
        tec = rng.uniform(-0.1, 0.1, (n, na, 1))
        off = rng.uniform(-1, 1, (n, na, 1))
        dl = rng.uniform(-5e-9, 5e-9, (n, na, 1))
        combo = os.path.join(self.dir, "combo.h5")
        write_h5parm(combo, NAMES, POS, list(range(na)), DIRS, RADEC, TIMES, float(FREQS.mean()), tec, off, dl,
                     np.ones_like(tec), "")
        add_rotationmeasure(combo, NAMES, list(range(na)), DIRS, TIMES, float(FREQS.mean()), self.rm,
                            np.ones_like(self.rm), "")
        zero = os.path.join(self.dir, "zero.h5")  # supplies the channel axis
        z = np.zeros((n, len(FREQS), na, 1))
        write_h5parm_phase(zero, NAMES, POS, list(range(na)), DIRS, RADEC, TIMES, FREQS, z, z + 1, "")
        out = os.path.join(self.dir, "merged.h5")
        merge_h5(h5_out=out, h5_tables=[combo, zero], convert_tec=True, merge_all_in_one=True,
                 propagate_weights=True, single_pol=False)
        J, _, _, f = jones(out)  # without an MS the merged channels include tec000's frequency
        nu = f[None, :, None]
        scal = -K_TEC * tec[:, None, :, 0] / nu + off[:, None, :, 0] + 2 * np.pi * dl[:, None, :, 0] * nu
        # all four terms: the TEC, offset and delay phase once (not twice), times the rotation
        np.testing.assert_allclose(J, self.expected(scal, f), atol=1e-6)

    def _tec_delay_h5(self, name, seed, with_phase):
        n, na = len(TIMES), len(NAMES)
        rng = np.random.default_rng(seed)
        tec = rng.uniform(-0.1, 0.1, (n, na, 1))
        off = rng.uniform(-1, 1, (n, na, 1)) if with_phase else np.zeros((n, na, 1))
        dl = rng.uniform(-5e-9, 5e-9, (n, na, 1))
        fn = os.path.join(self.dir, name)
        write_h5parm(fn, NAMES, POS, list(range(na)), DIRS, RADEC, TIMES, float(FREQS.mean()), tec, off, dl,
                     np.ones_like(tec), "")
        if not with_phase:
            with tables.open_file(fn, "a") as H:
                H.remove_node("/sol000/phase000", recursive=True)
        nu = FREQS[None, :, None]
        return -K_TEC * tec[:, None, :, 0] / nu + off[:, None, :, 0] + 2 * np.pi * dl[:, None, :, 0] * nu

    def test_tec_delay_table_before_and_after_rotation(self):
        """A scalar tec/delay h5parm before or after the full-Jones one multiplies all four terms."""
        for seed, order in ((7, "before"), (8, "after")):
            scal = self._tec_delay_h5("td.h5", seed, with_phase=True)
            out = os.path.join(self.dir, "merged_" + order + ".h5")
            tabs = [os.path.join(self.dir, "td.h5"), self.fr]
            merge_h5(h5_out=out, h5_tables=tabs if order == "before" else tabs[::-1], ms_files=None,
                     h5_time_freq=self.fr, convert_tec=True, merge_all_in_one=True, propagate_weights=True,
                     single_pol=False)
            J, _, _, f = jones(out)
            np.testing.assert_allclose(f, FREQS)
            np.testing.assert_allclose(J, self.expected(self.phase[..., 0] + scal), atol=1e-6, err_msg=order)

    def test_tec_delay_without_phase000(self):
        """tec000 + delay000 without phase000: both enter the merged phase."""
        scal = self._tec_delay_h5("td_nophase.h5", 9, with_phase=False)
        out = os.path.join(self.dir, "merged_np.h5")
        merge_h5(h5_out=out, h5_tables=[os.path.join(self.dir, "td_nophase.h5")], h5_time_freq=self.fr,
                 convert_tec=True, merge_all_in_one=True, propagate_weights=True, single_pol=True)
        with tables.open_file(out) as H:
            ph = H.root.sol000.phase000
            axes = ph.val.attrs["AXES"].decode().split(",")
            v = np.moveaxis(ph.val[:], [axes.index(a) for a in ("time", "freq", "ant")], [0, 1, 2])
            v = v.reshape(v.shape[:3] + (-1,))[..., 0]
        np.testing.assert_allclose(np.angle(np.exp(1j * (v - scal))), 0, atol=1e-6)


class TestFacetSolutions(unittest.TestCase):
    """Facet (several directions) solutions with a rotation: direction fill, time concat, merger guard."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.rng = np.random.default_rng(12)

    def tearDown(self):
        self.tmp.cleanup()

    def _fr(self, fn, dirs, radec, times=TIMES):
        n, nf, na = len(times), len(FREQS), len(NAMES)
        ph = self.rng.uniform(-np.pi, np.pi, (n, nf, na, len(dirs)))
        rm = self.rng.uniform(-0.05, 0.05, (n, na, len(dirs)))
        w = np.ones_like(rm)
        w[0, 1, -1] = 0.0
        write_h5parm_phase(fn, NAMES, POS, list(range(na)), dirs, radec, times, FREQS, ph, np.ones_like(ph), "")
        add_rotationmeasure(fn, NAMES, list(range(na)), dirs, times, float(FREQS.mean()), rm, w, "")
        return ph, rm, w

    def test_fill_skipped_directions(self):
        """Skipped directions get the closest solved one; soltabs, axes and weights are kept."""
        alldirs = np.array([[2.40, 0.90], [2.45, 0.90], [2.41, 0.90], [2.46, 0.91]])
        kept = [0, 1]
        fn = os.path.join(self.dir, "dd.h5")
        ph, rm, w = self._fr(fn, ["[A]", "[B]"], alldirs[kept].tolist())
        fill_skipped_directions(fn, alldirs, kept)
        src = [0, 1, 0, 1]  # direction 2 is closest to 0, direction 3 to 1
        with tables.open_file(fn) as H:
            s = H.root.sol000
            self.assertEqual(sorted(k for k in s._v_groups if k not in ("antenna", "source")),
                             ["phase000", "rotationmeasure000"])
            self.assertEqual(s.rotationmeasure000.val.attrs["AXES"].decode(), "time,ant,dir")
            np.testing.assert_allclose(s.rotationmeasure000.val[:], rm[:, :, src])
            np.testing.assert_allclose(s.rotationmeasure000.weight[:], w[:, :, src])
            np.testing.assert_allclose(s.phase000.val[:], ph[..., src], atol=1e-6)
            self.assertEqual(len(s.phase000.dir[:]), 4)
            np.testing.assert_allclose(s.source[:]["dir"], alldirs)

    def test_concat_h5_time_fulljones(self):
        """Per-MS fulljones facet solutions concatenated in time equal the merge of the whole time range."""
        dirs, radec = ["[A]", "[B]"], [[2.40, 0.90], [2.45, 0.90]]
        allt = 4.9e9 + 16.0 * np.arange(6)
        whole = os.path.join(self.dir, "whole_raw.h5")
        ph, rm, w = self._fr(whole, dirs, radec, times=allt)
        parts = []
        for k, sl in enumerate((slice(3, 6), slice(0, 3))):  # second half first: sorted by time
            raw = os.path.join(self.dir, "part%d_raw.h5" % k)
            write_h5parm_phase(raw, NAMES, POS, list(range(len(NAMES))), dirs, radec, allt[sl], FREQS, ph[sl],
                               np.ones_like(ph[sl]), "")
            add_rotationmeasure(raw, NAMES, list(range(len(NAMES))), dirs, allt[sl], float(FREQS.mean()), rm[sl],
                                w[sl], "")
            out = os.path.join(self.dir, "part%d.h5" % k)
            merge_h5(h5_out=out, h5_tables=[raw], h5_time_freq=raw, convert_tec=True, merge_all_in_one=False,
                     propagate_weights=True, single_pol=False)
            parts.append(out)
        ref = os.path.join(self.dir, "whole.h5")
        merge_h5(h5_out=ref, h5_tables=[whole], h5_time_freq=whole, convert_tec=True, merge_all_in_one=False,
                 propagate_weights=True, single_pol=False)
        cat = os.path.join(self.dir, "cat.h5")
        concat_h5_time(cat, parts)
        with tables.open_file(ref) as A, tables.open_file(cat) as B:
            for st in ("phase000", "amplitude000"):
                a, b = A.root.sol000._f_get_child(st), B.root.sol000._f_get_child(st)
                np.testing.assert_allclose(b.time[:], allt)
                np.testing.assert_allclose(b.val[:], a.val[:], atol=1e-6, err_msg=st)
                np.testing.assert_allclose(b.weight[:], a.weight[:], err_msg=st)

    def test_double_fulljones_several_directions_refused(self):
        """Two fulljones tables with several directions: the merger stops instead of mixing directions."""
        dirs, radec = ["[A]", "[B]"], [[2.40, 0.90], [2.45, 0.90]]
        fj = []
        for k in range(2):
            raw = os.path.join(self.dir, "fj%d_raw.h5" % k)
            self._fr(raw, dirs, radec)
            out = os.path.join(self.dir, "fj%d.h5" % k)
            merge_h5(h5_out=out, h5_tables=[raw], h5_time_freq=raw, convert_tec=True, merge_all_in_one=False,
                     propagate_weights=True, single_pol=False)
            fj.append(out)
        with self.assertRaises(SystemExit):
            merge_h5(h5_out=os.path.join(self.dir, "both.h5"), h5_tables=fj, convert_tec=True,
                     merge_all_in_one=False, propagate_weights=True, single_pol=False)


if __name__ == "__main__":
    unittest.main()
