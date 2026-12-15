"""Tests for the removal of stale products at the start of a run (_remove_previous_cycle_products):
the products of the cycles the run replaces go, earlier cycles and the inputs stay."""
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from facetselfcal import main as fs


def touch(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    return path


class RemovePreviousCycleProducts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def test_polalign_and_cycle_differences(self):
        stale = [touch(p) for p in (
            "polalign/polalign_selfcalcycle001.json",
            "polalign/polalign_model_selfcalcycle001-0000-Q-model.fits",
            "polalign/polalign1_selfcalcycle002_per_ms_nolosoto.png",
            "plots/cycle_differences/diff_001_000.png",
            "plots/cycle_differences/diff_002_001-panel.png",
            "h5_solutions/polalign0_selfcalcycle001_a.ms.h5",
            "solution_plots_a.ms/polalign0_selfcalcycle001_nolosoto.png",
        )]
        kept = [touch(p) for p in (
            "polalign/polalign_selfcalcycle000.json",
            "plots/cycle_differences/diff_000_000.png",
            "plots/cycle_differences/differences.json",
            "h5_solutions/polalign0_selfcalcycle000_a.ms.h5",
        )]
        removed = fs._remove_previous_cycle_products(1, 5, "image_")
        self.assertEqual(sorted(map(str, removed)), sorted(map(str, stale)))
        self.assertTrue(all(p.exists() for p in kept))

    def test_other_cycle_products(self):
        stale = [touch(p) for p in (
            "treemf/treemf1_selfcalcycle002_a.ms.json",
            "closure_chi2/closurechi2_selfcalcycle002_a.ms.json",
            "misc/wsclean_logs/image_002.log",
            "misc/wsclean_h5list002.npy",
            "wrnnls/positive_image_002.npz",
            "wrnnls/dirty_image_002-0000-dirty.fits",
        )]
        kept = [touch(p) for p in (
            "treemf/treemf1_selfcalcycle001_a.ms.json",
            "misc/wsclean_logs/image_001.log",
            "misc/wsclean_h5list001.npy",           # read by cycle 2 of the restart
            "wrnnls/positive_image_001.npz",        # warm start of cycle 2
            "wrnnls/wrnnls_state.json",             # the restart continues in WR-NNLS mode
            "misc/auto_niter.json",
            "misc/refant.txt",
            "misc/imsize_after_extract.txt",        # whole-run records go only on a run from cycle 0
            "plots/solution_settings/solves.png",
        )]
        removed = fs._remove_previous_cycle_products(2, 5, "image_")
        self.assertEqual(sorted(map(str, removed)), sorted(map(str, stale)))
        self.assertTrue(all(p.exists() for p in kept))

    def test_fresh_start_whole_run_records(self):
        stale = [touch(p) for p in (
            "wrnnls/wrnnls_state.json",
            "wrnnls/wrnnls_region.fits",
            "misc/imsize_after_extract.txt",
            "misc/extracted_ms.txt",
            "misc/solution_settings.json",
            "plots/solution_settings/solves.png",
        )]
        kept = [touch(p) for p in ("misc/refant.txt", "misc/restart_state.json", "misc/facetselfcal_mode.txt")]
        fs._remove_previous_cycle_products(0, 5, "image_")
        self.assertFalse(any(p.exists() for p in stale))
        self.assertTrue(all(p.exists() for p in kept))

    def test_fresh_start_removes_all_cycles(self):
        products = [touch(p) for p in ("polalign/polalign_selfcalcycle000.json",
                                        "plots/cycle_differences/diff_001_000.png")]
        fs._remove_previous_cycle_products(0, 5, "image_")
        self.assertFalse(any(p.exists() for p in products))


class ResetRunControlRecords(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.command = touch("misc/restart_command.txt")
        self.command.write_text("# Command that continues this run with cycle 2\nold command\n")
        self.early = touch("misc/stop.cycle000.applied")
        self.late = touch("misc/update_settings.cycle002.applied")

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def test_fresh_start(self):
        fs._reset_run_control_records({"start": 0, "stop": 5, "configpath": None})
        self.assertFalse(self.command.exists() or self.early.exists() or self.late.exists())

    def test_restart(self):
        with unittest.mock.patch("sys.argv", ["facetselfcal.py", "--start=1", "a.ms"]):
            fs._reset_run_control_records({"start": 1, "stop": 5, "configpath": None})
        text = self.command.read_text()
        self.assertIn("continues this run with cycle 1", text)
        self.assertIn("--start=1 --stop=5", text)
        self.assertTrue(self.early.exists())
        self.assertFalse(self.late.exists())


if __name__ == "__main__":
    unittest.main()
