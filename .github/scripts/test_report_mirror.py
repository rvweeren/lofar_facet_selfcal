import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from facetselfcal.arguments import option_parser
from facetselfcal.report_mirror import (MIRROR_MARKER, check_mirror_directory, claim_mirror_directory,
                                        clear_mirror_subdirectory, mirror_html_report, mirror_live_page,
                                        run_id)


class ReportMirrorTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        base = Path(self.temporary_directory.name)
        self.run_root = base / "run"
        self.mirror = base / "mirror"
        site = self.run_root / "html_overview"
        (site / "assets").mkdir(parents=True)
        (site / ".cache").mkdir()
        (site / "calibration").mkdir()
        (self.run_root / "plots").mkdir()
        (self.run_root / "fits_images").mkdir()
        (self.run_root / "solution_plots_a+b").mkdir()
        (site / "assets" / "report.css").write_text("body {}")
        (site / ".cache" / "stats.json").write_text("{}")
        (self.run_root / "plots" / "image_000.png").write_bytes(b"png0")
        (self.run_root / "plots" / "unlinked.png").write_bytes(b"not linked")
        (self.run_root / "fits_images" / "image_000-MFS-image.fits").write_bytes(b"fits")
        (self.run_root / "solution_plots_a+b" / "phase.png").write_bytes(b"phase")
        (site / "index.html").write_text(
            '<img src="../plots/image_000.png">'
            '<a href="../fits_images/image_000-MFS-image.fits">FITS</a>'
            '<a href="../../outside.png">outside</a>'
        )
        # nested page, quoted path, link inside HTML-escaped JSON of a data attribute
        (site / "calibration" / "cycle.html").write_text(
            '<img src="../../solution_plots_a%2Bb/phase.png">'
            '<div data-blink-images="[&quot;../../plots/image_000.png&quot;]"></div>'
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_cli_option(self):
        with patch("sys.argv", ["facetselfcal", "--html-mirror", "/shared/report", "input.ms"]):
            args = option_parser()
        self.assertEqual(args.html_mirror, "/shared/report")

    def test_rejects_run_directory_and_report_directory(self):
        with self.assertRaises(ValueError):
            check_mirror_directory(self.run_root, self.run_root)
        with self.assertRaises(ValueError):
            check_mirror_directory(self.run_root / "html_overview" / "copy", self.run_root)
        self.assertEqual(check_mirror_directory(self.mirror, self.run_root), self.mirror.resolve())

    def test_mirror_copies_report_and_linked_plots_only(self):
        copied = mirror_html_report(self.run_root, self.mirror)
        self.assertGreater(copied, 0)
        self.assertTrue((self.mirror / "html_overview" / "index.html").is_file())
        self.assertTrue((self.mirror / "html_overview" / "calibration" / "cycle.html").is_file())
        self.assertTrue((self.mirror / "html_overview" / "assets" / "report.css").is_file())
        self.assertEqual((self.mirror / "plots" / "image_000.png").read_bytes(), b"png0")
        self.assertEqual((self.mirror / "solution_plots_a+b" / "phase.png").read_bytes(), b"phase")
        self.assertFalse((self.mirror / "html_overview" / ".cache").exists())
        self.assertFalse((self.mirror / "plots" / "unlinked.png").exists())
        self.assertFalse((self.mirror / "fits_images").exists())
        self.assertFalse((self.mirror.parent / "outside.png").exists())

    def test_second_pass_copies_only_changes_and_prunes_old_pages(self):
        mirror_html_report(self.run_root, self.mirror)
        self.assertEqual(mirror_html_report(self.run_root, self.mirror), 0)

        page = self.run_root / "html_overview" / "index.html"
        page.write_text(page.read_text() + "<p>refreshed</p>")
        future = time.time() + 5
        os.utime(page, (future, future))
        (self.run_root / "html_overview" / "calibration" / "cycle.html").unlink()
        self.assertEqual(mirror_html_report(self.run_root, self.mirror), 1)
        self.assertIn("refreshed", (self.mirror / "html_overview" / "index.html").read_text())
        self.assertFalse((self.mirror / "html_overview" / "calibration" / "cycle.html").exists())
        # products stay, older mirrored pages may still show them
        self.assertTrue((self.mirror / "solution_plots_a+b" / "phase.png").is_file())

    def test_run_id_is_made_once(self):
        first = run_id(self.run_root)
        self.assertTrue(first)
        self.assertEqual(run_id(self.run_root), first)
        self.assertEqual((self.run_root / "misc" / "run_id").read_text().strip(), first)

    def test_claim_creates_directory_and_marker(self):
        mirror = self.mirror / "reports" / "run3"
        self.assertEqual(claim_mirror_directory(mirror, self.run_root), mirror.resolve())
        marker = json.loads((mirror / MIRROR_MARKER).read_text())
        self.assertEqual(marker["run_id"], run_id(self.run_root))
        self.assertEqual(marker["run_directory"], str(self.run_root.resolve()))

    def test_claim_accepts_empty_directory(self):
        self.mirror.mkdir()
        claim_mirror_directory(self.mirror, self.run_root)
        self.assertTrue((self.mirror / MIRROR_MARKER).is_file())

    def test_claim_refuses_directory_with_other_files(self):
        self.mirror.mkdir()
        (self.mirror / "notes.txt").write_text("not a report")
        with self.assertRaisesRegex(ValueError, "not empty"):
            claim_mirror_directory(self.mirror, self.run_root)
        self.assertFalse((self.mirror / MIRROR_MARKER).exists())

    def test_restart_of_moved_run_on_other_host_is_accepted(self):
        claim_mirror_directory(self.mirror, self.run_root)
        mirror_html_report(self.run_root, self.mirror)
        moved = Path(self.temporary_directory.name) / "moved_run"
        shutil.copytree(self.run_root, moved)
        with patch("facetselfcal.report_mirror.socket.gethostname", return_value="other-node"):
            claim_mirror_directory(self.mirror, moved)
        marker = json.loads((self.mirror / MIRROR_MARKER).read_text())
        self.assertEqual(marker["host"], "other-node")
        self.assertEqual(marker["run_directory"], str(moved.resolve()))
        self.assertEqual(marker["run_id"], run_id(self.run_root))

    def test_other_run_is_refused(self):
        claim_mirror_directory(self.mirror, self.run_root)
        other = Path(self.temporary_directory.name) / "other_run"
        other.mkdir()
        with self.assertRaisesRegex(ValueError, "another run"):
            claim_mirror_directory(self.mirror, other)
        marker = json.loads((self.mirror / MIRROR_MARKER).read_text())
        self.assertEqual(marker["run_id"], run_id(self.run_root))

    def test_fresh_run_in_same_place_is_accepted_only_on_same_host(self):
        claim_mirror_directory(self.mirror, self.run_root)
        (self.run_root / "misc" / "run_id").unlink()  # run directory made again from scratch
        claim_mirror_directory(self.mirror, self.run_root)
        (self.run_root / "misc" / "run_id").unlink()
        with patch("facetselfcal.report_mirror.socket.gethostname", return_value="other-node"):
            with self.assertRaisesRegex(ValueError, "another run"):
                claim_mirror_directory(self.mirror, self.run_root)

    def test_unreadable_marker_is_refused(self):
        self.mirror.mkdir()
        (self.mirror / MIRROR_MARKER).write_text("{not json")
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            claim_mirror_directory(self.mirror, self.run_root)

    def test_clear_mirror_subdirectory(self):
        nested = self.mirror / "phasecal_selfcal" / "J0000"
        (nested / "html_overview").mkdir(parents=True)
        clear_mirror_subdirectory(str(self.mirror), "phasecal_selfcal/J0000")
        self.assertFalse(nested.exists())
        self.assertTrue((self.mirror / "phasecal_selfcal").is_dir())
        # never the mirror itself or anything outside it
        outside = Path(self.temporary_directory.name) / "outside"
        outside.mkdir()
        clear_mirror_subdirectory(str(self.mirror), "../outside")
        clear_mirror_subdirectory(str(self.mirror), ".")
        clear_mirror_subdirectory(None, "phasecal_selfcal")
        self.assertTrue(outside.is_dir())
        self.assertTrue(self.mirror.is_dir())

    def test_live_page(self):
        mirror_live_page(self.mirror, "resource-live.html", "<p>live</p>")
        self.assertEqual((self.mirror / "html_overview" / "resource-live.html").read_text(), "<p>live</p>")


if __name__ == "__main__":
    unittest.main()
