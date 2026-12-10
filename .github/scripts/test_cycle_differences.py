"""Tests for the selfcal cycle difference images (submods/plotting.py) and their HTML report section."""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from submods.plotting import CYCLE_DIFFERENCE_PANEL_SIGMA, image_difference, plot_cycle_differences  # noqa: E402
from facetselfcal.report import _cycle_differences_html  # noqa: E402

SIZE = 300


def write_image(path, data, crval=(150.0, 60.0), bmaj=5e-3):
    header = fits.Header()
    header.update({'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN', 'CRPIX1': SIZE / 2 + 1, 'CRPIX2': SIZE / 2 + 1,
                   'CDELT1': -1e-3, 'CDELT2': 1e-3, 'CRVAL1': crval[0], 'CRVAL2': crval[1],
                   'BMAJ': bmaj, 'BMIN': bmaj, 'BPA': 0.0, 'BUNIT': 'JY/BEAM'})
    fits.PrimaryHDU(data.astype(np.float32)[None, None], header=header).writeto(path, overwrite=True)


class CycleDifferenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.outdir = self.tmp / 'plots' / 'cycle_differences'
        rng = np.random.default_rng(1)
        self.base = rng.normal(0.0, 1e-4, (SIZE, SIZE))
        self.images = {}
        for cycle in range(4):
            data = self.base.copy()
            data[140:160, 140:160] += 1e-3 * 0.5 ** cycle  # an error that halves every cycle
            path = self.tmp / 'image_{:03d}-MFS-image.fits'.format(cycle)
            write_image(path, data)
            self.images[cycle] = str(path)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_difference_values(self):
        data, stats = image_difference(self.images[1], self.images[0], max_pixels=SIZE, strip_rows=64)
        expected = np.zeros((SIZE, SIZE))
        expected[140:160, 140:160] = 1e-3 * (0.5 - 1.0)
        np.testing.assert_allclose(data, expected, atol=1e-9)
        self.assertAlmostEqual(stats['rms'], np.sqrt(np.mean(expected ** 2)), delta=1e-9)
        self.assertEqual(stats['rms_robust'], 0.0)
        self.assertFalse(stats['beam_changed'])

    def test_block_average(self):
        data, _ = image_difference(self.images[1], self.images[0], max_pixels=100, strip_rows=50)
        self.assertEqual(data.shape, (100, 100))
        self.assertAlmostEqual(float(np.nansum(data)) * 9, -0.5e-3 * 400, delta=1e-6)

    def test_manifest_and_pngs(self):
        manifest = plot_cycle_differences(self.images, str(self.outdir), 3e-4, lags=(1, 2))
        self.assertEqual(sorted(manifest['differences']),
                         ['001-000', '002-000', '002-001', '003-000', '003-001', '003-002'])
        self.assertEqual(manifest['first'], 0)
        self.assertEqual(manifest['differences']['003-000']['lag'], 3)
        entry = manifest['differences']['003-002']
        self.assertEqual((entry['cycle'], entry['reference'], entry['lag']), (3, 2, 1))
        self.assertEqual(manifest['vmax'], 3e-4)
        self.assertEqual(manifest['panel_sigma'], CYCLE_DIFFERENCE_PANEL_SIGMA)
        with Image.open(self.outdir / entry['png']) as png:
            self.assertEqual((png.mode, png.size), ('P', (SIZE, SIZE)))
        # rms of successive differences halves with the error
        rms = [manifest['differences']['{:03d}-{:03d}'.format(c, c - 1)]['rms'] for c in (1, 2, 3)]
        np.testing.assert_allclose(np.array(rms[1:]) / np.array(rms[:-1]), 0.5, rtol=1e-4)
        on_disk = json.loads((self.outdir / 'differences.json').read_text())
        self.assertEqual(sorted(on_disk['differences']), sorted(manifest['differences']))
        # without the first cycle the extra difference is dropped
        manifest = plot_cycle_differences(self.images, str(self.outdir), 3e-4, lags=(1, 2), versus_first=False)
        self.assertNotIn('003-000', manifest['differences'])
        self.assertNotIn('first', manifest)

    def test_existing_pngs_are_kept(self):
        plot_cycle_differences(self.images, str(self.outdir), 3e-4, lags=(1,))
        png = self.outdir / 'diff_002_001.png'
        before = png.stat().st_mtime_ns
        time.sleep(0.05)
        plot_cycle_differences(self.images, str(self.outdir), 3e-4, lags=(1,))
        self.assertEqual(png.stat().st_mtime_ns, before)
        # another display range remakes them
        time.sleep(0.05)
        plot_cycle_differences(self.images, str(self.outdir), 5e-4, lags=(1,))
        self.assertNotEqual(png.stat().st_mtime_ns, before)

    def test_restart_drops_stale_cycles(self):
        plot_cycle_differences(self.images, str(self.outdir), 3e-4, lags=(1,))
        fewer = {cycle: path for cycle, path in self.images.items() if cycle <= 1}
        manifest = plot_cycle_differences(fewer, str(self.outdir), 3e-4, lags=(1,))
        self.assertEqual(sorted(manifest['differences']), ['001-000'])

    def test_other_grid_is_skipped(self):
        write_image(self.images[3], self.base, crval=(151.0, 60.0))
        manifest = plot_cycle_differences(self.images, str(self.outdir), 3e-4, lags=(1,))
        self.assertEqual(manifest['differences']['003-002']['skipped'], 'image grid differs')
        self.assertNotIn('png', manifest['differences']['003-002'])

    def test_beam_change_flagged(self):
        write_image(self.images[3], self.base, bmaj=6e-3)
        manifest = plot_cycle_differences(self.images, str(self.outdir), 3e-4, lags=(1,))
        self.assertTrue(manifest['differences']['003-002']['beam_changed'])
        self.assertFalse(manifest['differences']['002-001']['beam_changed'])

    def test_report_section(self):
        write_image(self.images[3], self.base, crval=(151.0, 60.0))
        plot_cycle_differences(self.images, str(self.outdir), 3e-4, lags=(1, 2))
        site = self.tmp / 'html_overview'
        site.mkdir()
        html = _cycle_differences_html(site, self.outdir / 'differences.json')
        # latest: 003-002, 003-000; lag 1: 3; lag 2: 2; first cycle: 3
        self.assertEqual(html.count('data-cycdiff-tile'), 10)
        self.assertEqual(html.count('data-view="latest"'), 2)
        self.assertEqual(html.count('data-view="first"'), 3)
        self.assertIn('data-cycdiff-lag="latest" data-cycdiff-chart="1" aria-pressed="true"', html)
        self.assertIn('data-cycdiff-lag="1"', html)
        self.assertIn('data-cycdiff-lag="2"', html)
        self.assertIn('data-cycdiff-lag="first"', html)
        self.assertNotIn('data-view="latest" data-cycle="3" data-reference="2" hidden', html)
        self.assertIn('data-view="1" data-cycle="3" data-reference="2" hidden', html)
        self.assertIn('<option value="220" selected>Small</option>', html)
        self.assertIn('data-cycdiff-scale="panel"', html)
        self.assertIn('No difference: image grid differs', html)
        self.assertIn('../plots/cycle_differences/diff_002_001.png', html)
        self.assertIn('diff_002_001-panel.png', html)
        self.assertIn('<svg', html)


if __name__ == '__main__':
    unittest.main()
