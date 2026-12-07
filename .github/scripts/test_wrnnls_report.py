"""Tests for the WR-NNLS summary (submods/wrnnls.py), its region plot (submods/plotting.py) and the report section."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from submods import wrnnls  # noqa: E402
from submods.plotting import plot_wrnnls_cycle  # noqa: E402
from facetselfcal.report import (  # noqa: E402
    _RunConfig, _read_wrnnls_report, _summary_imaging_band, _wrnnls_content, _wrnnls_cycle_warnings,
)

SIZE = 96
BEAM_PIX = 3.0


def header(freq=1.0e9, extra=None):
    h = fits.Header()
    h.update({'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN', 'CRPIX1': SIZE / 2 + 1, 'CRPIX2': SIZE / 2 + 1,
              'CDELT1': -1e-3, 'CDELT2': 1e-3, 'CRVAL1': 150.0, 'CRVAL2': 60.0, 'CTYPE3': 'FREQ', 'CRVAL3': freq,
              'CDELT3': 1e6, 'CRPIX3': 1, 'CUNIT3': 'Hz', 'BMAJ': BEAM_PIX * 1e-3, 'BMIN': BEAM_PIX * 1e-3, 'BPA': 0.0,
              'BUNIT': 'JY/BEAM'})
    h.update(extra or {})
    return h


def write(path, data, freq=1.0e9, extra=None):
    fits.PrimaryHDU(np.asarray(data, np.float32)[None, None], header=header(freq, extra)).writeto(path, overwrite=True)


def gaussian(sigma, size=SIZE, cy=None, cx=None):
    cy = size // 2 if cy is None else cy
    cx = size // 2 if cx is None else cx
    y, x = np.mgrid[:size, :size]
    return np.exp(-0.5 * ((y - cy) ** 2 + (x - cx) ** 2) / sigma ** 2)


class WrnnlsDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.old_dir = wrnnls.WRNNLS_DIR
        wrnnls.set_workdir(str(self.tmp / 'wrnnls'))

    def tearDown(self):
        wrnnls.set_workdir(self.old_dir)
        shutil.rmtree(self.tmp)


class SummaryFileTest(WrnnlsDirTest):
    def test_update_merges(self):
        wrnnls.update_summary('image_003', {'region_pixels': 10, 'nparts': 1})
        wrnnls.update_summary('image_003', {'png': 'plots/wrnnls/image_003.png', 'nparts': 2})
        wrnnls.update_summary('image_004', {'region_pixels': 5})
        summary = wrnnls.load_summary()
        self.assertEqual(summary['image_003'], {'region_pixels': 10, 'nparts': 2, 'png': 'plots/wrnnls/image_003.png'})
        self.assertEqual(summary['image_004'], {'region_pixels': 5})
        self.assertFalse(os.path.exists(wrnnls.SUMMARY_FILE + '.tmp'))

    def test_pack_region(self):
        region = np.random.default_rng(2).random((37, 53)) > 0.7
        bits, shape = wrnnls.pack_region(region)
        np.testing.assert_array_equal(wrnnls.unpack_region(bits, shape), region)


class FitSummaryTest(WrnnlsDirTest):
    def test_low_weight_channel_is_anchored(self):
        nchan = 4
        base = str(self.tmp / 'dirty')
        psf = gaussian(1.2)
        truth = np.zeros((SIZE, SIZE))
        truth[SIZE // 2, SIZE // 2] = 1.0
        truth[SIZE // 2 + 2, SIZE // 2 + 1] = 0.5
        dirty = np.real(np.fft.ifft2(np.fft.fft2(truth) * np.fft.fft2(np.fft.ifftshift(psf))))
        for c in range(nchan):
            freq = 1.0e9 + 1e7 * c
            write(wrnnls.channel_names(base, 'dirty', nchan)[c], dirty, freq)
            # channel 3 has a tenth of the visibility weight of the others: it is anchored
            write(wrnnls.channel_names(base, 'psf', nchan)[c], psf, freq,
                  {'WSCVWSUM': 1.0 if c < 3 else 0.1})
        write(wrnnls.mfs_name(base, 'dirty', nchan), dirty)
        region = gaussian(1.0) > 0.01
        summary = {}
        xs = wrnnls.fit_positive_model(base, nchan, region, summary=summary)
        self.assertEqual(xs.shape, (nchan, SIZE, SIZE))
        self.assertEqual(summary['nparts'], 1)
        channels = summary['channels']
        self.assertEqual(len(channels), nchan)
        self.assertEqual([ch['anchored'] for ch in channels], [None, None, None, 'low_weight'])
        self.assertAlmostEqual(channels[1]['freq'], 1.01e9)
        for ch in channels:
            self.assertGreater(ch['flux'], 1.0)
            self.assertFalse(ch['empty'])
            self.assertIn('maxiter', ch)


class RegionPlotTest(WrnnlsDirTest):
    def test_plot_and_statistics(self):
        nchan = 2
        os.makedirs(wrnnls.WRNNLS_DIR)
        base = str(self.tmp / 'image_005')
        rng = np.random.default_rng(3)
        source = gaussian(BEAM_PIX)
        for c in range(nchan):
            for suffix in ('image', 'model'):
                write(wrnnls.channel_names(base, suffix, nchan)[c], source, 1e9 + 1e7 * c, {'WSCIMGWG': 1.0})
        write(wrnnls.mfs_name(base, 'image', nchan), source + rng.normal(0, 1e-4, (SIZE, SIZE)))
        write(wrnnls.coresub_base(base) + '-MFS-image.fits', rng.normal(0, 1e-4, (SIZE, SIZE)))
        model = np.zeros((SIZE, SIZE))
        model[SIZE // 2, SIZE // 2] = 2.0
        write(wrnnls.mfs_name(base, 'model', nchan), model)
        xs = np.zeros((nchan, SIZE, SIZE), np.float32)
        xs[:, SIZE // 2, SIZE // 2] = 1.5
        refined = gaussian(2.0) > 0.1
        outer = gaussian(4.0) > 0.1
        rb, rs = wrnnls.pack_region(refined)
        ob, os_ = wrnnls.pack_region(outer)
        posfile = os.path.join(wrnnls.WRNNLS_DIR, 'positive_image_005.npz')
        np.savez_compressed(posfile, X=xs, grid='', region=rb, region_shape=rs, region_outer=ob, region_outer_shape=os_)
        png = str(self.tmp / 'plots' / 'wrnnls' / 'image_005.png')
        info = plot_wrnnls_cycle(base, posfile, png, (-3e-4, 1e-3))
        self.assertTrue(os.path.isfile(png))
        self.assertEqual(info['png'], png)
        self.assertAlmostEqual(info['positive_flux'], 1.5, places=5)
        self.assertAlmostEqual(info['model_flux'], 2.0, places=5)
        self.assertGreater(info['dr_wrnnls'], info['dr_coresub'])
        self.assertGreater(info['crop_arcsec'], 0)
        # an npz file without regions (older version): no plot
        np.savez_compressed(posfile, X=xs, grid='')
        self.assertIsNone(plot_wrnnls_cycle(base, posfile, png + '2.png', (-3e-4, 1e-3)))


class ReportSectionTest(unittest.TestCase):
    def setUp(self):
        self.run = Path(tempfile.mkdtemp())
        self.site = self.run / 'html_overview'
        self.site.mkdir()

    def tearDown(self):
        shutil.rmtree(self.run)

    def write_run(self, with_cycles=True):
        wdir = self.run / 'wrnnls'
        wdir.mkdir(exist_ok=True)
        (wdir / 'wrnnls_state.json').write_text(json.dumps(
            {'start_cycle': 2, 'trigger_image': 'image_001-MFS-image.fits', 'trigger_dr': 123456.0,
             'min_dr': 75000.0}))
        (wdir / 'wrnnls_sources.json').write_text(json.dumps([{'ra': 150.0, 'dec': 60.0, 'peak': 1.25}]))
        if not with_cycles:
            return
        free = {'freq': 1e9, 'flux': 1.0, 'empty': False, 'maxiter': False, 'anchored': None}
        cycles = {
            # a cycle before WR-NNLS switched on: left over from an earlier run
            'image_001': {'cycle': 1, 'region_pixels': 1},
            'image_002': {'cycle': 2, 'region_pixels': 300, 'outer_pixels': 900, 'region_beams': 30.0,
                          'outer_beams': 90.0, 'nparts': 1, 'channels': [free, dict(free, freq=1.1e9)],
                          'positive_flux': 1.0, 'model_flux': 1.2, 'dr_wrnnls': 2e5, 'dr_coresub': 1e5},
            'image_003': {'cycle': 3, 'region_pixels': 250, 'outer_pixels': 900, 'region_beams': 25.0,
                          'outer_beams': 90.0, 'nparts': 2, 'facet_crossing': [1],
                          'channels': [free, dict(free, freq=1.1e9, maxiter=True),
                                       dict(free, freq=1.2e9, anchored='low_psf', flux=0.7),
                                       dict(free, freq=1.3e9, anchored='low_psf', flux=0.6)],
                          'positive_flux': 1.1, 'model_flux': 1.3, 'dr_wrnnls': 2.5e5, 'dr_coresub': 1.1e5,
                          'png': 'plots/wrnnls/image_003.png', 'crop_arcsec': 120.0},
        }
        (wdir / 'wrnnls_cycles.json').write_text(json.dumps(cycles))
        for tag in cycles:
            np.savez_compressed(wdir / 'positive_{}.npz'.format(tag), X=np.zeros((1, 2, 2)))
        (self.run / 'plots' / 'wrnnls').mkdir(parents=True)
        (self.run / 'plots' / 'wrnnls' / 'image_003.png').write_bytes(b'\x89PNG\r\n\x1a\n')

    def test_section(self):
        self.write_run()
        wr = _read_wrnnls_report(self.run)
        self.assertEqual([entry['cycle'] for entry in wr['cycles']], [2, 3])
        html = _wrnnls_content(self.site, self.run, wr)
        self.assertIn('On since cycle 2', html)
        self.assertIn('123,456', html)
        self.assertIn('75,000', html)
        self.assertIn('Automatic region', html)
        self.assertIn('Cycle 3: 2 of 4 channels fitted as a correction', html)
        self.assertIn('little sensitivity on the scale of the region: 2–3', html)
        self.assertIn('iteration limit', html)
        self.assertIn('region part 2 crosses a facet border', html)
        self.assertNotIn('Cycle 2:', html)
        self.assertIn('plots/wrnnls/image_003.png', html)
        self.assertIn('84.6%', html)  # 1.1 / 1.3
        self.assertIn('250,000 / 110,000', html)
        self.assertIn('Positive model spectrum, cycle 3', html)
        self.assertEqual(html.count('class="wrnnls-chart-anchored"'), 3)  # two channels + the legend

        config = _RunConfig({'auto_wrnnls': 'True'})
        _, chips = _summary_imaging_band(config, {'wrnnls': wr})
        self.assertTrue(any('fit warnings in cycle 3' in chip for chip in chips))

    def test_restart_drops_old_cycles(self):
        self.write_run()
        npz = self.run / 'wrnnls' / 'positive_image_003.npz'
        started = npz.stat().st_mtime + 10
        wr = _read_wrnnls_report(self.run, run_started_at=started, start_cycle=3)
        self.assertEqual([entry['cycle'] for entry in wr['cycles']], [2])

    def test_old_run_facts_only(self):
        self.write_run(with_cycles=False)
        html = _wrnnls_content(self.site, self.run, _read_wrnnls_report(self.run))
        self.assertIn('On since cycle 2', html)
        self.assertIn('No per-cycle WR-NNLS information', html)

    def test_no_wrnnls(self):
        self.assertIsNone(_read_wrnnls_report(self.run))
        self.assertIsNone(_wrnnls_content(self.site, self.run, None))

    def test_warnings_empty(self):
        self.assertEqual(_wrnnls_cycle_warnings({'channels': [{'anchored': None, 'maxiter': False}]}), [])


if __name__ == '__main__':
    unittest.main()
