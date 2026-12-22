"""
Tests for submods/facet_beam_models.py: -model-fpb images for a facet-beam predict with other
facets than the image.

A synthetic image with a beam that is linear in the pixel coordinates (so the median -image /
-image-pb ratio around a facet centre is the beam at that centre) and -model-fpb normalised per
image facet as WSClean does, with a non-beam factor (facet solutions) per image facet.
"""
import os
import sys
import tempfile
import unittest

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from submods import facet_beam_models as fbm  # noqa: E402

N = 200


def make_wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---SIN', 'DEC--SIN']
    w.wcs.crval = [120.0, 50.0]
    w.wcs.crpix = [N / 2 + 1, N / 2 + 1]
    w.wcs.cdelt = [-30 / 3600.0, 30 / 3600.0]
    return w


def beam(x, y):
    return 0.9 - 0.002 * x - 0.001 * y


def write_region(path, polys_px, wcs, labels=True):
    lines = ['# Region file format: DS9 version 4.1', 'fk5']
    for k, p in enumerate(polys_px):
        ra, dec = wcs.all_pix2world(np.array(p)[:, 0], np.array(p)[:, 1], 0)
        coords = ','.join(f'{r:.10f},{d:.10f}' for r, d in zip(ra, dec))
        lines.append(f'polygon({coords})' + (f' # text=Dir{k:02d}' if labels else ''))
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# image facets: left and right half; predict facets: left half split in two, right half the same
OLD = [[(-20, -20), (100, -20), (100, 220), (-20, 220)], [(100, -20), (220, -20), (220, 220), (100, 220)]]
NEW = [[(-20, -20), (100, -20), (100, 90), (-20, 90)], [(-20, 90), (100, 90), (100, 220), (-20, 220)], OLD[1]]
SOLUTION_FACTOR = [1.0, 1.25]  # non-beam part of the image normalisation, per image facet


class FacetBeamModels(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.wcs = make_wcs()
        self.header = self.wcs.to_header()
        self.old_reg = os.path.join(self.dir, 'old.reg')
        self.new_reg = os.path.join(self.dir, 'new.reg')
        write_region(self.old_reg, OLD, self.wcs)
        write_region(self.new_reg, NEW, self.wcs, labels=False)
        self.base = os.path.join(self.dir, 'img_003')
        rng = np.random.default_rng(1)
        yy, xx = np.mgrid[0:N, 0:N]
        self.model = np.zeros((N, N))
        idx = rng.choice(N * N, 400, replace=False)
        self.model.flat[idx] = rng.uniform(0.1, 2.0, idx.size)
        image = 1.0 + 0.1 * rng.standard_normal((N, N))
        self.old = [fbm._PixelFacet(np.array(self.wcs.all_pix2world(np.array(p)[:, 0], np.array(p)[:, 1], 0)).T,
                                    self.wcs, N, N) for p in OLD]
        self.k_old = fbm._facet_index(self.old, xx.ravel(), yy.ravel()).reshape(N, N)
        self.assertTrue((self.k_old >= 0).all())
        self.s = np.array([beam(*f.centre) * a for f, a in zip(self.old, SOLUTION_FACTOR)])
        self.fpb = self.model / self.s[self.k_old]
        for tag in ('-0000', '-0001'):
            self.write(tag + '-model.fits', self.model)
            self.write(tag + '-model-fpb.fits', self.fpb)
            self.write(tag + '-image.fits', image)
            self.write(tag + '-image-pb.fits', image / beam(xx, yy))

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, suffix, data):
        fits.writeto(self.base + suffix, data.astype(np.float32)[None, None], self.header, overwrite=True)

    def read(self, name):
        return fits.getdata(name).squeeze().astype(np.float64)

    def test_same_layout_writes_nothing(self):
        out, message = fbm.rescale_fpb_models(self.base, self.base, self.old_reg, self.old_reg,
                                              os.path.join(self.dir, 'out'))
        self.assertIsNone(out)
        self.assertIn('same facets', message)
        self.assertFalse([f for f in os.listdir(self.dir) if f.startswith('out')])

    def test_layout_comparison_ignores_labels_and_order(self):
        other = os.path.join(self.dir, 'other.reg')
        write_region(other, OLD[::-1], self.wcs, labels=False)
        self.assertTrue(fbm.same_facet_layout(fbm.facet_polygons(self.old_reg), fbm.facet_polygons(other)))
        self.assertFalse(fbm.same_facet_layout(fbm.facet_polygons(self.old_reg), fbm.facet_polygons(self.new_reg)))

    def test_same_layout_up_to_rounding(self):
        # the same facets drawn again (e.g. from an h5parm at a restart): corners move by rounding
        polys = fbm.facet_polygons(self.old_reg)
        moved = [p + 0.1 / 3600 * (-1.0) ** np.arange(p.size).reshape(p.shape) for p in polys]
        self.assertTrue(fbm.same_facet_layout(polys, moved))
        far = [p.copy() for p in polys]
        far[1][2, 1] += 3 / 3600  # one corner of one facet, 3 arcsec
        self.assertFalse(fbm.same_facet_layout(polys, far))
        # 0.36 arcsec apart across RA = 0
        a, b = np.array([[359.99995, 0.0], [1, 0], [1, 1]]), np.array([[0.00005, 0.0], [1, 0], [1, 1]])
        self.assertTrue(fbm.same_facet_layout([a], [b]))

    def test_rescale_to_predict_facets(self):
        outbase = os.path.join(self.dir, 'facetbeam_img_003')
        out, message = fbm.rescale_fpb_models(self.base, self.base, self.old_reg, self.new_reg, outbase)
        self.assertEqual(out, outbase)
        self.assertIn('2 facets changed', message)
        new = [fbm._PixelFacet(np.array(self.wcs.all_pix2world(np.array(p)[:, 0], np.array(p)[:, 1], 0)).T,
                               self.wcs, N, N) for p in NEW]
        yy, xx = np.mgrid[0:N, 0:N]
        k_new = fbm._facet_index(new, xx.ravel(), yy.ravel()).reshape(N, N)
        for tag in ('-0000', '-0001'):
            got = self.read(outbase + tag + '-model-fpb.fits')
            # model / (beam at the predict facet centre * non-beam factor of the image facet)
            b_new = np.array([beam(*f.centre) for f in new])
            expect = self.model / (b_new[k_new] * np.array(SOLUTION_FACTOR)[self.k_old])
            changed = k_new < 2
            np.testing.assert_allclose(got[changed], expect[changed], rtol=1e-5, atol=1e-7)
            # the unchanged facet keeps the image values exactly
            np.testing.assert_array_equal(got[~changed], self.fpb.astype(np.float32)[~changed])
            # a predict with -apply-facet-beam gives back -model (apparent) where the solution factor is one
            pred = got * b_new[k_new]
            left = changed & (self.k_old == 0)
            np.testing.assert_allclose(pred[left], self.model[left], rtol=1e-5, atol=1e-7)

    def test_edge_pixel_takes_facet_of_its_ratio(self):
        # a model pixel next to the image-facet edge that WSClean put in the other image facet
        y, x = 40, 99
        self.assertEqual(self.k_old[y, x], 0)
        model = self.model.copy()
        model[y, x] = 1.0
        fpb = self.fpb.copy()
        fpb[y, x] = 1.0 / self.s[1]
        for tag in ('-0000', '-0001'):
            self.write(tag + '-model.fits', model)
            self.write(tag + '-model-fpb.fits', fpb)
        outbase = os.path.join(self.dir, 'out')
        fbm.rescale_fpb_models(self.base, self.base, self.old_reg, self.new_reg, outbase)
        got = self.read(outbase + '-0000-model-fpb.fits')[y, x]
        b_old1 = beam(*self.old[1].centre)
        new0 = fbm._PixelFacet(np.array(self.wcs.all_pix2world(np.array(NEW[0])[:, 0], np.array(NEW[0])[:, 1], 0)).T,
                               self.wcs, N, N)
        self.assertAlmostEqual(got, fpb[y, x] * b_old1 / beam(*new0.centre), places=5)

    def test_single_channel_and_compressed_inputs(self):
        base = os.path.join(self.dir, 'one')
        for suffix in ('-model.fits', '-model-fpb.fits', '-image.fits', '-image-pb.fits'):
            data = fits.getdata(self.base + '-0000' + suffix)
            if suffix.startswith('-image'):  # images tile-compressed, as after the cycle
                fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data.squeeze(), self.wcs.to_header())]).writeto(
                    base + suffix + '.fz')
            else:
                fits.writeto(base + suffix + ('.gz' if suffix == '-model.fits' else ''), data, self.header)
        self.assertEqual(fbm.channel_tags(base), [''])
        out, _ = fbm.rescale_fpb_models(base, base, self.old_reg, self.new_reg, base + '_out')
        self.assertTrue(os.path.isfile(base + '_out-model-fpb.fits'))

    def test_no_fpb_images(self):
        out, message = fbm.rescale_fpb_models(os.path.join(self.dir, 'none'), self.base, self.old_reg,
                                              self.new_reg, os.path.join(self.dir, 'out'))
        self.assertIsNone(out)
        self.assertIn('no -model-fpb', message)

    def test_missing_image_pb_is_an_error(self):
        for tag in ('-0000', '-0001'):
            os.remove(self.base + tag + '-image-pb.fits')
        with self.assertRaises(ValueError):
            fbm.rescale_fpb_models(self.base, self.base, self.old_reg, self.new_reg, os.path.join(self.dir, 'out'))

    def test_layout_record(self):
        fbm.record_facet_layout(self.base, self.old_reg)
        record = fbm.layout_record(self.base)
        with open(record) as a, open(self.old_reg) as b:
            self.assertEqual(a.read(), b.read())
        fbm.record_facet_layout(self.base, None)
        self.assertFalse(os.path.exists(record))


if __name__ == '__main__':
    unittest.main()
