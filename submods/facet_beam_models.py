"""
Model images for a facet-beam predict whose facet layout differs from that of the image.

With -apply-facet-beam, WSClean writes the model as -model-fpb: the -model image divided, per
facet of the image, by the square root of that facet's average correction (beam, times the facet
solutions when they are applied), which is constant over the facet. A predict with
-apply-facet-beam multiplies -model-fpb by the beam at the direction of each facet of the predict.
When the predict uses other facets than the image (directions added, removed or moved between
cycles), a region that the image had in one facet and the predict has in another is predicted with
the wrong beam: an inner region of an outer image facet, for example, keeps the large correction
of that outer facet and comes out several times too bright.

rescale_fpb_models writes -model-fpb images for the facets of the predict:

    fpb_predict(p) = fpb_image(p) * B(image facet of p) / B(predict facet of p)

B is WSClean's beam at a facet's direction (the centroid of the facet clipped to the image),
read as the -image / -image-pb ratio there. A predict facet identical to an image facet keeps
the -model-fpb values of the image exactly. The part of the image normalisation that is not beam
(the facet solutions) stays with the pixel.
"""

import os
import re

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

_POLYGON = re.compile(r'polygon\s*\(([^)]*)\)', re.IGNORECASE)
# vertices of the same facet agree to this (degrees): facets drawn again from an h5parm move by
# rounding, up to about 0.1 arcsec
_SAME_VERTEX_DEG = 1 / 3600.0
_SAME_RATIO = 1e-3  # model/fpb of pixels of one image facet agree to this (relative)


def layout_record(imagebase):
    """File with the facet layout an image was made with: <imagebase>-facets.reg."""
    return imagebase + '-facets.reg'


def record_facet_layout(imagebase, regionfile=None):
    """
    Keep the facet regions an image was made with next to it, for later predicts.

    Parameters
    ----------
    imagebase : str
        WSClean -name of the image.
    regionfile : str or None
        Facet region file of the imaging; None when the image has no facet-beam -model-fpb
        images (an earlier record of the same name is then removed).
    """
    record = layout_record(imagebase)
    if os.path.lexists(record):
        os.remove(record)
    if regionfile is not None:
        with open(regionfile) as fin, open(record, 'w') as fout:
            fout.write(fin.read())


def facet_polygons(regionfile):
    """Polygon vertices (RA, Dec in degrees, shape (n, 2)) of the facets of a ds9 region file."""
    with open(regionfile) as f:
        text = f.read()
    return [np.array([float(v) for v in m.group(1).split(',')]).reshape(-1, 2)
            for m in _POLYGON.finditer(text)]


def _same_polygon(a, b):
    if a.shape != b.shape:
        return False
    dra = (a[:, 0] - b[:, 0] + 180.0) % 360.0 - 180.0
    dist = np.hypot(dra * np.cos(np.radians(a[:, 1])), a[:, 1] - b[:, 1])
    return bool(np.all(dist <= _SAME_VERTEX_DEG))


def same_facet_layout(polygons_a, polygons_b):
    """True when two facet layouts have the same polygons (in any order)."""
    if len(polygons_a) != len(polygons_b):
        return False
    return all(any(_same_polygon(a, b) for b in polygons_b) for a in polygons_a)


def _clip_to_box(x, y, width, height):
    """Clip a convex polygon to the image box [0, width] x [0, height] (Sutherland-Hodgman)."""
    pts = list(zip(np.asarray(x, float), np.asarray(y, float)))
    edges = ((0, 0.0, 1), (0, float(width), -1), (1, 0.0, 1), (1, float(height), -1))
    for axis, bound, sign in edges:
        if not pts:
            break
        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            cur_in = sign * (cur[axis] - bound) >= 0
            prev_in = sign * (prev[axis] - bound) >= 0
            if cur_in != prev_in:
                t = (bound - prev[axis]) / (cur[axis] - prev[axis])
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
            if cur_in:
                out.append(cur)
        pts = out
    return np.array(pts, float).reshape(-1, 2)


class _PixelFacet:
    """A facet in image pixels, rasterised as WSClean does (integer vertices, row intersections)."""

    def __init__(self, polygon, wcs, width, height):
        x, y = wcs.all_world2pix(polygon[:, 0], polygon[:, 1], 0)
        px = _clip_to_box(np.round(x), np.round(y), width, height)
        self.empty = len(px) < 3
        if self.empty:
            return
        # rows y with min_y <= y < max_y; columns int(x_left) <= x < int(x_right)
        self.min_y = int(np.floor(px[:, 1].min()))
        self.max_y = int(np.floor(px[:, 1].max()))
        rows = np.arange(self.min_y, self.max_y, dtype=float)
        left = np.full(rows.size, np.inf)
        right = np.full(rows.size, -np.inf)
        for (x1, y1), (x2, y2) in zip(px, np.roll(px, -1, axis=0)):
            if y1 == y2:
                continue
            sel = (rows >= min(y1, y2)) & (rows <= max(y1, y2))
            xs = x1 + (rows[sel] - y1) * (x2 - x1) / (y2 - y1)
            left[sel] = np.minimum(left[sel], xs)
            right[sel] = np.maximum(right[sel], xs)
        ok = np.isfinite(left)
        self.left = np.where(ok, np.trunc(np.where(ok, left, 0)), 0).astype(int)
        self.right = np.where(ok, np.trunc(np.where(ok, right, 0)), 0).astype(int)
        # area centroid, truncated to a pixel as in WSClean
        x0, y0 = px[:, 0], px[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        cross = x0 * y1 - x1 * y0
        area = cross.sum() / 2.0
        if area == 0:
            self.centre = (int(x0.mean()), int(y0.mean()))
        else:
            self.centre = (int(((x0 + x1) * cross).sum() / (6 * area)),
                           int(((y0 + y1) * cross).sum() / (6 * area)))

    def contains(self, x, y):
        """Whether the pixels (x, y) (integer arrays) lie in the facet."""
        if self.empty:
            return np.zeros(np.shape(x), bool)
        row = y - self.min_y
        inside = (row >= 0) & (row < self.max_y - self.min_y)
        r = np.where(inside, row, 0)
        return inside & (x >= self.left[r]) & (x < self.right[r])


def _facet_index(facets, x, y):
    """Index of the facet that holds each pixel (-1 for none)."""
    index = np.full(np.shape(x), -1, int)
    for k, facet in enumerate(facets):
        index[(index < 0) & facet.contains(x, y)] = k
    return index


def _read2d(name):
    """2-D float64 data of a FITS image (also .gz, and .fz tile-compressed)."""
    with fits.open(name) as hdul:
        hdu = next(h for h in hdul if h.data is not None)
        return np.asarray(hdu.data, dtype=np.float64).squeeze()


def _existing(name):
    for candidate in (name, name + '.gz', name + '.fz'):
        if os.path.isfile(candidate):
            return candidate
    return None


def _beam_at(ratio_source, centre):
    """WSClean's beam at a pixel: the median -image / -image-pb ratio around it."""
    image, image_pb = ratio_source
    x, y = centre
    ny, nx = image.shape
    for half in (3, 7, 25):
        sl = (slice(max(y - half, 0), min(y + half + 1, ny)), slice(max(x - half, 0), min(x + half + 1, nx)))
        a, b = image[sl], image_pb[sl]
        with np.errstate(divide='ignore', invalid='ignore'):
            r = a / b
        r = r[(a != 0) & (b != 0) & np.isfinite(r) & (r > 0)]
        if r.size:
            return float(np.median(r))
    raise ValueError(f'no beam value from -image/-image-pb near pixel {centre}')


def channel_tags(imagebase):
    """Output-channel tags ('-0000', ...; '' for one channel) of the -model-fpb images of a run."""
    tags = []
    prefix, suffix = imagebase, '-model-fpb.fits'
    folder = os.path.dirname(imagebase) or '.'
    for fn in sorted(os.listdir(folder)):
        path = os.path.join(os.path.dirname(imagebase), fn)
        for ext in ('', '.gz'):
            if path.startswith(prefix) and path.endswith(suffix + ext):
                tag = path[len(prefix):len(path) - len(suffix + ext)]
                if (tag == '' or (len(tag) == 5 and tag[0] == '-' and tag[1:].isdigit())) and tag not in tags:
                    tags.append(tag)
    return sorted(tags)


def rescale_fpb_models(modelbase, imagebase, image_regionfile, predict_regionfile, outbase):
    """
    Write -model-fpb images for a facet-beam predict with other facets than the image.

    Parameters
    ----------
    modelbase : str
        WSClean -name of the -model and -model-fpb images to rescale (the image itself, or a
        masked copy of its model images).
    imagebase : str
        WSClean -name of the image (for its -image and -image-pb images).
    image_regionfile : str
        Facet regions the image was made with.
    predict_regionfile : str
        Facet regions of the predict.
    outbase : str
        WSClean -name to write the rescaled <outbase>[-NNNN]-model-fpb.fits images to (may equal
        modelbase, which then gets overwritten).

    Returns
    -------
    tuple
        (outbase, message), or (None, message) when the layouts are the same or there are no
        -model-fpb images, and nothing was written.
    """
    old_polys = facet_polygons(image_regionfile)
    new_polys = facet_polygons(predict_regionfile)
    if same_facet_layout(old_polys, new_polys):
        return None, 'Facet-beam predict: same facets as the image, -model-fpb used as is'
    tags = channel_tags(modelbase)
    if not tags:
        return None, 'Facet-beam predict: no -model-fpb images of ' + modelbase + ' to rescale'

    header = fits.getheader(_existing(modelbase + tags[0] + '-model-fpb.fits'))
    wcs = WCS(header).celestial
    width, height = int(header['NAXIS1']), int(header['NAXIS2'])
    old = [_PixelFacet(p, wcs, width, height) for p in old_polys]
    new = [_PixelFacet(p, wcs, width, height) for p in new_polys]
    # a predict facet identical to an image facet keeps the image values exactly
    twin = [next((k for k, q in enumerate(old_polys) if _same_polygon(p, q)), None) for p in new_polys]

    lines, changed = [], set()
    for tag in tags:
        fpb_name = _existing(modelbase + tag + '-model-fpb.fits')
        model_name = _existing(modelbase + tag + '-model.fits')
        image_name = _existing(imagebase + tag + '-image.fits')
        pb_name = _existing(imagebase + tag + '-image-pb.fits')
        missing = [n for n, f in (('-model', model_name), ('-image', image_name), ('-image-pb', pb_name))
                   if f is None]
        if missing:
            raise ValueError('no ' + ', '.join(missing) + ' image for channel ' + (tag or 'image')
                             + ' of ' + imagebase)
        with fits.open(fpb_name) as hdul:
            hdu = next(h for h in hdul if h.data is not None)
            fpb_hdr, shape = hdu.header.copy(), hdu.data.shape
            fpb = np.asarray(hdu.data, dtype=np.float64).squeeze()
        model = _read2d(model_name)
        ratio_source = (_read2d(image_name), _read2d(pb_name))

        y, x = np.nonzero(fpb)
        k_old = _facet_index(old, x, y)
        k_new = _facet_index(new, x, y)
        # pixels on an image-facet edge: take the facet whose model/fpb ratio they carry
        with np.errstate(divide='ignore', invalid='ignore'):
            s = model[y, x] / fpb[y, x]
        s_facet = np.full(len(old), np.nan)
        for k in range(len(old)):
            sk = s[(k_old == k) & np.isfinite(s) & (s > 0)]
            if sk.size:
                s_facet[k] = np.median(sk)
        known = np.isfinite(s_facet)
        if known.any() and len(s):
            with np.errstate(divide='ignore', invalid='ignore'):
                own = np.where(k_old >= 0, s_facet[np.maximum(k_old, 0)], np.nan)
                off = ~(np.abs(s / own - 1) <= _SAME_RATIO) & np.isfinite(s) & (s > 0)
            if off.any():
                dist = np.abs(np.log(s[off][:, None] / np.where(known, s_facet, np.nan)[None, :]))
                dist[:, ~known] = np.inf
                best = np.argmin(dist, axis=1)
                fits_one = dist[np.arange(best.size), best] <= _SAME_RATIO
                idx = np.flatnonzero(off)[fits_one]
                k_old[idx] = best[fits_one]

        b_old = np.array([np.nan if f.empty else _beam_at(ratio_source, f.centre) for f in old])
        b_new = np.array([np.nan if f.empty else (b_old[twin[n]] if twin[n] is not None
                                                   else _beam_at(ratio_source, f.centre))
                          for n, f in enumerate(new)])
        factor = np.ones(len(y))
        ok = (k_old >= 0) & (k_new >= 0)
        factor[ok] = b_old[k_old[ok]] / b_new[k_new[ok]]
        factor[~np.isfinite(factor)] = 1.0
        out = fpb.copy()
        out[y, x] = fpb[y, x] * factor
        fits.writeto(outbase + tag + '-model-fpb.fits', out.astype(np.float32).reshape(shape),
                     fpb_hdr, overwrite=True)

        for n in range(len(new)):
            sel = k_new == n
            if sel.any() and twin[n] is None:
                changed.add(n)
                if tag == tags[len(tags) // 2]:
                    lines.append(f'  facet {n}: flux {fpb[y[sel], x[sel]].sum():.4g} -> '
                                 f'{out[y[sel], x[sel]].sum():.4g} Jy (channel {tag.lstrip("-") or "image"})')
    message = (f'Facet-beam predict: the facets of the predict ({predict_regionfile}, {len(new_polys)}) differ '
               f'from those of {imagebase} ({image_regionfile}, {len(old_polys)}); -model-fpb rescaled to '
               f'the beams of the predict facets ({len(changed)} facets changed)')
    return outbase, '\n'.join([message] + lines)
