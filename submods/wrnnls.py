"""WR-NNLS-CLEAN: wideband regional non-negative least squares (NNLS) combined with CLEAN.

CLEAN models a bright compact source with diffuse surroundings with positive and negative point
components. These leave negative arcs around the source and spread deconvolution errors over the
image. WR-NNLS-CLEAN fits a non-negative pixel
model in a region around the bright emission and leaves the rest of the field to CLEAN:

- Wideband: an independent flux per pixel per WSClean output channel, so the model matches the
  WSClean predict exactly (a smooth spectrum per pixel was measurably worse).
- Regional: only the region around the bright emission gets the non-negative model; the data minus
  that model are CLEANed as usual (sequential, so the combined model satisfies the data).
- NNLS in the image plane: per output channel PSF (*) X = dirty with X >= 0 on the region pixels,
  solved with FISTA and FFT convolutions over the bounding box of the region (no n x n matrix, so
  large regions are possible). The dirty image and PSF are made with the weighting, uv range and
  taper of the CLEAN; with natural weighting the few long baselines hardly count in the fit.
- Multi-scale (default, --wrnnls-multiscale): X is a sum of delta functions and Gaussians (1, 2, 4
  beams) with non-negative amplitudes and a per-scale L1 penalty of MS_K times the noise of that
  scale, which avoids the speckle of a pixel model on smooth emission.
- The region is selected again from the previous image in every cycle.
- Grid aligned: the image grid is shifted by a fraction of a pixel (WSClean -shift) so that the
  brightest compact source falls on a pixel centre, which a non-negative pixel model needs.
- Centred PSF (default, --wrnnls-centre-psf): the dirty image and PSF of the fit are made on a grid
  moved by whole pixels so that the brightest source is at the image centre, because the PSF varies
  with position through the w-term and WSClean computes it for the image centre only.
- In self-calibration the predicted model is the NNLS model plus the complete CLEAN model (also its
  components inside the region); the NNLS model is restored into the image with the restoring beam.

Precedents: NNLS deconvolution (Briggs 1995, PhD thesis), pixelization limits (Cotton & Uson 2008,
A&A 490, 455). The functions here work on FITS images only. The steps of a WR-NNLS-CLEAN round are in
submods/wrnnls_driver.py, which facetselfcal (--auto-wrnnls) and wsclean-wrnnls (imaging only) both use;
they differ only in how the WSClean runs are made.
"""
import glob
import json
import os
import shutil
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.signal
from astropy.io import fits

from submods.image_utils import findrms
from submods.runtime_utils import allocated_cpu_count, get_logger, terminal_print

WRNNLS_DIR = 'wrnnls'
STATE_FILE = os.path.join(WRNNLS_DIR, 'wrnnls_state.json')
REGION_FILE = os.path.join(WRNNLS_DIR, 'wrnnls_region.fits')
SOURCES_FILE = os.path.join(WRNNLS_DIR, 'wrnnls_sources.json')
# one entry per WR-NNLS round (region, fit outcome, image statistics), read by the HTML report
SUMMARY_FILE = os.path.join(WRNNLS_DIR, 'wrnnls_cycles.json')

# automatic region: the island of the brightest source above this fraction of the image peak, grown by this many
# restoring beams. A compact region is best: on smooth extended emission a non-negative pixel model is speckly
# (simulation: 2-3x larger image-truth deviation at 20-60'' than multiscale CLEAN for a 10-beam margin, equal to
# CLEAN for 2 beams), and the positivity bias disappears (in a test the residual mean in the region went from -2.2 to +0.2 uJy/beam)
REGION_PEAK_FRACTION = 0.01
REGION_MARGIN_BEAMS = 2.
# each cycle the region is limited to emission above this many sigma (mad rms) in the newest image, plus the
# island of the brightest source; emission below it is left to CLEAN. This limits the positivity bias of the NNLS
# model for faint emission (in a test: diffuse flux +4% over CLEAN-only for the full region, +1.8% at 5 sigma)
REGION_NSIGMA = 5.
# FISTA settings
FIT_MAXITER = 20000
FIT_TOL = 1e-7  # stop when the relative change of the cost over CHECK_EVERY iterations is below this
FIT_CHECK_EVERY = 100
# parallel fit: the output channels are fitted in forked processes (threads scale only ~3x: the many small numpy
# operations per FISTA iteration hold the GIL), each with (allocated cores / processes) FFT workers. The number of
# processes is limited so that their estimated memory (see channel_fit_memory, plus FIT_PROCESS_OVERHEAD each)
# stays below FIT_MEMORY_FRACTION of the memory available at the start of the fit.
FIT_MEMORY_FRACTION = 0.5
FIT_PROCESS_OVERHEAD = 0.3e9  # bytes: pages of the forked interpreter that get copied on write
# channels whose PSF, summed over the bounding box of the region, is below this fraction of the median
# over the channels with data have little sensitivity to emission on the scale of the region (few short
# baselines, e.g. after RFI flagging). A free fit of such a channel is unstable: flux on scales the data do
# not measure costs nothing (in a test with a large region, +12% flux on the large scales in such a channel). Their
# model is anchored instead: the model interpolated in frequency from the freely fitted channels plus a
# correction with an L1 penalty (see _fit_anchored_channel), so the data change it only where they constrain it.
# A channel that is anchored unnecessarily loses little (the correction follows the data), so the limit is generous.
# The PSF sum is a noisy proxy (it also scales with frequency, short baselines in wavelengths): a heavily flagged
# channel at 0.33 of the median escaped a limit of 0.3 and its free fit put +11% flux in a broad halo.
WEAK_CHANNEL_FRACTION = 0.4
# channels whose visibility weight sum (WSClean WSCVWSUM of the PSF) is below this fraction of the median over the
# channels are anchored too (heavily flagged channels; the imaging weight sum WSCIMGWG does not show it with Briggs
# weighting, which up-weights the remaining sparse uv cells)
WEAK_WEIGHT_FRACTION = 0.4
# spectral check of the free fits (spectral_outliers), the check that does not depend on a proxy: limit of the
# deviation, factor above the median deviation, smoothing FWHM of the difference in beams, minimum flux of a tested
# part (fraction of the brightest part) and minimum number of free channels that is kept. Real data (13 cycles,
# 12 and 24 channels): good free channels 0.008-0.042, a free fit with a large-scale halo 0.11-0.12.
SPECTRAL_OUTLIER_LIMIT = 0.06
SPECTRAL_OUTLIER_FACTOR = 3.
SPECTRAL_SMOOTH_BEAMS = 4.
SPECTRAL_PART_FRACTION = 0.1
SPECTRAL_MIN_FREE = 3
# model variants besides -model.fits that WSClean can write (primary-beam corrected, facet beam)
MODEL_VARIANTS = ('model-pb', 'model-fpb')
# multi-scale positive model (--wrnnls-multiscale): X = sum_s G_s (*) a_s with a_s >= 0, G_0 a delta function and
# G_s unit-sum Gaussians of these FWHM in restoring beams (geometric mean of the axes). Each scale gets an L1
# penalty of MS_K times the noise of that scale (the residual image smoothed with G_s), so smooth components are
# preferred where the data allow it. Without that weighting all flux stays in the delta scale (the kernels have unit
# sum, so an equal L1 weight only penalises the total flux). Simulation (realistic noise, known truth): image-truth
# within 60'' 25-28 instead of 36 uJy for K = 10-30, no speckle on smooth emission. Real data: K = 10 is neutral or
# halves stripe artefacts; K = 30 smears a slightly resolved bright core (DR 120k -> 100k).
MS_SCALES_BEAMS = (0., 1., 2., 4.)
MS_K = 10.


# ------------------------------------------------------------------ files

def channel_names(base, suffix, nchan):
    """
    File names of the channel images of a WSClean run.

    Parameters
    ----------
    base : str
        WSClean -name.
    suffix : str
        Image type, for example 'model', 'image', 'dirty', 'psf'.
    nchan : int
        Number of output channels.

    Returns
    -------
    list of str
        ``base-XXXX-suffix.fits`` per channel, or ``[base-suffix.fits]`` for one channel.
    """
    if nchan == 1:
        return [base + '-' + suffix + '.fits']
    return [base + '-' + str(c).zfill(4) + '-' + suffix + '.fits' for c in range(nchan)]


def mfs_name(base, suffix, nchan):
    """MFS image name of a WSClean run (``base-MFS-suffix.fits``), None for one channel."""
    return None if nchan == 1 else base + '-MFS-' + suffix + '.fits'


def full_psf_base(dirtybase):
    """
    WSClean -name of the extra full-size PSF run of the fit (needed with -dd-psf-grid, see
    full_psf_names); its files are removed together with those of ``dirtybase``.
    """
    return dirtybase + '-fullpsf'


def full_psf_names(dirtybase, nchan):
    """
    Full-size PSF images of the fit, for the coupling between the parts of the region: the normal
    PSFs of the dirty run, or, with -dd-psf-grid (which writes only PSFs of the size of a grid
    cell), those of the extra PSF-only run (full_psf_base).
    """
    names = channel_names(dirtybase, 'psf', nchan)
    if all(os.path.isfile(n) for n in names):
        return names
    return channel_names(full_psf_base(dirtybase), 'psf', nchan)


def existing_fits(path):
    """
    The file of a FITS image as it is on disk: ``path``, or its gzip (.gz, model images) or FITS tile
    compressed (.fz, channel images with --compress-channel-images) version; None if there is none.
    """
    for name in (path, path + '.gz', path + '.fz'):
        if os.path.isfile(name):
            return name
    return None


def image_header(path):
    """Header of the image of a FITS file (``path``, .gz or .fz; for .fz the first extension holds the image)."""
    name = existing_fits(path)
    if name is None:
        raise FileNotFoundError(path)
    return fits.getheader(name, 1 if name.endswith('.fz') else 0)


def read2d(path):
    """Read the image plane of a FITS file as float64 (NaN/Inf -> 0); also reads .fits.gz and .fits.fz."""
    name = existing_fits(path)
    if name is None:
        raise FileNotFoundError(path)
    data = np.asarray(fits.getdata(name, 1 if name.endswith('.fz') else 0), dtype=float).squeeze()
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def write2d(path, data, template):
    """Write a 2D array into the image plane of a copy of the FITS file ``template``."""
    with fits.open(template) as hdul:
        hdul[0].data = data.reshape(hdul[0].data.shape).astype(hdul[0].data.dtype)
        hdul.writeto(path, overwrite=True)


def update2d(path, data):
    """Overwrite the image plane of the FITS file ``path`` with ``data``."""
    with fits.open(path) as hdul:
        hdul[0].data = data.reshape(hdul[0].data.shape).astype(hdul[0].data.dtype)
        hdul.writeto(path, overwrite=True)


def add2d(path, addition):
    """
    Add ``addition`` to the image plane of the FITS file ``path``.

    Blanked pixels (NaN or Inf, for example outside the primary-beam limit of an -image-pb.fits image) stay
    blanked; read2d would turn them into zeros, which later steps would take for data.
    """
    with fits.open(path) as hdul:
        data = hdul[0].data
        plane = np.asarray(data, dtype=float).reshape(addition.shape)
        blank = ~np.isfinite(plane)
        total = np.where(blank, 0.0, plane) + addition
        total[blank] = plane[blank]
        hdul[0].data = total.reshape(data.shape).astype(data.dtype)
        hdul.writeto(path, overwrite=True)


# ------------------------------------------------------------------ state

def set_workdir(path):
    """
    Use ``path`` as the WR-NNLS working directory (state, region and source files).

    facetselfcal uses the default ``wrnnls``; wsclean-wrnnls uses a directory per image name, so
    that several runs can share a directory.
    """
    global WRNNLS_DIR, STATE_FILE, REGION_FILE, SOURCES_FILE, SUMMARY_FILE
    WRNNLS_DIR = path
    STATE_FILE = os.path.join(WRNNLS_DIR, 'wrnnls_state.json')
    REGION_FILE = os.path.join(WRNNLS_DIR, 'wrnnls_region.fits')
    SOURCES_FILE = os.path.join(WRNNLS_DIR, 'wrnnls_sources.json')
    SUMMARY_FILE = os.path.join(WRNNLS_DIR, 'wrnnls_cycles.json')


def load_state():
    """The saved WR-NNLS-CLEAN state (dict), or None."""
    if not os.path.isfile(STATE_FILE):
        return None
    with open(STATE_FILE) as f:
        return json.load(f)


def save_state(state):
    """Save the WR-NNLS-CLEAN state (dict) to STATE_FILE."""
    os.makedirs(WRNNLS_DIR, exist_ok=True)
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=2)


def load_summary():
    """The per-round WR-NNLS summary (dict: round name -> entry), or {} if there is none."""
    try:
        with open(SUMMARY_FILE) as f:
            summary = json.load(f)
    except (OSError, ValueError):
        return {}
    return summary if isinstance(summary, dict) else {}


def update_summary(tag, entry):
    """
    Merge ``entry`` (dict) into the summary entry of round ``tag`` and save the summary.

    The summary is read by the HTML report (WR-NNLS section of the imaging page). It is written
    to a temporary file first, so that a report made at the same time never reads half a file.
    """
    summary = load_summary()
    current = summary.get(tag) if isinstance(summary.get(tag), dict) else {}
    current.update(entry)
    summary[tag] = current
    os.makedirs(WRNNLS_DIR, exist_ok=True)
    tmp = SUMMARY_FILE + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(summary, f, indent=1)
    os.replace(tmp, SUMMARY_FILE)


def pack_region(region):
    """A boolean 2D region as (packed bits, shape), to store it compactly in an npz file."""
    region = np.asarray(region, bool)
    return np.packbits(region, axis=None), np.array(region.shape)


def unpack_region(bits, shape):
    """The boolean 2D region stored by pack_region."""
    shape = tuple(int(n) for n in shape)
    return np.unpackbits(bits, count=int(np.prod(shape))).astype(bool).reshape(shape)


def load_region(template=None):
    """
    The saved region as a boolean 2D array, on the pixel grid of ``template`` if given.

    The region is saved with the WCS of the image it was made from. If the template image has
    another size or pixel scale (for example after a restart with a different --imsize), or its
    centre differs by more than half a pixel, the region is regridded (nearest pixel in the sky).

    Parameters
    ----------
    template : str or None
        FITS image whose pixel grid the region is needed on.

    Returns
    -------
    numpy.ndarray of bool
        The region.
    """
    region = read2d(REGION_FILE) > 0.5
    if template is None or not os.path.isfile(template):
        return region
    return regrid_region(region, REGION_FILE, template)


def regrid_region(region, region_image, template):
    """
    Put a region (on the grid of ``region_image``) on the pixel grid of ``template``.

    Nothing is done if both grids have the same size and pixel scale and their centres agree to
    within half a pixel (a sub-pixel grid shift does not move the region).

    Parameters
    ----------
    region : numpy.ndarray of bool
        Region on the grid of ``region_image``.
    region_image : str
        FITS image with the WCS of ``region``.
    template : str
        FITS image with the target grid.

    Returns
    -------
    numpy.ndarray of bool
        Region on the grid of ``template``.
    """
    from astropy.wcs import WCS
    h0, h1 = fits.getheader(region_image), fits.getheader(template)
    shape1 = (h1['NAXIS2'], h1['NAXIS1'])
    w0, w1 = WCS(h0).celestial, WCS(h1).celestial
    same_scale = abs(abs(h0['CDELT2']) - abs(h1['CDELT2'])) < 1e-3 * abs(h0['CDELT2'])
    if region.shape == shape1 and same_scale:
        ra, dec = w1.wcs_pix2world([[shape1[1] // 2, shape1[0] // 2]], 0)[0]
        x0, y0 = w0.wcs_world2pix([[ra, dec]], 0)[0]
        if abs(x0 - shape1[1] // 2) < 0.5 and abs(y0 - shape1[0] // 2) < 0.5:
            return region
    yy, xx = np.indices(shape1)
    ra, dec = w1.wcs_pix2world(xx.ravel(), yy.ravel(), 0)
    x0, y0 = w0.wcs_world2pix(ra, dec, 0)
    ix, iy = np.rint(x0).astype(int), np.rint(y0).astype(int)
    inside = (ix >= 0) & (ix < region.shape[1]) & (iy >= 0) & (iy < region.shape[0])
    out = np.zeros(yy.size, dtype=bool)
    out[inside] = region[iy[inside], ix[inside]]
    msg = 'WR-NNLS region regridded from %s to the grid of %s: %d -> %d pixels' % (
        region_image, template, int(region.sum()), int(out.sum()))
    terminal_print(msg)
    get_logger().info(msg)
    return out.reshape(shape1)


# ------------------------------------------------------------------ pixel grid shift

def image_centre_world(fitsfile):
    """RA, Dec (deg) of the centre pixel (N/2, 0-based) of a WSClean image: its phase centre or -shift."""
    from astropy.wcs import WCS
    header = fits.getheader(fitsfile)
    ra, dec = WCS(header).celestial.wcs_pix2world([[header['NAXIS1'] // 2, header['NAXIS2'] // 2]], 0)[0]
    return float(ra) % 360., float(dec)


def ms_phase_centre(ms):
    """RA, Dec (deg) of the phase centre of a Measurement Set (first field)."""
    from casacore.tables import table  # type: ignore
    with table(ms + '::FIELD', ack=False) as t:
        ra, dec = t.getcol('PHASE_DIR')[0, 0]
    return float(np.degrees(ra)) % 360., float(np.degrees(dec))


def shift_option(ra, dec):
    """WSClean -shift option for a position in degrees."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    sc = SkyCoord(ra * u.deg, dec * u.deg)
    return '-shift %s %s ' % (sc.ra.to_string(unit=u.hour, sep='hms', precision=5),
                              sc.dec.to_string(unit=u.deg, sep='dms', precision=4, alwayssign=True))


def shift_position(option):
    """RA, Dec (deg) of a WSClean -shift option as written by shift_option."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    parts = option.split()
    sc = SkyCoord(parts[1], parts[2], unit=(u.hourangle, u.deg))
    return float(sc.ra.deg) % 360., float(sc.dec.deg)


def separation_arcsec(ra1, dec1, ra2, dec2):
    """Angular separation in arcsec between two positions in degrees."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    return SkyCoord(ra1 * u.deg, dec1 * u.deg).separation(SkyCoord(ra2 * u.deg, dec2 * u.deg)).arcsec


def peak_offset_2d(box):
    """
    Sub-pixel offset of the maximum of a 3x3 box centred on the brightest pixel.

    A quadratic with the cross term, a + b x + c y + d x^2 + e x y + f y^2, is fitted (least squares)
    to the logarithm of the pixel values, which is exact for a Gaussian peak of any orientation. A
    parabola through the row and column of the peak (the previous estimator) is biased for a tilted,
    elongated beam: by 0.3 pixel for a 3:1 beam at position angle 78 degrees.

    Parameters
    ----------
    box : numpy.ndarray
        3x3 pixel values, the brightest pixel in the centre.

    Returns
    -------
    tuple of float
        (dy, dx) in pixels, each within -1..1 (a narrow tilted beam can peak more than half a
        pixel from its brightest pixel); 0, 0 when the box has no maximum.
    """
    box = np.asarray(box, dtype=float)
    if box.shape != (3, 3) or not np.all(np.isfinite(box)):
        return 0., 0.
    vals = np.log(box) if np.all(box > 0) else box  # the values themselves if the peak has negative wings
    gy, gx = np.mgrid[-1:2, -1:2]
    gx, gy, vals = gx.ravel(), gy.ravel(), vals.ravel()
    design = np.stack([np.ones(9), gx, gy, gx ** 2, gx * gy, gy ** 2], axis=1)
    _, b, c, d, e, f = np.linalg.lstsq(design, vals, rcond=None)[0]
    hess = np.array([[2 * d, e], [e, 2 * f]])
    if not (hess[0, 0] < 0 and np.linalg.det(hess) > 0):  # not a maximum
        return 0., 0.
    dx, dy = np.linalg.solve(hess, [-b, -c])
    return float(np.clip(dy, -1., 1.)), float(np.clip(dx, -1., 1.))


def grid_shift_for_peak(imagename, xs=None, roll=(0, 0)):
    """
    WSClean -shift that puts the brightest compact source on a pixel centre.

    The sub-pixel position of the source is the maximum of a 2D quadratic fitted to the 3x3 pixels
    around the image peak (peak_offset_2d; used by facetselfcal, on the dirty image of the region
    data), or the flux-weighted centre of the positive
    model in the 3x3 pixels around its brightest pixel (``xs`` given). The latter depends on the
    starting point of the fit (in a test -0.27 or -0.01 pixel for the same data), so it is not used. The image centre is moved by that fraction of a pixel, so the image layout is unchanged.
    A positive pixel model cannot represent a point source between pixel centres (in a test the
    model error was 27% at the longest baselines for a core 0.37, 0.27 pixel off-centre).

    Parameters
    ----------
    imagename : str
        Image (with the grid that is shifted) used for the WCS and, without ``xs``, the peak.
    xs : numpy.ndarray or None
        Positive model per channel (nchan, ny, nx) on the grid of ``imagename``.
    roll : tuple of int
        (ry, rx) when ``imagename`` is on the fit grid of fit_grid_roll (fit pixel = main-grid pixel +
        roll): the shift is then that of the main grid (its centre moved by the same fraction).

    Returns
    -------
    str
        The -shift option, and the offsets (dy, dx) in pixels.
    """
    from astropy.wcs import WCS
    header = fits.getheader(imagename)
    if xs is not None and np.any(xs > 0):
        xm = xs.sum(axis=0)
        py, px = np.unravel_index(np.argmax(xm), xm.shape)
        box = xm[py - 1:py + 2, px - 1:px + 2]
        gy, gx = np.mgrid[-1:2, -1:2]
        dy, dx = (box * gy).sum() / box.sum(), (box * gx).sum() / box.sum()
    else:
        im = read2d(imagename)
        py, px = np.unravel_index(np.argmax(im), im.shape)
        dy, dx = peak_offset_2d(im[py - 1:py + 2, px - 1:px + 2])
    ra, dec = WCS(header).celestial.wcs_pix2world([[header['NAXIS1'] // 2 + roll[1] + dx,
                                                     header['NAXIS2'] // 2 + roll[0] + dy]], 0)[0]
    return shift_option(float(ra) % 360., float(dec)), float(dy), float(dx)


def fit_grid_roll(region, image):
    """
    Integer pixel offset of the grid of the fit (dirty image + PSF) that centres the brightest source.

    WSClean computes the PSF for the image centre only. Away from it the PSF differs through the w-term
    (a source at l0 sees the uv coordinates shifted by w*l0): in a MeerKAT test (Dec +26 deg) the dirty image
    minus the image-centre PSF ~3.4e-6 of the flux per arcsec of offset near the source (core 36" off
    centre: true residual of the fit 16-34 instead of 3-6 uJy/beam per channel). The fit grid is the
    image grid moved by whole pixels, so that the brightest pixel of ``image`` in the region is at its
    centre (N/2); clipped so that the whole region stays on the grid. The pixels of both grids
    coincide (in a test the dirty images were equal to 6e-8 of the peak), so the model is moved back by the same offset.

    Parameters
    ----------
    region : numpy.ndarray of bool
        Region of the positive model on the image grid.
    image : numpy.ndarray
        Image on the same grid (the previous image).

    Returns
    -------
    tuple of int
        (ry, rx): fit-grid pixel = image-grid pixel + (ry, rx).
    """
    ny, nx = region.shape
    ys, xs = np.nonzero(region)
    if len(ys) == 0:
        return (0, 0)
    peak = np.unravel_index(np.argmax(np.where(region, np.nan_to_num(image), -np.inf)), region.shape)
    ry = int(np.clip(ny // 2 - peak[0], -ys.min(), ny - 1 - ys.max()))
    rx = int(np.clip(nx // 2 - peak[1], -xs.min(), nx - 1 - xs.max()))
    return (ry, rx)


def fit_grid_shift(imagename, roll):
    """WSClean -shift of the fit grid: the sky position of image-grid pixel (N/2 - ry, N/2 - rx) of ``imagename``."""
    from astropy.wcs import WCS
    header = fits.getheader(imagename)
    ra, dec = WCS(header).celestial.wcs_pix2world([[header['NAXIS1'] // 2 - roll[1], header['NAXIS2'] // 2 - roll[0]]], 0)[0]
    return shift_option(float(ra) % 360., float(dec))


def wsclean_shift_for_model(base, mslist, active):
    """
    WSClean -shift option for predicting the model images ``base-*model*.fits``.

    Only used when a grid shift is active in the run (``active``): model images made on a shifted
    grid get -shift with their centre, model images made before the shift get none.

    Parameters
    ----------
    base : str
        WSClean -name of the model images.
    mslist : list of str or str
        Measurement Sets (the phase centre of the first is used).
    active : bool or str
        Whether a grid shift is in use in this run.

    Returns
    -------
    str
        '-shift ... ' or ''.
    """
    if not active:
        return ''
    names = sorted(glob.glob(base + '-????-model*.fits')) or sorted(glob.glob(base + '-model*.fits'))
    if len(names) == 0:
        return ''
    ms = mslist if isinstance(mslist, str) else mslist[0]
    ra, dec = image_centre_world(names[0])
    ra0, dec0 = ms_phase_centre(ms)
    if separation_arcsec(ra, dec, ra0, dec0) < 1e-3:
        return ''
    return shift_option(ra, dec)


# ------------------------------------------------------------------ region

def beam_fwhm_pixels(header):
    """Restoring beam major axis FWHM in pixels from an image header."""
    return header['BMAJ'] / abs(header['CDELT2'])


# at most this many sources get their own island
MAX_ISLANDS = 10


def source_islands(image, island_min_dr=None, peak_fraction=REGION_PEAK_FRACTION, max_islands=MAX_ISLANDS):
    """
    Islands of the bright sources in an image.

    The brightest source always gets an island. Other sources get one if their own peak over the
    image rms (mad) is at least ``island_min_dr``. The island of a source is its connected emission
    above ``peak_fraction`` of its own peak.

    Parameters
    ----------
    image : numpy.ndarray
        Restored image.
    island_min_dr : float or None
        Minimum peak/sigma for sources other than the brightest (None: only the brightest).
    peak_fraction : float
        Island threshold as a fraction of the source's peak.
    max_islands : int
        Maximum number of islands.

    Returns
    -------
    list of numpy.ndarray of bool
        One mask per island, brightest first.
    list of float
        Peak of each island.
    """
    sigma = 1.4826 * np.median(np.abs(image - np.median(image)))
    peak = np.max(image)
    candidates = [(peak, np.unravel_index(np.argmax(image), image.shape))]
    if island_min_dr is not None:
        labels, n = scipy.ndimage.label(image > island_min_dr * sigma)
        for k in range(1, n + 1):
            comp = labels == k
            pk = np.max(np.where(comp, image, -np.inf))
            pos = np.unravel_index(np.argmax(np.where(comp, image, -np.inf)), image.shape)
            if pos != candidates[0][1]:
                candidates.append((pk, pos))
    candidates.sort(key=lambda c: -c[0])
    islands, peaks, covered = [], [], np.zeros(image.shape, bool)
    for pk, pos in candidates[:max_islands]:
        if covered[pos]:  # already in the island of a brighter source
            continue
        labels, _ = scipy.ndimage.label(image > peak_fraction * pk)
        island = labels == labels[pos]
        islands.append(island)
        peaks.append(pk)
        covered |= island
    return islands, peaks


def select_region(imagename, fitsmask=None, ds9region=None,
                  peak_fraction=REGION_PEAK_FRACTION, margin_beams=REGION_MARGIN_BEAMS, island_min_dr=None):
    """
    Choose the pixels that get a positive model, and save them to REGION_FILE.

    Automatic: the islands of the bright sources (see source_islands: the brightest source, plus
    other sources with peak/sigma >= ``island_min_dr``), each grown by ``margin_beams``
    restoring-beam FWHM. With a clean mask, the grown part is limited to the mask (the islands
    themselves are always kept). With ``ds9region`` the region file is used; each separate piece of it
    (shapes that touch or overlap form one piece) becomes one part of the fit (see region_components).
    The bounding box of each island must be smaller than half the image, so that the PSF covers it.

    Parameters
    ----------
    imagename : str
        Restored (MFS) image the region is based on.
    fitsmask : str or None
        Clean mask FITS image (non-zero inside the mask).
    ds9region : str or None
        DS9 region file, overrides the automatic region.
    peak_fraction : float
        Island threshold as a fraction of the source's peak.
    margin_beams : float
        Margin around the islands in restoring-beam FWHM.
    island_min_dr : float or None
        Minimum peak/sigma for an island of a source other than the brightest.

    Returns
    -------
    numpy.ndarray of bool
        The region.
    """
    image = read2d(imagename)
    header = fits.getheader(imagename)
    if ds9region is not None:
        region = ds9_mask(ds9region, imagename)
        # one part of the fit per separate piece of the region (shapes that touch or overlap form one piece)
        labels, npieces = scipy.ndimage.label(region)
        pieces = [labels == k for k in range(1, npieces + 1)]
        peaks = [float(np.max(np.where(p, image, -np.inf))) for p in pieces]
        order = np.argsort(peaks)[::-1]
        save_sources(imagename, [np.unravel_index(np.argmax(np.where(pieces[k], image, -np.inf)), image.shape)
                                 for k in order], [peaks[k] for k in order], ds9region=ds9region)
        how = 'DS9 region %s, %d separate piece(s)' % (ds9region, npieces)
    else:
        islands, peaks = source_islands(image, island_min_dr, peak_fraction)
        margin = margin_beams * beam_fwhm_pixels(header)
        region = np.zeros(image.shape, bool)
        for island in islands:
            region |= scipy.ndimage.distance_transform_edt(~island) <= margin
        allislands = np.any(islands, axis=0)
        if fitsmask is not None and os.path.isfile(fitsmask):
            mask = read2d(fitsmask) > 0
            if mask.shape == region.shape:
                region &= (mask | allislands)
        how = '%d island(s) of sources with peaks %s mJy, above %.3g of their peak + %.1f beams' % (
            len(islands), ', '.join('%.0f' % (pk * 1e3) for pk in peaks), peak_fraction, margin_beams)
        save_sources(imagename, [np.unravel_index(np.argmax(np.where(isl, image, -np.inf)), image.shape)
                                 for isl in islands], peaks)

    # each connected part of the region must fit in half the image, so that the PSF covers it
    ny, nx = region.shape
    labels, n = scipy.ndimage.label(region)
    for k, sl in enumerate(scipy.ndimage.find_objects(labels), start=1):
        if (sl[0].stop - sl[0].start) > ny // 2 or (sl[1].stop - sl[1].start) > nx // 2:
            part = labels == k
            py, px = np.unravel_index(np.argmax(np.where(part, image, -np.inf)), image.shape)
            box = np.zeros_like(region)
            box[max(0, py - ny // 4):py + ny // 4, max(0, px - nx // 4):px + nx // 4] = True
            region &= ~part | box
            msg = 'WR-NNLS region part larger than half the image; limited to %d x %d pixels around its peak' \
                  % (ny // 2, nx // 2)
            terminal_print(msg)
            get_logger().warning(msg)
    if not region.any():
        raise ValueError('WR-NNLS region is empty')

    os.makedirs(WRNNLS_DIR, exist_ok=True)
    write2d(REGION_FILE, region.astype(np.float32), imagename)
    msg = 'WR-NNLS region (%s): %d pixels, saved to %s' % (how, int(region.sum()), REGION_FILE)
    terminal_print(msg)
    get_logger().info(msg)
    return region


def refine_region(region, imagename, nsigma=REGION_NSIGMA, peak_fraction=REGION_PEAK_FRACTION):
    """
    Limit the region to the emission above ``nsigma`` times the rms of an image, plus the island of
    the brightest source (its connected emission above ``peak_fraction`` of the peak).

    The region saved when WR-NNLS-CLEAN switches on is the outer boundary; this limit is applied in
    every cycle with the newest image, so it follows the improving image.

    Parameters
    ----------
    region : numpy.ndarray of bool
        Outer boundary (the saved region).
    imagename : str
        Restored image of the previous cycle (same pixel grid, up to a sub-pixel shift).
    nsigma : float
        Threshold in units of the mad rms of the image.
    peak_fraction : float
        Threshold of the island of the brightest source, as a fraction of the peak.

    Returns
    -------
    numpy.ndarray of bool
        The region for this cycle.
    """
    if not os.path.isfile(imagename):
        return region
    image = read2d(imagename)
    if image.shape != region.shape:
        return region
    sigma = 1.4826 * np.median(np.abs(image - np.median(image)))
    labels, _ = scipy.ndimage.label(image > peak_fraction * np.max(image))
    island = labels == labels[np.unravel_index(np.argmax(image), image.shape)]
    refined = region & ((image > nsigma * sigma) | island)
    msg = ('WR-NNLS region limited to emission above %.1f sigma (%.2f uJy/beam) in %s: %d of %d pixels'
           % (nsigma, sigma * 1e6, imagename, int(refined.sum()), int(region.sum())))
    terminal_print(msg)
    get_logger().info(msg)
    return refined if refined.any() else region


def facet_labels(facetregions, imagename):
    """
    Facet number per pixel of a DS9 facet region file (as given to WSClean -facet-regions) on the grid
    of an image: the index of the polygon in the file, -1 outside all facets.
    """
    import pyregion  # only needed here
    from submods.fits_utils import flatten
    shapes = pyregion.open(facetregions)
    with fits.open(imagename) as hdu:
        hduflat = flatten(hdu)
        labels = np.full(hduflat.data.shape, -1, dtype=int)
        for k in range(len(shapes)):
            mask = np.asarray(shapes[k:k + 1].get_mask(hdu=hduflat), dtype=bool)
            labels[mask & (labels < 0)] = k
    return labels


def warn_facet_crossing(region, imagename, facetregions, boundary=None):
    """
    Warn for every part of the region (see region_components) that crosses a facet border.

    The fit uses one PSF per part, while with facet solutions WSClean images each side of a facet border
    with the solutions of its own facet: the sidelobes of the emission on one side, seen on the other
    side, then carry the ratio of the two facets' gains and are not PSF-shaped.

    Parameters
    ----------
    region : numpy.ndarray of bool
        Region of the positive model on the grid of ``imagename``.
    imagename : str
        Image of the previous cycle (orders the parts and gives the grid).
    facetregions : str
        DS9 facet region file (WSClean -facet-regions).
    boundary : list of (y, x), numpy.ndarray of int, or None
        See region_components (on the grid of ``imagename``).

    Returns
    -------
    list of int
        Indices (from 0, brightest part first) of the parts that cross a facet border.
    """
    image = read2d(imagename)
    labels = facet_labels(facetregions, imagename)
    if labels.shape != region.shape:
        return []
    crossing = []
    parts = region_components(region, image, boundary)
    for k, part in enumerate(parts):
        ids, counts = np.unique(labels[part], return_counts=True)
        if len(ids) < 2:
            continue
        crossing.append(k)
        py, px = np.unravel_index(np.argmax(np.where(part, image, -np.inf)), image.shape)
        where = ', '.join(('%d pixels outside all facets' if i < 0 else '%d pixels in facet ' + str(i)) % n
                          for i, n in zip(ids.tolist(), counts.tolist()))
        msg = ('WR-NNLS: part %d of %d of the region (%d pixels, peak %.1f mJy/beam at pixel x %d, y %d) crosses '
               'a facet border: %s. The fit uses one PSF per part, while WSClean images each side of the border '
               'with the '
               'solutions of its own facet, so the fit is less accurate there (the residual fit corrects this from '
               'cycle to cycle, but not in the first WR-NNLS cycle). Keep each part inside one facet, for example '
               'with a facet direction on this source.'
               % (k + 1, len(parts), int(part.sum()), image[py, px] * 1e3, px, py, where))
        terminal_print(msg)
        get_logger().warning(msg)
    return crossing


def region_box(region):
    """Slices of the bounding box of the region."""
    ys, xs = np.nonzero(region)
    return slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)


# ------------------------------------------------------------------ fit

def conv_fft_shape(boxshape, halfsize):
    """
    FFT size for the linear convolution of an array of ``boxshape`` with a kernel of half-size ``halfsize``
    (2 * halfsize + 1 pixels per axis), when only the result on the box itself is needed.

    A circular convolution of N >= box + halfsize pixels per axis is then exact: the wrapped-around terms would
    need an offset of at least N - (box - 1) > halfsize between two box pixels, where the kernel is zero. (The
    full linear convolution needs box + 2 * halfsize, 2.25 times more pixels for a kernel as large as the box.)
    The last axis is a real transform, for which only the factors 2, 3 and 5 are fast.

    Returns
    -------
    tuple of int
        (ny, nx).
    """
    return (scipy.fft.next_fast_len(int(boxshape[0] + halfsize[0])),
            scipy.fft.next_fast_len(int(boxshape[1] + halfsize[1]), real=True))


def _kernel_transform(kernel, boxshape):
    """
    Transform of a centred kernel (odd size) for the convolution of box-size arrays (see conv_fft_shape).

    The kernel is cut to the offsets that occur between two pixels of the box (at most box - 1 per axis) and
    put with its centre at pixel (0, 0) of the FFT grid, wrapped around, so that the result of the convolution
    starts at pixel (0, 0).

    Returns
    -------
    tuple
        (FFT shape, real-to-complex transform of the kernel on that grid).
    """
    by, bx = boxshape
    cy, cx = kernel.shape[0] // 2, kernel.shape[1] // 2
    ky, kx = min(cy, by - 1), min(cx, bx - 1)
    shape = conv_fft_shape(boxshape, (ky, kx))
    padded = np.zeros(shape)
    padded[np.ix_(np.arange(-ky, ky + 1) % shape[0], np.arange(-kx, kx + 1) % shape[1])] = \
        kernel[cy - ky:cy + ky + 1, cx - kx:cx + kx + 1]
    return shape, scipy.fft.rfft2(padded)


class _KernelOperator:
    """
    Linear (zero-padded, not circular) convolution of box-size arrays with a centred kernel, on the box.

    The array that is convolved must be zero outside the box, and only the result on the box is returned
    (see conv_fft_shape).
    """

    def __init__(self, kernel, boxshape):
        self.by, self.bx = boxshape
        self.shape, self.fkernel = _kernel_transform(kernel, boxshape)

    def __call__(self, x):
        out = scipy.fft.irfft2(scipy.fft.rfft2(x, s=self.shape) * self.fkernel, s=self.shape)
        return out[:self.by, :self.bx]


class _PSFOperator(_KernelOperator):
    """Convolution with the PSF over a box, with zero padding (linear, not circular)."""

    def __init__(self, psf, boxshape):
        by, bx = boxshape
        cy, cx = psf.shape[0] // 2, psf.shape[1] // 2  # WSClean puts the PSF peak at N/2
        ky = min(by - 1, cy, psf.shape[0] - cy - 1)
        kx = min(bx - 1, cx, psf.shape[1] - cx - 1)
        super().__init__(psf[cy - ky:cy + ky + 1, cx - kx:cx + kx + 1], boxshape)


class _ScaleOperator:
    """
    The scales of the multi-scale model on a box: sum_s G_s (*) a_s (synth) and its adjoint G_s (*) r per scale.

    G_s is a delta function for a scale of 0 and a unit-sum Gaussian otherwise (gaussian_kernel). All Gaussians
    share one FFT grid, so the sum over the scales is taken in the Fourier plane and needs one inverse transform
    (and the adjoint one forward transform) instead of one per scale. The kernels are symmetric, so the adjoint
    is a convolution with the same kernels.
    """

    def __init__(self, scales, boxshape):
        self.by, self.bx = boxshape
        self.nscale = len(scales)
        self.delta = [k for k, s in enumerate(scales) if s <= 0]
        self.gauss = [k for k, s in enumerate(scales) if s > 0]
        self.shape, self.fkernels = None, None
        if self.gauss:
            kernels = [gaussian_kernel(scales[k]) for k in self.gauss]
            half = max(kernel.shape[0] // 2 for kernel in kernels)
            # all kernels on the grid of the largest one (a smaller kernel is zero-padded to that size)
            padded = [np.pad(kernel, half - kernel.shape[0] // 2) for kernel in kernels]
            transforms = [_kernel_transform(kernel, boxshape) for kernel in padded]
            self.shape = transforms[0][0]
            self.fkernels = np.array([fk for _, fk in transforms])

    def synth(self, a):
        """sum_s G_s (*) a_s on the box, for amplitudes ``a`` of shape (nscale, by, bx)."""
        out = np.zeros((self.by, self.bx))
        for k in self.delta:
            out += a[k]
        if self.gauss:
            fa = scipy.fft.rfft2(a[self.gauss], s=self.shape)
            fa *= self.fkernels
            out += scipy.fft.irfft2(fa.sum(axis=0), s=self.shape)[:self.by, :self.bx]
        return out

    def adjoint(self, r):
        """G_s (*) r on the box per scale, shape (nscale, by, bx)."""
        out = np.empty((self.nscale, self.by, self.bx))
        for k in self.delta:
            out[k] = r
        if self.gauss:
            fr = scipy.fft.rfft2(r, s=self.shape)
            out[self.gauss] = scipy.fft.irfft2(fr * self.fkernels, s=self.shape)[:, :self.by, :self.bx]
        return out


def gaussian_kernel(fwhm):
    """Unit-sum circular Gaussian kernel of the given FWHM in pixels (a delta function for fwhm <= 0)."""
    if fwhm <= 0:
        return np.ones((1, 1))
    sigma = fwhm / 2.3548
    r = int(np.ceil(3.5 * sigma))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    kernel = np.exp(-0.5 * (x * x + y * y) / sigma ** 2)
    return kernel / kernel.sum()


def multiscale_scales(header):
    """FWHM in pixels of the multi-scale kernels (MS_SCALES_BEAMS times the geometric-mean beam FWHM)."""
    fwhm = np.sqrt(header['BMAJ'] * header['BMIN']) / abs(header['CDELT2'])
    return [s * fwhm for s in MS_SCALES_BEAMS]


def penalty_mask(region, scales):
    """Pixels used for the noise per scale: outside the region grown by the FWHM of the largest kernel."""
    outside = ~scipy.ndimage.binary_dilation(region, iterations=max(1, int(round(max(scales)))))
    if outside.sum() < 0.1 * outside.size:
        outside = ~region
    return outside


def scale_penalties(residual, outside, scales):
    """
    MS_K times the noise of a residual image per scale.

    The residual is smoothed with each kernel and the noise is the mad of the ``outside`` pixels.

    Returns
    -------
    numpy.ndarray or None
        Penalty per scale (Jy/beam), None if the residual has no noise (no data).
    """
    lam = []
    for s in scales:
        smooth = residual if s <= 0 else scipy.ndimage.gaussian_filter(residual, s / 2.3548, truncate=3.5)
        v = smooth[outside]
        lam.append(MS_K * 1.4826 * np.median(np.abs(v - np.median(v))))
    return np.array(lam) if lam[0] > 0 else None


def channel_grid(names):
    """
    Frequency, width and WSClean weight (WSCIMGWG) of channel images.

    Returns
    -------
    tuple of numpy.ndarray
        (freq, width, weight) in Hz, Hz and WSClean weight units; NaN/0 for a missing image.
    """
    freq, width, weight = [], [], []
    for name in names:
        if existing_fits(name) is None:
            freq.append(np.nan), width.append(np.nan), weight.append(0.0)
            continue
        header = image_header(name)
        freq.append(float(header.get('CRVAL3', np.nan)))
        width.append(abs(float(header.get('CDELT3', np.nan))))
        weight.append(float(header.get('WSCIMGWG', 0.0)))
    return np.array(freq), np.array(width), np.array(weight)


def channel_data_weights(psfnames, imagenames):
    """
    Data weight per output channel: the visibility weight sum (WSCVWSUM) of the PSF images (0 for a channel
    without data), or, if no PSF has it, the imaging weight sum (WSCIMGWG) of the channel images.

    With Briggs weighting the imaging weight sum hardly drops for a heavily flagged channel (the remaining sparse
    uv cells are up-weighted); the visibility weight sum does.

    Parameters
    ----------
    psfnames : list of str
        PSF image per channel.
    imagenames : list of str
        Channel images (dirty or image) for the fallback.

    Returns
    -------
    numpy.ndarray
        Weight per channel (0 for a missing image).
    """
    fallback = channel_grid(imagenames)[2]
    vws = []
    for name in psfnames:
        try:
            vws.append(float(fits.getheader(name).get('WSCVWSUM', 0.0)))
        except (OSError, FileNotFoundError):
            vws.append(0.0)
    vws = np.array(vws)
    return vws if np.any(vws > 0) else fallback


def map_channel_penalties(lams_prev, grid_prev, grid_new):
    """
    Penalties per scale for other output channels, from those of the previous channels.

    A new channel gets the penalties of the previous channel nearest in frequency, scaled with
    sqrt(W_prev / W_new), W = WSClean weight of the channel image (WSCIMGWG). For thermal noise this scaling
    is exact for any channel width and flagging; calibration errors in the residual do not scale with the
    weight, so the result is an estimate, used for the one cycle after the channels change (the next cycle
    measures the penalties again).

    Parameters
    ----------
    lams_prev : list
        Penalties per previous channel (array per scale, or None), from scale_penalties.
    grid_prev, grid_new : tuple
        (freq, width, weight) of the previous and new channels, from channel_grid.

    Returns
    -------
    list or None
        Per new channel an array of penalties, or None for a channel without data or without a previous
        channel within one previous channel width; None if no channel could be mapped.
    """
    f_prev, w_prev, wt_prev = grid_prev
    f_new, _, wt_new = grid_new
    valid = np.array([lam is not None and wt > 0 and np.isfinite(f) for lam, f, wt in zip(lams_prev, f_prev, wt_prev)])
    if not np.any(valid):
        return None
    lams = []
    for f, wt in zip(f_new, wt_new):
        if not (wt > 0 and np.isfinite(f)):
            lams.append(None)
            continue
        dist = np.where(valid, np.abs(f_prev - f), np.inf)
        p = int(np.argmin(dist))
        lams.append(lams_prev[p] * np.sqrt(wt_prev[p] / wt) if dist[p] <= w_prev[p] else None)
    return lams if any(lam is not None for lam in lams) else None


def multiscale_penalties(prevbase, nchan_prev, nchan, region, scales, new_images=None):
    """
    L1 penalty per scale and channel for the multi-scale fit: MS_K times the noise of each scale.

    The noise image of a channel is the residual of the previous cycle, image - model (*) restoring beam
    (the channel residual images are not kept; for a WR-NNLS image the model includes the positive model, which
    the image also restores). It is smoothed with each kernel, and the mad outside the region (grown by the FWHM of
    the largest kernel) gives the noise of that scale. An image-plane residual (dirty minus PSF (*) model) does not
    work: the dirty image of a bright source differs from PSF (*) model by ~1e-5 of its flux over the whole image
    (in a test 9-18 uJy/beam per channel against 10-16 thermal), which would double the penalties.

    If this cycle has other output channels than the previous one (a restart with another --channelsout, or
    --update-channelsout), the penalties of the previous channels are mapped to the new channels with
    map_channel_penalties, using the frequencies and weights of ``new_images``.

    Parameters
    ----------
    prevbase : str
        WSClean -name of the images of the previous cycle (restored channel images and model images).
    nchan_prev : int
        Number of output channels of the previous cycle.
    nchan : int
        Number of output channels of this cycle.
    region : numpy.ndarray of bool
        Region on the grid of the previous images.
    scales : list of float
        Kernel FWHM in pixels (0 = delta function).
    new_images : list of str or None
        Channel images of this cycle (for example the dirty images of the fit), for their frequencies and
        weights; needed only if the channels differ from the previous cycle.

    Returns
    -------
    list or None
        Per channel an array of penalties (Jy/beam, one per scale), or None for a channel without data or
        without images; None if no penalties could be derived (then the pixel model is used in this cycle).
    """
    if nchan_prev != nchan and new_images is None:
        return None
    imagenames = channel_names(prevbase, 'image', nchan_prev)
    modelnames = channel_names(prevbase, 'model', nchan_prev)
    outside = penalty_mask(region, scales)

    def channel_penalties(c):
        if existing_fits(imagenames[c]) is None or existing_fits(modelnames[c]) is None:
            return None
        image = read2d(imagenames[c])
        if not np.any(image):
            return None
        residual = image - restore(read2d(modelnames[c]), image_header(imagenames[c]))
        return scale_penalties(residual, outside, scales)

    # the channels are independent: in parallel processes, as many as the cores and the memory allow
    lams = [None] * nchan_prev

    def store(c, lam):
        lams[c] = lam

    nproc, workers = plan_channel_processes(nchan_prev, penalty_memory(region.shape), 'penalties')
    run_channel_fits(channel_penalties, list(range(nchan_prev)), nproc, workers, store)
    if nchan_prev == nchan:
        return lams
    return map_channel_penalties(lams, channel_grid(imagenames), channel_grid(new_images))


def _fista(x, step, cost, maxiter, tol):
    """
    FISTA iterations of the positive fits (proximal gradient steps with momentum).

    Every FIT_CHECK_EVERY iterations the cost is evaluated and compared with the cost at the last check at which
    it went down (the best iterate so far):

    - lower by more than ``tol`` (relative): continue;
    - lower by at most ``tol``: converged;
    - higher: the momentum has overshot. If the cost also changed by at most ``tol`` since the previous check,
      the fit has converged and the best iterate is returned; otherwise the momentum is restarted. A rise below
      ``tol`` has to count as converged: a restart at every check until the cost has crept below its earlier
      value again can take until ``maxiter``.

    Parameters
    ----------
    x : numpy.ndarray
        Starting point (feasible).
    step : callable
        ``step(z)``: the proximal gradient step from ``z`` with step size 1/L, as a new array.
    cost : callable
        ``cost(x)``: the function that is minimised.
    maxiter : int
        Maximum number of iterations.
    tol : float
        Relative change of the cost over FIT_CHECK_EVERY iterations to stop.

    Returns
    -------
    numpy.ndarray
        The solution.
    int
        Number of iterations.
    float
        Cost of the starting point.
    """
    z = x.copy()
    t = 1.0
    f_start = f_old = f_last = cost(x)  # f_old: cost of the best iterate, f_last: cost at the previous check
    best = x
    niter = 0
    for niter in range(1, maxiter + 1):
        xn = step(z)
        if niter % FIT_CHECK_EVERY == 0:
            f_new = cost(xn)
            if f_new > f_old:
                if abs(f_new - f_last) <= tol * abs(f_new):  # no progress within the tolerance: converged
                    x = best
                    break
                f_last = f_new
                t = 1.0  # restart the momentum
                z = x.copy()
                continue
            converged = abs(f_old - f_new) <= tol * abs(f_new)
            f_old = f_last = f_new
            best = xn
            if converged:
                x = xn
                break
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        # z = xn + ((t - 1) / tn) * (xn - x), without temporary arrays
        np.subtract(xn, x, out=z)
        z *= (t - 1.0) / tn
        z += xn
        x = xn
        t = tn
    else:  # stopped at maxiter: the last iterate, unless the best one at a check had a lower cost
        if best is not x and cost(x) > f_old:
            x = best
    return x, niter, f_start


def _lipschitz(normal, shape, mask):
    """
    Largest eigenvalue (times 1.01) of the positive semi-definite operator ``normal`` on arrays of ``shape`` that
    are zero outside ``mask``, from 30 power iterations: the Lipschitz constant of the gradient of the fit.
    """
    e = np.random.default_rng(0).standard_normal(shape) * mask
    for _ in range(30):
        e = normal(e)
        e /= np.linalg.norm(e)
    return 1.01 * np.sum(e * normal(e))


def _fit_multiscale_channel(dirty, psf, region, scales, lam, maxiter=FIT_MAXITER, tol=FIT_TOL):
    """
    Multi-scale positive fit of one output channel (see MS_SCALES_BEAMS).

    Minimises 0.5 X.(PSF*X) - h.X + sum_s lam_s sum(a_s) with X = M sum_s G_s (*) a_s, a_s >= 0 on the region
    (M the region mask, h the dirty image on the region), with FISTA; the proximal step of the weighted L1 norm
    and the positivity is max(a - step (gradient + lam), 0).

    Returns
    -------
    numpy.ndarray
        Positive model image (Jy/pixel), zero outside the region.
    dict
        Fit information (iterations, flux, flux per scale).
    """
    out = np.zeros_like(dirty)
    sy, sx = region_box(region)
    mask = region[sy, sx]
    op = _PSFOperator(psf, mask.shape)
    sop = _ScaleOperator(scales, mask.shape)
    h = dirty[sy, sx] * mask
    nscale = len(scales)
    lam = np.asarray(lam, dtype=float)[:, None, None]

    def synth(a):
        x = sop.synth(a)
        x *= mask
        return x

    def normal(a):
        """Gradient of the quadratic term: G^T M PSF M G a."""
        r = op(synth(a))
        r *= mask
        g = sop.adjoint(r)
        g *= mask
        return g

    def cost(a):
        x = synth(a)
        return 0.5 * np.sum(x * op(x) * mask) - np.sum(h * x) + np.sum(lam * a)

    gh = sop.adjoint(h)
    gh *= mask
    lip = _lipschitz(normal, (nscale,) + mask.shape, mask)

    def step(z):
        # max(z - (gradient - gh + lam) / lip, 0) on the region
        g = normal(z)
        g -= gh
        g += lam
        g /= lip
        np.subtract(z, g, out=g)
        np.maximum(g, 0.0, out=g)
        g *= mask
        return g

    a, niter, _ = _fista(np.zeros((nscale,) + mask.shape), step, cost, maxiter, tol)
    x = synth(a)
    out[sy, sx] = x
    return out, {'niter': niter, 'flux': float(x.sum()), 'npix_nonzero': int((x > 0).sum()), 'empty': False,
                 'scale_flux': [float(a[s].sum()) for s in range(nscale)]}


def _fit_anchored_channel(dirty, psf, prior, region, lam, maxiter=FIT_MAXITER, tol=FIT_TOL):
    """
    Positive fit of one output channel anchored to a prior model.

    Minimises 0.5 X.(PSF*X) - h.X + lam sum|X - P| with X >= 0 on the region (h the dirty image on the region,
    P >= 0 the prior), with FISTA. The proximal step is per pixel: soft thresholding of X - P by lam/L, then
    clipping at 0 (exact for P >= 0). A change of the model that the data do not measure gives no gain in the
    data term but costs lam per Jy, so there the model stays at the prior; where the data constrain the model
    (gain above lam) the correction follows them.

    Parameters
    ----------
    dirty : numpy.ndarray
        Dirty image of the data of the region.
    psf : numpy.ndarray
        PSF of the same run (peak 1, centred at N/2).
    prior : numpy.ndarray
        Prior model (Jy/pixel), e.g. interpolated in frequency from the neighbouring channels.
    region : numpy.ndarray of bool
        Region pixels.
    lam : float
        L1 penalty of the correction (Jy/beam).
    maxiter : int
        Maximum number of FISTA iterations.
    tol : float
        Relative change of the cost over FIT_CHECK_EVERY iterations to stop.

    Returns
    -------
    numpy.ndarray
        Positive model image (Jy/pixel), zero outside the region.
    dict
        Fit information (iterations, flux, flux of the prior, net and absolute change).
    """
    out = np.zeros_like(dirty)
    if not np.any(psf) or np.max(psf) <= 0:  # flagged output channel
        return out, {'niter': 0, 'flux': 0.0, 'empty': True}
    sy, sx = region_box(region)
    mask = region[sy, sx]
    op = _PSFOperator(psf, mask.shape)
    h = dirty[sy, sx] * mask
    p = np.maximum(prior[sy, sx], 0.0) * mask

    def normal(v):
        g = op(v)
        g *= mask
        return g

    lip = _lipschitz(normal, mask.shape, mask)
    thresh = lam / lip

    def cost(v):
        return 0.5 * np.sum(v * op(v) * mask) - np.sum(h * v) + lam * np.sum(np.abs(v - p))

    def step(z):
        # gradient step, soft thresholding of the difference with the prior, positivity
        g = normal(z)
        g -= h
        g /= lip
        np.subtract(z, g, out=g)
        g -= p
        d = np.abs(g)
        d -= thresh
        np.maximum(d, 0.0, out=d)
        np.sign(g, out=g)
        g *= d
        g += p
        np.maximum(g, 0.0, out=g)
        g *= mask
        return g

    x, niter, _ = _fista(p.copy(), step, cost, maxiter, tol)
    out[sy, sx] = x
    return out, {'niter': niter, 'flux': float(x.sum()), 'prior_flux': float(p.sum()),
                 'change': float((x - p).sum()), 'abs_change': float(np.abs(x - p).sum()),
                 'npix_nonzero': int((x > 0).sum()), 'empty': False}


def anchor_penalty(lams, good, dirty, region):
    """
    L1 penalty of the correction of an anchored channel (Jy/beam).

    With the multi-scale model: the median over the freely fitted channels of their delta-function penalty (the
    penalty of the channel itself comes from a residual without large-scale power and is too small). For the
    pixel model: MS_K times the mad of the dirty image outside the region (an image-plane noise, somewhat higher
    than the noise of the restored residual, see multiscale_penalties).

    Parameters
    ----------
    lams : list or None
        Penalties per channel and scale (see multiscale_penalties), or None for the pixel model.
    good : numpy.ndarray of int
        Freely fitted channels.
    dirty : numpy.ndarray
        Dirty image of the channel.
    region : numpy.ndarray of bool
        Region pixels.

    Returns
    -------
    float
    """
    if lams is not None:
        values = [lams[c][0] for c in good if lams[c] is not None]
        if values:
            return float(np.median(values))
    v = dirty[~region]
    v = v[v != 0]
    return MS_K * 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 0.0


def fit_positive_channel(dirty, psf, model_in, x0, region, maxiter=FIT_MAXITER, tol=FIT_TOL, scales=None, lam=None):
    """
    Fit a positive model to one output channel.

    With ``scales`` and ``lam`` (multi-scale model, see MS_SCALES_BEAMS) the model is a sum of non-negative
    delta-function and Gaussian components (``model_in`` and ``x0`` are not used); otherwise it is a
    non-negative pixel model as described below.

    Solves min 0.5 X.(PSF*X) - h.X with X >= 0 on the region pixels, where
    h = dirty + PSF*model_in (the data term without the predicted model inside the region).

    Parameters
    ----------
    dirty : numpy.ndarray
        Dirty image (natural weighting) of the data minus the predict of the model images.
    psf : numpy.ndarray
        PSF of the same run (peak 1, centred at N/2).
    model_in : numpy.ndarray
        Model image that was predicted and subtracted (Jy/pixel); only the region part is used.
    x0 : numpy.ndarray or None
        Starting model; None starts from max(model_in, 0).
    region : numpy.ndarray of bool
        Region pixels.
    maxiter : int
        Maximum number of FISTA iterations.
    tol : float
        Relative change of the cost over FIT_CHECK_EVERY iterations to stop.
    scales : list of float or None
        Kernel FWHM in pixels of the multi-scale model (0 = delta function); None for the pixel model.
    lam : numpy.ndarray or None
        L1 penalty per scale (Jy/beam), see multiscale_penalties.

    Returns
    -------
    numpy.ndarray
        Positive model image (Jy/pixel), zero outside the region.
    dict
        Fit information (iterations, cost, flux).
    """
    out = np.zeros_like(dirty)
    if not np.any(psf) or np.max(psf) <= 0:  # flagged output channel
        return out, {'niter': 0, 'flux': 0.0, 'empty': True}
    if scales is not None and lam is not None:
        return _fit_multiscale_channel(dirty, psf, region, scales, lam, maxiter=maxiter, tol=tol)
    sy, sx = region_box(region)
    mask = region[sy, sx]
    op = _PSFOperator(psf, mask.shape)
    m = np.where(mask, model_in[sy, sx], 0.0)
    h = (dirty[sy, sx] + op(m)) * mask
    x = np.maximum(m if x0 is None else x0[sy, sx], 0.0) * mask

    def normal(v):
        g = op(v)
        g *= mask
        return g

    lip = _lipschitz(normal, mask.shape, mask)

    def cost(v):
        return 0.5 * np.sum(v * op(v) * mask) - np.sum(h * v)

    def step(z):
        # max(z - gradient / lip, 0) on the region
        g = normal(z)
        g -= h
        g /= lip
        np.subtract(z, g, out=g)
        np.maximum(g, 0.0, out=g)
        g *= mask
        return g

    x, niter, f_start = _fista(x, step, cost, maxiter, tol)
    out[sy, sx] = x
    return out, {'niter': niter, 'cost_start': f_start, 'cost': cost(x), 'flux': float(x.sum()),
                 'npix_nonzero': int((x > 0).sum()), 'empty': False}


# ------------------------------------------------------------------ model variants (pb, fpb)

def near_region(region):
    """Pixels within 20 pixels of the region, where the variant/model ratio is fitted first."""
    return scipy.ndimage.binary_dilation(region, iterations=20)


def variant_ratio_coef(model, variant, near):
    """
    Coefficients of a smooth fit of variant/model (for example model-pb/model) over the image.

    The ratio is fitted with a quadratic surface in pixel coordinates (see ratio_map), from the
    pixels where both images have CLEAN flux, first near the region, otherwise over the whole image.

    Parameters
    ----------
    model : numpy.ndarray
        -model.fits image.
    variant : numpy.ndarray
        -model-pb.fits or -model-fpb.fits image of the same run and channel.
    near : numpy.ndarray of bool
        Pixels near the region of the positive model (near_region).

    Returns
    -------
    numpy.ndarray or None
        Six coefficients, or None if fewer than 6 pixels have CLEAN flux in both images.
    """
    ny, nx = model.shape
    for sel in (near, None):
        ok = (np.abs(model) > 0) & (np.abs(variant) > 0)
        if sel is not None:
            ok &= sel
        if ok.sum() >= 6:
            break
    if ok.sum() < 6:
        return None
    yy, xx = np.nonzero(ok)
    ratio = variant[ok] / model[ok]
    good = np.abs(ratio - np.median(ratio)) < 0.5 * abs(np.median(ratio))
    y = (yy[good] - ny / 2.) / ny
    x = (xx[good] - nx / 2.) / nx
    a = np.vstack([np.ones_like(x), x, y, x * x, x * y, y * y]).T
    w = np.abs(model[ok][good])
    return np.linalg.lstsq(a * w[:, None], ratio[good] * w, rcond=None)[0]


def ratio_map(coef, shape, step=1):
    """
    Ratio map of variant_ratio_coef coefficients on an image of shape ``shape``.

    Parameters
    ----------
    coef : numpy.ndarray or None
        Coefficients; None gives a ratio of 1.
    shape : tuple of int
        (ny, nx) of the image.
    step : int
        Evaluate on every ``step``-th pixel only (for statistics of the map).

    Returns
    -------
    numpy.ndarray
        Ratio map.
    """
    ny, nx = shape
    yn = (np.arange(0, ny, step)[:, None] - ny / 2.) / ny
    xn = (np.arange(0, nx, step)[None, :] - nx / 2.) / nx
    if coef is None:
        return np.ones((yn.shape[0], xn.shape[1]))
    return coef[0] + coef[1] * xn + coef[2] * yn + coef[3] * xn * xn + coef[4] * xn * yn + coef[5] * yn * yn


def variant_ratio(model, variant, region):
    """
    Smooth map of variant/model (for example model-pb/model = 1/primary beam) over the image.

    Parameters
    ----------
    model : numpy.ndarray
        -model.fits image.
    variant : numpy.ndarray
        -model-pb.fits or -model-fpb.fits image of the same run and channel.
    region : numpy.ndarray of bool
        Region of the positive model.

    Returns
    -------
    numpy.ndarray
        Ratio map with the image shape (1 if too few pixels have CLEAN flux).
    """
    return ratio_map(variant_ratio_coef(model, variant, near_region(region)), model.shape)


def channel_variant_ratio_coefs(model_names, variant_names, region):
    """
    variant/model ratio coefficients (variant_ratio_coef) for every channel.

    The ratio has to be determined per channel: with facet solutions the -model-pb images are the
    -model images divided by a facet normalisation that follows the solutions of each channel
    (it can differ by a percent between neighbouring channels), and a primary beam changes with
    frequency. A ratio from one channel applied to all channels makes the predicts with facet
    solutions or a facet beam inconsistent with the image. Channels with fewer than 6 pixels with
    CLEAN flux get the coefficients of the channel with the most such pixels.

    Parameters
    ----------
    model_names : list of str
        -model.fits channel images.
    variant_names : list of str
        -model-pb.fits or -model-fpb.fits channel images of the same run.
    region : numpy.ndarray of bool
        Region of the positive model.

    Returns
    -------
    list
        Coefficients per channel (None for all channels if no channel has enough pixels).
    """
    near = near_region(region)
    coefs, counts = [], []
    for mname, vname in zip(model_names, variant_names):
        model = read2d(mname)
        variant = read2d(vname)
        coefs.append(variant_ratio_coef(model, variant, near))
        counts.append(int(np.count_nonzero((np.abs(model) > 0) & (np.abs(variant) > 0))))
    valid = [c for c in range(len(coefs)) if coefs[c] is not None]
    if not valid:
        return [None] * len(coefs)
    best = max(valid, key=lambda c: counts[c])
    return [coef if coef is not None else coefs[best] for coef in coefs]


def mfs_variant_ratio_coef(base, variant, nchan, coefs, weights, region):
    """
    variant/model ratio coefficients for the MFS images of a WSClean run.

    Fitted on the MFS -model and variant images if both exist, otherwise the MFS-weighted mean of
    the channel coefficients.

    Parameters
    ----------
    base : str
        WSClean -name.
    variant : str
        'model-pb' or 'model-fpb'.
    nchan : int
        Number of output channels.
    coefs : list
        Channel coefficients (channel_variant_ratio_coefs).
    weights : numpy.ndarray
        MFS weights of the channels (mfs_weights).
    region : numpy.ndarray of bool
        Region of the positive model.

    Returns
    -------
    numpy.ndarray or None
        Coefficients.
    """
    mname, vname = mfs_name(base, 'model', nchan), mfs_name(base, variant, nchan)
    if all(os.path.isfile(n) or os.path.isfile(n + '.gz') for n in (mname, vname)):
        coef = variant_ratio_coef(read2d(mname), read2d(vname), near_region(region))
        if coef is not None:
            return coef
    if any(c is None for c in coefs):
        return None
    return np.tensordot(weights, np.array(coefs), axes=1)


def model_channel(c, nchan, nchan_model):
    """Channel of a run with ``nchan_model`` output channels whose centre is closest to channel ``c`` of ``nchan``."""
    return min(nchan_model - 1, ((2 * c + 1) * nchan_model) // (2 * nchan))


# ------------------------------------------------------------------ restore

def gaussian_beam_kernel(header):
    """Restoring beam (peak 1) as a kernel in pixels, from BMAJ/BMIN/BPA of an image header."""
    pix = abs(header['CDELT2'])
    smaj = header['BMAJ'] / pix / 2.3548
    smin = header['BMIN'] / pix / 2.3548
    pa = np.radians(header['BPA'])
    half = int(np.ceil(5 * smaj))
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    # position angle from north (+y) through east (-x, RA increases to the left)
    along = -x * np.sin(pa) + y * np.cos(pa)
    across = x * np.cos(pa) + y * np.sin(pa)
    return np.exp(-0.5 * ((along / smaj) ** 2 + (across / smin) ** 2))


def restore(x, header):
    """
    Model convolved with the restoring beam of the image header (Jy/beam).

    Only the bounding box of the non-zero model pixels, grown by the half-size of the beam kernel, is convolved:
    outside it the result is zero, and a positive model fills a small part of the image.
    """
    out = np.zeros(x.shape)
    rows, cols = np.flatnonzero(np.any(x, axis=1)), np.flatnonzero(np.any(x, axis=0))
    if rows.size == 0:
        return out
    kernel = gaussian_beam_kernel(header)
    half = kernel.shape[0] // 2
    sy = slice(max(0, rows[0] - half), min(x.shape[0], rows[-1] + 1 + half))
    sx = slice(max(0, cols[0] - half), min(x.shape[1], cols[-1] + 1 + half))
    out[sy, sx] = scipy.signal.fftconvolve(x[sy, sx], kernel, mode='same')
    return out


def mfs_weights(base, nchan):
    """WSClean channel weights (WSCIMGWG) of the channel images, used for the MFS images."""
    weights = []
    for name in channel_names(base, 'image', nchan):
        try:
            weights.append(float(image_header(name).get('WSCIMGWG', 1.0)))
        except FileNotFoundError:
            weights.append(0.0)
    weights = np.asarray(weights)
    return weights / weights.sum() if weights.sum() > 0 else np.ones(nchan) / nchan


# ------------------------------------------------------------------ steps used by facetselfcal

def ds9_mask(ds9region, imagename):
    """Mask of a DS9 region file on the pixel grid of an image."""
    import pyregion  # only needed here
    from submods.fits_utils import flatten
    with fits.open(imagename) as hdu:
        return np.asarray(pyregion.open(ds9region).get_mask(hdu=flatten(hdu)), dtype=bool)


def save_sources(imagename, positions, peaks, ds9region=None):
    """
    Save the sky positions (and peaks) of the sources that have their own island, brightest first.

    With ``ds9region`` the sources are the separate pieces of that DS9 region (their peaks), and the
    region file is saved with them: the parts of the fit then follow the pieces (see load_boundary).
    """
    from astropy.wcs import WCS
    wc = WCS(fits.getheader(imagename)).celestial
    out = []
    for (py, px), pk in zip(positions, peaks):
        ra, dec = wc.wcs_pix2world([[px, py]], 0)[0]
        src = {'ra': float(ra), 'dec': float(dec), 'peak': float(pk)}
        if ds9region is not None:
            src['ds9region'] = os.path.abspath(ds9region)
        out.append(src)
    os.makedirs(WRNNLS_DIR, exist_ok=True)
    with open(SOURCES_FILE, 'w') as f:
        json.dump(out, f, indent=2)


def load_sources(template):
    """
    Pixel positions (y, x) on the grid of ``template`` of the sources with their own island.

    Returns an empty list if no sources were saved (a region from an earlier version).
    """
    from astropy.wcs import WCS
    if not os.path.isfile(SOURCES_FILE):
        return []
    wc = WCS(fits.getheader(template)).celestial
    out = []
    for src in json.load(open(SOURCES_FILE)):
        x, y = wc.wcs_world2pix([[src['ra'], src['dec']]], 0)[0]
        out.append((float(y), float(x)))
    return out


def load_boundary(template):
    """
    What divides the region into the parts of the fit, on the grid of ``template``.

    With a DS9 region (saved by select_region): the separate pieces of the region file, as a label
    image (0 outside the pieces). Otherwise the pixel positions of the sources with their own island
    (see load_sources).

    Returns
    -------
    numpy.ndarray of int, or list of (y, x)
    """
    if os.path.isfile(SOURCES_FILE):
        sources = json.load(open(SOURCES_FILE))
        ds9 = sources[0].get('ds9region') if sources else None
        if ds9 is not None and os.path.isfile(ds9):
            return scipy.ndimage.label(ds9_mask(ds9, template))[0]
    return load_sources(template)


def _label_parts(region, labels):
    """Parts of the region from a label image: each region pixel belongs to the piece it is in (or to the nearest
    piece, for a pixel outside all pieces)."""
    if labels.shape != region.shape or not labels.any():
        return [region]
    if np.any(region & (labels == 0)):
        idx = scipy.ndimage.distance_transform_edt(labels == 0, return_distances=False, return_indices=True)
        labels = labels[idx[0], idx[1]]
    return [region & (labels == k) for k in np.unique(labels[region])]


def region_components(region, image, boundary=None):
    """
    Parts of the region, one per source, brightest (in ``image``) first.

    Each region pixel belongs to the nearest of the sources that were given their own island, so
    that fragments of one source's emission (e.g. above 5 sigma, or cut by the clean mask) stay
    together. With one source (or none saved) the whole region is one part. With a DS9 region each
    region pixel belongs to the piece of the region file it is in.

    Parameters
    ----------
    region : numpy.ndarray of bool
        Region of the positive model.
    image : numpy.ndarray
        Image used to order the parts (e.g. the MFS dirty image).
    boundary : list of (y, x), numpy.ndarray of int, or None
        Pixel positions of the sources with their own island (see load_sources; with none or one,
        the whole region is one part), or the label image of the pieces of a DS9 region (see
        load_boundary).

    Returns
    -------
    list of numpy.ndarray of bool
        One mask per part.
    """
    if isinstance(boundary, np.ndarray):  # the pieces of a DS9 region (label image)
        parts = _label_parts(region, boundary)
        parts.sort(key=lambda m: -np.max(np.where(m, image, -np.inf)))
        return parts
    if boundary is None or len(boundary) <= 1:
        return [region]
    # boundary: the pixel positions of the sources; each region pixel belongs to the nearest source
    yy, xx = np.nonzero(region)
    dist = np.array([np.hypot(yy - sy, xx - sx) for sy, sx in boundary])
    owner = np.argmin(dist, axis=0)
    parts = []
    for k in range(len(boundary)):
        part = np.zeros(region.shape, bool)
        part[yy[owner == k], xx[owner == k]] = True
        if part.any():
            parts.append(part)
    parts.sort(key=lambda m: -np.max(np.where(m, image, -np.inf)))
    return parts


def needs_full_psf(dirtybase, nchan, region, boundary=None):
    """
    Whether the fit needs the extra full-size PSF run (full_psf_base): the region has more than one
    part and the dirty run wrote no full-size PSF (-dd-psf-grid).

    Parameters
    ----------
    dirtybase : str
        WSClean -name of the dirty + PSF run.
    nchan : int
        Number of output channels.
    region : numpy.ndarray of bool
        Region of the positive model (on the grid of the dirty images).
    boundary : list of (y, x), numpy.ndarray of int, or None
        See region_components.

    Returns
    -------
    bool
    """
    if all(os.path.isfile(n) for n in channel_names(dirtybase, 'psf', nchan)):
        return False
    # the image only orders the parts, their number does not depend on it
    return len(region_components(region, region.astype(float), boundary)) > 1


def coupling(x, part_from, part_to, psf):
    """
    Response of the model ``x`` (inside ``part_from``) on the bounding box of ``part_to``: psf (*) x.

    Parameters
    ----------
    x : numpy.ndarray
        Model image (zero outside ``part_from``).
    part_from, part_to : numpy.ndarray of bool
        The two parts of the region.
    psf : numpy.ndarray
        Full-size PSF (peak at N/2), large enough to cover the offset between the parts.

    Returns
    -------
    numpy.ndarray
        Response on the bounding box of ``part_to`` (zero where the PSF does not reach).
    """
    sj, sk = region_box(part_from), region_box(part_to)
    xj = x[sj]
    hj, wj = xj.shape
    hk, wk = sk[0].stop - sk[0].start, sk[1].stop - sk[1].start
    cy, cx = psf.shape[0] // 2, psf.shape[1] // 2
    dy0 = sk[0].start - (sj[0].start + hj - 1)
    dx0 = sk[1].start - (sj[1].start + wj - 1)
    kernel = np.zeros((hk + hj - 1, wk + wj - 1))
    y0, x0 = cy + dy0, cx + dx0
    ya, yb = max(0, y0), min(psf.shape[0], y0 + kernel.shape[0])
    xa, xb = max(0, x0), min(psf.shape[1], x0 + kernel.shape[1])
    if ya < yb and xa < xb:
        kernel[ya - y0:yb - y0, xa - x0:xb - x0] = psf[ya:yb, xa:xb]
    return scipy.signal.fftconvolve(kernel, xj, mode='valid')


def _cgroup_available_memory():
    """
    Memory left under the cgroup memory limits of this process (Slurm jobs, containers), in bytes.

    For every cgroup from that of the process up to the root that has a limit: the limit minus the usage
    without the inactive page cache (which the kernel reclaims first). None if there is no limit.
    """
    try:
        with open('/proc/self/cgroup') as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in lines:
        fields = line.split(':', 2)
        if len(fields) != 3:
            continue
        if fields[0] == '0' and fields[1] == '':  # cgroup v2
            root, limit_name, usage_name, inactive_name = '/sys/fs/cgroup', 'memory.max', 'memory.current', \
                'inactive_file'
        elif 'memory' in fields[1].split(','):  # cgroup v1
            root, limit_name, usage_name, inactive_name = '/sys/fs/cgroup/memory', 'memory.limit_in_bytes', \
                'memory.usage_in_bytes', 'total_inactive_file'
        else:
            continue
        left = []
        path = os.path.normpath(root + '/' + fields[2])
        while path.startswith(root):
            try:
                with open(os.path.join(path, limit_name)) as f:
                    limit = f.read().strip()
                with open(os.path.join(path, usage_name)) as f:
                    usage = int(f.read().strip())
            except (OSError, ValueError):
                limit = None
            if limit is not None and limit.isdigit() and int(limit) < 2 ** 60:  # 'max' or a huge v1 value: no limit
                inactive = 0
                try:
                    with open(os.path.join(path, 'memory.stat')) as f:
                        for stat in f:
                            key, value = stat.split()[:2]
                            if key == inactive_name:
                                inactive = int(value)
                                break
                except (OSError, ValueError):
                    pass
                left.append(max(0, int(limit) - max(0, usage - inactive)))
            if path == root:
                break
            path = os.path.dirname(path)
        if left:
            return min(left)
    return None


def available_memory():
    """
    Memory available to this process in bytes: MemAvailable of the node, limited by the cgroup memory limits
    (see _cgroup_available_memory). Falls back to the free memory if MemAvailable is missing; None if unknown.
    """
    values = []
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    values.append(int(line.split()[1]) * 1024)
                    break
    except (OSError, ValueError, IndexError):
        pass
    if not values:
        try:
            values.append(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_AVPHYS_PAGES'))
        except (AttributeError, OSError, ValueError):
            pass
    cgroup = _cgroup_available_memory()
    if cgroup is not None:
        values.append(cgroup)
    return min(values) if values else None


def channel_fit_memory(shape, parts, psf_shapes, scales=None, anchored=False, residual=False):
    """
    Estimated peak memory (bytes) of the fit of one output channel (fit_channel in fit_positive_model).

    Counts the full-size images of the fit (dirty image, its copy, the full PSF, the PSFs of the other parts,
    the model per part, their sum and the prior of an anchored channel) and, for the largest part, the FFT
    convolutions over its bounding box, the FISTA arrays and the coupling to the other parts; times 1.5 for
    temporaries that are not counted.

    Parameters
    ----------
    shape : tuple of int
        Image shape (ny, nx).
    parts : list of numpy.ndarray of bool
        Parts of the region (see region_components).
    psf_shapes : list of tuple of int
        Shape of the PSF image of each part.
    scales : list of float or None
        Multi-scale kernel FWHM in pixels (see multiscale_scales); None for the pixel model.
    anchored : bool
        Fit of a channel anchored to a prior model.
    residual : bool
        Residual fit (one more full-size image: the previous model).

    Returns
    -------
    int
    """
    npix = shape[0] * shape[1]
    nparts = len(parts)
    # + 2: the pickled result of a worker process and its copy in the main process
    total = (7 + 2 * nparts + (2 if anchored else 0) + (1 if residual else 0)) * 8 * npix
    total += sum(8 * psf_shapes[k][0] * psf_shapes[k][1] for k in range(1, nparts))
    boxes = [region_box(part) for part in parts]
    largest = 0
    for k, (sy, sx) in enumerate(boxes):
        by, bx = sy.stop - sy.start, sx.stop - sx.start
        py, px = psf_shapes[k]
        ky, kx = min(by - 1, py // 2, py - py // 2 - 1), min(bx - 1, px // 2, px - px // 2 - 1)
        # PSF operator: kernel, its padded copy and transform (half plane, complex), and per call the transform,
        # the product and the output
        nfft = int(np.prod(conv_fft_shape((by, bx), (ky, kx))))
        part = 8 * (2 * ky + 1) * (2 * kx + 1) + 40 * nfft
        nscale = 1
        if scales is not None and not anchored:
            nscale = len(scales)
            radii = [int(np.ceil(3.5 * s / 2.3548)) for s in scales if s > 0]
            if radii:
                # scale operator: the kernel transforms on one grid, and per call the transforms of the scales,
                # their products with the kernels, the sum and the output
                r = max(radii)
                nfft = int(np.prod(conv_fft_shape((by, bx), (min(r, by - 1), min(r, bx - 1)))))
                part += 8 * nfft * (3 * len(radii) + 2)
        part += 12 * nscale * 8 * by * bx  # FISTA iterates, gradient, momentum and their temporaries
        # coupling (one other part at a time): kernel of the size of both boxes and its fftconvolve
        part += max((8 * (by + oy.stop - oy.start) * (bx + ox.stop - ox.start)
                     + 32 * (by + 2 * (oy.stop - oy.start)) * (bx + 2 * (ox.stop - ox.start))
                     for j, (oy, ox) in enumerate(boxes) if j != k), default=0)
        largest = max(largest, part)
    return int(1.5 * (total + largest))


def penalty_memory(shape):
    """
    Estimated peak memory (bytes) of the penalties of one channel (channel_penalties in multiscale_penalties):
    the image, the model, its convolution with the restoring beam (two padded transforms and the result), the
    residual, a smoothed copy and the temporaries of the noise estimate, all of the size of the image.
    """
    return int(20 * 8 * shape[0] * shape[1])


def plan_channel_processes(ntask, task_memory, label):
    """
    Number of processes and FFT workers per process for ``ntask`` channel fits of ``task_memory`` bytes each.

    The processes are limited to the allocated cores and to FIT_MEMORY_FRACTION of the available memory
    (FIT_PROCESS_OVERHEAD extra per process); with unknown available memory, or without the fork start method,
    the fits run one at a time in this process. The FFT workers share the allocated cores.

    Returns
    -------
    tuple of int
        (processes, FFT workers per process); 1 process means no worker processes.
    """
    ncpu = allocated_cpu_count()
    if ntask <= 0:
        return 1, ncpu
    avail = available_memory()
    by_memory = 1 if avail is None else int(FIT_MEMORY_FRACTION * avail // (task_memory + FIT_PROCESS_OVERHEAD))
    can_fork = 'fork' in multiprocessing.get_all_start_methods()
    nproc = max(1, min(ntask, ncpu, by_memory)) if can_fork else 1
    workers = max(1, ncpu // nproc)
    msg = ('WR-NNLS %s: %d channel(s) in %d process(es) with %d FFT worker(s) each (estimated %.2f GB per channel, '
           '%s available)' % (label, ntask, nproc, workers, task_memory / 1e9,
                              'unknown memory' if avail is None else '%.1f GB' % (avail / 1e9)))
    if by_memory < min(ntask, ncpu):
        msg += '; limited by memory'
    terminal_print(msg)
    get_logger().info(msg)
    return nproc, workers


_FORK_STATE = {}  # the fit function of run_channel_fits, inherited by the forked worker processes


def _fit_channel_task(c, workers):
    with scipy.fft.set_workers(workers):  # also used by scipy.signal.fftconvolve
        return _FORK_STATE['func'](c)


def run_channel_fits(func, channels, nproc, workers, report):
    """
    Run ``func(c)`` for the channels in ``nproc`` forked processes with ``workers`` FFT workers each.

    Used for the fits and for the other work that is independent per channel (the penalties of the multi-scale
    model). ``func`` is not pickled: the forked processes inherit it (and the data it refers to, shared
    copy-on-write); only its result is sent back. ``report(c, result)`` is called in this process as each channel
    finishes. If a worker process dies (e.g. killed when the memory runs out), the remaining channels are done
    here one at a time.
    """
    done = set()
    if nproc > 1:
        _FORK_STATE['func'] = func
        try:
            with ProcessPoolExecutor(max_workers=nproc, mp_context=multiprocessing.get_context('fork')) as pool:
                futures = {pool.submit(_fit_channel_task, c, workers): c for c in channels}
                try:
                    for future in as_completed(futures):
                        c = futures[future]
                        report(c, future.result())
                        done.add(c)
                except BaseException:
                    for future in futures:  # do not wait for the channels that have not started
                        future.cancel()
                    raise
        except BrokenProcessPool:
            msg = ('WR-NNLS: a worker process died (out of memory?); doing the remaining %d channel(s) one at a time'
                   % (len(channels) - len(done)))
            terminal_print(msg)
            get_logger().warning(msg)
            workers = allocated_cpu_count()
        finally:
            _FORK_STATE.clear()
    for c in channels:
        if c not in done:
            with scipy.fft.set_workers(workers):
                report(c, func(c))


def fit_positive_model(dirtybase, nchan, region, x0_file=None, grid='', boundary=None, multiscale=None, x0_roll=(0, 0),
                       model_in=None, summary=None):
    """
    Fit the positive model for all output channels.

    The dirty images are of the data of the region (the data minus the predict of the previous
    model outside the region), so the data term is the dirty image itself. Each connected part of
    the region (one per bright source, or per piece of a DS9 region) is fitted on its own bounding
    box with the PSF for its position (with a direction-dependent PSF grid, the PSF of its cell). With several parts the
    fits alternate from bright to faint, twice; before each fit the response of the other parts'
    current models (the full-size PSF at their offset) is subtracted. With a direction-dependent
    PSF grid the full-size PSF comes from an extra PSF-only run (full_psf_names).

    With ``model_in`` (residual fit, see wrnnls_driver.prepare_wrnnls_imaging) the dirty images are of the
    data minus the complete previous model, and the data term of each part is the dirty image plus the
    previous model inside that part convolved with the part's PSF. The other parts are then already
    subtracted in the visibilities, so the parts are fitted once each, without image-plane coupling.

    Parameters
    ----------
    dirtybase : str
        WSClean -name of the dirty + PSF run.
    nchan : int
        Number of output channels of the dirty run (and of the next CLEAN).
    region : numpy.ndarray of bool
        Region of the positive model.
    x0_file : str or None
        npz file with the positive model of the previous cycle (warm start), used only if it has
        the same channels and pixel grid.
    grid : str
        Grid shift option of the current images ('' for none), compared with that of ``x0_file``.
    boundary : list of (y, x), numpy.ndarray of int, or None
        Groups the region into one part per source (or per piece of a DS9 region), see region_components.
    multiscale : tuple or None
        (scales, lams): kernel FWHM in pixels and the penalties per channel from multiscale_penalties, for the
        multi-scale model (fitted from zero, no warm start); None for the pixel model.
    x0_roll : tuple of int
        Offset (fit grid - image grid, see fit_grid_roll) to put ``x0_file`` (saved on the image grid) on
        the grid of the dirty images.
    model_in : list of str or None
        Residual fit: per output channel the model image (on the image grid, moved by ``x0_roll``) that was
        predicted and subtracted from the data of the dirty images; None for the fit of the data of the region.
    summary : dict or None
        If given, filled with the outcome of the fit for the HTML report: ``nparts`` and ``channels``, a list
        with per output channel ``freq`` (Hz), ``flux`` (Jy), ``empty``, ``maxiter`` (the fit stopped at
        FIT_MAXITER iterations) and ``anchored`` (None, or why the channel was fitted as a correction to the
        model interpolated from the other channels: 'low_psf', 'low_weight' or 'spectral').

    Returns
    -------
    numpy.ndarray
        Positive model per channel, shape (nchan, ny, nx), Jy/pixel.
    """
    dirtynames = channel_names(dirtybase, 'dirty', nchan)
    scales, lams = multiscale if multiscale is not None else (None, None)
    x0 = None
    if x0_file is not None and os.path.isfile(x0_file) and multiscale is None:
        saved = np.load(x0_file)
        x0 = saved['X'].astype(float)
        saved_grid = str(saved['grid']) if 'grid' in saved.files else ''
        if x0.shape[0] != nchan or x0.shape[1:] != region.shape or saved_grid != grid:
            x0 = None
        elif tuple(x0_roll) != (0, 0):
            x0 = np.roll(x0, tuple(x0_roll), axis=(1, 2))
    mfs = mfs_name(dirtybase, 'dirty', nchan)
    parts = region_components(region, read2d(mfs if mfs and os.path.isfile(mfs) else dirtynames[0]), boundary)
    psfnames = [psf_names_for_region(dirtybase, nchan, part) for part in parts]
    fullnames = full_psf_names(dirtybase, nchan)
    residual = model_in is not None
    if residual and len(model_in) != nchan:
        raise ValueError('WR-NNLS residual fit: %d model images for %d output channels' % (len(model_in), nchan))
    if residual and len(parts) > 1:
        # the dirty image is the residual of the complete previous model, so its peaks do not order the parts:
        # order them by the flux of the previous model (the first part sets the box of the weak-channel check)
        prevsum = np.zeros(region.shape)
        for name in model_in:
            prev = read2d(name)
            if prev.shape == region.shape:
                prevsum += np.roll(prev, tuple(x0_roll), axis=(0, 1)) if tuple(x0_roll) != (0, 0) else prev
        order = np.argsort([-prevsum[part].sum() for part in parts], kind='stable')
        parts = [parts[k] for k in order]
        psfnames = [psfnames[k] for k in order]
    have_full = not residual and all(os.path.isfile(n) for n in fullnames)
    if len(parts) > 1:
        if residual:
            msg = ('WR-NNLS: %d separate parts of the region (one per bright source or piece of the region file), '
                   'each fitted to the residual '
                   'plus its own previous model (the other parts are subtracted in the visibilities)' % len(parts))
        else:
            msg = ('WR-NNLS: %d separate parts of the region (one per bright source or piece of the region file), '
                   'fitted alternately%s') % (
                len(parts), '' if have_full else ' (no full-size PSF: their coupling is ignored)')
        terminal_print(msg)
        get_logger().info(msg)
    zero = np.zeros(region.shape)
    psfs0 = [read2d(name) for name in psfnames[0]]
    freqs = np.array([fits.getheader(name).get('CRVAL3', 0.) for name in dirtynames])
    # large-scale sensitivity per channel: the PSF summed over a box of the size of the brightest part
    sy, sx = region_box(parts[0])
    by, bx = sy.stop - sy.start, sx.stop - sx.start
    boxsum = np.zeros(nchan)
    for c, psf in enumerate(psfs0):
        cy, cx = psf.shape[0] // 2, psf.shape[1] // 2
        boxsum[c] = psf[max(0, cy - by // 2):cy + by // 2 + 1, max(0, cx - bx // 2):cx + bx // 2 + 1].sum()
    has_data = np.array([np.any(psf) and np.max(psf) > 0 for psf in psfs0])
    median = np.median(boxsum[has_data]) if np.any(has_data) else 0.
    # channel weights: a heavily flagged channel is anchored even if its PSF sum happens to pass (the PSF sum of
    # such a channel is noisy and can be just above the limit)
    weights = channel_data_weights(psfnames[0], dirtynames)
    wmedian = np.median(weights[has_data]) if np.any(has_data) else 0.
    low_psf = has_data & (boxsum < WEAK_CHANNEL_FRACTION * median)
    low_weight = has_data & (weights < WEAK_WEIGHT_FRACTION * wmedian) if wmedian > 0 else np.zeros(nchan, bool)
    weak = low_psf | low_weight
    reason = {int(c): 'little sensitivity on the scale of the region (PSF sum %.1f, median %.1f)' % (boxsum[c], median)
              for c in np.flatnonzero(low_psf)}
    reason.update({int(c): 'low weight (%.2f of the median channel weight)' % (weights[c] / wmedian)
                   for c in np.flatnonzero(low_weight & ~low_psf)})
    msg = ('WR-NNLS: per channel PSF sum over the region box (median %.1f, anchored below %.1f) and weight '
           '(fraction of the median, anchored below %.2f): %s' % (
               median, WEAK_CHANNEL_FRACTION * median, WEAK_WEIGHT_FRACTION, ', '.join(
                   '%d: %.1f/%.2f%s' % (c, boxsum[c], weights[c] / wmedian if wmedian > 0 else 0., '*' if weak[c] else '')
                   for c in range(nchan) if has_data[c])))
    terminal_print(msg)
    get_logger().info(msg)
    good = np.flatnonzero(has_data & ~weak)
    xs = [zero.copy() for _ in range(nchan)]
    anchored = {int(c): 'low_psf' for c in np.flatnonzero(low_psf)}
    anchored.update({int(c): 'low_weight' for c in np.flatnonzero(low_weight & ~low_psf)})
    channel_info = [{'freq': float(freqs[c]), 'flux': 0.0, 'empty': not bool(has_data[c]), 'maxiter': False,
                     'anchored': None} for c in range(nchan)]

    def record(c, infos):
        """Outcome of the fit of channel c (all parts) for the summary."""
        channel_info[c].update({
            'flux': float(sum(inf['flux'] for inf in infos)),
            'empty': all(inf['empty'] for inf in infos),
            'maxiter': any(inf['niter'] >= FIT_MAXITER for inf in infos),
            'anchored': anchored.get(int(c))})

    def fit_channel(c, prior=None, lam_anchor=None):
        """Fit channel c (all parts); with a prior model, anchored to it (see _fit_anchored_channel)."""
        dirty = read2d(dirtynames[c])
        psf_parts = [psfs0[c]] + [read2d(names[c]) for names in psfnames[1:]]
        if prior is not None:
            xk = [np.where(part, prior, 0.0) for part in parts]
        else:
            xk = [None if x0 is None else np.where(part, x0[c], 0.0) for part in parts]
        full = read2d(fullnames[c]) if (len(parts) > 1 and have_full) else None
        prev = None
        if residual:  # the previous model that was subtracted, on the grid of the dirty images
            prev = read2d(model_in[c])
            if tuple(x0_roll) != (0, 0):
                prev = np.roll(prev, tuple(x0_roll), axis=(0, 1))
            if prev.shape != dirty.shape:
                raise ValueError('WR-NNLS residual fit: model image %s is not on the grid of the dirty images'
                                 % model_in[c])
        infos = [None] * len(parts)
        if prior is not None and lam_anchor is None:
            lam_anchor = anchor_penalty(lams, good, dirty, region)
        for it in range(1 if (len(parts) == 1 or residual) else 2):
            for k, part in enumerate(parts):
                data = dirty
                if prev is not None:
                    # data term of this part: residual + its own previous model convolved with its PSF
                    data = dirty.copy()
                    sk = region_box(part)
                    data[sk] += _PSFOperator(psf_parts[k], part[sk].shape)(np.where(part[sk], prev[sk], 0.0))
                if full is not None:
                    data = dirty.copy()
                    sk = region_box(part)
                    for j, other in enumerate(parts):
                        if j != k and xk[j] is not None and np.any(xk[j]):
                            data[sk] -= coupling(xk[j], other, part, full)
                if prior is not None:
                    xk[k], infos[k] = _fit_anchored_channel(data, psf_parts[k], np.where(part, prior, 0.0), part,
                                                            lam_anchor)
                else:
                    xk[k], infos[k] = fit_positive_channel(data, psf_parts[k], zero, xk[k], part, scales=scales,
                                                           lam=None if lams is None else lams[c])
        return np.sum([x for x in xk if x is not None], axis=0), infos, lam_anchor

    # the channels are fitted in parallel processes, as many as the cores and the memory allow (plan_channel_processes)
    psf_shapes = [psfs0[0].shape] + [(fits.getheader(names[0])['NAXIS2'], fits.getheader(names[0])['NAXIS1'])
                                     for names in psfnames[1:]]

    # 1. the channels with sensitivity on the scale of the region: free fits
    def report_free(c, result):
        xs[c], infos, _ = result
        record(c, infos)
        if infos[0]['empty']:
            msg = 'WR-NNLS channel %d: no data' % c
        else:
            msg = 'WR-NNLS channel %d: %s' % (c, '; '.join('%d iterations, %.2f mJy, %d pixels > 0%s' % (
                inf['niter'], inf['flux'] * 1e3, inf['npix_nonzero'],
                ', per scale %s mJy' % np.round(np.array(inf['scale_flux']) * 1e3, 1).tolist() if 'scale_flux' in inf else '')
                for inf in infos))
        terminal_print(msg)
        get_logger().info(msg)

    free = [int(c) for c in np.flatnonzero(~weak)]
    nproc, workers = plan_channel_processes(len(free), channel_fit_memory(region.shape, parts, psf_shapes, scales,
                                                                          residual=residual), 'fit')
    run_channel_fits(fit_channel, free, nproc, workers, report_free)

    # 1b. spectral check of the free fits: a free channel whose large-scale model does not follow the other free
    #      channels (spectral_outliers) is anchored as well, whatever the reason its fit went wrong
    header = fits.getheader(mfs if mfs and os.path.isfile(mfs) else dirtynames[0])
    beam = np.sqrt(header['BMAJ'] * header['BMIN']) / abs(header['CDELT2']) if header.get('BMAJ') else 0.
    if beam > 0 and len(good) > SPECTRAL_MIN_FREE:
        rejected, devs = spectral_outliers(xs, freqs, good, parts, SPECTRAL_SMOOTH_BEAMS * beam)
        msg = ('WR-NNLS: spectral check of the free fits, large-scale deviation from the neighbouring channels '
               '(limit %.2f and %.0f x the median): %s' % (SPECTRAL_OUTLIER_LIMIT, SPECTRAL_OUTLIER_FACTOR, ', '.join(
                   '%d: %.3f' % (c, devs[c]) for c in sorted(devs))))
        terminal_print(msg)
        get_logger().info(msg)
        for c, dev, med in rejected:
            weak[c] = True
            anchored[int(c)] = 'spectral'
            reason[c] = ('free fit rejected: large-scale model deviates from the neighbouring channels '
                         '(%.3f, median %.3f; PSF sum %.1f, weight %.2f of the median)'
                         % (dev, med, boxsum[c], weights[c] / wmedian if wmedian > 0 else 0.))
            get_logger().warning('WR-NNLS channel %d: %s, refitted anchored' % (c, reason[c]))
        good = np.flatnonzero(has_data & ~weak)

    # 2. the other channels: the model interpolated from the free fits, corrected where the data constrain it
    #    (the priors use only the free fits, so an anchored channel does not influence another one and they can
    #    be fitted in parallel)
    def fit_weak(c):
        return fit_channel(c, prior=interpolate_channel_model(xs, freqs, good, c))

    def report_weak(c, result):
        xs[c], infos, lam_anchor = result
        record(c, infos)
        msg = ('WR-NNLS channel %d: %s, '
               'fitted as a correction to the model interpolated from channels %s (penalty %.1f uJy/beam): %s'
               % (c, reason[c], good.tolist(), lam_anchor * 1e6, '; '.join(
                   '%d iterations, %.2f mJy (interpolated %.2f mJy, change %+.2f mJy, |change| %.2f mJy)' % (
                       inf['niter'], inf['flux'] * 1e3, inf['prior_flux'] * 1e3, inf['change'] * 1e3,
                       inf['abs_change'] * 1e3) if not inf['empty'] else 'no data' for inf in infos)))
        terminal_print(msg)
        get_logger().info(msg)

    weak_channels = [int(c) for c in np.flatnonzero(weak)]
    if weak_channels:
        nproc, workers = plan_channel_processes(
            len(weak_channels), channel_fit_memory(region.shape, parts, psf_shapes, scales, anchored=True,
                                                   residual=residual),
            'anchored fit')
        run_channel_fits(fit_weak, weak_channels, nproc, workers, report_weak)
    if summary is not None:
        summary.clear()
        summary.update({'nparts': len(parts), 'channels': channel_info})
    return np.array(xs)


def interpolate_channel_model(xs, freqs, good, c):
    """
    Model of channel ``c`` interpolated per pixel from the nearest fitted channels in frequency.

    Between two channels a power law is used where both are positive, otherwise a linear
    interpolation; outside the fitted range the nearest fitted channel is used.

    Parameters
    ----------
    xs : list of numpy.ndarray
        Models per channel.
    freqs : numpy.ndarray
        Channel frequencies.
    good : numpy.ndarray of int
        Indices of the fitted channels.
    c : int
        Channel to interpolate.

    Returns
    -------
    numpy.ndarray
        Interpolated model (Jy/pixel, >= 0).
    """
    if len(good) == 0:
        return np.zeros_like(xs[c])
    below = good[freqs[good] < freqs[c]]
    above = good[freqs[good] > freqs[c]]
    if len(below) == 0 or len(above) == 0:
        return xs[(above if len(below) == 0 else below)[0 if len(below) == 0 else -1]].copy()
    c1, c2 = below[-1], above[0]
    f = (freqs[c] - freqs[c1]) / (freqs[c2] - freqs[c1])
    x1, x2 = xs[c1], xs[c2]
    linear = x1 + f * (x2 - x1)
    both = (x1 > 0) & (x2 > 0)
    powerlaw = np.zeros_like(x1)
    powerlaw[both] = x1[both] * (x2[both] / x1[both]) ** (np.log(freqs[c] / freqs[c1]) / np.log(freqs[c2] / freqs[c1]))
    return np.maximum(np.where(both, powerlaw, linear), 0.0)


def spectral_deviation(xs, freqs, others, c, part, fwhm):
    """
    Large-scale deviation of the model of channel ``c`` from the model interpolated from other channels.

    The model of channel ``c`` (X) and the model interpolated in frequency from the channels ``others`` (P, see
    interpolate_channel_model) are compared on the bounding box of ``part``: P is scaled to the flux of X (so a
    smooth spectrum or a flux-scale difference between channels does not count) and the difference is smoothed
    with a Gaussian of FWHM ``fwhm`` pixels (so a different split of compact emission over neighbouring pixels does
    not count either). The deviation is the sum of the absolute smoothed difference divided by the flux of X: about
    0 for a model that differs from its neighbours only by a smooth spectrum, about 2 f for a fraction f of the
    flux moved to other positions on scales above ``fwhm``.

    Parameters
    ----------
    xs : list of numpy.ndarray
        Models per channel (Jy/pixel).
    freqs : numpy.ndarray
        Channel frequencies.
    others : numpy.ndarray of int
        Channels to interpolate from (without ``c``).
    c : int
        Channel to test.
    part : numpy.ndarray of bool
        Part of the region (see region_components).
    fwhm : float
        FWHM in pixels of the smoothing of the difference.

    Returns
    -------
    float
        Deviation (0 if the channel or the interpolated model has no flux).
    """
    sy, sx = region_box(part)
    pad = int(np.ceil(2 * fwhm))
    sy = slice(max(0, sy.start - pad), min(part.shape[0], sy.stop + pad))
    sx = slice(max(0, sx.start - pad), min(part.shape[1], sx.stop + pad))
    mask = part[sy, sx]
    x = np.where(mask, xs[c][sy, sx], 0.0)
    p = np.where(mask, interpolate_channel_model([np.asarray(m)[sy, sx] for m in xs], freqs, others, c), 0.0)
    fx, fp = x.sum(), p.sum()
    if fx <= 0 or fp <= 0:
        return 0.0
    diff = scipy.ndimage.gaussian_filter(x - p * (fx / fp), fwhm / 2.3548, truncate=3.5)
    return float(np.abs(diff).sum() / fx)


def spectral_outliers(xs, freqs, free, parts, fwhm, limit=None):
    """
    Freely fitted channels whose model on large scales does not follow their neighbours in frequency.

    A free fit of a channel with few short baselines can put flux on scales the data hardly measure (a broad
    halo, flux moved between distant parts of the source) without a clear sign in its own residual, and the
    PSF-based test of fit_positive_model need not catch it. A real spectrum is smooth from one channel to the
    next, so each free channel is compared with the model interpolated from the other free channels (leave one
    out, see spectral_deviation). Channels whose deviation exceeds ``limit`` and SPECTRAL_OUTLIER_FACTOR times the
    median deviation are removed one at a time, the worst first, and the others are tested again without it (a
    bad channel also raises the deviation of its neighbours). Parts of the region with less than
    SPECTRAL_PART_FRACTION of the flux of the brightest part are not tested (their deviation is dominated by noise).

    Parameters
    ----------
    xs : list of numpy.ndarray
        Models per channel (Jy/pixel).
    freqs : numpy.ndarray
        Channel frequencies.
    free : array-like of int
        Freely fitted channels.
    parts : list of numpy.ndarray of bool
        Parts of the region (see region_components).
    fwhm : float
        FWHM in pixels of the smoothing of the difference (see spectral_deviation).
    limit : float or None
        Deviation above which a channel can be an outlier (default SPECTRAL_OUTLIER_LIMIT).

    Returns
    -------
    list of (int, float, float)
        Rejected channels with their deviation and the median deviation of the channels at that point.
    dict
        Deviation per channel at the final test (channels that were rejected keep the deviation they had then).
    """
    limit = SPECTRAL_OUTLIER_LIMIT if limit is None else limit
    free = [int(c) for c in free if np.any(xs[c] > 0)]
    flux = [sum(float(xs[c][part].sum()) for c in free) for part in parts]
    tested = [part for part, f in zip(parts, flux) if f >= SPECTRAL_PART_FRACTION * max(flux + [0.0]) and f > 0]
    rejected, devs = [], {}
    while len(free) > SPECTRAL_MIN_FREE and tested:
        for c in free:
            others = np.array([o for o in free if o != c])
            devs[c] = max(spectral_deviation(xs, freqs, others, c, part, fwhm) for part in tested)
        med = float(np.median([devs[c] for c in free]))
        worst = max(free, key=lambda c: devs[c])
        if devs[worst] <= limit or devs[worst] <= SPECTRAL_OUTLIER_FACTOR * med:
            break
        rejected.append((worst, devs[worst], med))
        free.remove(worst)
    return rejected, devs


def psf_names_for_region(dirtybase, nchan, region):
    """
    PSF images to use for the region: the normal PSFs, or with -dd-psf-grid those of the grid cell
    that contains the centre of the region.

    With a direction-dependent PSF grid WSClean writes ``<name>-dNNNN-XXXX-psf.fits`` cut-outs of
    the size of a sub-image (and no normal PSF); the cell position follows from the difference of
    the reference pixel of the cut-out and of the full image.

    Parameters
    ----------
    dirtybase : str
        WSClean -name of the dirty + PSF run.
    nchan : int
        Number of output channels.
    region : numpy.ndarray of bool
        Region of the positive model (on the grid of the dirty images).

    Returns
    -------
    list of str
        PSF image per channel.
    """
    names = channel_names(dirtybase, 'psf', nchan)
    if all(os.path.isfile(n) for n in names):
        return names
    ys, xs = np.nonzero(region)
    cy, cx = ys.mean(), xs.mean()
    full = fits.getheader(channel_names(dirtybase, 'dirty', nchan)[0])
    first = '0000-psf.fits' if nchan > 1 else 'psf.fits'
    for cand in sorted(glob.glob(dirtybase + '-d????-' + first)):
        h = fits.getheader(cand)
        x0, y0 = full['CRPIX1'] - h['CRPIX1'], full['CRPIX2'] - h['CRPIX2']
        if x0 <= cx < x0 + h['NAXIS1'] and y0 <= cy < y0 + h['NAXIS2']:
            direction = cand[len(dirtybase) + 1:len(dirtybase) + 6]  # 'dNNNN'
            msg = 'WR-NNLS: using the direction-dependent PSF %s (cell at x %d-%d, y %d-%d) for the region' % (
                direction, x0, x0 + h['NAXIS1'], y0, y0 + h['NAXIS2'])
            terminal_print(msg)
            get_logger().info(msg)
            return channel_names(dirtybase + '-' + direction, 'psf', nchan)
    raise FileNotFoundError('no PSF images found for ' + dirtybase)


def facet_solution_model_base(modelbase, outbase, nchan):
    """
    Model images for a predict that applies facet solutions.

    WSClean predicts the -model-pb images when it applies facet solutions. An image made without facet
    solutions and without a beam (the first image of a DDE run, before the first direction-dependent
    solve) has only -model images. Those are the model the solutions were solved against, so they are
    also the right -model-pb images. In that case links ``outbase-XXXX-model.fits`` and
    ``outbase-XXXX-model-pb.fits`` to the -model images are made and ``outbase`` is returned; otherwise
    ``modelbase``.

    Parameters
    ----------
    modelbase : str
        WSClean -name of the model images.
    outbase : str
        Base name for the links.
    nchan : int
        Number of channels of the model images.

    Returns
    -------
    str
        Base name of model images that include -model-pb.
    """
    if all(os.path.isfile(n) for n in channel_names(modelbase, 'model-pb', nchan)):
        return modelbase
    models = channel_names(modelbase, 'model', nchan)
    for variant in ('model', 'model-pb'):
        for src, dst in zip(models, channel_names(outbase, variant, nchan)):
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(src), dst)
    return outbase


def write_outer_model_images(modelbase, outbase, nchan, region):
    """
    Copy the model images (and -model-pb / -model-fpb) with the region set to zero.

    Parameters
    ----------
    modelbase : str
        WSClean -name of the model images.
    outbase : str
        Output base name.
    nchan : int
        Number of channels of the model images.
    region : numpy.ndarray of bool
        Region of the positive model.
    """
    for variant in ('model',) + MODEL_VARIANTS:
        names = channel_names(modelbase, variant, nchan)
        if not all(os.path.isfile(n) for n in names):
            continue
        for name, out in zip(names, channel_names(outbase, variant, nchan)):
            data = read2d(name)
            data[region] = 0.0
            write2d(out, data, name)


def write_positive_model_images(xs, outbase, templatebase, modelbase, nchan_model, region, roll=(0, 0)):
    """
    Write the positive model as WSClean model images that can be predicted.

    ``outbase-XXXX-model.fits``, and the -model-pb / -model-fpb variants if ``modelbase`` has
    them (scaled per channel with the smooth variant/model ratio of the nearest model channel).

    Parameters
    ----------
    xs : numpy.ndarray
        Positive model per channel (nchan, ny, nx).
    outbase : str
        Output base name.
    templatebase : str
        Base name of channel images with the right headers (the dirty run).
    modelbase : str
        Base name of the model images of the previous cycle (for the variant ratios).
    nchan_model : int
        Number of channels of those model images.
    region : numpy.ndarray of bool
        Region of the positive model.
    roll : tuple of int
        (ry, rx) if the templates are on the fit grid of fit_grid_roll (template pixel = pixel of ``xs`` +
        roll) and ``xs`` on the image grid. WSClean puts the reference pixel of a shifted image at the
        phase centre (CRVAL = phase centre, CRPIX moved), so the header of the image grid is that of the
        template with CRPIX1/2 moved back by the roll.
    """
    nchan = xs.shape[0]
    templates = channel_names(templatebase, 'dirty', nchan)
    moved_grid = tuple(roll) != (0, 0)
    if moved_grid:
        tmpdir = os.path.join(os.path.dirname(outbase) or '.', 'templates_' + os.path.basename(outbase))
        os.makedirs(tmpdir, exist_ok=True)
        moved = []
        for name in templates:
            with fits.open(name) as hdul:
                hdul[0].header['CRPIX1'] -= roll[1]
                hdul[0].header['CRPIX2'] -= roll[0]
                out = os.path.join(tmpdir, os.path.basename(name))
                hdul.writeto(out, overwrite=True)
            moved.append(out)
        templates = moved
    for c in range(nchan):
        write2d(channel_names(outbase, 'model', nchan)[c], xs[c], templates[c])
    for variant in MODEL_VARIANTS:
        names_in = channel_names(modelbase, variant, nchan_model)
        if not all(os.path.isfile(n) or os.path.isfile(n + '.gz') for n in names_in):
            continue
        model_names = channel_names(modelbase, 'model', nchan_model)
        model_shape = read2d(model_names[0]).shape
        same_grid = model_shape == xs.shape[1:]
        coefs = channel_variant_ratio_coefs(model_names, names_in,
                                            region if same_grid else np.zeros(model_shape, bool))
        for c in range(nchan):
            coef = coefs[model_channel(c, nchan, nchan_model)]
            if same_grid:
                ratio = ratio_map(coef, xs.shape[1:])
            else:  # other grid (restart with another image size): the ratio is smooth, use its median
                ratio = float(np.median(ratio_map(coef, model_shape, step=16)))
            write2d(channel_names(outbase, variant, nchan)[c], xs[c] * ratio, templates[c])
    if moved_grid:
        shutil.rmtree(tmpdir, ignore_errors=True)


def coresub_base(imageout):
    """Base name under which the CLEAN products of the core-subtracted data are kept."""
    return imageout + '_coresub'


def restore_wrnnls_images(imageout, nchan, xs):
    """
    Add the restored positive model to the images of a CLEAN of the core-subtracted data.

    The CLEAN images are first copied to ``<imageout>_coresub-*``. Then the positive model,
    convolved with the restoring beam, is added to ``-image.fits`` (and ``-image-pb.fits``,
    scaled with the model-pb/model ratio) per channel and for the MFS image.

    Parameters
    ----------
    imageout : str
        WSClean -name of the CLEAN run.
    nchan : int
        Number of output channels.
    xs : numpy.ndarray
        Positive model per channel (nchan, ny, nx).
    """
    template = channel_names(imageout, 'image', nchan)[0]
    region = np.any(xs > 0, axis=0) | load_region(template=template)
    # keep the images of the CLEAN of the core-subtracted data (not the channel models, to save space)
    names = [name for name in glob.glob(imageout + '-*.fits')
             if not (nchan > 1 and not name[len(imageout):].startswith('-MFS-') and '-model' in name)]
    if names:
        with ThreadPoolExecutor(max_workers=min(len(names), allocated_cpu_count(), 8)) as pool:
            list(pool.map(lambda name: shutil.copy(name, coresub_base(imageout) + name[len(imageout):]), names))
    weights = mfs_weights(imageout, nchan)
    pb_coefs = None
    if all(os.path.isfile(n) for n in channel_names(imageout, 'model-pb', nchan)):
        pb_coefs = channel_variant_ratio_coefs(channel_names(imageout, 'model', nchan),
                                               channel_names(imageout, 'model-pb', nchan), region)
    targets = [(channel_names(imageout, 'image', nchan)[c], xs[c],
                pb_coefs[c] if pb_coefs is not None else None) for c in range(nchan)]
    if nchan > 1:
        mfs_coef = None if pb_coefs is None else mfs_variant_ratio_coef(imageout, 'model-pb', nchan,
                                                                         pb_coefs, weights, region)
        targets.append((mfs_name(imageout, 'image', nchan), np.tensordot(weights, xs, axes=1), mfs_coef))
    for name, x, coef in targets:
        if not os.path.isfile(name):
            continue
        r = restore(x, fits.getheader(name))
        add2d(name, r)
        pbname = name.replace('-image.fits', '-image-pb.fits')
        if pb_coefs is not None and os.path.isfile(pbname):
            add2d(pbname, r * ratio_map(coef, r.shape))
    terminal_print('WR-NNLS: restored the positive model into the images of ' + imageout
                   + ' (CLEAN of the core-subtracted data kept as ' + coresub_base(imageout) + ')')


def combine_wrnnls_models(imageout, nchan, xs):
    """
    Add the positive model to the CLEAN model, for the predicts.

    Per channel (and MFS): -model.fits = CLEAN model of the core-subtracted data + positive
    model. The CLEAN components inside the region are kept: they correct what the positive model
    cannot represent (for example a compact source between pixel centres), and the image restores
    them too. Dropping them leaves the solves with a model that is wrong by more than a mJy near
    the core (in a test: residual rms within 60" of 117 instead of 5.5 uJy). The -model-pb /
    -model-fpb variants get the positive model scaled with their smooth ratio to -model.fits of
    the same channel (channel_variant_ratio_coefs).

    Parameters
    ----------
    imageout : str
        WSClean -name of the CLEAN run.
    nchan : int
        Number of output channels.
    xs : numpy.ndarray
        Positive model per channel (nchan, ny, nx).
    """
    region = load_region(template=channel_names(imageout, 'model', nchan)[0])
    weights = mfs_weights(imageout, nchan)
    model_names = channel_names(imageout, 'model', nchan)
    coefs = {}
    for variant in MODEL_VARIANTS:
        vnames = channel_names(imageout, variant, nchan)
        if all(os.path.isfile(n) for n in vnames):
            chan = channel_variant_ratio_coefs(model_names, vnames, region)
            coefs[variant] = dict(enumerate(chan))
            if nchan > 1:
                coefs[variant]['MFS'] = mfs_variant_ratio_coef(imageout, variant, nchan, chan, weights, region)
    sets = [(c, xs[c]) for c in range(nchan)]
    if nchan > 1:
        sets.append(('MFS', np.tensordot(weights, xs, axes=1)))
    for c, x in sets:
        for variant in ('model',) + tuple(coefs):
            name = mfs_name(imageout, variant, nchan) if c == 'MFS' else channel_names(imageout, variant, nchan)[c]
            if not os.path.isfile(name):
                continue
            scale = 1.0 if variant == 'model' else ratio_map(coefs[variant][c], x.shape)
            update2d(name, read2d(name) + x * scale)
    flux = xs.sum(axis=(1, 2))
    msg = 'WR-NNLS: positive model added to the CLEAN model, flux per channel [mJy] ' \
          + str(np.round(flux * 1e3, 1))
    terminal_print(msg)
    get_logger().info(msg)


def wrnnls_dynamic_range_summary(imageout, nchan):
    """Peak / rms of the WR-NNLS-CLEAN and core-subtracted MFS (or single) image, for the log."""
    name = mfs_name(imageout, 'image', nchan) or channel_names(imageout, 'image', nchan)[0]
    out = {}
    for label, n in (('wrnnls', name), ('coresub', coresub_base(imageout) + name[len(imageout):])):
        if os.path.isfile(n):
            d = read2d(n)
            out[label] = float(np.max(d) / findrms(d.flatten()))
    return out
