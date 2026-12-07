"""WR-NNLS-CLEAN imaging round: the steps between two CLEANs (see submods/wrnnls.py).

This is the one implementation of the WR-NNLS-CLEAN steps. It is used by facetselfcal (--auto-wrnnls)
and by wsclean-wrnnls. Each caller supplies an *imager* that runs WSClean for it, with two methods:

``predict_subtract(modelbase, nchan, outcol)``
    Predict the model images ``<modelbase>-*model*.fits`` (``nchan`` output channels) into
    MODEL_DATA with the -shift of :func:`wrnnls.wsclean_shift_for_model`, and write
    ``outcol = <data column> - MODEL_DATA`` (see :func:`subtract_model_column`).
``dirty_psf(base, shift, psfonly, dirtyonly=False)``
    Dirty images and PSFs (``-niter 0 -make-psf``, or ``-make-psf-only`` with ``psfonly``) of
    RESIDUAL_DATA with ``-name base``, the -shift option ``shift`` (None: no -shift), and the
    weighting, uv range, taper, beam and facet options of the CLEAN; without ``psfonly`` with the
    -dd-psf-grid of the CLEAN. With ``dirtyonly`` only the dirty images are made (``-niter 0``
    without ``-make-psf`` and without -dd-psf-grid): the run that determines the grid shift needs no PSF.

The imager can read ``settings.image_shift`` (the grid shift of the CLEAN), which changes during the
first round with a grid shift.
"""
import glob
import json
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from astropy.io import fits
from casacore.tables import table  # type: ignore

from submods.dysco_settings import dp3_dysco_args
from submods import wrnnls
from submods.image_utils import gzip_model_images
from submods.runtime_utils import allocated_cpu_count, get_logger, run, terminal_print


@dataclass
class WrnnlsSettings:
    """
    Settings of WR-NNLS-CLEAN (the facetselfcal --wrnnls-* options).

    Attributes
    ----------
    channelsout : int
        Number of output channels of the CLEAN.
    pixelscale : float
        Pixel scale in arcsec.
    imsize : int
        Image size in pixels.
    ddpsfgrid : int or None
        WSClean -dd-psf-grid size, or None.
    ds9region : str or None
        DS9 region file for the positive model instead of the automatic region.
    multiscale : bool
        Multi-scale positive model (delta functions and Gaussians) instead of a pixel model.
    gridshift : bool
        Shift the image grid so that the brightest compact source falls on a pixel centre.
    centre_psf : bool
        Make the dirty image and PSF of the fit on a grid with the brightest source at the centre.
    island_min_dr : float or None
        Minimum peak/sigma for another source to get its own island.
    image_shift : str or None
        WSClean -shift option of the image grid ('-shift ra dec '), or None; set by
        :func:`prepare_wrnnls_imaging` in the first round with a grid shift.
    facet_regions : str or None
        DS9 facet region file (WSClean -facet-regions) when facet solutions are applied; a part of the
        region that crosses a facet border gets a warning.
    residual_fit : bool
        Fit each part of the region to the residual of the complete previous model plus its own previous
        model (see :func:`prepare_wrnnls_imaging`), from the second WR-NNLS round on. Used with facet
        solutions: there the sidelobes of a source in one facet are not PSF-shaped in another facet,
        so the parts must be subtracted from each other in the visibilities, not in the image plane.
    """
    channelsout: int
    pixelscale: float
    imsize: int
    ddpsfgrid: Optional[int] = None
    ds9region: Optional[str] = None
    multiscale: bool = True
    gridshift: bool = True
    centre_psf: bool = True
    island_min_dr: Optional[float] = None
    image_shift: Optional[str] = None
    residual_fit: bool = False
    facet_regions: Optional[str] = None


# fraction of the available memory that the parallel column subtraction may use (see subtract_model_column)
SUBTRACT_MEMORY_FRACTION = 0.5


def _subtract_model_ms(ms, datacolumn, outcol, stepsize, progress=True):
    """
    Write ``outcol = datacolumn - MODEL_DATA`` in one MS (``outcol`` must exist).

    Returns
    -------
    tuple
        (number of rows, seconds).
    """
    start = time.time()
    with table(ms, readonly=False, ack=False) as t:
        nrows = t.nrows()
        step = max(1, min(stepsize, nrows))
        for row in range(0, nrows, step):
            if progress:
                terminal_print("Doing {} out of {}, (step: {})".format(row, nrows, step))
            nrow = min(step, nrows - row)
            data = t.getcol(datacolumn, startrow=row, nrow=nrow, rowincr=1)
            data -= t.getcol('MODEL_DATA', startrow=row, nrow=nrow, rowincr=1)
            t.putcol(outcol, data, startrow=row, nrow=nrow, rowincr=1)
    return nrows, time.time() - start


def _subtract_chunk_bytes(ms, datacolumn, stepsize):
    """Memory (bytes) of one step of _subtract_model_ms: the data and model of ``stepsize`` rows and a copy."""
    with table(ms, ack=False) as t:
        nrows = t.nrows()
        cell = int(np.prod(t.getcell(datacolumn, 0).shape)) if nrows > 0 else 0
    return 3 * 8 * cell * min(stepsize, nrows)


def subtract_model_column(mslist, datacolumn, outcol, dysco=True, stepsize=100000):
    """
    Write ``outcol = datacolumn - MODEL_DATA`` in every MS (``outcol`` is made with DP3 if missing).

    The Measurement Sets are independent, so they are done in parallel (forked processes, one MS each), as
    many as the allocated cores and SUBTRACT_MEMORY_FRACTION of the available memory allow. An MS whose
    process fails is done again in this process (the column is written again from the start).

    Parameters
    ----------
    mslist : list of str
        Measurement Sets.
    datacolumn : str
        Column with the data (the column that is imaged).
    outcol : str
        Output column.
    dysco : bool
        Store a newly made output column with Dysco compression.
    stepsize : int
        Rows per read/write.
    """
    for ms in mslist:
        with table(ms, ack=False) as t:
            colnames = t.colnames()
        if outcol not in colnames:
            cmd = 'DP3 msin=' + ms + ' msout=. steps=[] msout.datacolumn=' + outcol + ' '
            cmd += 'msin.datacolumn=' + datacolumn + ' '
            if dysco:
                cmd += dp3_dysco_args(16)
            terminal_print('Command:', cmd)
            run(cmd)

    nproc = 1
    if len(mslist) > 1 and 'fork' in multiprocessing.get_all_start_methods():
        avail = wrnnls.available_memory()
        chunk = max(_subtract_chunk_bytes(ms, datacolumn, stepsize) for ms in mslist)
        by_memory = 1 if avail is None else int(SUBTRACT_MEMORY_FRACTION * avail // max(chunk, 1))
        nproc = max(1, min(len(mslist), allocated_cpu_count(), by_memory))
    done = set()
    if nproc > 1:
        terminal_print('%s = %s - MODEL_DATA: %d Measurement Sets in %d processes' % (
            outcol, datacolumn, len(mslist), nproc))
        try:
            with ProcessPoolExecutor(max_workers=nproc, mp_context=multiprocessing.get_context('fork')) as pool:
                futures = {pool.submit(_subtract_model_ms, ms, datacolumn, outcol, stepsize, False): ms
                           for ms in mslist}
                for future in as_completed(futures):
                    ms = futures[future]
                    try:
                        nrows, seconds = future.result()
                    except Exception as err:  # noqa: BLE001  (also a died process: BrokenProcessPool)
                        get_logger().warning('%s: subtracting MODEL_DATA in a separate process failed (%s); '
                                             'done again in the main process' % (ms, err))
                        continue
                    done.add(ms)
                    terminal_print('%s: %s written (%d rows, %.0f s)' % (ms, outcol, nrows, seconds))
        except Exception as err:  # noqa: BLE001
            get_logger().warning('Parallel subtraction of MODEL_DATA stopped (%s); the remaining Measurement '
                                 'Sets are done one at a time' % err)
    for ms in mslist:
        if ms not in done:
            _subtract_model_ms(ms, datacolumn, outcol, stepsize)


def _info(msg):
    terminal_print(msg)
    get_logger().info(msg)


def previous_on_image_grid(previmage, mslist, settings):
    """
    Whether the previous image is on the image grid of this round (same size, pixel scale and centre).

    Parameters
    ----------
    previmage : str
        Image of the previous cycle.
    mslist : list of str
        Measurement Sets (phase centre of the first).
    settings : WrnnlsSettings
        WR-NNLS settings.

    Returns
    -------
    bool
    """
    header = fits.getheader(previmage)
    if settings.image_shift:
        ra0, dec0 = wrnnls.shift_position(settings.image_shift)
    else:
        ra0, dec0 = wrnnls.ms_phase_centre(mslist[0])
    ra, dec = wrnnls.image_centre_world(previmage)
    pixelscale = float(settings.pixelscale)
    return not (header['NAXIS1'] != int(settings.imsize) or header['NAXIS2'] != int(settings.imsize) or
                abs(abs(header['CDELT2']) * 3600. - pixelscale) > 1e-4 * pixelscale or
                wrnnls.separation_arcsec(ra, dec, ra0, dec0) > 0.01 * pixelscale)


def residual_fit_reason(settings, previmage, mslist, x0_file, nchan_model, gridshift_now):
    """
    Why the residual fit (settings.residual_fit) cannot be used in this round, or None if it can.

    It needs the previous round's positive model on the image grid of this round (so not in the first
    WR-NNLS round, nor in the round that determines the grid shift) and model images with the output
    channels of this round.

    Returns
    -------
    str or None
    """
    if gridshift_now:
        return 'first WR-NNLS round (grid shift)'
    if not os.path.isfile(x0_file):
        return 'no positive model of the previous round'
    saved = np.load(x0_file)
    saved_grid = str(saved['grid']) if 'grid' in saved.files else ''
    if saved_grid != (settings.image_shift or ''):
        return 'the previous positive model is on another grid shift'
    if nchan_model != int(settings.channelsout):
        return 'the previous model has %d output channels, this round %d' % (nchan_model, int(settings.channelsout))
    if not previous_on_image_grid(previmage, mslist, settings):
        return 'the previous image is on another grid'
    return None


def wrnnls_fit_grid(previmage, region, mslist, settings):
    """
    Grid of the WR-NNLS fit (--wrnnls-centre-psf): the image grid moved by whole pixels so that the
    brightest source of the region is at the centre, where WSClean computes the PSF.

    Only used if the previous image is on the grid of this cycle (same size, pixel scale and centre)
    and the direction-dependent PSF grid, if any, has an odd number of cells (so that its centre cell
    is centred on the source).

    Parameters
    ----------
    previmage : str
        Image of the previous cycle.
    region : numpy.ndarray of bool
        Region of the positive model on the grid of ``previmage``.
    mslist : list of str
        Measurement Sets (phase centre of the first).
    settings : WrnnlsSettings
        WR-NNLS settings.

    Returns
    -------
    tuple
        (ry, rx) offset of the fit grid (fit pixel = image pixel + offset) and its -shift option, or
        ((0, 0), None) for the image grid itself.
    """
    if not settings.centre_psf:
        return (0, 0), None
    ddpsfgrid = settings.ddpsfgrid
    if ddpsfgrid is not None and int(ddpsfgrid) > 1 and int(ddpsfgrid) % 2 == 0:
        _info('WR-NNLS: the fit uses the image grid (the -dd-psf-grid of %d x %d cells has no cell centred '
              'on the image centre)' % (int(ddpsfgrid), int(ddpsfgrid)))
        return (0, 0), None
    if not previous_on_image_grid(previmage, mslist, settings):
        _info('WR-NNLS: the previous image is on another grid; the fit uses the image grid in this cycle')
        return (0, 0), None
    roll = wrnnls.fit_grid_roll(region, wrnnls.read2d(previmage))
    if roll == (0, 0):
        return (0, 0), None
    shift = wrnnls.fit_grid_shift(previmage, roll)
    _info('WR-NNLS: dirty image and PSF of the fit centred on the brightest source (%d, %d pixels from the '
          'image centre): %s' % (-roll[0], -roll[1], shift))
    return roll, shift


def record_round_summary(tag, previmage, region, region_outer, crossing, fit_summary):
    """
    Write the summary entry of one WR-NNLS round (wrnnls.SUMMARY_FILE), for the HTML report.

    The entry has the image the region was selected from, the sources that got their own part (or the
    DS9 region file), the size of the region (pixels and restoring beams, the region of this round and
    the outer region it was limited from), the region parts that cross a facet border, and the outcome
    of the fit per output channel (see wrnnls.fit_positive_model). The report never stops the imaging,
    so an error here is only logged.
    """
    try:
        header = fits.getheader(previmage)
        beam_area = 0.
        if header.get('BMAJ') and header.get('BMIN'):
            beam_area = np.pi / (4. * np.log(2.)) * header['BMAJ'] * header['BMIN'] / header['CDELT2'] ** 2
        sources, ds9region = [], None
        if os.path.isfile(wrnnls.SOURCES_FILE):
            with open(wrnnls.SOURCES_FILE) as f:
                for src in json.load(f):
                    sources.append({'ra': src['ra'], 'dec': src['dec'], 'peak': src['peak']})
                    ds9region = src.get('ds9region', ds9region)
        entry = {
            'previous_image': previmage,
            'region_pixels': int(np.sum(region)),
            'outer_pixels': int(np.sum(region_outer)),
            'region_beams': float(np.sum(region) / beam_area) if beam_area > 0 else None,
            'outer_beams': float(np.sum(region_outer) / beam_area) if beam_area > 0 else None,
            'sources': sources,
            'ds9region': ds9region,
            'facet_crossing': [int(k) for k in crossing],
        }
        entry.update(fit_summary)
        wrnnls.update_summary(tag, entry)
    except Exception as err:  # noqa: BLE001
        get_logger().warning('WR-NNLS: could not write the summary for the report (%s)' % err)


def prepare_wrnnls_imaging(imager, settings, mslist, prevbase, tag, prevtag, fitsmask=None):
    """
    Fit the positive model of the WR-NNLS-CLEAN sky model and subtract it from the data.

    Steps (see submods/wrnnls.py):

    0. The region is selected again from the previous image (the islands of the bright sources +
       2 beams, within the clean mask, or the DS9 region file) and limited to the emission
       above 5 sigma in it. Keeping the region of the trigger image instead can leave it much too
       large, because the first image has artefacts above 1% of the peak (in a test 25918 pixels from
       cycle 0 against 3240 from cycle 8, and a weaker stripe artefact with the latter).
    1. RESIDUAL_DATA = data - predict of the model images of the previous cycle with the region
       set to zero (corrupted with the facet solutions in a DDE run): the data of the region.
    2. Dirty image and PSF of RESIDUAL_DATA per output channel, with the weighting, uv range and
       taper of the CLEAN, and the same beam (and facet) options. Fitting with the weighting of
       the image matters: with natural weighting the few long baselines hardly count in the fit,
       but they do in the image (in a test the minimum near the core was -297 instead of -8 uJy).
    3. Fit the positive model in the region (FISTA in the image plane), per output channel: by default
       a multi-scale model (delta functions and Gaussians with non-negative amplitudes and a per-scale
       L1 penalty from the noise of each scale, see wrnnls.MS_SCALES_BEAMS), or a non-negative pixel
       model.
    4. WRNNLS_DATA = data - predict of the positive model; this column is CLEANed next.

    Residual fit (``settings.residual_fit``, used with facet solutions from the second WR-NNLS round on):
    step 1 subtracts the complete previous model, also inside the region, so every source is removed
    with the solutions of its own facet; in step 3 each part of the region is fitted to that residual plus
    its own previous model convolved with its PSF. With facet solutions the sidelobes of a source in one
    facet are not PSF-shaped in another facet (they carry the ratio of the two facets' gains), so the
    parts cannot be subtracted from each other in the image plane; here they only affect each other
    through the change of their models since the previous round. PSF errors also enter only through that
    change, so they are corrected from round to round, as in the major cycles of CLEAN. No full-size PSF
    is needed for the coupling then.

    With a grid shift (wrnnls.grid_shift_for_peak) the dirty image, the positive model and
    the CLEAN are on the shifted grid; every predict takes the shift from its model images. In the
    round that determines the shift, step 2 first makes the dirty images only (the shift follows from
    the peak of the MFS dirty image); the dirty images and PSFs of the fit are then made on the shifted grid.

    With ``settings.centre_psf`` the dirty image and PSF of steps 2-3 are made on a grid moved by whole
    pixels so that the brightest source is at the image centre, where WSClean computes the PSF (the
    PSF varies with position through the w-term, see wrnnls.fit_grid_roll). The fitted model is
    moved back by the same number of pixels; the predict (step 4), the CLEAN, the restore and the warm
    start of the next cycle use the image grid.

    Parameters
    ----------
    imager : object
        Runs WSClean (see the module docstring).
    settings : WrnnlsSettings
        WR-NNLS settings; ``image_shift`` is set in the first round with a grid shift.
    mslist : list of str
        Measurement Sets of the run.
    prevbase : str
        WSClean -name of the previous CLEAN (its image and model images are used).
    tag : str
        Name of this round for the files in the WR-NNLS directory.
    prevtag : str
        Name of the previous round (warm start from its positive model, if any).
    fitsmask : str or None
        Clean mask of this imaging cycle (on the grid of the previous image); the automatic region is
        limited to it.

    Returns
    -------
    numpy.ndarray
        Positive model per output channel (nchan, ny, nx), to be restored into the image and added to
        the model images after the CLEAN of WRNNLS_DATA (wrnnls.restore_wrnnls_images,
        wrnnls.combine_wrnnls_models).
    """
    channelsout = settings.channelsout
    gzipped = glob.glob(prevbase + '-????-model*.fits.gz') + glob.glob(prevbase + '-model*.fits.gz')
    if gzipped:
        with ThreadPoolExecutor(max_workers=min(len(gzipped), allocated_cpu_count(), 8)) as pool:
            list(pool.map(lambda gz: subprocess.run(['gunzip', '-f', gz], check=True), gzipped))
    nchan_model = max(1, len(glob.glob(prevbase + '-????-model.fits')))
    previmage = prevbase + ('-MFS-image.fits' if nchan_model > 1 else '-image.fits')
    # 0. the region from the previous image (on its grid); this cycle only the emission above a few
    #    sigma in it (plus the island of the brightest source) gets the positive model
    region = wrnnls.select_region(previmage, fitsmask=fitsmask if fitsmask not in (None, 'nofitsmask') else None,
                                  ds9region=settings.ds9region, island_min_dr=settings.island_min_dr)
    region_outer = region
    region = wrnnls.refine_region(region, previmage)
    crossing = []
    if settings.facet_regions:
        # the check only warns: it never stops the imaging
        try:
            crossing = wrnnls.warn_facet_crossing(region, previmage, settings.facet_regions,
                                                  wrnnls.load_boundary(previmage))
        except Exception as err:  # noqa: BLE001
            get_logger().warning('WR-NNLS: could not check the region against the facets (%s)' % err)
    region_image = region  # the region of this round on the image grid (region is moved to the fit grid below)
    dirtybase = os.path.join(wrnnls.WRNNLS_DIR, 'dirty_' + tag)
    posbase = os.path.join(wrnnls.WRNNLS_DIR, 'positive_' + tag)
    outerbase = os.path.join(wrnnls.WRNNLS_DIR, 'outer_' + tag)
    get_logger().info('WR-NNLS: fitting the positive model for ' + tag)
    # the predicts below apply facet solutions: they need -model-pb images, which the previous image does
    # not have if it was made without facet solutions and without a beam (image 000 of a DDE run)
    modelbase = prevbase
    if getattr(imager, 'applies_facet_solutions', False):
        modelbase = wrnnls.facet_solution_model_base(prevbase, os.path.join(wrnnls.WRNNLS_DIR, 'prev_' + tag),
                                                     nchan_model)
        if modelbase != prevbase:
            _info('WR-NNLS: %s has no -model-pb images; its -model images are used for the facet predicts'
                  % prevbase)

    x0_file = os.path.join(wrnnls.WRNNLS_DIR, 'positive_' + prevtag + '.npz')
    gridshift_now = settings.gridshift and not settings.image_shift
    residual = False
    if settings.residual_fit:
        why_not = residual_fit_reason(settings, previmage, mslist, x0_file, nchan_model, gridshift_now)
        residual = why_not is None
        if residual:
            _info('WR-NNLS: residual fit: the complete previous model is subtracted in the visibilities (each '
                  'source with its own facet solutions); each part of the region is fitted to that residual '
                  'plus its own previous model convolved with its PSF')
        else:
            _info('WR-NNLS: fit of the data of the region in this cycle (residual fit not possible: %s)' % why_not)

    # 1. residual of the previous model outside the region (= the data of the region), or with the residual
    #    fit of the complete previous model
    if residual:
        imager.predict_subtract(modelbase, nchan_model, 'RESIDUAL_DATA')
    else:
        wrnnls.write_outer_model_images(modelbase, outerbase, nchan_model, region)
        imager.predict_subtract(outerbase, nchan_model, 'RESIDUAL_DATA')

    # 2. dirty image + PSF with the weighting of the CLEAN (on the fit grid: centred on the brightest source)
    def dirty_psf_images(shift, psfonly=False, dirtyonly=False):
        """
        Dirty images and PSFs of RESIDUAL_DATA for the fit; with psfonly the full-size PSF only, with dirtyonly
        the dirty images only.
        """
        if dirtyonly:
            imager.dirty_psf(dirtybase, shift or settings.image_shift, False, dirtyonly=True)
        else:
            imager.dirty_psf(wrnnls.full_psf_base(dirtybase) if psfonly else dirtybase,
                             shift or settings.image_shift, psfonly)

    def full_psf_for_coupling(shift):
        """
        With -dd-psf-grid WSClean writes only PSFs of the size of a grid cell. A region with several
        parts (one per bright source or piece of the DS9 region) needs a full-size PSF for the response
        of each part on the others, which can be further apart than half a cell: make it in an extra PSF-only run.
        """
        if residual or not wrnnls.needs_full_psf(dirtybase, channelsout, region, boundary):
            return
        _info('WR-NNLS: the region has several parts and -dd-psf-grid gives no full-size PSF; making a '
              'full-size PSF (PSF only) for the coupling between the parts')
        dirty_psf_images(shift, psfonly=True)

    roll, fit_shift = wrnnls_fit_grid(previmage, region, mslist, settings)
    # in the round that determines the grid shift (3b) this first run only locates the peak of the dirty image:
    # no PSF is needed, and the fit is done once, on the shifted grid
    dirty_psf_images(fit_shift, dirtyonly=gridshift_now)
    # multi-scale model: the penalty per scale from the residual of the previous cycle (region still on the
    # grid of the previous images). With other output channels than the previous cycle (a restart with another
    # number of output channels) the penalties are mapped to the new channels by frequency and
    # weight (the dirty images give these); the pixel model is used only if that is not possible.
    ms_model = None
    if settings.multiscale:
        scales = wrnnls.multiscale_scales(fits.getheader(previmage))
        lams = wrnnls.multiscale_penalties(prevbase, nchan_model, channelsout, region, scales,
                                           new_images=wrnnls.channel_names(dirtybase, 'dirty', channelsout))
        if lams is None or all(lam is None for lam in lams):
            msg = ('WR-NNLS: no residual of the previous cycle for these output channels; '
                   'the pixel model is used in this cycle instead of the multi-scale model')
        else:
            ms_model = (scales, lams)
            first = next(lam for lam in lams if lam is not None)
            msg = ('WR-NNLS: multi-scale model, kernel FWHM %s pixels, penalty %g x noise per scale '
                   '(first channel %s uJy/beam)' % (np.round(scales, 1).tolist(), wrnnls.MS_K,
                                                    np.round(first * 1e6, 1).tolist()))
            if nchan_model != channelsout:
                msg += ('; penalties mapped from the %d output channels of the previous cycle to %d '
                        '(nearest channel in frequency, scaled with the channel weights)'
                        % (nchan_model, channelsout))
        _info(msg)
    # 3. fit (warm start from the previous positive model if it is on the same grid)
    # the region on the grid of the dirty images (the fit grid, or another image size or pixel scale after a restart)
    region_prev = region
    dirtytemplate = wrnnls.channel_names(dirtybase, 'dirty', channelsout)[0]
    if fit_shift:
        region = np.roll(region_prev, roll, axis=(0, 1))
    else:
        region = wrnnls.regrid_region(region_prev, previmage, dirtytemplate)
    # what divides the region into parts: the sources with their own island, or the pieces of the DS9 region
    boundary = wrnnls.load_boundary(dirtytemplate)
    fit_summary = {}
    if not gridshift_now:
        full_psf_for_coupling(fit_shift)
        # residual fit: the previous model (image grid) that was subtracted in step 1, added back per part
        model_in = wrnnls.channel_names(modelbase, 'model', nchan_model) if residual else None
        xs = wrnnls.fit_positive_model(dirtybase, channelsout, region, x0_file=x0_file,
                                       grid=settings.image_shift or '', boundary=boundary, multiscale=ms_model,
                                       x0_roll=roll, model_in=model_in, summary=fit_summary)
    else:
        # 3b. first WR-NNLS cycle: shift the grid so that the brightest compact source falls on a pixel
        #     centre, then make the dirty image and PSF and fit on the shifted grid.
        # 2D quadratic through the peak of the (MFS) dirty image of the region data: deterministic, unlike the
        # centre of the fitted model, which depends on the starting point of the fit
        template = wrnnls.mfs_name(dirtybase, 'dirty', channelsout) or \
            wrnnls.channel_names(dirtybase, 'dirty', channelsout)[0]
        shift, dy, dx = wrnnls.grid_shift_for_peak(template, roll=roll)
        if fit_shift:  # the fit grid moves by the same fraction of a pixel
            fit_shift = wrnnls.grid_shift_for_peak(template)[0]
        _info('WR-NNLS: the brightest compact source is %+.2f, %+.2f pixel from a pixel centre; '
              'shifting the image grid: %s' % (dy, dx, shift))
        settings.image_shift = shift
        state = wrnnls.load_state() or {}
        state['image_shift'] = shift
        state['image_shift_pixelscale'] = float(settings.pixelscale)
        wrnnls.save_state(state)
        dirty_psf_images(fit_shift)
        full_psf_for_coupling(fit_shift)
        # the penalties of the multi-scale model (noise levels) do not depend on the sub-pixel shift
        xs = wrnnls.fit_positive_model(dirtybase, channelsout, region, x0_file=None, grid=shift,
                                       boundary=boundary, multiscale=ms_model, summary=fit_summary)
    # the model on the image grid (for the CLEAN, the restore and the warm start of the next cycle)
    xs_image = np.roll(xs, (-roll[0], -roll[1]), axis=(1, 2)) if fit_shift else xs
    # compressed: the model is zero outside the region (much smaller for a compact region); np.load reads both forms
    # with the regions of this round (outer region and the part above a few sigma), for the plot in the report
    refined_bits, refined_shape = wrnnls.pack_region(region_image)
    outer_bits, outer_shape = wrnnls.pack_region(region_outer)
    np.savez_compressed(posbase + '.npz', X=xs_image.astype(np.float32), grid=settings.image_shift or '',
                        region=refined_bits, region_shape=refined_shape,
                        region_outer=outer_bits, region_outer_shape=outer_shape)
    record_round_summary(tag, previmage, region_image, region_outer, crossing, fit_summary)
    # 4. subtract the positive model from the data. It is predicted from the image grid: a WSClean facet
    #    predict fails (segmentation fault, WSClean 3.7) if a facet is outside the image, which happens on
    #    the fit grid; the pixels of both grids coincide, so the predicted model is the same.
    wrnnls.write_positive_model_images(xs_image, posbase, dirtybase, modelbase, nchan_model,
                                       np.roll(region, (-roll[0], -roll[1]), axis=(0, 1)) if fit_shift else region,
                                       roll=roll if fit_shift else (0, 0))
    imager.predict_subtract(posbase, channelsout, 'WRNNLS_DATA')
    for name in glob.glob(dirtybase + '-*.fits') + glob.glob(posbase + '-*.fits') + glob.glob(outerbase + '-*.fits') \
            + (glob.glob(modelbase + '-*.fits') if modelbase != prevbase else []):
        Path(name).unlink(missing_ok=True)
    gzip_model_images(prevbase)
    return xs_image
