#!/usr/bin/env python
"""wsclean-wrnnls: WSClean imaging with WR-NNLS-CLEAN deconvolution.

Usage::

    wsclean-wrnnls [-wrnnls-* options] <WSClean options> ms1 [ms2 ...]

The WSClean options are those of a normal WSClean imaging run. The WR-NNLS-CLEAN steps are the ones
of facetselfcal --auto-wrnnls (submods/wrnnls_driver.py and submods/wrnnls.py); this program only runs
WSClean for them, with commands made from the given WSClean command line. See print_help() for the
options and the products.
"""
import glob
import logging
import os
import shlex
import shutil
import sys
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning
from casacore.tables import table  # type: ignore

if __package__ in (None, ''):
    # run as a script (python .../submods/wsclean_wrnnls.py): use the submods package of this source
    # tree, not an installed (possibly older) one
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# astropy reports every FITS header keyword it fixes when it makes a WCS (for example 'datfix' setting
# MJD-OBS from DATE-OBS). The fixes are harmless and the warnings flood the output.
warnings.filterwarnings('ignore', category=FITSFixedWarning)

from submods import wrnnls, wrnnls_driver  # noqa: E402
from submods.dysco_settings import set_dysco_databitrate  # noqa: E402
from submods.image_utils import findrms, model_images, removeneNaNfrommodel
from submods.imaging_params import (AUTO_WRNNLS_MIN_DR_DEFAULT, WRNNLS_DDE_MIN_DDPSFGRID, wrnnls_island_min_dr,
                                    wrnnls_min_dr)
from submods.runtime_utils import get_logger, run, set_logger, terminal_print
from submods.table_columns import removecols
from submods.wsclean_cmdline import WSCleanCommand, scale_arcsec

PROGRAM = 'wsclean-wrnnls'

HELP = """\
{prog}: WSClean imaging with WR-NNLS-CLEAN deconvolution.

Usage:
  {prog} [-wrnnls-* options] <WSClean options> ms1 [ms2 ...]

WR-NNLS-CLEAN (wideband regional non-negative least squares + CLEAN) fits a non-negative model
(by default a multi-scale model of delta functions and Gaussians, an independent model per output
channel) in a region around the brightest emission, and CLEANs the data minus that model. This
avoids the positive and negative CLEAN components, and the negative arcs they leave, around a
bright compact source with diffuse surroundings. It is the same implementation as in facetselfcal
(--auto-wrnnls).

The WSClean options are passed on as given: weighting, taper, uv range, masks, multiscale, beam,
facet and solution options all keep their meaning. The run consists of:
  1. a CLEAN with the given options (skipped with -wrnnls-start-from);
  2. -wrnnls-rounds rounds, each: select the region from the previous image, fit the positive
     model to a dirty image and PSF of the region data (made with the weighting, uv range, taper,
     beam and facets of the CLEAN), subtract its prediction from the data, CLEAN the rest with the
     given options, and restore the positive model into the image with the restoring beam;
  3. a predict of the full model (positive model + CLEAN model) into MODEL_DATA, unless
     -no-update-model-required is given.
In the first round the image grid is shifted by a fraction of a pixel (WSClean -shift) so that the
brightest compact source falls on a pixel centre (see -no-wrnnls-gridshift).

With facet solutions (-facet-regions and -apply-facet-solutions):
  - the fit needs a PSF that includes the facet solutions, and WSClean makes its single PSF without
    them. -dd-psf-grid must then be an odd number of at least {min_grid}; if it is not given,
    -dd-psf-grid {min_grid} {min_grid} is used, with -parallel-deconvolution of at most the image
    size / {min_grid};
  - from the second round on, the complete model of the previous round is subtracted from the data
    (each source with the solutions of its own facet), and each part of the region is fitted to that
    residual plus its own previous model. The sidelobes of a source in one facet are not PSF-shaped
    in another facet, so this keeps the parts of the region (one per bright source, or per separate
    piece of -wrnnls-region) from disturbing each other, and PSF errors are corrected from round to
    round.

Products: the images of the last round have the names WSClean gives them for -name (the positive
model is in -model, -image and -image-pb, and in the MFS images); <name>_coresub-* are the images of
the CLEAN of the data minus the positive model. Earlier rounds and the WR-NNLS files are in
<name>-wrnnls/. The columns RESIDUAL_DATA and WRNNLS_DATA are added to the Measurement Sets during
the run and removed at the end (see -wrnnls-keep-columns); MODEL_DATA is overwritten.
The model images are on the shifted image grid, so a later predict needs the same -shift: the
WSClean -predict command for them is printed at the end and saved in <name>-wrnnls/predict_command.txt.

WR-NNLS options:
  -wrnnls-rounds <N>        Number of WR-NNLS-CLEAN rounds after the first CLEAN. Default: 3.
  -wrnnls-region <file.reg> DS9 region file for the positive model, instead of the automatic region
                            (the island of the brightest source, and of every other source whose
                            peak/sigma reaches -wrnnls-min-dr, grown by 2 restoring beams and limited
                            to the -fits-mask if given). Each separate piece of the region (shapes
                            that touch or overlap form one piece) is fitted as its own part, like an
                            island of the automatic region. Default: automatic.
  -wrnnls-min-dr <value>    Peak/sigma at which a source other than the brightest gets its own
                            island in the automatic region. A warning is given if the dynamic range
                            of the first image is below it. Default: {min_dr:.0f}.
  -no-wrnnls-multiscale     Fit a non-negative pixel model instead of the multi-scale model.
  -no-wrnnls-gridshift      Do not shift the image grid to put the brightest compact source on a
                            pixel centre (also not done if -shift is given).
  -no-wrnnls-centre-psf     Make the dirty image and PSF of the fit on the image grid, instead of
                            on a grid moved by whole pixels to put the brightest source at the
                            image centre (where WSClean computes the PSF).
  -wrnnls-start-from <name> Start from the products of an earlier WSClean run with -name <name>
                            (its image and model images, on the same grid and with the same number
                            of output channels) instead of the first CLEAN.
  -wrnnls-keep-columns      Keep the RESIDUAL_DATA and WRNNLS_DATA columns.
  -wrnnls-no-dysco          Do not use Dysco compression for the RESIDUAL_DATA and WRNNLS_DATA
                            columns.
  -wrnnls-dysco-databitrate <bits>
                            Dysco bitrate of the visibilities in these columns (2, 3, 4, 6, 8, 10,
                            12 or 16). Default: 10.
  -wrnnls-wsclean <binary>  WSClean binary. Default: wsclean.
  -h, -help, --help         Show this help.

Not supported: -predict, -continue, -restore, -restore-list, -gridder idg, -pol other than I,
-intervals-out, -join-polarizations, non-square images. -save-source-list lists the CLEAN
components only (not the positive model).
"""

# options of the wrapper: name -> number of values
WRAPPER_OPTIONS = {
    '-wrnnls-rounds': 1, '-wrnnls-region': 1, '-wrnnls-min-dr': 1, '-wrnnls-start-from': 1,
    '-wrnnls-wsclean': 1, '-no-wrnnls-multiscale': 0, '-no-wrnnls-gridshift': 0,
    '-no-wrnnls-centre-psf': 0, '-wrnnls-keep-columns': 0, '-wrnnls-no-dysco': 0,
    '-wrnnls-dysco-databitrate': 1,
}

# WSClean options without meaning for a dirty image and PSF (deconvolution and output options)
DIRTY_DROP = ('-niter', '-nmiter', '-auto-mask', '-auto-threshold', '-threshold', '-fits-mask', '-casa-mask',
              '-fit-spectral-pol', '-fit-spectral-log-pol', '-save-source-list', '-deconvolution-channels',
              '-local-rms', '-local-rms-window', '-local-rms-method', '-local-rms-strength', '-baseline-averaging',
              '-mgain', '-gain', '-no-negative', '-iuwt', '-make-psf', '-make-psf-only',
              '-update-model-required', '-no-update-model-required', '-parallel-deconvolution',
              '-dd-psf-grid', '-shift', '-name', '-data-column', '-squared-channel-joining',
              '-save-first-residual', '-save-weights', '-save-uv', '-save-psf-pb', '-no-dirty')
DIRTY_DROP_PREFIXES = ('-multiscale', '-python-deconvolution', '-deconvolution-threads', '-save-component')

# WSClean options a predict uses
PREDICT_KEEP = ('-j', '-channels-out', '-channel-division-frequencies', '-gap-channel-division', '-pol', '-gridder',
                '-wgridder-accuracy', '-no-min-grid-resolution', '-no-small-inversion', '-parallel-gridding',
                '-model-storage-manager', '-temp-dir', '-mem', '-abs-mem', '-channel-range', '-interval', '-field',
                '-spws', '-reorder', '-no-reorder', '-parallel-reordering', '-padding')
# with facets (-facet-regions) the predict corrupts the model like the imaging corrects the data
PREDICT_KEEP_FACETS = ('-facet-regions', '-apply-facet-solutions', '-apply-facet-beam', '-facet-beam-update',
                       '-beam-model',
                       '-use-differential-lofar-beam', '-diagonal-visibilities', '-scalar-visibilities',
                       '-diagonal-solutions', '-shared-facet-reads', '-shared-facet-writes')

REFUSED = {'-predict': 'a predict-only run', '-continue': '-continue', '-restore': '-restore',
           '-restore-list': '-restore-list', '-intervals-out': '-intervals-out',
           '-join-polarizations': 'polarization imaging', '-link-polarizations': 'polarization imaging'}


def print_help():
    """Print the help text."""
    print(HELP.format(prog=PROGRAM, min_dr=AUTO_WRNNLS_MIN_DR_DEFAULT, min_grid=WRNNLS_DDE_MIN_DDPSFGRID))


def split_arguments(argv):
    """
    Split the command line into the wrapper options and the WSClean command line.

    Returns
    -------
    tuple
        (dict of wrapper options, list of WSClean tokens).
    """
    opts = {}
    rest = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        name = '-' + tok.lstrip('-') if tok.startswith('--') and tok.lstrip('-') in \
            [o.lstrip('-') for o in WRAPPER_OPTIONS] else tok
        if name in WRAPPER_OPTIONS:
            n = WRAPPER_OPTIONS[name]
            if i + n >= len(argv):
                raise SystemExit('%s: option %s needs a value' % (PROGRAM, name))
            opts[name] = argv[i + 1] if n == 1 else True
            i += 1 + n
        else:
            rest.append(tok)
            i += 1
    return opts, rest


class WSCleanWrnnlsImager:
    """
    WSClean runs for the WR-NNLS-CLEAN steps (submods/wrnnls_driver.py), made from the user's WSClean
    command line.

    Parameters
    ----------
    cmd : WSCleanCommand
        The user's WSClean command.
    datacolumn : str
        Column that is imaged.
    settings : wrnnls_driver.WrnnlsSettings
        WR-NNLS settings (the grid shift is read from it).
    dysco : bool
        Dysco compression for new columns.
    """

    def __init__(self, cmd, datacolumn, settings, dysco=True):
        self.cmd = cmd
        self.datacolumn = datacolumn
        self.settings = settings
        self.dysco = dysco
        self.applies_facet_solutions = uses_facet_solutions(cmd)

    def run(self, command, what):
        """Run a WSClean command; stop if it fails."""
        msg = '%s: %s' % (what, command)
        terminal_print(msg)
        get_logger().info(msg)
        if run(str(command)) != 0:
            raise SystemExit('%s: WSClean failed (%s)' % (PROGRAM, what))

    def predict(self, modelbase, nchan):
        """Predict the model images ``modelbase-*model*.fits`` into MODEL_DATA."""
        self.run(self.predict_command(modelbase, nchan), 'PREDICT')

    def predict_command(self, modelbase, nchan):
        """WSClean -predict command for the model images ``modelbase-*model*.fits``."""
        cmd = self.cmd.copy().keep(PREDICT_KEEP + (PREDICT_KEEP_FACETS if self.cmd.has('-facet-regions') else ()))
        cmd.options.insert(0, ['-predict', []])
        if nchan > 1:
            cmd.set('-channels-out', nchan)
        else:
            cmd.remove('-channels-out', '-channel-division-frequencies', '-gap-channel-division')
        shift = wrnnls.wsclean_shift_for_model(modelbase, cmd.mslist, True).split()
        if shift:
            cmd.set('-shift', *shift[1:])
        cmd.set('-name', modelbase)
        return cmd

    def predict_subtract(self, modelbase, nchan, outcol):
        """Predict the model images and write outcol = data - MODEL_DATA."""
        self.predict(modelbase, nchan)
        wrnnls_driver.subtract_model_column(self.cmd.mslist, self.datacolumn, outcol, dysco=self.dysco)

    def dirty_psf(self, base, shift, psfonly, dirtyonly=False):
        """
        Dirty images and PSFs of RESIDUAL_DATA with the options of the CLEAN (with ``dirtyonly`` the dirty
        images only, with ``psfonly`` the full-size PSF only).
        """
        cmd = self.cmd.copy().remove(*DIRTY_DROP, prefixes=DIRTY_DROP_PREFIXES)
        if self.settings.ddpsfgrid and not psfonly and not dirtyonly:
            cmd.set('-dd-psf-grid', *self.cmd.get('-dd-psf-grid'))
            if self.cmd.has('-parallel-deconvolution'):
                cmd.set('-parallel-deconvolution', *self.cmd.get('-parallel-deconvolution'))
        cmd.set('-niter', 0)
        if not dirtyonly:
            cmd.set('-make-psf-only' if psfonly else '-make-psf')
        cmd.set('-no-update-model-required')
        cmd.set('-data-column', 'RESIDUAL_DATA')
        # the fit of WR-NNLS-CLEAN needs a more accurate dirty image and PSF (as in facetselfcal)
        if self.cmd.get1('-gridder', 'wgridder') == 'wgridder':
            cmd.set('-wgridder-accuracy', min(float(self.cmd.get1('-wgridder-accuracy', 1e-4)), 1e-5))
        if shift:
            cmd.set('-shift', *shift.split()[1:])
        cmd.set('-name', base)
        self.run(cmd, 'WR-NNLS DIRTY IMAGE' if dirtyonly else 'WR-NNLS DIRTY IMAGE AND PSF')

    def clean(self, name, datacolumn):
        """CLEAN with the user's options, of ``datacolumn``, on the grid of the WR-NNLS run."""
        cmd = self.cmd.copy()
        cmd.set('-data-column', datacolumn)
        if self.settings.image_shift:
            cmd.set('-shift', *self.settings.image_shift.split()[1:])
        cmd.remove('-update-model-required')
        cmd.set('-no-update-model-required')  # the full model is predicted at the end
        cmd.set('-name', name)
        self.run(cmd, 'CLEAN')


def normalise_shift(values):
    """The -shift option of the user as written by wrnnls.shift_option ('-shift <ra> <dec> ')."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    ra, dec = values
    try:
        sc = SkyCoord(ra, dec, unit=(u.hourangle, u.deg))
    except ValueError:
        # CASA-style declination dd.mm.ss(.s)
        parts = dec.split('.')
        sc = SkyCoord(ra, ':'.join(parts[:3]) + ('.' + '.'.join(parts[3:]) if len(parts) > 3 else ''),
                      unit=(u.hourangle, u.deg))
    return wrnnls.shift_option(float(sc.ra.deg), float(sc.dec.deg))


def mfs_image(base, nchan):
    """MFS image (or the image of a single output channel) of a WSClean run."""
    return base + ('-MFS-image.fits' if nchan > 1 else '-image.fits')


def dynamic_range(imagename):
    """Peak over the clipped rms of an image."""
    data = fits.getdata(imagename)
    return float(np.nanmax(data) / findrms(np.ndarray.flatten(data)))


def copy_start_products(src, dst):
    """Copy the image and model images of an earlier run (-name src) to -name dst."""
    names = [n for n in glob.glob(src + '-*.fits') + glob.glob(src + '-*.fits.gz')
             if '-image' in os.path.basename(n)[len(os.path.basename(src)):]
             or '-model' in os.path.basename(n)[len(os.path.basename(src)):]]
    if not names:
        raise SystemExit('%s: no image or model images %s-*.fits found (-wrnnls-start-from)' % (PROGRAM, src))
    for name in names:
        shutil.copy(name, dst + name[len(src):])


def default_datacolumn(ms):
    """WSClean default: CORRECTED_DATA if the MS has it, otherwise DATA."""
    with table(ms, ack=False) as t:
        return 'CORRECTED_DATA' if 'CORRECTED_DATA' in t.colnames() else 'DATA'


def ms_columns(mslist):
    """Column names per MS."""
    out = {}
    for ms in mslist:
        with table(ms, ack=False) as t:
            out[ms] = set(t.colnames())
    return out


def remove_columns(mslist, columns, existing):
    """Remove the columns that this run added."""
    for ms in mslist:
        cols = [c for c in columns if c not in existing[ms]]
        with table(ms, readonly=False, ack=False) as t:
            cols = [c for c in cols if c in t.colnames()]
            if cols:
                terminal_print('Removing column(s) %s from %s' % (', '.join(cols), ms))
                removecols(t, cols)


def write_history(imagebase, command):
    """Write the wsclean-wrnnls command line to the FITS headers of the images."""
    ver = 'unknown'
    # the version of the source tree this runs from (an installed package can be older)
    pyproject = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pyproject.toml')
    if os.path.isfile(pyproject):
        with open(pyproject) as f:
            for line in f:
                if line.startswith('version'):
                    ver = line.split('=', 1)[1].strip().strip('"\'')
                    break
    else:
        try:
            from importlib.metadata import version
            ver = version('lofar_facet_selfcal')
        except Exception:
            pass
    for image in glob.glob(imagebase + '-*image*.fits') + glob.glob(imagebase + '_coresub-*image*.fits'):
        with fits.open(image, mode='update') as hdul:
            hdul[0].header['HISTORY'] = '%s (facetselfcal %s)' % (PROGRAM, ver)
            hdul[0].header['HISTORY'] = command


def check_command(cmd):
    """Stop with a message for WSClean modes that wsclean-wrnnls does not support."""
    for opt, what in REFUSED.items():
        if cmd.has(opt):
            raise SystemExit('%s: %s is not supported' % (PROGRAM, what))
    if cmd.get1('-gridder', 'wgridder') == 'idg':
        raise SystemExit('%s: -gridder idg is not supported' % PROGRAM)
    if cmd.get1('-pol', 'i').lower() != 'i':
        raise SystemExit('%s: only Stokes I imaging is supported (-pol i)' % PROGRAM)
    if not cmd.mslist:
        raise SystemExit('%s: no Measurement Sets given (they go at the end of the command line)' % PROGRAM)
    size = cmd.get('-size')
    if not size or not cmd.has('-scale'):
        raise SystemExit('%s: -size and -scale are required' % PROGRAM)
    if int(size[0]) != int(size[1]):
        raise SystemExit('%s: only square images are supported (-size N N)' % PROGRAM)
    grid = cmd.get('-dd-psf-grid')
    if grid and int(grid[0]) != int(grid[1]):
        raise SystemExit('%s: only a square -dd-psf-grid is supported' % PROGRAM)
    if cmd.has('-save-source-list'):
        terminal_print('%s: the source list (-save-source-list) has the CLEAN components only, '
                       'not the positive model' % PROGRAM)


def uses_facet_solutions(cmd):
    """True if the WSClean command applies facet solutions (-facet-regions with -apply-facet-solutions)."""
    return cmd.has('-facet-regions') and cmd.has('-apply-facet-solutions')


def ensure_facet_ddpsfgrid(cmd):
    """
    With facet solutions the WR-NNLS fit needs direction-dependent PSFs (WSClean makes its single PSF
    without the solutions): check -dd-psf-grid (odd, at least WRNNLS_DDE_MIN_DDPSFGRID), or add
    -dd-psf-grid WRNNLS_DDE_MIN_DDPSFGRID with a -parallel-deconvolution of at most size / grid (WSClean
    uses the direction-dependent PSFs only with sub-images of at most that size). Changes ``cmd``.

    Returns
    -------
    str or None
        Message about the added options, or None.
    """
    if not uses_facet_solutions(cmd):
        return None
    nmin = WRNNLS_DDE_MIN_DDPSFGRID
    grid = cmd.get('-dd-psf-grid')
    if grid:
        n = int(grid[0])
        if n < nmin or n % 2 == 0:
            raise SystemExit('%s: with facet solutions -dd-psf-grid must be an odd number of at least %d (got %d): '
                             'the WR-NNLS fit needs a PSF that includes the facet solutions, and WSClean makes '
                             'its single PSF without them. Leave -dd-psf-grid out to get %d %d.'
                             % (PROGRAM, nmin, n, nmin, nmin))
        return None
    maxsize = int(cmd.get('-size')[0]) // nmin
    pd = cmd.get1('-parallel-deconvolution')
    pd = min(int(pd), maxsize) if pd is not None else maxsize
    cmd.set('-dd-psf-grid', nmin, nmin)
    cmd.set('-parallel-deconvolution', pd)
    return ('%s: facet solutions: using -dd-psf-grid %d %d and -parallel-deconvolution %d (the WR-NNLS fit needs '
            'a PSF that includes the facet solutions; WSClean makes its single PSF without them)'
            % (PROGRAM, nmin, nmin, pd))


def setup_logging(workdir):
    """Log to <workdir>/wsclean-wrnnls.log (the logger of submods.runtime_utils)."""
    logger = logging.getLogger(PROGRAM)
    logger.setLevel(logging.DEBUG)
    handler = logging.FileHandler(os.path.join(workdir, PROGRAM + '.log'))
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    set_logger(logger)
    return logger


def main(argv=None):
    """Run WSClean with WR-NNLS-CLEAN deconvolution (see the module docstring)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or any(a in ('-h', '-help', '--help') for a in argv):
        print_help()
        return 0
    opts, tokens = split_arguments(argv)
    cmd = WSCleanCommand(tokens, binary=opts.get('-wrnnls-wsclean', 'wsclean'))
    check_command(cmd)
    grid_msg = ensure_facet_ddpsfgrid(cmd)

    name = cmd.get1('-name', 'wsclean')
    nchan = int(cmd.get1('-channels-out', 1))
    datacolumn = cmd.get1('-data-column') or default_datacolumn(cmd.mslist[0])
    nrounds = int(opts.get('-wrnnls-rounds', 3))
    if nrounds < 1:
        raise SystemExit('%s: -wrnnls-rounds must be at least 1' % PROGRAM)
    # the thresholds of facetselfcal (per telescope, --wrnnls-min-dr)
    dr_args = {'wrnnls_min_dr': float(opts['-wrnnls-min-dr']) if '-wrnnls-min-dr' in opts else None}
    if dr_args['wrnnls_min_dr'] is not None and dr_args['wrnnls_min_dr'] <= 0:
        raise SystemExit('%s: -wrnnls-min-dr must be positive' % PROGRAM)
    min_dr = wrnnls_min_dr(cmd.mslist, dr_args)
    region = opts.get('-wrnnls-region')
    if region is not None and not os.path.isfile(region):
        raise SystemExit('%s: region file %s not found' % (PROGRAM, region))
    fitsmask = cmd.get1('-fits-mask')

    workdir = name + '-wrnnls'
    os.makedirs(workdir, exist_ok=True)
    wrnnls.set_workdir(workdir)
    setup_logging(workdir)
    command = PROGRAM + ' ' + shlex.join(argv)
    get_logger().info(command)
    if grid_msg:
        terminal_print(grid_msg)
        get_logger().info(grid_msg)

    grid = cmd.get('-dd-psf-grid')
    settings = wrnnls_driver.WrnnlsSettings(
        channelsout=nchan, pixelscale=scale_arcsec(cmd.get1('-scale')), imsize=int(cmd.get('-size')[0]),
        ddpsfgrid=int(grid[0]) if grid else None, ds9region=region,
        multiscale='-no-wrnnls-multiscale' not in opts, gridshift='-no-wrnnls-gridshift' not in opts,
        centre_psf='-no-wrnnls-centre-psf' not in opts, island_min_dr=wrnnls_island_min_dr(cmd.mslist, dr_args),
        image_shift=normalise_shift(cmd.get('-shift')) if cmd.has('-shift') else None,
        residual_fit=uses_facet_solutions(cmd),
        facet_regions=cmd.get1('-facet-regions') if uses_facet_solutions(cmd) else None)
    if '-wrnnls-dysco-databitrate' in opts:
        set_dysco_databitrate(opts['-wrnnls-dysco-databitrate'])
    imager = WSCleanWrnnlsImager(cmd, datacolumn, settings, dysco='-wrnnls-no-dysco' not in opts)
    existing = ms_columns(cmd.mslist)

    def round_base(r):
        return name if r == nrounds else os.path.join(workdir, 'round%03d' % r)

    # round 0: CLEAN with the given options (or the products of an earlier run)
    base0 = round_base(0)
    if '-wrnnls-start-from' in opts:
        copy_start_products(opts['-wrnnls-start-from'], base0)
    else:
        imager.clean(base0, datacolumn)
    removeneNaNfrommodel(model_images(base0))
    dr = dynamic_range(mfs_image(base0, nchan))
    msg = '%s: dynamic range of the first image %.0f' % (PROGRAM, dr)
    if dr < min_dr:
        msg += (' (below %.0f; WR-NNLS-CLEAN is meant for images limited by CLEAN artefacts around a bright '
                'source, and only the brightest source gets an island)' % min_dr)
    terminal_print(msg)
    get_logger().info(msg)

    # WR-NNLS-CLEAN rounds
    for r in range(1, nrounds + 1):
        base = round_base(r)
        terminal_print('%s: round %d of %d' % (PROGRAM, r, nrounds))
        xs = wrnnls_driver.prepare_wrnnls_imaging(imager, settings, cmd.mslist, prevbase=round_base(r - 1),
                                                  tag='round%03d' % r, prevtag='round%03d' % (r - 1),
                                                  fitsmask=fitsmask)
        imager.clean(base, 'WRNNLS_DATA')
        wrnnls.restore_wrnnls_images(base, nchan, xs)
        removeneNaNfrommodel(model_images(base))
        wrnnls.combine_wrnnls_models(base, nchan, xs)
        msg = '%s: round %d, dynamic range %.0f' % (PROGRAM, r, dynamic_range(mfs_image(base, nchan)))
        terminal_print(msg)
        get_logger().info(msg)

    # the full model (positive model + CLEAN) in MODEL_DATA, as WSClean would leave it
    if not cmd.has('-no-update-model-required'):
        imager.predict(name, nchan)
    if '-wrnnls-keep-columns' not in opts:
        remove_columns(cmd.mslist, ('RESIDUAL_DATA', 'WRNNLS_DATA'), existing)
    write_history(name, command)
    terminal_print('%s: done, images %s-*' % (PROGRAM, name))
    # the model images are on the (shifted) image grid: a later predict needs the same -shift
    msg = ('%s: to predict the full model (positive model + CLEAN) into MODEL_DATA later, use:\n%s'
           % (PROGRAM, imager.predict_command(name, nchan)))
    terminal_print(msg)
    get_logger().info(msg)
    with open(os.path.join(workdir, 'predict_command.txt'), 'w') as f:
        f.write(str(imager.predict_command(name, nchan)) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
