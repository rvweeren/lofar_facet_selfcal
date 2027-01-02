"""Command-line argument definitions and value conversion helpers."""

import ast
import argparse
import numpy as np
import re
import sys


def option_parser(argv=None):
    """
    Create the command-line parser and parse the supplied arguments.

    Parameters
    ----------
    argv : list of str, optional
        The options to parse (default: the command line).

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    message = flag_value_error(parser, argv) or per_solve_switch_error(argv)
    if message:
        parser.error(message)
    return parser.parse_args(expand_per_solve_switches(argv))


# switches that also take a per-solve list (--treemf-delayshare, or --treemf-delayshare=[True,False])
PER_SOLVE_SWITCHES = ('--treemf-propagate', '--treemf-tiecore', '--treemf-delayshare', '--treemf-offsetshare',
                      '--treemf-timetrack', '--treemf-clocksplit')


def per_solve_switch_error(argv):
    """Why a per-solve switch is given a list without '=' (argparse would read it as a measurement
    set), or None."""
    for index, token in enumerate(argv):
        if token == '--':
            break
        if token in PER_SOLVE_SWITCHES and index + 1 < len(argv) and argv[index + 1].lstrip().startswith('['):
            return '{0} takes a list only with "=": {0}="{1}"'.format(token, argv[index + 1])
    return None


def expand_per_solve_switches(argv):
    """A per-solve switch given alone (--treemf-delayshare) becomes --treemf-delayshare=True, so
    that it cannot take the next argument (a measurement set) as its value."""
    out, done = [], False
    for token in argv:
        if token == '--':
            done = True
        out.append(token + '=True' if not done and token in PER_SOLVE_SWITCHES else token)
    return out


_FLAG_ACTIONS = (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse.BooleanOptionalAction)
_FLAG_LIKE_VALUES = ('true', 'false', 'yes', 'no', 'on', 'off', '0', '1', 'none')


def _flag_option(parser, token):
    """The flag action (store_true/store_false/--x/--no-x) that a command-line token names, or None.
    Unique abbreviations count, as argparse accepts them."""
    if not token.startswith('-') or token == '-':
        return None
    name = token.split('=', 1)[0]
    actions = parser._option_string_actions
    action = actions.get(name)
    if action is None and parser.allow_abbrev and name.startswith('--'):
        matches = {actions[option] for option in actions if option.startswith(name)}
        action = matches.pop() if len(matches) == 1 else None
    return action if isinstance(action, _FLAG_ACTIONS) else None


def flag_value_error(parser, argv):
    """
    Why a flag option (an option without a value, such as --docircular) is given a value on the
    command line, or None. A flag is switched on by giving it alone: '--docircular=False' and
    '--docircular False' are refused (the second would otherwise read False as a measurement set).

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The facetselfcal parser.
    argv : list of str
        The command-line options.
    """
    for index, token in enumerate(argv):
        if token == '--':
            break
        action = _flag_option(parser, token)
        if action is None:
            continue
        name = token.split('=', 1)[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            usage = 'give {} or {} alone'.format(*action.option_strings[:2])
        else:
            usage = 'give {} alone to set it'.format(name)
        if '=' in token:
            return '{} takes no value ({}): {}'.format(name, token, usage)
        following = argv[index + 1] if index + 1 < len(argv) else None
        if following is not None and following.strip().lower() in _FLAG_LIKE_VALUES:
            return '{} takes no value ({} {}): {}'.format(name, token, following, usage)
    return None


def build_parser():
    """
    Create the facetselfcal command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        The parser with all facetselfcal options.
    """
    parser = argparse.ArgumentParser(description='Self-Calibrate a facet from a LOFAR observation')

    imagingparser = parser.add_argument_group("-------------------------Imaging Settings-------------------------")
    # Imaging settings
    imagingparser.add_argument('--imager',
                               help="Imager to use WSClean or DDFACET. The default is WSCLEAN.",
                               default='WSCLEAN',
                               type=str)
    imagingparser.add_argument('-i', '--imagename',
                               help='Prefix name for image. This is by default "image".',
                               default='image',
                               type=str)
    imagingparser.add_argument('--imsize',
                               help='Image size, required if boxfile is not used. The default is None. If a text file is provided it should contain a single integer which is the image size to use.',
                               type=str_or_int)
    imagingparser.add_argument('-n', '--niter',
                               help='Number of iterations. This is computed automatically if None. With --auto-niter it is the starting value.',
                               default=None,
                               type=int)
    imagingparser.add_argument('--auto-niter',
                               help="Raise the WSClean niter automatically after each imaging cycle. The WSClean output of each selfcal image is read to find out why CLEAN stopped. When niter stopped it more than 1.15 times above the final threshold (-auto-threshold times the noise), the number of iterations needed is extrapolated from the earlier major cycles, and the next image uses that value plus 25%%, at least 1.5 and at most 8 times the niter used. niter is never lowered, not raised when the noise rose by more than 5%% since the previous cycle, and not raised beyond --auto-niter-max. On a restart (--start) the raised niter is kept if --niter and the CLEAN settings (image size, pixel scale, weighting, uv range, tapers, multiscale, parallel deconvolution, channels, auto-mask) are the same as in the earlier run, otherwise niter starts again from its starting value. Without a threshold (--automask-threshold 0.5 or lower) niter is not changed. The check itself is always done and shown in the log and the HTML report. On by default with --auto, unless --no-auto-niter is given; otherwise off. See submods/documentation/auto_niter.md.",
                               default=None,
                               action=argparse.BooleanOptionalAction)
    imagingparser.add_argument('--auto-niter-max',
                               help='Upper limit for niter with --auto-niter. The default is None, which means 10 times the starting niter.',
                               default=None,
                               type=int)
    imagingparser.add_argument('--maskthreshold',
                               help="Mask noise thresholds used from image 1 to N made by MakeMask.py/breizorro. This is by default [5.0,4.5,4.5,4.5,4.0].",
                               default=[5.0, 4.5, 4.5, 4.5, 4.0],
                               type=arg_as_list)
    imagingparser.add_argument('--automask-threshold',
                               help="WSClean automask thresholds for each selfcal cycle. This is by default [2.5, 2.5, 2.5, 2.5, 2.5, ...]. If maskthreshold is lower than this value for a selfcal cycle, the maskthreshold value is used instead. A value of <0.5 turns off automasking.",
                               default=[2.5, 2.5, 2.5, 2.5, 2.5],
                               type=arg_as_list)
    add_bool_arg(imagingparser, 'mask-extended', help='Add an extra masking step for very extended emission. For LOFAR-NL and MeerKAT only. Image size needs to be at least 1600x1600 pixels', default=None)                           
    imagingparser.add_argument('--mask-extended-start',
                               help='Start --mask-extended emission at this selfcal cycle. Default 2.',
                               default=2,
                               type=int)
    imagingparser.add_argument('--localrmswindow',
                               help="local-rms-window parameter for automasking in WSClean (in units of psfs), default=0 (0 means it is not used; suggested value 50)",
                               default=0,
                               type=int)
    imagingparser.add_argument('--removenegativefrommodel',
                               help="Remove negative clean components in model predict. This is by default turned off at selfcalcycle 2. See also option autoupdate-removenegativefrommodel.",
                               type=ast.literal_eval,
                               default=True)
    imagingparser.add_argument('--autoupdate-removenegativefrommodel',
                               help="Turn off removing negative clean components at selfcalcycle 2 (for high dynamic range imaging it is better to keep all clean components). The default is True.",
                               type=ast.literal_eval,
                               default=True)
    imagingparser.add_argument('--fitsmask',
                               help='Fits mask for deconvolution (needs to match image size). The fitsmask stays fixed during selfcal. If this is not provided automasking is used in combination with MakeMask.py/breizorro. If set to "nofitsmask" then only WSCLean auto-masking is used.',
                               type=str)
    imagingparser.add_argument('--fitsmask-start',
                               help='Fits mask for deconvolution for image000 (needs to match image size). For subsequent selfcal cycles automasking is used with MakeMask.py/breizorro.',
                               type=str)
    imagingparser.add_argument('--DS9cleanmaskregionfile',
                               help='A DS9 region file (with WCS coordinates) that will be added to the clean mask used in combination with breizorro.',
                               type=str)
    imagingparser.add_argument('--DS9cleanmaskregionfile-exclude',
                               help='A DS9 region file (with WCS coordinates) that will exclude this region end up in the clean mask (i.e., to ensure that artefacts are not cleaned). Only works if the cleaning is employing a fitsmask, by default this is the case as we use breizorro to make masks automatically.',
                               type=str)                           
    imagingparser.add_argument('--robust',
                               help='Briggs robust parameter for imaging. The default is -0.5 for LOFAR, ASKAP, MWA, and MeerKAT UHF and L-band, and 0.0 for MeerKAT S-band, the GMRT, and the VLA. For a run that combines telescopes or bands (for example MeerKAT UHF, L, and S-band) the default is -0.5. Also allowed are the strings uniform or natural which will override Briggs weighting.',
                               default=None,
                               type=str_or_float)
    imagingparser.add_argument('--multiscale-start',
                               help='Start multiscale deconvolution at this selfcal cycle. This is by default 1.',
                               default=1,
                               type=int)
    imagingparser.add_argument('--uvminim',
                               help='Inner uv-cut for imaging in lambda. The default is 80 for LOFAR and 10 for all other telescopes.',
                               default=None,
                               type=floatlist_or_float)
    imagingparser.add_argument('--uvmaxim',
                               help='Outer uv-cut for imaging in lambda. The default is None',
                               default=None,
                               type=floatlist_or_float)
    imagingparser.add_argument('--pixelscale', '--pixelsize',
                               help='Pixel size in arcsec. Typically, 3.0 for LBA and 1.5 for HBA for the Dutch stations \
                               (these are also the default values). For LOFAR ILT the defaults are 0.04 and 0.08 for \
                               HBA and LBA, respectively. For MeerKAT the defaults are 1.8, 1.0, and 0.5 for UHF, L, \
                               and S-band, respectively. For ASKAP the defaults are 1.5 and 1.0 for the lower and upper \
                               parts of the band, respectively. For the GMRT the defaults are 3, 1.25, 0.75, 0.35, for \
                               band2, 3, 4, and 5, respectively. When the MSs cover several bands or telescopes, \
                               the smallest default of the MSs is used.',
                               type=float)
    imagingparser.add_argument('--channelsout',
                               help='Number of channels out during imaging (see WSClean documentation). \
                               This is by default 6 for LOFAR and 12 for MeerKAT UHF/L-band, and \
                               8 for MeerKAT S-band.',
                               default='auto',
                               type=str_or_int)
    imagingparser.add_argument('--mgain',
                               help='Deconvolution --mgain setting for WSCLean, see WSClean documentation. The default value is 0.75',
                               default=0.75,
                               type=float)
    imagingparser.add_argument('--nmiter',
                               help='Deconvolution --nmiter setting for WSCLean, see WSClean documentation. A list gives one value per self-calibration cycle, the last value is used for the later cycles (e.g. [5,5,12] limits the first two cycles to 5 major iterations). The default value is 12',
                               default=12,
                               type=int_or_intlist)    
    add_bool_arg(imagingparser, 'multiscale', help='Use multiscale deconvolution (see WSClean documentation; default=None).', default=None)                           
    imagingparser.add_argument('--multiscalescalebias',
                               help='Multiscalescale bias scale parameter for WSClean (see WSClean documentation). This is by default 0.75.',
                               default=0.75,
                               type=float)
    imagingparser.add_argument('--multiscalemaxscales',
                               help='Multiscalescale max scale parameter for WSClean (see WSClean documentation). Default 0 (means set automatically).',
                               default=0,
                               type=int)

    imagingparser.add_argument('--paralleldeconvolution',
                               help="Parallel-deconvolution size for WSCLean (see WSClean documentation). The default is 0 which means the parallel deconvolution value is determined automatically in facetselfcal. For large images, values around 1000-2000 usually work well. For any value below zero the option is turned off.",
                               default=0,
                               type=int)
    imagingparser.add_argument('--parallelgridding',
                               help="Parallel-gridding for WSClean (see WSClean documentation). The default is 0 which means it is set automatically",
                               default=0,
                               type=int)
    imagingparser.add_argument('--deconvolutionchannels',
                               help="Deconvolution channels value for WSClean (see WSClean documentation). This is by default 0 (means deconvolution-channels equals channels-out).",
                               default=0,
                               type=int)
    imagingparser.add_argument('--idg',
                               help="Use the Image Domain gridder (see WSClean documentation).",
                               action='store_true')
    imagingparser.add_argument('--fitspectralpol',
                               help="Use fit-spectral-pol in WSClean (see WSClean documentation) with this order. The default is 3. fit-spectral-pol can be disabled by setting it to a value less than 1",
                               default='auto',
                               type=str_or_int)
    imagingparser.add_argument('--auto-ddpsfgrid',
                               help="Choose the WSClean -dd-psf-grid size automatically after each imaging cycle (off by default; --ddpsfgrid set by hand wins). A source at a distance dtheta from the centre of its PSF cell sees the uv coordinates shifted by w*dtheta (non-coplanar baselines), so its PSF differs by about 2 pi w_rms dtheta beam within the main lobe. The allowed error near the brightest source is (5/DR)^(1/3), because PSF errors are corrected iteratively (CLEAN major cycles, the next --auto-wrnnls fit). The grid size is the smallest odd number (at most 7) of cells of that size over the image; the parallel deconvolution sub-images are set to at most imsize/N, because WSClean only uses direction-dependent PSFs with parallel deconvolution. Without this option the suggested size is still written to the log after each imaging cycle and shown in the HTML report, with a warning if it differs from the size used. With --DDE and --auto-wrnnls the size is at least 3 once WR-NNLS-CLEAN is used (see --ddpsfgrid).",
                               default=False,
                               action=argparse.BooleanOptionalAction)
    imagingparser.add_argument('--ddpsfgrid',
                               help="Value for option -dd-psf-grid with WSClean (integer, by default this value is None and the option is not used). With --DDE and --auto-wrnnls it must be an odd number of at least 3: the WR-NNLS fit needs a PSF that includes the facet solutions, and WSClean makes its single PSF without them. If it is not set, 3 is used (with the parallel deconvolution sub-images at most imsize/3) once WR-NNLS-CLEAN is switched on.",
                               type=int, default=None)
    imagingparser.add_argument("--gapchanneldivision",
                               help='Use the -gap-channel-division option in wsclean imaging and predicts (default is not to use it)',
                               action='store_true')
    imagingparser.add_argument('--taperinnertukey',
                               help="Value for taper-inner-tukey in WSClean (see WSClean documentation), useful to suppress negative bowls when using --uvminim. Typically values between 1.5 and 4.0 give good results. The default is None.",
                               default=None,
                               type=float)
    imagingparser.add_argument('--tapertukey',
                               help="Width in lambda of an outer Tukey taper of the imaging weights (WSClean -taper-tukey). The weights roll off smoothly over this range up to --uvmaxim, which must also be set. Use it to avoid the sharp edge of the uv coverage, where the few outermost visibilities get a large weight with Briggs weighting and the clean model of a bright compact source is least accurate. For example --uvmaxim=45000 --tapertukey=15000 for MeerKAT L-band. The default is None.",
                               default=None,
                               type=float)
    imagingparser.add_argument('--tapergaussian',
                               help="FWHM in arcsec of a Gaussian taper of the imaging weights (WSClean -taper-gaussian). This lowers the weight of the long baselines and gives a lower resolution image with more sensitivity to extended emission. Increase --pixelscale to match the larger restoring beam (about 4 pixels per beam). Only used with WSClean. The default is None.",
                               default=None,
                               type=float)
    imagingparser.add_argument('--auto-tapertukey',
                               help="Switch on an outer Tukey taper of the imaging weights automatically (see --tapertukey). After each imaging cycle the dynamic range of the MFS image (peak over clipped rms) is checked. Once it is at least 50000 and the Briggs robust value is 0 or lower (or uniform), the following images use --uvmaxim set to the longest uv distance in the data and --tapertukey set to a third of that (--niter is not changed). Once switched on, the taper stays on. It is not used if --uvmaxim or --tapertukey is set by hand, with --stack, or with DDFacet. The default is off.",
                               default=False,
                               action=argparse.BooleanOptionalAction)
    imagingparser.add_argument('--auto-wrnnls',
                               help="Switch on WR-NNLS-CLEAN (wideband regional non-negative least squares + CLEAN) automatically. After each imaging cycle the dynamic range of the MFS image (peak over clipped rms) is checked. Once it is at least 75000 (see --wrnnls-min-dr), the following cycles fit a non-negative model (by default a multi-scale model of delta functions and Gaussians, see --wrnnls-multiscale; an independent model per output channel) in a region around the brightest emission, using a dirty image and PSF with the same weighting, uv range and taper as the image, on a grid shifted so that the brightest compact source falls on a pixel centre (see --wrnnls-gridshift). The data minus that model are CLEANed, the positive model is added to the CLEAN model for the predicts, and it is restored into the image with the restoring beam. This avoids the positive and negative CLEAN components (and the negative arcs they leave) around a bright compact source with diffuse surroundings. The region is selected again from the previous image in every cycle. It consists of the island of the brightest source and of every other source whose own peak/sigma also reaches the dynamic-range threshold (each island: its connected emission above 1 percent of its own peak, grown by 2 restoring beams, limited to the clean mask), or is set with --wrnnls-region; fainter sources are left to CLEAN. Several islands are fitted alternately, with the response of each island's model in the others subtracted; only the brightest source is put on a pixel centre (--wrnnls-gridshift). In each cycle the model is further limited to the emission above 5 sigma in the previous image (plus the island of the brightest source), which keeps the positivity bias for faint emission small. Once switched on, it stays on. Works in DI and --DDE runs (with --DDE-predict WSCLEAN), not with --stack, IDG or DDFacet. With --DDE it needs a direction-dependent PSF: --ddpsfgrid must be an odd number of at least 3, and 3 is used if it is not set. With --DDE, from the second WR-NNLS cycle on, the complete previous model is subtracted from the data (each source with the solutions of its own facet) and each island is fitted to that residual plus its own previous model: the sidelobes of a source in one facet are not PSF-shaped in another facet, so islands in different facets cannot be separated in the image plane. PSF errors are then also corrected from cycle to cycle. The default is off.",
                               default=False,
                               action=argparse.BooleanOptionalAction)
    imagingparser.add_argument('--wrnnls-gridshift',
                               help="With --auto-wrnnls, shift the image grid by a fraction of a pixel (WSClean -shift) so that the brightest compact source in the region falls on a pixel centre. A positive pixel model cannot represent a point source between pixel centres. The shift is determined once, in the first WR-NNLS cycle, and used for all later imaging; predicts take it from their model images. The default is on.",
                               default=True,
                               action=argparse.BooleanOptionalAction)
    imagingparser.add_argument('--wrnnls-multiscale',
                               help="With --auto-wrnnls, fit the positive model as a sum of delta functions and circular Gaussians (FWHM 1, 2 and 4 restoring beams) with non-negative amplitudes, instead of a non-negative pixel model. Each scale gets an L1 penalty of 10 times its noise (the residual image smoothed with that Gaussian), so smooth components are used where the data allow it. This avoids the speckle of a pixel model on smooth emission and reduces the artefacts around a slightly resolved bright source; where a pixel model already reaches the noise it makes no difference. Use --no-wrnnls-multiscale for the non-negative pixel model. The default is on.",
                               default=True,
                               action=argparse.BooleanOptionalAction)
    imagingparser.add_argument('--wrnnls-centre-psf',
                               help="With --auto-wrnnls, make the dirty image and PSF for the fit of the positive model on a grid moved by whole pixels so that the brightest source is at the image centre. WSClean computes the PSF only for the image centre, and away from it the PSF differs through the w-term (non-coplanar baselines): for a field observed at low elevation the dirty image of a source can differ from the image-centre PSF by a few times 1e-6 of its flux per arcsec of offset, which matters at high dynamic range. The fitted model is moved back to the image grid for the predict, the CLEAN and the restore. Not used with an even --ddpsfgrid. Use --no-wrnnls-centre-psf to fit on the image grid. The default is on.",
                               action=argparse.BooleanOptionalAction, default=True)
    imagingparser.add_argument('--wrnnls-region',
                               help="DS9 region file for the positive model of --auto-wrnnls, instead of the automatic region. Each separate piece of the region (shapes that touch or overlap form one piece) is fitted as its own part, like the island of a source in the automatic region; draw one shape per bright source. The default is None.",
                               default=None,
                               type=str)
    imagingparser.add_argument('--wrnnls-min-dr',
                               help="With --auto-wrnnls, the dynamic range of the MFS image (peak over clipped rms) at which WR-NNLS-CLEAN is switched on. Other sources than the brightest get their own island when their own peak/sigma also reaches this value. A lower value is useful when CLEAN artefacts around a bright source with diffuse surroundings already limit the image at a lower dynamic range. The default is None, which means 75000.",
                               default=None,
                               type=float)
    imagingparser.add_argument('--makeimage-ILTlowres-HBA',
                               help='Make 1.2 arcsec tapered image as quality check of ILT 1 arcsec imaging.',
                               action='store_true')
    imagingparser.add_argument('--makeimage-fullpol',
                               help='Make Stokes IQUV version for quality checking. Only done for the first (000) and last selfcal cycle (stop-1).',
                               action='store_true')
    imagingparser.add_argument('--groupms-h5facetspeedup', '--groupms-speedup',
                               help='Speed up DDE imaging with h5s',
                               action='store_true')
    imagingparser.add_argument('--DP3-BDA-imaging',
                               help='Speed up DDE facet-imaging by compressing MS with time-BDA.',
                               action='store_true')
    imagingparser.add_argument("--update-channelsout",
                               help='Change --channelsout automatically if there is high peak flux.',
                               action='store_true')
    imagingparser.add_argument("--update-fitspectralpol",
                               help='Change --fitspectralpol automatically if there is high peak flux.',
                               action='store_true')
    imagingparser.add_argument("--wgridderaccuracy",
                               help='Accuracy for wgridder in WSClean (see WSClean documentation). The default is 0.0001 which is a good value for high resolution imaging.',
                               type=float,
                               default=None)
    imagingparser.add_argument('--ncpu-max-WSClean',
                               help='Maximum number of threads for WSClean, default=None. None means WSClean can use all available threads, i.e., all CPU cores.',
                               type=int,
                               default=None)
    imagingparser.add_argument('--wsclean-in-memory',
                               help='Let WSClean keep the visibilities in memory during imaging (WSClean option -in-memory) instead of writing reordered copies to disk. The images are the same; reading into memory is slower than reordering, so -in-memory mainly saves the disk space of the reordered files and is faster only where reading those files back from disk is slow. "False" (default) never uses it. "True" always uses it; this needs a WSClean version newer than 3.8 (in 3.8 the option has no effect). "auto" uses it when the estimated memory fits in what is available on the node at the time of each imaging run, taking job limits (cgroup, SLURM allocation, ulimit -v, --max-memory-GB) into account, but only for a WSClean version in which -in-memory is known to be faster (none yet). It can be combined with the primary beam (-apply-primary-beam, -apply-facet-beam); it is not used with IDG.',
                               type=str,
                               choices=['auto', 'True', 'False'],
                               default='False')
    imagingparser.add_argument('--max-memory-GB',
                               help='Memory (GB) facetselfcal may assume it has on the node. Only needed on systems where the job memory limit cannot be detected (it is read from cgroups, SLURM and ulimit). Used by --wsclean-in-memory auto and by the treemf and treemfphasediff solves (the number of processes they run at the same time). Default is None (no extra limit).',
                               type=float,
                               default=None)
    imagingparser.add_argument('--enlarge-safe-FoV-diameter',
                               help='Expert option to enlarge the safe FoV diameter for -apply-facet-beam/-apply-primary-beam. Default is 1.0 (no enlargement).',
                               type=float,
                               default=1.0)

    calibrationparser = parser.add_argument_group(
        "-------------------------Calibration Settings-------------------------")
    # Calibration options
    calibrationparser.add_argument('--avgfreqstep',
                                   help="Extra DP3 frequency averaging to speed up a solve. This is done before any other correction and could be useful for long baseline infield calibrators. Allowed are integer values or for example '195.3125kHz'; options for units: 'Hz', 'kHz', or 'MHz'. The default is None.",
                                   type=str_or_int,
                                   default=None)
    calibrationparser.add_argument('--avgtimestep',
                                   help="Extra DP3 time averaging to speed up a solve. This is done before any other correction and could be useful for long baseline infield calibrators. Allowed are integer values or for example '16.1s'; options for units: 's' or 'sec'. The default is None.",
                                   type=str_or_int,
                                   default=None)
    calibrationparser.add_argument('--msinnchan',
                                   help="Before averaging, only take this number of input channels. The default is None.",
                                   type=int,
                                   default=None)
    calibrationparser.add_argument('--msinstartchan',
                                   help="Before averaging, start channel for --msinnchan. The default is 0. ",
                                   type=int,
                                   default=0)
    calibrationparser.add_argument('--msinntimes',
                                   help="DP3 msin.ntimes setting. The default is None.",
                                   type=int,
                                   default=None)
    calibrationparser.add_argument('--msinstarttimeslot',
                                   help="DP3 msin.starttimeslot setting. The default is None.",
                                   type=int,
                                   default=None)                                   
    add_bool_arg(calibrationparser, 'autofrequencyaverage', help='Try frequency averaging if it does not result in bandwidth smearing', default=None)

    calibrationparser.add_argument('--phaseupstations',
                                   help="Phase up to a superstation. Possible input: 'core' or 'superterp'. The default is None.",
                                   default=None,
                                   type=str)
    calibrationparser.add_argument('--refant',
                                   help="Reference antenna for all solves (phase referencing, resetting solutions and plots), for example 'ea10'. By default one reference antenna is chosen at the start of the run, the least flagged of the preferred (core) antennas present in all MSs (ST001 if --phaseupstations is set), and used for the whole run. A fixed reference antenna keeps the cross-hand (R-L, X-Y) phase consistent between solves, which matters for polarisation calibration. For MSs from different telescopes give one antenna per telescope, comma-separated (for example 'm000,ea10'); by default one is chosen per telescope. The default is None.",
                                   default=None,
                                   type=str)
    calibrationparser.add_argument('--closure-chi2',
                                   help="Compute the closure-phase and closure-amplitude chi^2 of the sky model against the data in the first solve of every cycle, with a DP3 Python step behind DDECal that reuses the model DDECal reads (no extra I/O, about 5 percent extra solve time; needs DP3 6.6 or later). Antenna gains cancel in closure quantities, so unlike the chi^2 of the solve this measure cannot improve by the gains absorbing errors of the model: it only goes down when the model fits the data better. The results are written to closure_chi2/ and shown on the Calibration page of the HTML overview. Compare values between cycles of the same run; for direction-dependent solves they also include differences between the direction-dependent gains. The default is False.",
                                   default=False,
                                   action=argparse.BooleanOptionalAction)
    calibrationparser.add_argument('--solve-imaging-weights',
                                   help="Weight the visibilities in the self-calibration solves with the imaging weights, so that the solves fit the data with the same relative weights as the image. The solve weights are the noise weights times the factor of the imaging weighting (--robust, --uvminim, --uvmaxim, --tapergaussian, --taperinnertukey, --tapertukey, for the image size, pixel scale and output channels of the imaging), which WSClean computes for all MSs together (-store-imaging-weights). With a low robust value this can lower the residual errors around a bright source in a high dynamic-range image. Because the short baselines then get less weight, an image at lower resolution can get slightly worse; with natural weighting nothing changes. The weights are stored in the column WEIGHT_SPECTRUM_IMAGING (as large as WEIGHT_SPECTRUM) and recomputed when the imaging weighting changes. The cross-hand correlations get the weights of the parallel hands. Not used for the phase-difference solves, which have their own weights. Only with WSClean imaging, not with --stack. The default is False.",
                                   default=False,
                                   action=argparse.BooleanOptionalAction)
    calibrationparser.add_argument('--blcal-cycles',
                                   help="Selfcal cycles after whose (antenna-based) calibration a baseline-based calibration is done, for example [6]. Closure errors that antenna gains cannot absorb (for example from bandpass mismatches in old single-channel VLA continuum data) are solved as one complex factor per baseline and parallel hand (XX/YY or RR/LL; the cross hands get the geometric mean) against the model of that cycle, and divided into DATA and CORRECTED_DATA of the working MSs, so all later cycles use the corrected data. With --DDE the model is predicted with the facet solutions of that cycle applied and the factors are solved from DATA and divided into DATA (needs --DDE-predict=WSCLEAN). Only use it with a good model, it can absorb model errors (see --blcal-uvmin). Not for --idg or --stack. The solutions are in blcal/, the plots in solution_plots_<ms>/. The default is None (no baseline-based calibration).",
                                   default=None,
                                   type=arg_as_list)
    calibrationparser.add_argument('--blcal-telescopes',
                                   help="Only do the baseline-based calibration (--blcal-cycles) for the MSs of these telescopes (TELESCOPE_NAME), for example ['VLA']. The default is None (all MSs).",
                                   default=None,
                                   type=arg_as_list)
    calibrationparser.add_argument('--blcal-solint',
                                   help="Solution interval of the baseline-based calibration, as a number of time slots or a time like '30min' or '2h'. The default is None (one solution for the whole observation, like AIPS BLCAL).",
                                   default=None,
                                   type=str)
    calibrationparser.add_argument('--blcal-nchan',
                                   help="Channels per baseline-based solution. The default is 0 (one solution for all channels).",
                                   default=0,
                                   type=int)
    calibrationparser.add_argument('--blcal-minsnr',
                                   help="Baseline-based factors B with |B-1| below this many times their formal error are not applied (set to 1). The default is 3.0.",
                                   default=3.0,
                                   type=float)
    calibrationparser.add_argument('--blcal-maxdev',
                                   help="Baseline-based factors with |B-1| larger than this are not applied (likely bad data or a model error rather than a closure error). The default is 0.1.",
                                   default=0.1,
                                   type=float)
    calibrationparser.add_argument('--blcal-uvmin',
                                   help="Only apply baseline-based factors (--blcal-cycles) to baselines whose mean uv distance (per solution interval and channel block) is at least this value, in klambda. On short baselines one factor per baseline rescales the data to the model over the short uv track, so it removes emission that is missing from the model, such as faint diffuse emission. A limit of a few klambda keeps the large scales out of the baseline-based calibration. The default is 0 (all baselines).",
                                   default=0.0,
                                   type=float)
    calibrationparser.add_argument('--phaseshiftbox',
                                   help="DS9 region file to shift the phasecenter to. This is by default None.",
                                   default=None,
                                   type=str)
    calibrationparser.add_argument('--weightspectrum-clipvalue',
                                   help="Extra option to clip WEIGHT_SPECTRUM values above the provided number. Use with care and test first manually to see what is a fitting value. The default is None.",
                                   type=float,
                                   default=None)
    calibrationparser.add_argument('--data-clipvalue',
                                   help="Extra option to flag DATA values above the provided number (this is done by setting WEIGHT_SPECTRUM to 0). Use with care and test first manually to see what is a fitting value. The default is None.",
                                   type=float,
                                   default=None)                                   
    calibrationparser.add_argument('-u', '--uvmin', '--uvmin-list', dest='uvmin',
                                   help="Inner uv-cut for calibration in lambda. A single value applies to every solve; a list gives one value per --soltype-list entry, e.g. --uvmin-list=\"[2000,20000]\", and a None entry, or a solve past the end of the list, gets the default. The default is 20000 for LOFAR data with international stations; otherwise 80 for LBA (60 below 40 MHz), 350 for HBA, 250 for MWA, 1 for the VLA, and 350 for other telescopes. The automatic settings (--auto, --update-uvmin) change only the default, never a value given here. --uvminscalarphasediff, when set, replaces this value for the phase-difference solves. --uvmin and --uvmin-list are the same option; in a config file the key is uvmin.",
                                   type=uvcut_value,
                                   default=None)
    calibrationparser.add_argument('--uvmax', '--uvmax-list', dest='uvmax',
                                   help="Outer uv-cut for calibration in lambda. A single value applies to every solve; a list gives one value per --soltype-list entry, and a None entry, or a solve past the end of the list, has no outer cut. The phase-difference solves (scalarphasediff, scalarphasediffFR, treemfphasediff) have no outer cut. --uvmax and --uvmax-list are the same option; in a config file the key is uvmax. The default is None (no outer cut).",
                                   type=uvcut_value,
                                   default=None)
    calibrationparser.add_argument('--uvminscalarphasediff',
                                   help='Inner uv-cut for scalarphasediff calibration in lambda. The default is equal to input for --uvmin.',
                                   type=float,
                                   default=None)
    add_bool_arg(calibrationparser, 'update-uvmin', help='Update uvmin automatically when extended emission is found (Dutch LOFAR array and MWA).', default=None)
    add_bool_arg(calibrationparser, 'update-multiscale', help='Switch to multiscale automatically if large islands of emission are present.', default=None)
    calibrationparser.add_argument("--soltype-list",
                                   type=arg_as_list,
                                   default=['tecandphase', 'tecandphase', 'scalarcomplexgain'],
                                   help="List with solution types. Possible input: 'complexgain', 'scalarcomplexgain', 'scalaramplitude', 'amplitudeonly', 'phaseonly', 'fulljones', 'rotation', 'rotation+diagonal', 'rotation+diagonalphase', 'rotation+diagonalamplitude', 'rotation+scalar', 'rotation+scalaramplitude', 'rotation+scalarphase', 'faradayrotation', 'faradayrotation+diagonal', 'faradayrotation+diagonalphase', 'faradayrotation+diagonalamplitude', 'faradayrotation+scalar', 'faradayrotation+scalaramplitude', 'faradayrotation+scalarphase' , 'tec', 'tecandphase', 'scalarphase', 'scalarphasediff', 'scalarphasediffFR', 'phaseonly_phmin', 'rotation_phmin', 'tec_phmin', 'tecandphase_phmin', 'scalarphase_phmin', 'leakage', 'leakageamplitude', 'tec+phase', 'tec+delay', 'tec+phase+delay', 'treemf' (tec+phase+delay solved with the Python treeMF solver instead of DP3, also direction-dependent with --DDE, see the --treemf-* options), 'treemfphasediff' (in place of scalarphasediff: a per-station rotation measure fitted to RR-LL with the Python treeMF solver, see the --treemfphasediff-* options), 'polalign' (a rotation of the polarisation angle, the same for all antennas, angle offset per observation plus RM(t) lambda^2, solved against a Stokes Q/U model; it removes changes of the Faraday rotation during an observation and aligns the polarisation angles and Faraday rotation of several observations; must be the last solve in the list, see the --polalign-* options). Note: treemf and treemfphasediff are experimental, meant for expert testing, and will likely be replaced in a future version. The default is [tecandphase,tecandphase,scalarcomplexgain].")
    calibrationparser.add_argument("--solint-list",
                                   type=check_strlist_or_intlist,
                                   default=[1, 1, 120],
                                   help="Solution interval corresponding to solution types (in same order as soltype-list input). The default is [1,1,120].")
    calibrationparser.add_argument("--nchan-list",
                                   type=arg_as_list,
                                   default=[1, 1, 1],
                                   help="Number of channels corresponding to solution types (in same order as soltype-list input). The default is [1,1,1].")
    calibrationparser.add_argument("--solve-msinnchan-list",
                                   type=arg_as_list,
                                   default=['all', 'all', 'all'],
                                   help="Number of channels selected for the solve via msin.nchan. By default this is ['all','all','all'] which means all channels are used in the solve. If this is not 'all' the solve step will always run with ddecal.nchan=0, which means there will be no frequency dependence. Solution will be applied to the full channel range of the MS. Example is [50,'all',150]")
    calibrationparser.add_argument("--solve-msinstartchan-list",
                                   type=arg_as_list,
                                   default=[0, 0, 0],
                                   help="Start channel selected for the solve via msin.startchan. Only relevant is --solve-msinnchan-list is set. By default --solve-msinstartchan-list is [0,0,0] which means msin.startchan=0 in the solve.")    
    calibrationparser.add_argument("--smoothnessconstraint-list",
                                   type=arg_as_list,
                                   default=[0., 0., 5.],
                                   help="List with frequency smoothness values in MHz (in same order as soltype-list input). Must be 0 for the tec/delay-type and faradayrotation soltypes, whose fitted frequency model is already smooth. The default is [0.,0.,5.].")
    calibrationparser.add_argument("--smoothnessreffrequency-list",
                                   type=arg_as_list,
                                   default=[0., 0., 0.],
                                   help="List with optional reference frequencies in MHz for the smoothness constraint (in same order as soltype-list input). When unequal to 0, the size of the smoothing kernel will vary over frequency by a factor of smoothnessreffrequency*(frequency^smoothnessspectralexponent). The default is [0.,0.,0.].")
    calibrationparser.add_argument("--smoothnessspectralexponent-list",
                                   type=arg_as_list,
                                   default=[-1., -1., -1.],
                                   help="If smoothnessreffrequency is not equal to zero then this parameter determines the frequency scaling law. It is typically useful to take -2 for scalarphasediff, otherwise -1 (1/nu). The default is [-1.,-1.,-1.].")
    calibrationparser.add_argument("--smoothnessrefdistance-list",
                                   type=arg_as_list,
                                   default=[0., 0., 0.],
                                   help="If smoothnessrefdistance is not equal to zero then this parameter determines the frequency smoothness reference distance in units of km, with the smoothness scaling with distance. See DP3 documentation. The default is a list of zeros")
    
    calibrationparser.add_argument("--antenna-averaging-factors-list",
                                   type=arg_as_list,
                                   default=[None, None, None],
                                   help="Averaging factors per antenna to allow antenna-dependent solution intervals. One list entry per soltype. A list entry can contain multiple antenna groups. Example is ['core:6,remote:3', None,'closeinternational:10']. A group is an antenna group of --antennaconstraint-list (for LOFAR for example superterp, core, corebutsuperterp, remote, closeremote, mediumremote, distantremote, international, closeinternational, distantinternational, superstation) or the name of one antenna in the MS, for example 'remote:48,DE602LBA:3,SE607LBA:3'. Antennas in no group get factor 1. The default is [None,None,None].")   
    calibrationparser.add_argument("--antenna-smoothness-factors-list",
                                   type=arg_as_list,
                                   default=[None, None, None],
                                   help="A list of extra smoothing factors per antenna group in the same format as antenna-averaging-factors-list but these value can be float, e.g. ['core:1,remote:0.5', None,'closeinternational:0.1']. Values need to be less or equal than 1 and cause less smoothing. Groups are the same as for --antenna-averaging-factors-list, including single antenna names. The default is [None,None,None].") 
    calibrationparser.add_argument("--antennaconstraint-list",
                                   type=arg_as_list,
                                   default=[None, None, None],
                                   help="List with constraints on the antennas used (in same order as soltype-list input). Possible input: 'superterp', 'coreandfirstremotes', 'core', 'remote', 'distantremote', 'all', 'international', 'alldutch', 'core-remote', 'coreandallbutmostdistantremotes, alldutchandclosegerman', 'alldutchbutnoST001'. The default is [None,None,None].")
    calibrationparser.add_argument("--resetsols-list",
                                   type=arg_as_list,
                                   default=[None, None, None],
                                   help="Values of these stations will be reset to 0.0 (phases), or 1.0 (amplitudes), default None, possible settings are the same as for antennaconstraint-list (alldutch, core, etc.). The default is [None,None,None].")
    calibrationparser.add_argument("--resetdir-list",
                                   type=arg_as_list,
                                   default=[None, None, None],
                                   help="Values of these directions will be reset to 0.0 (phases), or 1.0 (amplitudes) for DDE solves. The default is [None,None,None]. It requires --facetdirections to be set to a user-defined direction list so the directions are known. An example would be '[None,[1,4],None]', meaning that directions 1 and 4 are being reset; counting starts at zero in the second solve in the perturbation list.")
    calibrationparser.add_argument("--soltypecycles-list",
                                   type=arg_as_list,
                                   default=[0, 999, 3],
                                   help="Selfcalcycle where step from soltype-list starts. The default is [0,999,3].")

    calibrationparser.add_argument("--BLsmooth-list",
                                   type=arg_as_list,
                                   default=[False, False, False],
                                   help="Employ BLsmooth, this is a list of length soltype-list. For example --BLsmooth-list='[True, False,True]'. Default is all False.")
    calibrationparser.add_argument('--dejumpFR',
                                   help='Dejump Faraday solutions when using scalarphasediffFR.',
                                   action='store_true')
    calibrationparser.add_argument('--usemodeldataforsolints',
                                   help='Determine solints from MODEL_DATA.',
                                   action='store_true')
    calibrationparser.add_argument("--preapplyH5-list",
                                   type=arg_as_list,
                                   default=[None],
                                   help="Update April 2024: Avoid usage because of corrupt vs correct. List of H5 files to preapply (one for each MS). The default is [None].")
    calibrationparser.add_argument("--preapplybandpassH5-list",
                                   type=arg_as_list,
                                   default=[None],
                                   help="List of possible h5parm files to preapply. For each MS, the closest h5parm in time in the list will be the one that is preapplied. Times do not have to overlap between the h5parm and the MS. It is assumed (and not checked) that there is 'perfect' frequency overlap and the solutions are constant along the time axis of the h5parm. Note that DATA will be overwritten via a correct step, and these h5parms are not merged in the merged output solution files. A list of length 1 with a glob-like string containing * or ? is also allowed, e.g. ['mybandpass*.h5']")
    calibrationparser.add_argument('--preapplybandpassH5-updateweights',
                                   help='This determines whether WEIGHT_SPECTRUM will be updated based on the amplitude values when --preapplybandpassH5-list is set. By default this is True.',type=ast.literal_eval,
                                   default=True)
    calibrationparser.add_argument('--normamps',
                                   help='Normalize global amplitudes to 1.0. The default is True (False if fulljones/leakage/leakageamplitude is used). Note that if set to False --normamps-list is ignored.',
                                   type=ast.literal_eval,
                                   default=True)
    calibrationparser.add_argument('--normampsskymodel',
                                   help='Normalize global amplitudes to 1.0 when solving against an external skymodel. The default is False (turned off if fulljones/leakage/leakageamplitude is used). Note that this parameter is False (the default) --normamps-list is ignored for the solve against the skymodel.',
                                   type=ast.literal_eval,
                                   default=False)
    calibrationparser.add_argument('--normamps-per-ms',
                                   help='Normalize amplitudes to 1.0 for each MS separately, by default this is not done',
                                   action='store_true')
    calibrationparser.add_argument("--normamps-list",
                                   type=arg_as_list,
                                   default=['normamps', 'normamps', 'normamps'],
                                   help="List with amplitude normalization options. Possible input: 'normamps', 'normslope', 'normamps_per_ant, 'normslope+normamps', 'normslope+normamps_per_ant', or None. The default is [normamps,normamps,normamps,etc]. Only has an effect if the corresponding soltype outputs and amplitude000 table (and is not fulljones/leakage/leakageamplitude).")
    calibrationparser.add_argument('--startfrominitialsolutions',
                                   help='Use the solutions from the previous selfcalcycle in DP3 as initial solutions for the solve (if possible). This could speed up convergence in the solve.',
                                   action='store_true') 

    # Expert settings
    calibrationparser.add_argument('--tecfactorsolint',
                                   help='Experts only.',
                                   type=float,
                                   default=1.0)
    calibrationparser.add_argument('--gainfactorsolint',
                                   help='Experts only.',
                                   type=float,
                                   default=1.0)
    calibrationparser.add_argument('--gainfactorsmoothness',
                                   help='Experts only.',
                                   type=float,
                                   default=1.0)
    calibrationparser.add_argument('--ampresetvalfactor',
                                   help='Experts only.',
                                   type=float,
                                   default=10.)  
    calibrationparser.add_argument('--flag-ampresetvalfactor',
                                   help='Flag solutions outside this range. Experts only.',
                                   action='store_true')
    calibrationparser.add_argument('--phasefactorsolint',
                                   help='Experts only.',
                                   type=float,
                                   default=1.0)
    calibrationparser.add_argument('--compute-phasediffstat',
                                   help='Get phasediff statistics for long-baseline calibrator dataset (see de Jong et al. 2024)',
                                   action='store_true')
    calibrationparser.add_argument('--early-stopping',
                                   help='Automatic decision to perform early stopping during self-calibration based on image quality and solution stability. Currently only optimized for LOFAR HBA data for VLBI imaging.',
                                   action='store_true')
    calibrationparser.add_argument('--stop-noise-increase-factor',
                                   help='Stop self-calibration when the noise of the image of a selfcal cycle is more than this factor above the lowest noise of the earlier cycles. Such an increase means the calibration diverged. Selfcal then stops before the solve (and any flagging) of that cycle, so the run can be restarted with --start from the best cycle. Set to 0 to switch the check off. The default is 5.0.',
                                   type=float,
                                   default=5.0)
    calibrationparser.add_argument('--nn-model-cache',
                                   help='Cache storage for Neural Network model for early stopping. This only works if --early-stopping.',
                                   default='.cache/cortexchange')
    calibrationparser.add_argument('--QualityBasedWeights',
                                   help='Experts only.',
                                   action='store_true')
    calibrationparser.add_argument('--QualityBasedWeights-start',
                                   help='Experts only.',
                                   type=int,
                                   default=5)
    calibrationparser.add_argument('--QualityBasedWeights-dtime',
                                   help='QualityBasedWeights timestep in units of minutes (default 5)',
                                   type=float,
                                   default=5.0)
    calibrationparser.add_argument('--QualityBasedWeights-dfreq',
                                   help='QualityBasedWeights frequency in units of MHz (default 5)',
                                   type=float,
                                   default=5.0)
    calibrationparser.add_argument('--ncpu-max-DP3solve',
                                   help='Maximum number of threads for DP3 solves, default=64 (too high value can result in BLAS errors)',
                                   type=int,
                                   default=64)
    calibrationparser.add_argument('--DDE',
                                   help='Experts only.',
                                   action='store_true')
    calibrationparser.add_argument('--Nfacets',
                                   help='Number of directions to solve into when --DDE is used. Directions are found automatically. Only used if --facetdirections is not set. Keep to default (=0) if you want to use --targetFlux instead',
                                   type=int,
                                   default=0)
    calibrationparser.add_argument('--targetFlux',
                                   help='targetFlux in Jy for groupalgorithm to create facet directions when --DDE is set (default = 2.0). Directions are found automatically. Only used if --facetdirections is not set. Ignored when --NFacets is set to > 0',
                                   type=float,
                                   default=2.0)
    calibrationparser.add_argument('--facetdirections',
                                   help='Experts only. ASCII csv file containing facet directions. File needs at least two columns with decimal degree RA and Dec. Default is None.',
                                   type=arg_as_str_or_list,
                                   default=None)
    calibrationparser.add_argument('--DDE-predict',
                                   help='Type of DDE predict to use. Options: DP3 or WSCLEAN, default=WSCLEAN (note: option WSCLEAN will use a lot of disk space as there is one MODEL column per direction written to the MS)',
                                   type=str,
                                   default='WSCLEAN')
    calibrationparser.add_argument('--disable-primary-beam',
                                   help='For WSCLEAN imaging and predicts disable the primary beam corrections (so run with "apparent" images only)',
                                   action='store_true')
    calibrationparser.add_argument('--reduce-h5size',
                                   help='Save the merged h5 file with only the times and channels of the MS that are needed to apply the solutions: the first and last time slot and channel of every run of slots and channels that get the same solutions from every solve. DP3 applycal (nearest-neighbour lookup) then applies to every slot and channel the same solutions as from an h5 file on the full time and frequency grid of the MS (the default). The size reduction depends on the solution intervals: the longer the time and frequency intervals of all solves, the fewer times and channels are kept. Solves that become a phase or rotation per channel (tec, delay, rotation measure, polalign) keep every channel.',
                                   action='store_true')
    calibrationparser.add_argument('--treemf-model',
                                   help="For soltype treemf (experimental, for expert testing; likely to be replaced in a future version): the phase model fitted per station, one of 'tec+phase+delay', 'tec+phase', 'tec+delay', 'tec', 'delay+phase' or 'delay'. Parameters not in the model are fixed at zero. One model for all treemf solves, or a list with one entry per --soltype-list entry for different models per solve, e.g. \"['tec+phase+delay',None,'tec']\" for --soltype-list \"['treemf','scalarcomplexgain','treemf']\" (entries of solves that are not treemf are ignored). The other --treemf-* options take such a list as well, except the --treemf-fr-* options; their single values apply to every treemf solve, except --treemf-fr (see there). The delay options (--treemf-delaymax, --treemf-delaysigma, --treemf-delayshare, --treemf-delaycentre, --treemf-delaytrack-*, --treemf-delayadapt) are not used by a solve whose model has no delay. The default is 'tec+phase+delay'.",
                                   type=per_solve_str,
                                   default='tec+phase+delay')
    calibrationparser.add_argument('--treemf-delaymax',
                                   help='For soltype treemf: bound on |delay| relative to the reference station in ns. Residual clock delays after the calibrator transfer can reach several tens of ns on international stations; watch the delay bound check in the solver log for stations whose solutions pile up at the edge (raise the bound, or use --treemf-delaycentre track). A wider bound makes the solve slower. The default is 70. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=70.0)
    calibrationparser.add_argument('--treemf-delaysigma',
                                   help='For soltype treemf: width of an optional Gaussian delay prior in ns, in addition to --treemf-delaymax. The prior is centred on zero delay, or on the per-station centre with --treemf-delaycentre. At very low S/N a wide --treemf-delaymax lets noise peaks at large delays compete with the true delay, and a prior of about 20 ns reduces that. The prior can also pull real residual delays of several tens of ns towards zero, so use it only when the delays are known to be small or together with --treemf-delaycentre track. The default is None (no Gaussian prior). A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=None)
    calibrationparser.add_argument('--treemf-tecmax',
                                   help='For soltype treemf: bound on |TEC| relative to the reference station in TECU (the TEC search range). The default is 4. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=4.0)
    calibrationparser.add_argument('--treemf-tecprior',
                                   help="For soltype treemf: TEC prior. 'geometric' gives each station a zero-mean prior whose width grows with its ionospheric pierce-point distance from the reference station, 'none' uses only the --treemf-tecmax bound. The default is 'geometric'. A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_str,
                                   default='geometric')
    calibrationparser.add_argument('--treemf-search',
                                   help="For soltype treemf: search for a better solution after the solve of an interval. When no single baseline is strong enough to start from, the solve can end in a wrong solution although all stations together have enough signal; this mainly happens for faint sources without a sensitive (phased-up) core station. The search grows many small groups of stations into full solutions and keeps the best one when its posterior is higher than that of the solve. 'auto' searches only the intervals where this can happen (no strong baseline, enough signal per station, and a solution that does not already fit very well). 'always' searches every interval. 'none' switches it off. A searched interval takes several times longer than a normal one, more so with many channels. With --antenna-averaging-factors-list all solutions of an interval are searched together, linked in time by the TEC prior, and the run time grows with the number of solutions in the interval. With --treemf-fr tied the search runs in the first pass with the tie. For direction-independent solves with --treemf-model tec+phase+delay or tec+phase and --treemf-tecprior geometric; not with --treemf-fr free, --treemf-tec3 auto or --treemf-propagate. The number of searched and improved intervals is in the solver log. The default is 'none'. A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_str,
                                   default='none')
    calibrationparser.add_argument('--treemf-bandpass',
                                   help="For soltype treemf: amplitude template per station and channel that is multiplied into the model. The fit weights each channel by the data and model amplitudes, so when the model lacks the stations' bandpass and sensitivity (for example the international stations' larger collecting area, or a strongly curved LBA bandpass), stations and channels with a low response get too much weight; the template restores the optimal weighting and puts the model on the amplitude scale of the data. It matters for weak long-baseline signals. 'measure' measures the template from the data against the model, in a pass over the data before the solve that costs little compared with the solve. A file gives the template: the .bandpass.npz of an earlier 'measure' run (for example on a calibrator, or on a longer stretch of the observation; stations are matched by name, frequencies interpolated, and a station not in the file gets the median template), or a text file with the columns frequency (Hz) and amplitude, one curve for all stations (see --treemf-bandpass-intl). 'none' uses the model as it is. The template used is written to <h5parm>.bandpass.npz. The default is 'none'. A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_str,
                                   default='none')
    calibrationparser.add_argument('--treemf-bandpass-intl',
                                   help='For soltype treemf with a text file in --treemf-bandpass: factor of the amplitude of the international stations relative to the Dutch stations (core, remote), for their larger collecting area (about 2 in LBA when the Dutch stations use 48 of their 96 antennas). The default is 1. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=1.0)
    calibrationparser.add_argument('--treemf-tecsig100',
                                   help='For soltype treemf with --treemf-tecprior geometric: prior width in TECU at 100 km pierce-point separation; it scales with separation^(5/6). The default is 0.25. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=0.25)
    add_per_solve_bool_arg(calibrationparser, 'treemf-propagate',
                 help='For soltype treemf: use each solution interval as the prior mean for the next one (with widths --treemf-propagate-tecsigma and --treemf-propagate-delaysigma). Without it every interval is solved independently. A list gives one value per --soltype-list entry, with "=" (e.g. --treemf-propagate=\"[True,None,False]\"; see --treemf-model).',
                 default=False)
    calibrationparser.add_argument('--treemf-propagate-tecsigma',
                                   help='For soltype treemf with --treemf-propagate: TEC prior width around the previous solution in TECU. The default is 0.1. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=0.1)
    calibrationparser.add_argument('--treemf-propagate-delaysigma',
                                   help='For soltype treemf with --treemf-propagate: delay prior width around the previous solution in ns. The default is 5. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=5.0)
    add_per_solve_bool_arg(calibrationparser, 'treemf-timetrack',
                 help='For soltype treemf: after the solve, track every station along the time axis. The solve fits every solution interval on its own, with one interval length per station; a weak distant station is then caught between noise (short intervals) and smearing (long intervals), and its solutions jump to false TEC peaks. The tracker uses that the TEC of a station is continuous in time and that the phase offset changes slowly: it sums the data of a station over its baselines per time slot (with the current solutions of the other stations), fits TEC, TEC rate and phase offset coherently in overlapping time windows, connects the windows by the path through their candidate peaks that is continuous in phase, and can then fit the offset on a slower time scale (--treemf-timetrack-slow). The window length is chosen per station by cross-validation over the channels, so a weak station gets the long windows it needs and a strong station short ones, down to one time slot; --solint-list and --antenna-averaging-factors-list only set the intervals of the solve that the tracker starts from. The solutions are written per time slot of the data. A station that the tracker does not detect keeps the solutions of the solve. A station whose solutions of the solve are not continuous in time (they are fitted to noise) starts from the median of those solutions over an hour, and until the tracker detects it, it counts for the other stations only by how certain its track is. With --treemf-fr tied the tracker also fits the slow rotation measure of every station, starting from that of the solve. --treemf-timetrack-flagtime lets the tracker flag the time ranges in which it loses a station. The window, S/N and detection per station are in the solver log and in <h5parm>.timetrack.npz. For direction-independent solves with --treemf-model tec+phase+delay or tec+phase, and --treemf-fr none or tied; the delay is a slow version of that of the solve (--treemf-timetrack-delaywin). The tracker reads the data once per iteration (--treemf-timetrack-iter). A list gives one value per --soltype-list entry, with "=" (e.g. --treemf-timetrack=\"[True,None,False]\"; see --treemf-model).',
                 default=False)
    calibrationparser.add_argument('--treemf-timetrack-iter',
                                   help='For soltype treemf with --treemf-timetrack: smallest number of tracker iterations. Each iteration uses the tracks of the one before as the solutions of the other stations (the first one uses the solve). After these the tracker goes on while the tracks are not settled and their change from one iteration to the next still falls, up to six iterations in all, or ten when stations whose solve failed are found jointly. The default is 3. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_int,
                                   default=3)
    calibrationparser.add_argument('--treemf-timetrack-slow',
                                   help='For soltype treemf with --treemf-timetrack: time scale in seconds on which the phase offset of a station is fitted; the TEC keeps the time resolution of the windows. It is used for a station when the cross-validation of that station prefers it to an offset per window. 0 fits an offset per window for all stations. The default is 300. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=300.0)
    calibrationparser.add_argument('--treemf-timetrack-maxwindow',
                                   help='For soltype treemf with --treemf-timetrack: longest time window in seconds that the tracker may choose for a station. The default is 1800. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=1800.0)
    calibrationparser.add_argument('--treemf-timetrack-delaywin',
                                   help='For soltype treemf with --treemf-timetrack and a model with a delay: the tracker keeps the delay of a station fixed at the median of the delays of the solve over this time in minutes (linearly interpolated in between); the delay of a single solution is noisy. 0 keeps the delay of every solution of the solve. The default is 10. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=10.0)
    calibrationparser.add_argument('--treemf-timetrack-delaymodel',
                                   help="For soltype treemf with --treemf-timetrack and a model with a delay: the delay that the tracker keeps fixed. 'median': the medians of the delays of the solve over --treemf-timetrack-delaywin. 'clock': per station a clock model fitted to the delays of the solve over the whole observation (continuous and piecewise linear in time, see --treemf-delaycentre clock, --treemf-clock-ratemax and --treemf-clock-minseg), combined with the medians by their precision: where the delays of the solve scatter little the medians count, where they scatter much the clock model counts; a station whose clock model is too uncertain keeps the medians. 'auto': 'clock' with --treemf-delaycentre clock, else 'median'. The default is 'auto'. A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_str,
                                   default='auto')
    calibrationparser.add_argument('--treemf-timetrack-flagtime',
                                   help='For soltype treemf with --treemf-timetrack: length in minutes of the time ranges in which the tracker checks whether it still follows a station. A range in which a detected station gives no signal, where its average signal says that it should, gets no solution (the solutions are flagged there), and the station does not count in the sums of the other stations in that range. Flagged solutions flag the data when they are applied. 0 switches this off: a station is then tracked over the whole observation or not at all. The default is 0. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=0.0)
    add_per_solve_bool_arg(calibrationparser, 'treemf-tiecore',
                 help='For soltype treemf: solve all core stations (CS*) as one station; they share the clock and see the same ionosphere. The tied core is then the reference station. Core stations in an --antennaconstraint group stay in that group. With --no-treemf-tiecore every core station has its own solution and the most sensitive one is the reference; --antenna-averaging-factors-list can give the core stations a longer solution interval than the other stations. A list gives one value per --soltype-list entry, with "=" (e.g. --treemf-tiecore=\"[True,None,False]\"; see --treemf-model).',
                 default=True)
    add_per_solve_bool_arg(calibrationparser, 'treemf-delayshare',
                 help='For soltype treemf in a direction-dependent solve (several facet directions, WSClean-predicted model columns): one delay per station for all directions, fitted from all directions together, with TEC and phase offset per direction. The delay is instrumental, so the bright directions constrain it for the faint ones. A list gives one value per --soltype-list entry, with "=" (e.g. --treemf-delayshare=\"[True,None,False]\"; see --treemf-model).',
                 default=True)
    add_per_solve_bool_arg(calibrationparser, 'treemf-offsetshare',
                 help='For soltype treemf in a direction-dependent solve: one phase offset per station for all directions, fitted from all directions together. Without it each direction has its own offset. A list gives one value per --soltype-list entry, with "=" (e.g. --treemf-offsetshare=\"[True,None,False]\"; see --treemf-model).',
                 default=False)
    calibrationparser.add_argument('--treemf-delaycentre',
                                   help="For soltype treemf: centre of each station's delay window (--treemf-delaymax applies around it). 'zero' centres the windows on zero delay; 'track' estimates a slowly varying delay per station from the data first (the delay likelihoods of all solution intervals stacked in --treemf-delaytrack-block minute blocks, with a test per station against shuffled data; stations that fail it keep zero; the core stations are tied for the track also with --no-treemf-tiecore), so that a narrow window can follow large and drifting residual clock delays; 'clock' fits a clock model per station and puts a Gaussian delay prior around it (--treemf-clock-sigma): the station clocks drift linearly and change their rate now and then, so the delay of a station is modelled as continuous and piecewise linear in time over the whole observation, with a rate of at most --treemf-clock-ratemax and rate changes at least --treemf-clock-minseg apart. The solve then runs twice: first with the windows centred on a clock model from the stacked delay likelihoods of the baselines to the reference station (searched over --treemf-delaytrack-search), then with the prior around the clock model fitted to the delays of that first solve, which exists for every station; or an h5parm with a delay000 soltab (e.g. an earlier treemf solve) whose delays are used as centres. The clock model assumes that the fitted delay is the clock; at low frequencies the delay also takes up ionospheric terms steeper than 1/frequency and then moves with the TEC. The default is 'zero'. A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_str,
                                   default='zero')
    add_per_solve_bool_arg(calibrationparser, 'treemf-clocksplit',
                 help='For soltype treemf with --treemf-model tec+phase+delay, for a bright calibrator: after the solve, determine what the station clock, the TEC, the third-order ionospheric term, the phase offset and (with --treemf-fr) the Faraday rotation each contribute to the solved phases, and write these terms to a separate h5parm next to the solutions (the name of the solution file with .split.h5 added; soltabs clock000, tec000, tec3rd000, phase000 and rotationmeasure000). At low frequencies the TEC, offset and delay of the solve itself give the right phase together but are not these terms one by one, because delay and offset take up a part of the ionospheric phase. The terms are found by describing the solved phases with a dispersive term that includes the third-order term (one time-variable coefficient for the array), a constant phase offset per station and a clock that is piecewise linear in time. The phase solutions themselves do not change. The solver log gives an error per station and marks stations whose slow clock drift the data do not determine. It needs a good S/N and preferably several hours of data. A list gives one value per --soltype-list entry, with "=" (see --treemf-model).',
                 default=False)
    calibrationparser.add_argument('--treemf-clock-sigma',
                                   help='For soltype treemf with --treemf-delaycentre clock: width in ns of the Gaussian delay prior around the clock model of a station. The error estimate of the model of each station is added to it in quadrature, and a station whose model is too uncertain (a width above half of --treemf-delaymax) gets no prior. The delay of a station also has parts that a clock model does not follow, such as changes within --treemf-clock-minseg; the width has to leave room for those. 0 keeps the window centres of the first solve and runs no second solve. The default is 5. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=5.0)
    calibrationparser.add_argument('--treemf-clock-ratemax',
                                   help='For soltype treemf with --treemf-delaycentre clock, or with --treemf-timetrack-delaymodel clock: largest rate of the clock model in ns per hour. GPS-steered rubidium station clocks are quoted to drift by up to 20 ns in 20 minutes (60 ns per hour). The default is 60. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=60.0)
    calibrationparser.add_argument('--treemf-clock-minseg',
                                   help='For soltype treemf with --treemf-delaycentre clock, or with --treemf-timetrack-delaymodel clock: time in minutes between the knots of the clock model, the points in time where its rate can change. The default is 30. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=30.0)
    calibrationparser.add_argument('--treemf-delaytrack-search',
                                   help='For soltype treemf with --treemf-delaycentre track: half-width in ns of the delay range searched for the track. It has to cover the residual clock delays of the stations against the reference, typically 100-250 ns for the international stations. The default is 500. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=500.0)
    calibrationparser.add_argument('--treemf-delaytrack-tecwander',
                                   help='For soltype treemf with --treemf-delaycentre track: how far (TECU) the TEC of a solution interval may wander around that of its block when the delay likelihoods are stacked. The default is 0.1. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=0.1)
    calibrationparser.add_argument('--treemf-delaytrack-block',
                                   help='For soltype treemf with --treemf-delaycentre track or --treemf-delayadapt: block length in minutes over which the delay is taken as constant. The default is 30. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=30.0)
    calibrationparser.add_argument('--treemf-delaytrack-maxstep',
                                   help='For soltype treemf with --treemf-delaycentre track: largest change of the delay track between consecutive blocks in ns. The default is 15. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=15.0)
    calibrationparser.add_argument('--treemf-delaytrack-nodetime',
                                   help='For soltype treemf with --treemf-delaycentre track: shortest time in seconds over which a station\'s data are summed coherently for the track (within a solution interval). Shorter per-station solutions within an interval (--antenna-averaging-factors-list) are joined for the track only: for a weak distant station the coherent sum sets the delay better than the sum over many short sub-solutions each with its own TEC. The default is 16. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=16.0)
    calibrationparser.add_argument('--treemf-delaytrack-shortblock',
                                   help='For soltype treemf with --treemf-delaycentre track: short-block length in minutes. A station whose delay the data set within each short block (see --treemf-delaytrack-margin) gets its track through the short blocks, free to move between them, so that it can follow a fast drift of its delay (at low frequencies the delay of a distant station can drift by about 100 ns within 15 minutes). Weak stations keep the track through the --treemf-delaytrack-block blocks. 0 switches this off. The default is 15. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=15.0)
    calibrationparser.add_argument('--treemf-delaytrack-margin',
                                   help='For soltype treemf with --treemf-delaycentre track: log-likelihood margin by which the peak of a short block (--treemf-delaytrack-shortblock) has to beat the best delay more than 30 ns away from it for the block to set the delay; a station gets the short-block track if at least 60%% of its short blocks with data do. The default is 30. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=30.0)
    calibrationparser.add_argument('--treemf-delaytrack-fallback',
                                   help="For soltype treemf with --treemf-delaycentre track: rounds of the delay-bound check (see --treemf-delayadapt) for the stations whose track was rejected. Their delay window is centred at 0; at low S/N their delay can lie beyond --treemf-delaymax, so that their solutions pile up at the edge of the window. Where at least 5 solutions of such a station pile up at one edge within a block, its window there is moved by half of --treemf-delaymax towards them and the block is solved again. 0 switches this off. The default is 2. A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_int,
                                   default=2)
    calibrationparser.add_argument('--treemf-delayadapt',
                                   help="For soltype treemf: number of rounds of the delay-bound check. Where a station's solutions pile up at one edge of its delay window within a block, the window there is moved by half of --treemf-delaymax towards the pile-up and that block is solved again. The default is 0 (only report pile-ups in the log). A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_int,
                                   default=0)
    calibrationparser.add_argument('--treemf-tec3',
                                   help="For soltype treemf: third-order ionospheric phase term for decameter data. The TEC phase -K TEC/nu gets a nu^-3 part tied to it, -K TEC C3/nu^3, with one coefficient C3 (MHz^2) for the whole array, so no extra parameter per station. A number fixes C3; 'auto' fits C3 from the data per block of --treemf-tec3-block minutes (whole-array fit quality over a grid of C3 values, summed over the solution intervals of a block, then a track through the blocks). C3 is typically a few MHz^2 at night and tens of MHz^2 by day; the term matters for long baselines at the lowest frequencies, where TEC, phase offset and delay cannot absorb it. With C3 not zero the solutions are written as per-channel phases (scalarphase layout, phase000), with the TEC, offset, delay and C3 per solution in <h5parm>.tec3.npz. The default is 0 (no term). A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_str,
                                   default='0')
    calibrationparser.add_argument('--treemf-tec3-block',
                                   help='For soltype treemf with --treemf-tec3 auto: block length in minutes over which C3 is taken as constant. Shorter blocks follow faster changes (sunrise, sunset) but are noisier. The default is 15. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=15.0)
    calibrationparser.add_argument('--treemf-tec3-max',
                                   help='For soltype treemf with --treemf-tec3 auto: largest C3 of the search grid in MHz^2 (the grid starts at 0). The default is 40. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=40.0)
    calibrationparser.add_argument('--treemf-tec3-maxstep',
                                   help='For soltype treemf with --treemf-tec3 auto: largest change of C3 between consecutive blocks in MHz^2. The default is 10. A list gives one value per --soltype-list entry (see --treemf-model).',
                                   type=per_solve_float,
                                   default=10.0)
    calibrationparser.add_argument('--treemf-tec3-fof2file',
                                   help="For soltype treemf with --treemf-tec3 auto: optional ionosonde foF2 series used as a wide prior on C3. A text file with lines '<time> <foF2 in MHz>', time as ISO 8601 UTC (e.g. 2024-03-01T12:00:00) or MJD in days; '#' starts a comment. The prior mean is 1.5 (0.16 foF2^2 + 1.6) MHz^2 with a width of half of that. The default is None (no prior). A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_str,
                                   default=None)
    calibrationparser.add_argument('--treemf-tec3-ddprofile',
                                   help="For soltype treemf with --treemf-tec3 auto in a direction-dependent solve: which directions the C3 fit uses. 'bright' fits C3 on the brightest direction, with the other directions subtracted at their solutions. 'all' uses all directions together, with a pass over all of them at every C3 grid value. WARNING: 'all' is slow: its passes at every C3 grid value cost about as much as the rest of the solve, so the run takes about twice as long as with 'bright'. The default is 'bright'. A list gives one value per --soltype-list entry (see --treemf-model).",
                                   type=per_solve_str,
                                   default='bright')
    calibrationparser.add_argument('--treemf-fr',
                                   help="For soltype treemf: fit differential Faraday rotation together with TEC, on RR and LL against the Stokes I model (linear data are converted with all four correlations, so they need XY-phase calibration first, as for the phase-difference solves). 'none' fits TEC on Stokes I only; 'free' fits one rotation measure per station and solution interval; 'tied' takes the fast part of the rotation measure from the fitted TEC, RM = kappa TEC with kappa from the geomagnetic field (--treemf-fr-kappa), plus a slow rotation measure per station and block (--treemf-fr-slowblock), so the rotation needs no fast parameters of its own. 'tied' replaces the phase-difference solve: it cannot be combined with scalarphasediff, scalarphasediffFR or treemfphasediff in --soltype-list (to use the solutions of an earlier phase-difference solve, preapply its h5parm and pass it in --treemf-fr-applied). An RM correction already in the data (the RMextract correction of the LOFAR pipelines) must be given in --treemf-fr-applied for 'tied'. The rotation is written as a rotationmeasure000 soltab for linear data, and as per-channel RR and LL phases for circular data. A 'tied' solve also writes the terms of its phase as separate soltabs to the name of the solution file with .terms.h5 added (tec000, phase000, delay000, rotationmeasure000, and tec3rd000 with a third-order term), for --treemf-fr-applied-solve of a later solve. The tie holds while the geomagnetic field is quiet; use 'free' during geomagnetic storms. It matters most at LBA and decameter frequencies, where the rotation changes fast. A single value applies to the first treemf solve in --soltype-list only; a later treemf solve gets the rotation of the first one preapplied. For other choices give a list with one entry per --soltype-list entry (None for solves without a rotation fit), e.g. \"['tied',None,'free']\" for --soltype-list \"['treemf','scalarcomplexgain','treemf']\". 'tied' is only possible in the first treemf solve with a rotation fit: after it, the applied rotation (--treemf-fr-applied) and the spinifex term (--treemf-fr-term2) would be added back twice. With --DDE the rotation is fitted per facet direction; the facet solutions are then full-Jones on linear data and RR and LL phases on circular data (circular LOFAR data need --disable-primary-beam, as the LOFAR facet beam needs linear correlations). The default is 'none'.",
                                   type=per_solve_str,
                                   default='none')
    calibrationparser.add_argument('--treemf-fr-kappa',
                                   help="For soltype treemf with --treemf-fr tied: kappa, the rotation measure per slant TECU (rad/m^2 per TECU), per station and time. 'spinifex' computes it from the geomagnetic field (IGRF) at each station's ionospheric pierce point (needs IONEX downloads, see --treemf-fr-ionexdir); 'auto' fits a factor on the spinifex kappa per block of --treemf-fr-slowblock, one factor for all stations (and directions), with a Gaussian prior around 1 of width --treemf-fr-kappasigma (this makes the solve about three times slower); a number uses one value for all stations. The default is 'spinifex'.",
                                   type=str,
                                   default='spinifex')
    calibrationparser.add_argument('--treemf-fr-kappasigma',
                                   help='For soltype treemf with --treemf-fr-kappa auto: width of the Gaussian prior on the kappa factor around 1. The default is 0.1.',
                                   type=float,
                                   default=0.1)
    calibrationparser.add_argument('--treemf-fr-applied',
                                   help="For soltype treemf with --treemf-fr tied: Faraday rotation already corrected in the data, which the tie has to add back. A list of h5parms with rotationmeasure soltabs (for example the RMextract h5parm of the pipeline, or the h5parm of an earlier phase-difference solve), summed; 'spinifex' recomputes the correction with spinifex as an approximation; 'none' states that the data carry the full Faraday rotation. The correction is taken as that of the phase centre for all directions. The default is None: no correction added back, with a warning for LOFAR data, which usually carry one.",
                                   type=str,
                                   default=None)
    calibrationparser.add_argument('--treemf-fr-slowblock',
                                   help='For soltype treemf with --treemf-fr tied: block length in minutes of the slow rotation measure per station, which takes up what the tie does not describe (the change of the geomagnetic field between the pierce points times the absolute TEC, errors of the IONEX map). The default is 30.',
                                   type=float,
                                   default=30.0)
    calibrationparser.add_argument('--treemf-fr-applied-solve',
                                   help="For soltype treemf with --treemf-fr tied, for example in a --DDE run: the data carry the corrections of an earlier direction-independent tied treemf solve (its TEC and Faraday rotation towards its direction, such as a bright source at the field centre), and this solve fits what is left in each direction. The tie of the residual rotation, kappa times the residual TEC of a direction, then misses (kappa_direction - kappa_earlier) TEC_earlier plus the difference of the spinifex terms of --treemf-fr-term2 between the directions; these are added from the earlier solve. Give the <h5parm>.terms.h5 that every tied treemf solve writes next to its h5parm, or the <h5parm>.split.h5 of a solve with --treemf-clocksplit (for both: its tec000 and its direction; kappa and slant TEC are recomputed with spinifex towards that direction, and kappa is multiplied by the factor of the earlier solve, the fitted factor of --treemf-fr-kappa auto times --treemf-fr-kappafactor, which these files store in the table sol000/treemf_kappa; this assumes that the earlier solve took kappa from spinifex, i.e. --treemf-fr-kappa spinifex or auto), or the <h5parm>.fr.npz that it also writes (its own TEC, kappa including a fitted kappa factor, and slant TEC; needed when the earlier solve used a number or a file for --treemf-fr-kappa). Needs --treemf-fr-applied none and --treemf-fr-term2 none, as the applied rotation and the spinifex term are part of the earlier correction; the slow rotation measure then fits only what differs from that of the earlier solve, so give a narrow --treemf-fr-slowsigma. The size of the added term per direction is in the solver log. The default is None (not used).",
                                   type=str,
                                   default=None)
    calibrationparser.add_argument('--treemf-fr-slowsigma',
                                   help="For soltype treemf with --treemf-fr tied: width (rad/m^2) of a Gaussian prior on the slow rotation measure of each station relative to the reference station, centred on the spinifex term of --treemf-fr-term2 (on zero with --treemf-fr-term2 none). It keeps stations near the detection limit from settling on noise peaks of the slow rotation measure. 'auto' gives 0.02 with --treemf-fr-term2 spinifex and no prior with --treemf-fr-term2 none; 'none' gives no prior; a number sets the width. On data that already carry the solutions of an earlier tied solve (for example a direction-dependent solve on data corrected by a direction-independent tied solve, run with --treemf-fr-applied none and --treemf-fr-term2 none), the remaining slow rotation measure is small, and a narrow width centred on zero suits it. The default is 'auto'.",
                                   type=str,
                                   default='auto')
    calibrationparser.add_argument('--treemf-fr-term2',
                                   help="For soltype treemf with --treemf-fr tied: 'spinifex' starts the slow rotation measure of each station from the part the interferometric TEC cannot carry, (kappa_station - kappa_reference) times the absolute slant TEC, from spinifex; 'none' leaves it to the slow rotation measure alone. The default is 'spinifex'.",
                                   type=str,
                                   choices=['spinifex', 'none'],
                                   default='spinifex')
    calibrationparser.add_argument('--treemf-fr-npass',
                                   help='For soltype treemf with --treemf-fr tied: number of passes over all solutions with the tie, after a first pass with a free rotation measure; the slow rotation measure is updated between them. --treemf-fr-kappa auto needs at least 2. The default is 3.',
                                   type=int,
                                   default=3)
    calibrationparser.add_argument('--treemf-fr-rmmax',
                                   help='For soltype treemf with --treemf-fr: bound on the differential rotation measure in rad/m^2 relative to the reference station. The default is 0.5.',
                                   type=float,
                                   default=0.5)
    calibrationparser.add_argument('--treemf-fr-ionexdir',
                                   help='For soltype treemf with --treemf-fr tied: directory for the IONEX maps that spinifex downloads. The default is IONEXdata in the run directory.',
                                   type=str,
                                   default='IONEXdata')
    calibrationparser.add_argument('--treemfphasediff-model',
                                   help="For soltype treemfphasediff (used in place of scalarphasediff; experimental, for expert testing; likely to be replaced in a future version): the model fitted per station to the RR-LL phase difference. 'rm' is a differential Faraday rotation, 2 RM lambda^2; 'rm+phase' adds a constant R-L phase offset (a residual frame rotation, e.g. without the full beam applied). The default is 'rm+phase'.",
                                   type=str,
                                   choices=['rm', 'rm+phase'],
                                   default='rm+phase')
    calibrationparser.add_argument('--treemfphasediff-rmmax',
                                   help='For soltype treemfphasediff: bound on |RM| relative to the reference station in rad/m^2 (the RM search range). The default is 5.',
                                   type=float,
                                   default=5.0)
    calibrationparser.add_argument('--treemfphasediff-rmprior',
                                   help="For soltype treemfphasediff: RM prior. 'none' uses only --treemfphasediff-rmmax; 'geometric' a zero-mean prior whose width grows with the pierce-point distance from the reference station (--treemfphasediff-rmsig100); 'rmextract' a prior mean from RMextract (GPS TEC maps and the geomagnetic field) with width --treemfphasediff-rmsigma, only for data that do not already have the RMextract Faraday-rotation correction applied (needs RMextract and IONEX downloads). The default is 'none'.",
                                   type=str,
                                   choices=['none', 'geometric', 'rmextract'],
                                   default='none')
    calibrationparser.add_argument('--treemfphasediff-rmsig100',
                                   help='For soltype treemfphasediff with --treemfphasediff-rmprior geometric: prior width in rad/m^2 at 100 km pierce-point separation; it scales with separation^(5/6). The default is 0.1.',
                                   type=float,
                                   default=0.1)
    calibrationparser.add_argument('--treemfphasediff-rmsigma',
                                   help='For soltype treemfphasediff with --treemfphasediff-rmprior rmextract: prior width around the RMextract value in rad/m^2. The default is 0.1.',
                                   type=float,
                                   default=0.1)
    calibrationparser.add_argument('--treemfphasediff-offsetsigma',
                                   help='For soltype treemfphasediff with model rm+phase: width in rad of a zero-mean Gaussian prior on the R-L phase offset. The default is None (no prior).',
                                   type=float,
                                   default=None)
    calibrationparser.add_argument('--treemfphasediff-amp',
                                   help="For soltype treemfphasediff: weighting of the RR conj(LL) phases. 'snr' weights each phase by its expected precision, from its own amplitudes and the signal-to-noise ratio measured from the data per baseline and 5 minutes; it suits both calibrated data and data whose weights follow an uncalibrated bandpass. 'unit' uses the phases with the data weights only (as scalarphasediff does), 'product' keeps the amplitude of RR conj(LL) as a weight. Without the circular correlations (only the phase-difference column) 'unit' is used. The default is 'snr'.",
                                   type=str,
                                   choices=['snr', 'unit', 'product'],
                                   default='snr')
    add_bool_arg(calibrationparser, 'treemfphasediff-propagate',
                 help='For soltype treemfphasediff: use each solution interval as the prior mean for the next one (with width --treemfphasediff-propagate-rmsigma).',
                 default=False)
    calibrationparser.add_argument('--treemfphasediff-propagate-rmsigma',
                                   help='For soltype treemfphasediff with --treemfphasediff-propagate: RM prior width around the previous solution in rad/m^2. The default is 0.05.',
                                   type=float,
                                   default=0.05)
    add_bool_arg(calibrationparser, 'treemfphasediff-tiecore',
                 help='For soltype treemfphasediff: solve all core stations (CS*) as one station (they see the same ionosphere). Core stations in an --antennaconstraint group stay in that group.',
                 default=True)
    calibrationparser.add_argument('--polalign-reference',
                                   help="For soltype polalign: what fixes the absolute polarisation angle and RM, which the alignment leaves free. 'mean' sets the weighted mean of the angle offsets and of the time-averaged RMs over all groups (see --polalign-groups) to zero; the name of one of the MSs sets the angle offset and time-averaged RM of its group to zero. The first polalign cycle takes its polarised model from the MSs of this group ('mean': the group of the first MS). The default is 'mean'.",
                                   type=str,
                                   default='mean')
    polalign_radius = calibrationparser.add_mutually_exclusive_group(required=False)
    polalign_radius.add_argument('--polalign-radius-hpbw',
                                 help='For soltype polalign: radius around the phase centre within which the polarised model is kept, in units of the half-power beam width (HPBW) of the primary beam at the central frequency. Sources further out are left out of the model, because their instrumental (primary-beam) polarisation differs between observations. Cannot be combined with --polalign-radius. The default (None) is 0.3, or no radius when only --polalign-region is given.',
                                 type=float,
                                 default=None)
    polalign_radius.add_argument('--polalign-radius',
                                 help='For soltype polalign: the radius of --polalign-radius-hpbw in degrees. Cannot be combined with --polalign-radius-hpbw. The default is None.',
                                 type=float,
                                 default=None)
    calibrationparser.add_argument('--polalign-region',
                                   help='For soltype polalign: DS9 region file; only the polarised model inside it is used. Combined with --polalign-radius when both are given. The default is None.',
                                   type=str,
                                   default=None)
    calibrationparser.add_argument('--polalign-rmmax',
                                   help='For soltype polalign: search range in rad/m^2 of the RM difference between data and model. The default is 10.',
                                   type=float,
                                   default=10.)
    calibrationparser.add_argument('--polalign-rmrate',
                                   help='For soltype polalign with more than one RM solution interval per observation: standard deviation in rad/m^2 per hour of the change of the RM between consecutive intervals (a random-walk prior). It keeps the RM of an interval from jumping to another maximum of its RM spectrum, such as a neighbouring lobe or the image of the instrumental leakage, and bridges intervals that are left out because something other than the model dominates them. Lower values smooth the RM over time; 0 fits every interval on its own. The default is 0.3.',
                                   type=float,
                                   default=0.3)
    calibrationparser.add_argument('--polalign-phimax',
                                   help='For soltype polalign: largest |Faraday depth| in rad/m^2 of the polarised sources the Q/U model represents. It sets the number of model channels: a source at this Faraday depth depolarises by 4%% within one model channel. The channel divisions are placed on boundaries between MS channels, so where the data have coarser channels every MS channel is a model channel. The default is 100.',
                                   type=float,
                                   default=100.)
    calibrationparser.add_argument('--polalign-groups',
                                   help="For soltype polalign: which MSs belong to one observation and share one angle offset psi0 (MSs split in time, for example per scan, or in frequency). 'auto': MSs with the same telescope, project, observer and schedule in their OBSERVATION table (and LOFAR observation ID) whose data are at most 6 hours apart. 'ms': every MS separately. Or a list with one label per MS, e.g. \"[0,0,0,1,1]\": MSs with the same label form a group. The RM is solved per solution interval of each MS; MSs of a group that cover the same time share it. The default is 'auto'.",
                                   type=str,
                                   default='auto')
    calibrationparser.add_argument('--polalign-psi0-solint',
                                   help="For soltype polalign: solution interval of the angle offset psi0, as minutes or with a unit ('60min', '1h'). Each group is split into intervals of about this length with equal amounts of data. None gives one psi0 per group. The default is None.",
                                   type=str,
                                   default=None)
    calibrationparser.add_argument('--polalign-channelsout',
                                   help='For soltype polalign: number of output channels of the Q/U model, instead of the number set by --polalign-phimax. The default is None.',
                                   type=int,
                                   default=None)
    calibrationparser.add_argument('--polalign-imsize',
                                   help='For soltype polalign: size in pixels of the Q/U model image, at the pixel scale of the Stokes I image. None sets it from the model radius (the model diameter plus a 25%% margin, at most --imsize); with only --polalign-region (no radius) it is --imsize. A size that does not cover the model radius cuts off the model. The default is None.',
                                   type=int,
                                   default=None)
    calibrationparser.add_argument('--auto-polalign',
                                   help='With --auto for MeerKAT direction-independent selfcal (not --bandpass): add soltype polalign (see --soltype-list) in the last two cycles, when every MS is a --meerkatcal output with a calibrated polarisation angle (MEERKATCAL_APPLIED lists the cross-hand phase table), in the sky frame, with four correlations. The RM solution interval is 10min for UHF and 20min for L-band; S-band data get one RM per MS and polalign only with more than one observation (see --polalign-groups). The first polalign cycle follows the number of cycles when --stop changes during the run (high dynamic range data, misc/stop requests). polalign is not added when the data already contain a polalign correction (keyword POLALIGN_APPLIED, written on MSs extracted with --remove-outside-center after a run with polalign and on MSs to which --preapplyH5-list applied solutions with polalign, or a --preapplyH5-list file of the run contains polalign solutions), or when the image (--imsize times --pixelscale) does not cover the polarised model radius (--polalign-radius-hpbw); giving --auto-polalign skips these two checks. --no-auto-polalign switches it off. The default (None) is on in that case and off otherwise.',
                                   default=None,
                                   action=argparse.BooleanOptionalAction)
    
    blsmoothparser = parser.add_argument_group("-------------------------BLSmooth Settings-------------------------")
    # BLsmooth settings
    blsmoothparser.add_argument("--iontimefactor",
                                help='BLsmooth ionfactor. The default is 0.01. Larger is more smoothing (see BLsmooth documentation).',
                                type=float,
                                default=0.01)
    blsmoothparser.add_argument("--ionfreqfactor",
                                help='BLsmooth tecfactor. The default is 1.0. Larger is more smoothing (see BLsmooth documentation).',
                                type=float,
                                default=1.0)
    blsmoothparser.add_argument("--blscalefactor",
                                help='BLsmooth blscalefactor. The default is 1.0 (see BLsmooth documentation).',
                                type=float,
                                default=1.0)
    blsmoothparser.add_argument('--blsmooth_chunking_size',
                                type=int,
                                help='Chunking size for blsmooth. Larger values are slower but save on memory, lower values are faster. The default is 8.',
                                default=8)

    flaggingparser = parser.add_argument_group("-------------------------Flagging Settings-------------------------")
    # Flagging options
    flaggingparser.add_argument('--doflagging',
                                help='Flag on complexgain solutions via rms outlier detection (True/False, default=True). The default is True (will be set to False if --forwidefield is set).',
                                type=ast.literal_eval,
                                default=True)
    flaggingparser.add_argument('--clipsolutions',
                                help='Flag amplitude solutions above --clipsolhigh and below  --clipsollow (will be set to False if --forwidefield is set).',
                                action='store_true')
    flaggingparser.add_argument('--clipsolhigh',
                                help='Flag amplitude solutions above this value, only done if --clipsolutions is set.',
                                default=1.5,
                                type=float)
    flaggingparser.add_argument('--clipsollow',
                                help='Flag amplitude solutions below this value, only done if --clipsolutions is set.',
                                default=0.667,
                                type=float)
    flaggingparser.add_argument('--flag-constant-interference',
                                help='Flag interference that is constant in time. It does not average out on baselines with u close to 0 and gives stripes in the image, also if it is weaker than the noise of one visibility. The residuals are averaged per baseline over blocks of a few minutes and 0.2 MHz, and blocks near u=0 that are much stronger than blocks at larger u with a similar baseline length are flagged. Nothing is flagged if strong blocks are not clearly more common near u=0. If interference is found, blocks near u=0 with too few data left for the comparison are flagged as well. For direction-independent calibration only. The default is False, but True for --auto with uGMRT data.',
                                action=argparse.BooleanOptionalAction,
                                default=None)
    flaggingparser.add_argument('--flag-constant-interference-selfcalcycle-list',
                                help='List of selfcal cycles in which --flag-constant-interference looks for interference, after the imaging. The model has to be good by then. With --compute-weightspectrum the search is done once more at the end, with the final weights. The default is [3,5].',
                                type=arg_as_list,
                                default=[3, 5])
    flaggingparser.add_argument('--flag-noisy-solutions',
                                help='Flag antennas, time ranges and frequency ranges in which the phase solutions are noise, and isolated solutions with mostly flagged solutions around them. This needs a phase solve with independent solutions in frequency (at least 10 solutions, set with --nchan-list, and no smoothness constraint); it is not done in cycles with a smoothness constraint. The data are flagged when the solutions are applied. For direction-independent solves only. The default is False, but True for --auto with uGMRT data.',
                                action=argparse.BooleanOptionalAction,
                                default=None)
    flaggingparser.add_argument('--flag-noisy-solutions-start',
                                help='Selfcal cycle at which --flag-noisy-solutions starts. In earlier cycles, in which the model is still poor, only antennas that give nothing but noise for at least several minutes are flagged. The default is 2.',
                                type=int,
                                default=2)
    flaggingparser.add_argument('--restoreflags',
                                help='Restore flagging column after each selfcal cycle, only relevant if --doflagging=True.',
                                action='store_true')
    flaggingparser.add_argument('--remove-flagged-from-startend',
                                help='Remove flagged time slots at the start and end of an observation. Do not use if you want to combine DD solutions later for widefield imaging.',
                                action='store_true')
    flaggingparser.add_argument('--flagslowamprms',
                                help='RMS outlier value to flag on slow amplitudes. The default is 7.0.',
                                default=7.0,
                                type=float)
    flaggingparser.add_argument('--flagslowphaserms',
                                help='RMS outlier value to flag on slow phases. The default 7.0.',
                                default=7.0,
                                type=float)
    flaggingparser.add_argument('--doflagslowphases',
                                help='If solution flagging is done also flag outliers phases in the slow phase solutions. The default is True.',
                                type=ast.literal_eval,
                                default=True)
    flaggingparser.add_argument('--flagsolutionsbeforeresetsolsall',
                                help='In case all solutions are reset via --resetsols-list carry out rms outlier solution flagging \
                                      before resetting the solutions. This can be useful for DI solves to find bad data but without \
                                      ever applying the solutions. In this way, the visibility data corresponding to the bad \
                                      solutions will be flagged, but the solution themselves will be reset afterwards.',
                                action='store_true')                                
    flaggingparser.add_argument('--flag-antenna-list',
                                help='List of antenna names to flag',
                                type=ast.literal_eval)


    # AOflagger settings
    add_bool_arg(flaggingparser, 'aoflagger', help='Run AOflagger on input data. With --auto for MeerKAT it is switched on by default (strategy defaultMeerKAT_StokesQUV.lua), except when all input MSs are --meerkatcal outputs, which were already flagged with that strategy after calibration. With --auto for the uGMRT it is switched on by default (strategy bandpass1GMRT_StokesI.lua), except when all input MSs are --gmrtcal outputs.', default=None, second_name='useaoflagger')
    add_bool_arg(flaggingparser, 'aoflaggerbeforeavg',
                                help='Flag with AOflagger before averaging. The default is True.',
                                default=True)
    add_bool_arg(flaggingparser, 'aoflagger-correcteddata', default=None, second_name='useaoflagger-correcteddata',
                                help='Run AOflagger on the CORRECTED_DATA column after calibration.')
    add_bool_arg(flaggingparser, 'aoflagger-residualdata', default=None, second_name='useaoflagger-residualdata',
                                help='Run AOflagger on the RESIDUAL_DATA column.')
    add_bool_arg(flaggingparser, 'aoflagger-afterbandpassapply', default=None, second_name='useaoflagger-afterbandpassapply',
                                help='Run AOflagger on DATA column after preapply bandpass solution.')
    flaggingparser.add_argument('--aoflagger-strategy', 
                                help='Use this strategy for AOflagger on DATA, default=None (means flag without a custom strategy). For custom-made strategies see: https://github.com/rvweeren/lofar_facet_selfcal/tree/main/facetselfcal/flagging_strategies',
                                default=None, type=str)
    flaggingparser.add_argument('--aoflagger-strategy-correcteddata',
                                help='Use this strategy for AOflagger on CORRECTED_DATA, default=None (means flag without a custom strategy). For custom-made strategies see: https://github.com/rvweeren/lofar_facet_selfcal/tree/main/facetselfcal/flagging_strategies',type=str)
    flaggingparser.add_argument("--aoflagger-correcteddata-selfcalcycle-list",
                                type=arg_as_list, default=[1], help="Select list of  selfcalcycle where --aoflagger-correcteddata is used. Only values larger than 1 are allowed in the list. The default is [1].")
    flaggingparser.add_argument('--aoflagger-strategy-residualdata',
                                help='Use this strategy for AOflagger on RESIDUAL_DATA, default=None (means flag without a custom strategy). For custom-made strategies see: https://github.com/rvweeren/lofar_facet_selfcal/tree/main/facetselfcal/flagging_strategies',type=str)
    flaggingparser.add_argument("--aoflagger-residualdata-selfcalcycle-list",
                                type=arg_as_list, default=[2], help="Select list of  selfcalcycle where --aoflagger-residualdata is used. Only values larger than 1 are allowed in the list. The default is [2].")
    flaggingparser.add_argument('--aoflagger-strategy-afterbandpassapply',
                                help='Use this strategy for AOflagger after applying the bandpass solutions, default=None (means flag without a custom strategy). For custom-made strategies see: https://github.com/rvweeren/lofar_facet_selfcal/tree/main/facetselfcal/flagging_strategies',type=str)
    add_bool_arg(flaggingparser, 'auto-flag-antennas', default=None,
                                help='Automatically flag antennas that show deviating amplitude solutions (for MeerKAT only; default=None).') 
    add_bool_arg(flaggingparser, 'flagtimesmeared', default=False,
                                help='Flag data that is severely time smeared (default=False). Warning: expert only.')
    add_bool_arg(flaggingparser, 'removeinternational', default=False,
                                help='Remove the international stations if present (default=False).')
    add_bool_arg(flaggingparser, 'removemostlyflaggedstations', default=None,
                                   help='Remove the stations that have a flagging percentage above --removemostlyflaggedstations-percentage (default=None).')
    flaggingparser.add_argument('--removemostlyflaggedstations-percentage',
                                help='If --removemostlyflaggedstations is set this determines the percentage above which stations are removed, default=85', type=float, default=85)

    startmodelparser = parser.add_argument_group(
        "-------------------------Starting model Settings-------------------------")
    # Startmodel
    startmodelparser.add_argument('--skymodel',
                                  help='Skymodel for first selfcalcycle. The default is None.',
                                  type=arg_as_str_or_list)
    startmodelparser.add_argument('--skymodelsource',
                                  help='Source name in skymodel. The default is None (means the skymodel only contains one source/patch).',
                                  type=str)
    startmodelparser.add_argument('--skymodelpointsource',
                                  help='If set, start from a point source in the phase center with the flux density given by this parameter. The default is None (means do not use this option).',
                                  type=arg_as_float_or_list,
                                  default=None)
    startmodelparser.add_argument('--wscleanskymodel',
                                  help='WSclean basename for model images (for a WSClean predict). The default is None.',
                                  type=arg_as_str_or_list,
                                  default=None)    
    startmodelparser.add_argument('--skymodelsetjy',
                                  help='3C48, 3C147, 3C138, 3C286 skymodels following the Perley-Butler 2017 flux density scale, based on the VLA clean-component model images that CASA setjy uses. Below 1.7 GHz also 3C196 and 3C380, on the same scale, with the source structure of the LOFAR models of LINC (for 3C380 adapted to uGMRT data at 650 MHz; only with --setjy-method=dp3). By default the model is predicted with DP3 (see --setjy-method). For 3C286 and 3C138 polarization information is also included: the polarization angle from Perley et al. 2026 (ApJS 283, 82), the polarization fraction of 3C286 from Hugo & Perley 2024 and of 3C138 from Perley et al. 2026. Skymodel is automatically selected based on the pointing center of the MS',
                                  action='store_true')
    startmodelparser.add_argument('--setjy-method',
                                  help='How --skymodelsetjy computes the model: "dp3" predicts the skymodels shipped in facetselfcal/data/setjy with DP3 (no CASA needed), "casa" runs CASA setjy. The default is "dp3".',
                                  type=str,
                                  choices=['dp3', 'casa'],
                                  default='dp3')
    startmodelparser.add_argument('--keepusingstartingskymodel',
                                  help='Keep using the initial skymodel for each selfcalcycle. Can be useful for bandpass calibration where some extra flagging rounds on CORRECTED_DATA are done. Relevant for --wscleanskymodel, --skymodelsetjy, --skymodel, --skymodelpointsource, --startfromtgss, --startfromgsm, --startfromimage, --startfromvlass', action='store_true')
    startmodelparser.add_argument('--startfromcorrecteddata',
                                  help='With --start=0, make the first image (selfcal cycle 0) from the CORRECTED_DATA column that is already in the MS instead of from DATA. The starting model then comes from an earlier calibration, for example from a previous run with --skipbackup. Only use it when that CORRECTED_DATA is known to be good. Not for --DDE. By default a fresh run (--start=0) removes an existing CORRECTED_DATA column and makes the first image from DATA.',
                                  action='store_true')
    
    startmodelparser.add_argument('--fix-model-frequencies',
                                  help='Force predict and imaging WSClean commands to divide on frequencies set by the WSClean skymodel',
                                  action='store_true')
    startmodelparser.add_argument('--predictskywithbeam',
                                  help='Predict the skymodel with the beam array factor.',
                                  action='store_true')
    startmodelparser.add_argument('--startfromtgss',
                                  help='Start from TGSS skymodel for positions (boxfile required).',
                                  action='store_true')
    startmodelparser.add_argument('--startfromvlass',
                                  help='Start from VLASS skymodel for ILT phase-up core data.',
                                  action='store_true')
    startmodelparser.add_argument('--startfromgsm',
                                  help='Start from LINC GSM skymodel.',
                                  action='store_true')
    startmodelparser.add_argument('--startfromsurveys',
                                  help='Start from a sky model made from the component catalogues of LoTSS DR3 (144 MHz) and RACS-low DR1 (888 MHz), which are downloaded for the field. Positions and source shapes come from LoTSS where it has coverage, with spectral indices from RACS (declinations below about +30 degrees). RACS alone is used outside LoTSS, and the GSM model (see --startfromgsm) if the surveys together do not cover the whole field of view or the servers cannot be reached. For the GMRT, MeerKAT, ASKAP and VLA the flux densities are multiplied by the primary beam.',
                                  action='store_true')
    startmodelparser.add_argument('--tgssfitsimage',
                                  help='Start TGSS fits image for model (if not provided use SkyView). The default is None.',
                                  type=str)
    startmodelparser.add_argument('--startfromimage',
                                  help='Start FITS image for model. The default is None.',
                                  action='store_true')


    # General options
    parser.add_argument('-b', '--boxfile',
                        help='DS9 box file. You need to provide a boxfile to use --startfromtgss. The default is None.',
                        type=str)
    parser.add_argument('--beamcor',
                        help='Correct the visibilities for the beam at the phase center; options: yes, no, or auto. This is a LOFAR-specific option. (Default is auto; auto means the LOFAR beam is taken out at the current phase center, with a tolerance of 10 arcsec.)',
                        type=str,
                        default='auto')
    parser.add_argument('--losotobeamcor-beamlib',
                        help="Beam library to use when not using DP3 for the beam correction. Possible input: 'stationresponse', 'lofarbeam' (identical and deprecated). The default is 'stationresponse'.",
                        type=str,
                        default='stationresponse')
    parser.add_argument('--docircular',
                        help='Convert linear to circular correlations.',
                        action='store_true')
    parser.add_argument('--dolinear',
                        help='Convert circular to linear correlations.',
                        action='store_true')
    parser.add_argument('--forwidefield',
                        help='Keep solutions such that they can be used for widefield imaging/screens.',
                        action='store_true')
    parser.add_argument('--remove-outside-center',
                        help='Subtract sources that are outside the central parts of the FoV. A square box is used at the phase center with sizes of 3.0, 2.0, and 1.5 deg for MeerKAT UHF, L, and S-band, respectively. To use a different size, set --remove-outside-center-box. In case of a --DDE solve, the solution closest to the box center is applied.',
                        action='store_true')
    parser.add_argument('--remove-outside-center-box', '--remove-outside-center-region',
                        help='User defined DS9 region file to subtract sources that are outside \
                        this part of the image, see also --remove-outside-center. If "keepall" is \
                        set then no subtract is done and everything is kept, this is mainly useful \
                        if you are already working on extracted data. If number is given a \
                        boxsize of this size (degr) will be used in the phase center. The option \
                        "auto" will determine the boxsize automatically based on the artifacts \
                        detected in last selfcal image the image. In case of a --DDE solve the \
                        solution closest to the center is applied (unless "keepall" is set). The \
                        region file must hold a single box, circle, ellipse, or polygon in fk5/icrs \
                        coordinates. The data are phase-shifted to the region center; for a \
                        polygon this is the center of its bounding box.',
                        type=str_or_float,
                        default=None)
    parser.add_argument('--remove-outside-center-auto-minboxsize',
                        help='Required minimum box size (degrees) when automatically determining the \
                        box size for --remove-outside-center-box="auto". Default is the FWHM of the \
                        primary beam for MeerKAT',
                        type=float,
                        default=None)
    parser.add_argument('--remove-outside-center-avgtimestep',
                        help='Timestep for averaging the MS after an extraction step (default=1, which means no time averaging).',
                        type=int,
                        default=1)                        
    parser.add_argument('--remove-outside-center-avgfreqstep',
                        help='Frequency step for averaging the MS after an extraction step (default=1, which means no frequency averaging).',
                        type=int,
                        default=1)
    parser.add_argument('--remove-outside-center-noddcor',
                        help='Do not applycal DD solutions from closest direction to the box center (if applicable).',
                        action='store_true')
    parser.add_argument('--remove-outside-center-predict-maxms',
                        help='Expert option. Maximum number of MSs in one WSClean predict of the --remove-outside-center step. With more MSs the predict is run several times, each on a group of at most this many MSs (with --DDE each group gets its own h5parms). Use this when WSClean crashes on a long list of MSs. Every group must cover all channel frequencies of the full list, otherwise WSClean would divide the channels differently per group. The MSs are therefore dealt out over the groups in turn, after sorting them by their channel frequencies, so MSs with the same channels (e.g. time chunks of one observation) go to different groups. This works as long as every set of channels occurs in at least as many MSs as there are groups; otherwise the run stops with an error. The default is None (one predict for all MSs).',
                        type=int,
                        default=None)
    parser.add_argument('--remove-outside-center-reuse-image',
                        help='Redo only the extract of --remove-outside-center with an image that was already made, for example with other averaging, box or --dysco-databitrate settings. Use it with --start=N --stop=N (N > 0): image N is not made again; its model images and the solutions of selfcal cycle N-1 (with which image N was made) are used for the subtraction. The default is False.',
                        type=ast.literal_eval,
                        default=False)
    parser.add_argument('--single-dual-speedup',
                        help='Speed up calibration and imaging if possible using datause=single/dual in DP3 and -scalar/diagonal-visibilities in WSClean. Requires a recent (mid July 2024) DP3 and WSClean versions. Default is True. Set to --single-dual-speedup=False to disable to speed-up',
                        type=ast.literal_eval,
                        default=True)
    parser.add_argument('--split-fieldname',
                        help='The FIELD name to split on. By default, the data are not split, but if you have multiple fields in your MS and want to split on those, you can set this to the name of the FIELD column entry that you want to split on. This is useful, for example, for MeerKAT L-band calibrator observations where there are often multiple fields (e.g. target, primary calibrator, and phase calibrator).',
                        type=str,
                        default=None)
    parser.add_argument('--dysco',
                        help='Use Dysco data compression. The default is True.',
                        type=ast.literal_eval,
                        default=True)
    parser.add_argument('--dysco-databitrate',
                        help='Dysco bitrate of the visibilities in every column facetselfcal writes with Dysco (2, 3, 4, 6, 8, 10, 12 or 16). The Dysco error grows with the visibility amplitude, so data dominated by a very bright source can need 12 or 16 bits, the more so after extra time/frequency averaging (which lowers the noise per visibility but not the amplitude). submods/dysco_ms.py analyse recommends a bitrate for an MS. The default is 10, as in DP3.',
                        type=int,
                        choices=[2, 3, 4, 6, 8, 10, 12, 16],
                        default=10)
    parser.add_argument('--metadata-compression',
                        help='Use MS metadata compression (flags, uvw coordinates, and antenna table). The default is True. Will be turned of always for non-LOFAR data.',
                        type=ast.literal_eval,
                        default=True)
    parser.add_argument('--compress-channel-images',
                        help='After every selfcal cycle, compress the per-channel images (<name>-NNNN-image.fits and -image-pb.fits, also of the core-subtracted WR-NNLS images) and the MFS beam images in fits_images/ with FITS tile compression, to <file>.fits.fz. The channel images are quantised (see --channel-image-quantize-level), the beam images are compressed losslessly. The MFS images and the model images are not changed. The compressed image is in the first FITS extension: astropy (fits.getdata) and ds9 read it directly, CASA and WSClean do not; funpack writes a plain FITS file again. The command compress_fits_images compresses the images of an existing run. The default is True.',
                        type=ast.literal_eval,
                        default=True)
    parser.add_argument('--channel-image-quantize-level',
                        help='Quantisation level q of --compress-channel-images: the pixel values are rounded (with dithering) to steps of the noise of an image row divided by q. The rms error is about noise/(q*sqrt(12)); relative to the image noise it is smaller, because that noise is estimated from pixel differences, which is below the image noise when the noise is correlated over the restoring beam. Higher values are more accurate and compress less (about one more bit per pixel for each doubling of q); 0 means lossless compression, which saves little on noise-like images. See submods/documentation/disk_space.md. The default is 4.',
                        type=float,
                        default=4.0)
    parser.add_argument('--compress-h5',
                        help='Compress the solution files in h5_solutions/ losslessly (HDF5 shuffle + gzip; files of at least 1 MB), right after the solutions of a cycle are merged and at the end of every cycle. DP3 (applycal, DDECal applycal and initial solutions), WSClean (-apply-facet-solutions), losoto and h5_merger read the compressed files. How much smaller the files get depends on the solutions: smooth or constant values compress well, noisy ones less. The default is True.',
                        type=ast.literal_eval,
                        default=True)
    parser.add_argument('--modelstoragemanager',
                        help='String input option for the compression of MODEL_DATA. The default is "auto". Other options are "sisco", "sisco_stokes_i", "sisco_diagonal" or "stokes_i"; option provided might be turned off automatically if the solve types do not allow for this type of compression. Set to "None" if you want to turn off MODEL_DATA compression entirely.',
                        type=str,
                        default='auto')
    parser.add_argument('--resetweights',
                        help='If you want to ignore weight_spectrum_solve.',
                        action='store_true')
    parser.add_argument('--start',
                        help='Start selfcal cycle at this iteration number, to restart an existing run in the same run directory (the preparation steps are skipped). After every cycle the command that continues the run is written to misc/restart_command.txt. See submods/documentation/run_control.md. The default is 0.',
                        default=0,
                        type=int)
    parser.add_argument('--stop',
                        help='Stop selfcal cycle at this iteration number. If the value is not set, it defaults to 10. The exception is for MeerKAT data where it defaults to 2, or 6 in case of a --DDE solve. On a restart (--start > 0) without --stop, the number of cycles of the earlier run is used (misc/restart_state.json). During a run, writing a number N to misc/stop in the run directory (or the --html-mirror directory) changes it to N at the end of the current cycle; an empty misc/stop stops the run after the current cycle. See submods/documentation/run_control.md.',
                        default=None,
                        type=int)
    parser.add_argument('--stopafterskysolve',
                        help='Stop calibration after solving against external skymodel.',
                        action='store_true')
    parser.add_argument('--stopafterpreapply',
                        help='Stop after preapply of solutions',
                        action='store_true')
    parser.add_argument('--bandpass',
                        help='Compute bandpass for MeerKAT or uGMRT primary calibrator observation. Stop calibration after solving against an external skymodel and then compute bandpass on merged solution file. Requires an external skymodel to be provided, or automatic selection via --skymodelsetjy (see the help for this option). For MeerKAT if no skymodel is provided or skymodelsetjy was not invoked, it will automatically select the ones for J0408-6545 and J1939-6342 provided by facetselfcal (both for UHF and L-band).',
                        action='store_true')
    parser.add_argument('--bandpass-stop',
                        help='Selfcalcycle after which to stop if --bandpass is used (default 0)', default=0, type=int)

    meerkatcalparser = parser.add_argument_group(
        "-------------------------MeerKAT calibrator-based calibration (1GC, --meerkatcal) Settings-------------------------")
    meerkatcalparser.add_argument('--meerkatcal',
                                  help='Calibrate MeerKAT data from the archive MS (all fields): feed swap, flagging, delay (treeMF), bandpass, leakage and polarisation angle (cross-hand phase) calibration, transfer to the target(s), parallactic angle and (optionally) ionospheric Faraday rotation correction. Writes calibrated target MSs (sky frame) for a facetselfcal run. Give one archive MS with all fields (the field roles can be overridden with --meerkatcal-bpcal, --meerkatcal-phasecal, --meerkatcal-polcal and --meerkatcal-targets), or already split MSs: the calibrator MSs with --meerkatcal-bpcal-ms, --meerkatcal-phasecal-ms and --meerkatcal-polcal-ms and the target MSs as input.',
                                  action='store_true')
    meerkatcalparser.add_argument('--meerkatcal-level', default='auto', type=str,
                                  choices=['auto', 'standard', 'leakage', 'full'],
                                  help="Calibration level: 'standard' (delay, bandpass, gains), 'leakage' (also leakage from the unpolarised bandpass calibrator), 'full' (also the polarisation angle) or 'auto' (the highest level the observed calibrators allow). The default is 'auto'.")
    meerkatcalparser.add_argument('--meerkatcal-angle', default='auto', type=str,
                                  choices=['auto', 'celestial', 'diode', 'nullv'],
                                  help="Source of the polarisation angle (cross-hand phase) calibration for level 'full': 'celestial' (3C286 or 3C138), 'diode' (noise diode autocorrelations), 'nullv' (Stokes V = 0 on a polarised field), or 'auto' (celestial if a polarisation calibrator was observed, else diode if noise diode data is found). The default is 'auto'.")
    meerkatcalparser.add_argument('--meerkatcal-bpcal', default=None, type=arg_as_list,
                                  help='Bandpass/flux calibrator field name(s), for example "[\'J1939-6342\']". By default from the scan intents and calibrator positions.')
    meerkatcalparser.add_argument('--meerkatcal-phasecal', default=None, type=arg_as_list,
                                  help='Phase (gain) calibrator field name(s). By default from the scan intents.')
    meerkatcalparser.add_argument('--meerkatcal-polcal', default=None, type=arg_as_list,
                                  help='Polarisation calibrator field name(s) (3C286 or 3C138). By default from the scan intents and calibrator positions.')
    meerkatcalparser.add_argument('--meerkatcal-targets', default=None, type=arg_as_list,
                                  help='Target field name(s). By default all fields with a TARGET scan intent.')
    meerkatcalparser.add_argument('--meerkatcal-bpcal-ms', default=None, type=arg_as_list,
                                  help='For already split input instead of the archive MS: the MS(s) with the bandpass/flux calibrator (J1939-6342 or J0408-6545), for example "[\'J0408-6545.ms\']". Every field in these MSs is used as a bandpass calibrator. The target MSs are given as input, the other calibrators with --meerkatcal-phasecal-ms and --meerkatcal-polcal-ms. A field may be spread over several MSs (for example one MS per scan) and an MS may contain several fields of the same role. All MSs must be raw data (feeds not swapped) of one observation, with the same channels and antennas. Required for split input; the field name options (--meerkatcal-bpcal etc.) cannot be used with it.')
    meerkatcalparser.add_argument('--meerkatcal-phasecal-ms', default=None, type=arg_as_list,
                                  help='For already split input: the MS(s) with the phase (gain) calibrator(s), see --meerkatcal-bpcal-ms.')
    meerkatcalparser.add_argument('--meerkatcal-polcal-ms', default=None, type=arg_as_list,
                                  help='For already split input: the MS(s) with the polarisation calibrator (3C286 or 3C138, matched by position), see --meerkatcal-bpcal-ms.')
    add_bool_arg(meerkatcalparser, 'meerkatcal-ionorm', default=False,
                 help='Correct ionospheric Faraday rotation (polarisation angle calibrator and targets) with spinifex, or with --meerkatcal-rmfile (giving that file switches the correction on). Off by default: in tests on MeerKAT data the time variation of the spinifex (IONEX map) RM over a night was not supported by the data and made the 3C286 polarisation angles worse. The default is False.')
    meerkatcalparser.add_argument('--meerkatcal-rmfile', default=None, type=str,
                                  help='Text file with the ionospheric rotation measure to use instead of spinifex (for example from ALBUS): columns MJD seconds, RM (rad/m^2), optionally a third column with the field name.')
    meerkatcalparser.add_argument('--meerkatcal-timeres', default=8., type=float,
                                  help='Time resolution (s) of the calibrated target MSs: the target scans are averaged in time by the integer factor closest to this resolution divided by the dump time (at least 1, so 8 s dumps are kept and 2 s dumps are averaged by 4). 0 keeps the native resolution. The default is 8.')
    meerkatcalparser.add_argument('--meerkatcal-nchan', default=2048, type=int,
                                  help='Maximum number of channels of the calibrated target MSs: the target scans are averaged in frequency by the smallest integer factor that gives at most this many channels (e.g. 32k and 4k to 2k). 0 keeps the native resolution. The default is 2048.')
    add_bool_arg(meerkatcalparser, 'meerkatcal-target-exactweights', default=False,
                 help='Keep the weights of the calibrated target MSs exact (uncompressed, separate per correlation). By default the target data and weights are Dysco compressed as facetselfcal writes its MSs, which stores one weight for all correlations and makes the MSs about half the size. The calibrator MSs always keep exact weights (the polarisation solves need them). The default is False.')
    add_bool_arg(meerkatcalparser, 'meerkatcal-target-concat', default=True,
                 help='Concatenate the calibrated scans of each target in time into one MS, targets/<target>_<date>_<band>.cal.ms (the per-scan MSs are removed). The MS has time gaps where other fields were observed; facetselfcal splits it at those gaps itself (see --timesplitbefore). With --no-meerkatcal-target-concat one MS per target scan is written instead, targets/<target>_<date>_<band>.scanNNN.cal.ms. A restart of a finished run in the same directory concatenates the per-scan MSs it wrote. The default is True.')
    add_bool_arg(meerkatcalparser, 'meerkatcal-weightgain', default=False,
                 help='WARNING: normally not to be used. Divide out a time-variable gain that is the same for all antennas, channels and polarisations, measured per dump from the archive weights (WEIGHT_SPECTRUM, which follows the raw system gain): G(t) = sqrt(w_ref / w(t)), applied to the data (divided by G) and the weights (multiplied by G^2) of all calibrator and target scans before any calibration, with w(t) the median weight of a dump after dividing out the channel shape of the weights and w_ref a reference level for the whole observation (so the flux scale still comes from the bandpass calibrator). Only for data with an array-wide gain problem, i.e. target amplitudes that jump or ramp by the same factor on all baselines within and between scans, which the per-scan calibrator solutions cannot follow. In normal data the weights also follow the system temperature (elevation, a bright calibrator in the beam), so the correction then adds gain errors of a few percent, different for calibrators and targets. It must be given from the start of a run (the prepare stage). The default is False.')
    meerkatcalparser.add_argument('--meerkatcal-calnchan', default=4096, type=int,
                                  help='Maximum number of channels of the calibrator scans: after flagging at the native resolution, the scans are averaged in frequency by the smallest integer factor that gives at most this many channels (e.g. 32k to 4k or 2k). 0 keeps the native resolution. The default is 4096.')
    meerkatcalparser.add_argument('--meerkatcal-rfimask', default='sdp', type=str, choices=['sdp', 'caracal', 'none'],
                                  help="Static RFI mask flagged before AOFlagger on baselines shorter than 1 km (not on autocorrelations): 'sdp' (the MeerKAT SDP pipeline static mask: GSM 935-960 MHz, GNSS 1146-1301 MHz, 1519-1608 MHz), 'caracal' (the more aggressive caracal L-band mask, about 40%% of L-band on those baselines, adding the aviation lines at 1030-1141 MHz, 1462-1492 MHz and Iridium) or 'none'. The band edges and the band-specific ranges are flagged on all baselines regardless. The default is 'sdp'.")
    meerkatcalparser.add_argument('--meerkatcal-flagcycles', default=2, type=int,
                                  help='Number of solve and flag cycles on the calibrators (the bandpass calibrator delays are solved in the first cycle only). The default is 2.')
    meerkatcalparser.add_argument('--meerkatcal-freqrange', default=None, type=arg_as_list,
                                  help='Lowest and highest frequency (MHz) of the calibrated target MSs, for example "[600,1040]". By default the range that --auto also uses: 595-1049 (UHF), 906-1655 (L), 1900-2500 (S0), 2046-2773 (S1), 2250-2950 (S2), 2450-3150 (S3) and 2650-3350 MHz (S4). Observations on different days then have the same range, and separate images of them the same output channels.')
    meerkatcalparser.add_argument('--meerkatcal-edgefraction', default=0.05, type=float,
                                  help='Fraction of the full MeerKAT band flagged at each edge. If the archive already removed channels at the band edges, they count as part of this fraction. The default is 0.05.')
    meerkatcalparser.add_argument('--meerkatcal-leakage-bandwidth', default=0., type=float,
                                  help='Bandwidth (MHz) per leakage (D) solution, rounded to whole channels. 0 gives one solution per channel. The default is 0.')
    meerkatcalparser.add_argument('--meerkatcal-xf-bandwidth', default=10., type=float,
                                  help="Bandwidth (MHz) per cross-hand phase (Xf) solution, rounded to whole channels. The solutions are interpolated linearly in frequency when applied. 0 gives one solution per channel. The default is 10.")
    meerkatcalparser.add_argument('--meerkatcal-xf-minfrac', default=None, type=float,
                                  help='Minimum rms fraction of the model polarisation of the polarisation calibrator in the feed-frame cross-hands (|U|/P, all scans together) for a cross-hand phase solution. Below it the model angle is so close to a zero of the feed-frame Stokes U that a model angle or ionospheric RM error flips the solution by 180 degrees (90 degrees in the polarisation angle), however bright the calibrator, so those solutions are flagged (see --meerkatcal-xf-interpolate). By default it depends on frequency: sin(2 delta) with delta = 1 deg + 0.5 rad/m^2 lambda^2 (a model error plus an ionospheric RM error), e.g. 0.25 at 650 MHz, 0.14 at 925 MHz, 0.08 at 1.4 GHz, 0.05 at 2.5 GHz. A value gives a fixed fraction at all frequencies. The default is None (frequency dependent).')
    meerkatcalparser.add_argument('--meerkatcal-diode-times', default=None, type=str,
                                  help="Noise diode-on time ranges for the diode polarisation angle calibration (--meerkatcal-angle diode), instead of finding them in the autocorrelations of the calibrator scans: comma-separated 'start~end' in UTC (YYYY/MM/DD/HH:MM:SS, as CASA, or ISO YYYY-MM-DDTHH:MM:SS) or in MS TIME (MJD seconds), for all antennas. The time ranges can be read from the archive metadata with katdal (sensor <antenna>_dig_<band>_band_noise_diode). By default the diode-on dumps are found automatically.")
    meerkatcalparser.add_argument('--meerkatcal-diode-minjump', default=0.01, type=float,
                                  help='Minimum increase of the autocorrelation coherence |XY|/sqrt(XX YY) (median over the channels) of a dump above the diode-off level of its antenna for the automatic noise diode detection. The default is 0.01.')
    add_bool_arg(meerkatcalparser, 'meerkatcal-diode-skyspline', default=True,
                 help='Correct the noise diode cross-hand phase to the sky with the per-band diode-to-sky spline of the MeerKAT SDP calibration pipeline (katsdpcal bcross_sky). Without it the cross-hand phase is that of the diode signal path. The default is True.')
    add_bool_arg(meerkatcalparser, 'meerkatcal-xf-interpolate', default=True,
                 help='Replace flagged cross-hand phase solutions (not constrained by the model, or outliers from the smooth frequency dependence) by a linear interpolation in frequency of the good solutions on both sides, instead of flagging the data there. The default is True.')
    add_bool_arg(meerkatcalparser, 'meerkatcal-phasecal-selfcal', default=True,
                 help='Build the phase calibrator model with a short facetselfcal DI run. If False a point source at the phase centre is used. The default is True.')
    meerkatcalparser.add_argument('--meerkatcal-phasecal-nchan', default=1024, type=int,
                                  help='Frequency resolution of the data imaged by the facetselfcal run that builds the phase calibrator model (--meerkatcal-phasecal-selfcal), as a number of channels over the full nominal band (UHF 544 MHz, L 856 MHz, S 875 MHz): the scans are averaged in frequency to about that channel width, e.g. 4x for 4k data and 2x for the 2k archive product with 1024, also when the archive trimmed the band edges (a Stokes I model; a few times faster imaging than at 4k channels, with small bandwidth smearing). The gain solves use the scans at the calibrator resolution (--meerkatcal-calnchan). 0 keeps that resolution. The default is 1024.')
    meerkatcalparser.add_argument('--meerkatcal-stopafter', default=None, type=str,
                                  choices=['discover', 'prepare', 'bandpass', 'leakage', 'phasecal', 'polangle', 'polcheck', 'targets'],
                                  help="Stop after this stage: 'discover', 'prepare', 'bandpass', 'leakage', 'phasecal', 'polangle', 'polcheck' or 'targets'. Finished stages are skipped when the run is restarted in the same directory.")

    vlacalparser = parser.add_argument_group(
        "-------------------------Historical VLA calibrator-based calibration (1GC, --vlacal) Settings-------------------------")
    vlacalparser.add_argument('--vlacal',
                              help='Calibrate historical (pre-2010, VA antennas) VLA data from the MS that CASA importvla makes of the archive files (all fields and spectral windows): quack, flagging, VLA gain curve, flux scale and bandpass (Perley-Butler 2017), phase calibrator gains, transfer to the target(s) and parallactic angle correction; optionally (--vlacal-level) leakage with the calibrator polarisation (D+QU) and the polarisation angle (R-L phase) on 3C286/3C138. Writes one calibrated MS (sky frame, no Dysco compression) per target and spectral window, targets/<target>_<date>_<band>_spwN.ms, for a facetselfcal run. L, C and X band.',
                              action='store_true')
    vlacalparser.add_argument('--vlacal-level', default='none', type=str, choices=['none', 'auto', 'leakage', 'full'],
                              help="Calibration level: 'none' (gains and flux scale only, no polarisation calibration), 'leakage' (also the leakage), 'full' (also the polarisation angle) or 'auto' (the highest level the observed calibrators allow). The default is 'none': polarisation calibration only when asked for, even if suitable calibrators were observed.")
    vlacalparser.add_argument('--vlacal-band', default=None, type=str, choices=['L', 'C', 'X'],
                              help='Band to calibrate. Needed for band-switching observations (spectral windows in more than one band): run each band in its own directory. By default the only band in the MS.')
    vlacalparser.add_argument('--vlacal-fluxcal', default=None, type=arg_as_list,
                              help='Flux density (and bandpass) calibrator field name(s), for example "[\'0137+331\']". By default the fields at the position of 3C48, 3C138, 3C147 or 3C286.')
    vlacalparser.add_argument('--vlacal-phasecal', default=None, type=arg_as_list,
                              help='Phase (gain) calibrator field name(s). By default all other fields with a VLA calibrator code (FIELD CODE not blank). Each target gets the phase calibrator nearest on the sky.')
    vlacalparser.add_argument('--vlacal-polcal', default=None, type=arg_as_list,
                              help='Polarisation angle calibrator field name(s) (3C286, or 3C138 at L-band). By default from the calibrator positions.')
    vlacalparser.add_argument('--vlacal-leakcal', default=None, type=arg_as_list,
                              help='Leakage calibrator field name(s). By default the unpolarised calibrators (3C84, OQ208, 3C147 at L-band) and the phase calibrators observed over at least --vlacal-min-parang of parallactic angle. The polarisation of a field is solved with the leakage unless it is one of the unpolarised calibrators.')
    vlacalparser.add_argument('--vlacal-targets', default=None, type=arg_as_list,
                              help='Target field name(s). By default all fields with a blank VLA calibrator code.')
    vlacalparser.add_argument('--vlacal-quack', default=10., type=float,
                              help='Seconds flagged at the start of every scan. The default is 10.')
    add_bool_arg(vlacalparser, 'vlacal-gaincurve', default=True,
                 help='Correct the elevation dependence of the antenna gains with the VLA gain curves (the CASA ones). The default is True.')
    add_bool_arg(vlacalparser, 'vlacal-flag-mixed-baselines', default=True,
                 help='In EVLA-transition data (VA and EA antennas) flag the VLA-EVLA baselines, which have closure errors in continuum mode. The default is True.')
    vlacalparser.add_argument('--vlacal-min-parang', default=60., type=float,
                              help='Minimum parallactic angle range (deg) of a polarised (or unknown) leakage calibrator, to separate its polarisation from the leakage. The default is 60.')
    vlacalparser.add_argument('--vlacal-leakage-nchan', default=1, type=int,
                              help='Channels per leakage solution (0: one per spectral window). The default is 1.')
    vlacalparser.add_argument('--vlacal-flagcycles', default=2, type=int,
                              help='Number of solve and flag cycles on the calibrators. The default is 2.')
    vlacalparser.add_argument('--vlacal-timeres', default=0., type=float,
                              help='Time resolution (s) of the calibrated target MSs (integer averaging factor closest to this resolution divided by the integration time). 0 keeps the native resolution. The default is 0.')
    vlacalparser.add_argument('--vlacal-target-clip', default=6., type=float,
                              help='Outlier threshold (robust standard deviations) for flagging the target scans on Stokes V and the cross-hands. The default is 6.')
    add_bool_arg(vlacalparser, 'vlacal-phasecal-selfcal', default=True,
                 help='Build the phase calibrator model with a short facetselfcal DI run. If False a point source at the phase centre is used. The default is True.')
    vlacalparser.add_argument('--vlacal-stopafter', default=None, type=str,
                              help="Stop after this stage: 'discover', 'prepare', 'fluxcal', 'phasecal', 'leakage', 'polangle', 'polcheck' or 'targets'. Finished stages are skipped when the run is restarted in the same directory.")

    gmrtcalparser = parser.add_argument_group(
        "-------------------------uGMRT calibrator-based calibration (--gmrtcal) Settings-------------------------")
    gmrtcalparser.add_argument('--gmrtcal',
                               help='Calibrate a multi-source uGMRT Measurement Set (all fields in one MS, as made by CASA importgmrt), parallel hands only. Under development: the discovery of the band and the field roles (printed, and written to misc/gmrtcal_discovery.json), the preparation of the flux calibrator scans (in cal/), the bandpass and flux scale (h5_solutions/gmrtcal_bandpass.h5), the gains of the phase calibrators (only with --gmrtcal-transfer) and the calibrated targets (one MS per target, targets/<target>_<date>_band<N>.ms, Dysco compressed unless --dysco=False, with the bitrate of --dysco-databitrate) are available. The input MS is not modified. Data of the wide-band backend (GWB) and of the narrow-band backend (GSB, 33 MHz bandwidth) can be used. Data from before the upgrade of the GMRT were not tested.',
                               action='store_true')
    gmrtcalparser.add_argument('--gmrtcal-fluxcal', default=None, type=arg_as_list,
                               help='Flux density (and bandpass) calibrator field name(s), for example "[\'3C48\',\'3C147\']". By default the fields at the position of 3C48, 3C138, 3C147, 3C196, 3C286 or 3C380. The model of 3C196 has the source structure at 150 MHz, and that of 3C380 the structure at 150 and 650 MHz: they are less accurate at other frequencies on baselines that resolve the source, so prefer the other calibrators if there is a choice.')
    gmrtcalparser.add_argument('--gmrtcal-phasecal', default=None, type=arg_as_list,
                               help='Phase calibrator field name(s). By default the other fields at the position of a source in the VLA calibrator list that were observed in short visits (median at most 17 minutes); with longer visits such a source is a target.')
    gmrtcalparser.add_argument('--gmrtcal-targets', default=None, type=arg_as_list,
                               help='Target field name(s). By default all fields that are not a calibrator.')
    gmrtcalparser.add_argument('--gmrtcal-freqrange', default=None, type=arg_as_list,
                               help='Lowest and highest frequency (MHz) to use, for example "[310,480]". By default 307.4-482.4 MHz in band 3 and 558.0-723.6 MHz in band 4, so that observations on different days have the same range. If the flux calibrator amplitudes are too low in a part of it, and in the other bands, the range where they are not too low compared with the rest of the band.')
    gmrtcalparser.add_argument('--gmrtcal-flag-antennas', default=None, type=arg_as_list,
                               help='Antennas to flag in all fields, for example "[\'E04\',\'W03\']". Antennas without signal on a flux calibrator are found and flagged automatically, per scan.')
    gmrtcalparser.add_argument('--gmrtcal-quack', default=10., type=float,
                               help='Seconds to flag at the start of every scan (rounded up to whole time slots). The default is 10.')
    gmrtcalparser.add_argument('--gmrtcal-chanwidth', default=None, type=float,
                               help='Maximum channel width (kHz) of the calibrated target MSs. After the calibration and the flagging, the targets are averaged in frequency by the largest integer factor that does not give wider channels than this. Channels that are wider already are not changed. 0 keeps the channels of the input MS. By default 98 in bands 2 and 3, and 196 in bands 4 and 5, where wide channels smear sources far from the pointing centre less.')
    gmrtcalparser.add_argument('--gmrtcal-transfer', default='none', type=str, choices=['none', 'amplitude', 'full'],
                               help='Phase calibrator gains that are applied to the targets, in addition to the bandpass and the flux scale. none (the default): no gains, the phase calibrators are not used. amplitude: the change of the gain amplitude of each antenna and polarisation since the flux calibrator scans. full: also the phases and delays. The gains are solved per scan against a point source, the flux density of the phase calibrator follows from the flux calibrators, and the gains are interpolated in time. Each target uses the nearest phase calibrator on the sky.')
    gmrtcalparser.add_argument('--gmrtcal-stopafter', default=None, type=str, choices=['discover', 'prepare', 'fluxcal', 'phasecal'],
                               help='Stop after this stage. With phasecal the gains of the phase calibrators are also solved if --gmrtcal-transfer is none, so that they can be inspected first (plots/gmrtcal_transfer_*.png).')

    add_bool_arg(parser, 'timesplitbefore', default=None,
                 help='Split the MS in time when the time axis is not contiguous. If this option is not set, facetselfcal splits the MS only if the gaps are more than a third of the total time from start to end; otherwise the gaps are filled with flagged data. A few large gaps in a long observation are therefore filled. This is mainly useful for MeerKAT, uGMRT, and (E)VLA observations. --no-timesplitbefore cannot be combined with --skipbackup for non-LOFAR MSs with an irregular time axis.')
    parser.add_argument('--noarchive',
                        help='Do not archive the data.',
                        action='store_true')
    parser.add_argument('--skipbackup',
                        help='Work directly on the input MS instead of on a copy. By default facetselfcal first copies the input MS with DP3 to <ms>.copy in the working directory and works on that copy, so the original MS is left intact. With --skipbackup the input MS itself is changed: facetselfcal writes CORRECTED_DATA, MODEL_DATA and other columns into it, and some options (for example --preapplyH5-list and --blcal-cycles) also change its DATA column.',
                        action='store_true')
    parser.add_argument('--tmpdir', type=str, default=None,
                        help='Directory for the working MSs and WSClean temporary files.')
    parser.add_argument('--skip-solution-plotting', action='store_true',
                 help='Skip creating solution plots of the solutions with losoto')
    parser.add_argument('--skip-Ateam-plotting', action='store_true', 
                    help='Skip creating A-team distance plots')
    parser.add_argument('--skip-time-coverage-plotting', action='store_true',
                    help='Skip creating time coverage plots')
    parser.add_argument('--skip-UV-coverage-plotting',
                        dest='skip_uv_coverage_plotting',
                        help='Skip creating UV-coverage plots for input measurement sets.',
                        action='store_true')
    parser.add_argument('--keepmodelcolumns',
                        help='Leave the MODEL_DATA-type columns, and the WR-NNLS scratch columns WRNNLS_DATA and RESIDUAL_DATA (RESIDUAL_DATA is always kept with --createresidualdatacolumn), in the MS. By default these are removed at the end of the run to save disk space; WR-NNLS makes its columns again when they are needed, also after a restart with --start.',
                        action='store_true')
    parser.add_argument('--createresidualdatacolumn',
                        help='Create a RESIDUAL_DATA column in the MS at the last selfcal cycle.',
                        action='store_true')
    parser.add_argument('--compute-weightspectrum',
                        help='Set the WEIGHT_SPECTRUM column in the MS based on the measured variances in RESIDUAL_DATA. Mainly useful for uGMRT observations. This is done once, after the last selfcal cycle, with an extra image made with the final solutions. Switched on by --auto for uGMRT DI selfcal. Note: it is important that the visibility units are in Jy for this to work properly.',
                        action='store_true')                        
    parser.add_argument('--phasediff_only',
                        help='For finding only the phase difference, we want to stop after calibrating and before imaging',
                        action='store_true')
    parser.add_argument('--configpath',
                        help='Path to user config file which will overwrite command line arguments. A switch without a value on the command line, such as --docircular, is set with docircular = True in the config file; any other value (such as False) is refused when the option has no off-switch, leave the line out to keep the option off. To change settings during a run, write them in the same format to misc/update_settings in the run directory: at the end of the cycle the run continues in a new process with the changed settings, which are written to misc/config_cycleNNN.txt. See submods/documentation/run_control.md.',
                        default='facetselfcal_config.txt',
                        type=str)
    parser.add_argument('--auto',
                        help='Trigger fully automated processing for HBA extracted datasets, HBA long baseline facet-calibrators, MeerKAT L-band DI/DD, MeerKAT UHF-band DI/DD, and uGMRT DI (the next step after --gmrtcal). For DD --auto-directions functionality is used. For MeerKAT DI selfcal of --meerkatcal outputs with a calibrated polarisation angle, polalign is added in the last two cycles (see --auto-polalign). For uGMRT DI selfcal, options given on the command line win over the automatic settings; for --gmrtcal outputs the steps that --gmrtcal did are left out (fixed list of bad frequency ranges, first AOFlagger pass), and the weights are set at the end (--compute-weightspectrum).',
                        action='store_true')
    parser.add_argument('--auto-directions',
                        help='Automatically determine directions for DD solves (under development).',
                        action='store_true')
    reportparser = parser.add_argument_group("HTML report viewer")
    reportparser.add_argument('--serve-html',
                              help='Serve the read-only HTML report on 127.0.0.1 while this run is active.',
                              action='store_true')
    reportparser.add_argument('--serve-html-port',
                              help='Local port for --serve-html (default: 8000).',
                              type=_tcp_port,
                              default=8000)
    reportparser.add_argument('--html-mirror',
                              help='Directory that receives a copy of the HTML report, with the plots it shows and the '
                                   'live resource usage, at every report refresh. Use a directory on a shared filesystem '
                                   'to follow a run from another node, e.g. a cluster job whose run directory is on '
                                   'node-local disk: open <directory>/html_overview/index.html there. FITS images, '
                                   'h5parms and measurement sets are not copied. The directory is created if it does '
                                   'not exist. Each run needs its own directory, e.g. /shared/reports/<run name>: a '
                                   'directory that holds the report of another run, or other files, is refused at '
                                   'startup. A restart (--start) of the same run can use the same directory, also on '
                                   'another host. See submods/documentation/html_report_remote.md. Default: no mirror.',
                              type=str,
                              default=None)
    parser.add_argument('--delaycal',
                        help='Trigger settings suitable for ILT delay calibration, HBA-ILT only - still under construction.',
                        action='store_true')
    parser.add_argument('--targetcalILT',
                        help="Type of automated target calibration for HBA international baseline data when --auto is used. Options are: 'tec', 'tecandphase', 'scalarphase'. The default is 'scalarphase'.",
                        default='scalarphase',
                        type=str)
    parser.add_argument('--stack',
                        help='Stacking of visibility data for multiple sources to increase S/N. Solve on stacked MSs that have the same time axis and imaging all MSs with the same phase center together - still under construction.',
                        action='store_true')
    parser.add_argument('--testing',
                        help='Skip MS validation for code testing.',
                        action='store_true')
    parser.add_argument('ms', nargs='+', help='msfile(s)')

    return parser


def add_bool_arg(parser, name, help, default=None, second_name=None):
    """
    Add mutually exclusive positive and negative boolean options to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to which the options are added.
    name : str
        Primary option name without leading dashes.
    help : str
        Help text for the positive option.
    default : bool, optional
        Default value for the parsed option.
    second_name : str, optional
        Alias without leading dashes.
    """
    group = parser.add_mutually_exclusive_group(required=False)
    if second_name is not None:
        group.add_argument('--' + name, '--' + second_name, dest=name.replace('-', '_'), action='store_true', help=help)
    else:
        group.add_argument('--' + name, dest=name.replace('-', '_'), action='store_true', help=help)
    group.add_argument('--no-' + name, dest=name.replace('-', '_'), action='store_false', help='Disable/set to False ' + name)
    parser.set_defaults(**{name.replace('-', '_'):default})


def add_per_solve_bool_arg(parser, name, help, default=None):
    """
    A boolean option that can also be set per --soltype-list entry: --name (True), --no-name
    (False), or --name=[True,False,...]. The value option is added after --no-name, so that it is
    the action of the option's dest (config files and settings updates check values against it).
    """
    dest = name.replace('-', '_')
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument('--no-' + name, dest=dest, action='store_false', help='Disable/set to False ' + name)
    group.add_argument('--' + name, dest=dest, nargs='?', const=True, type=per_solve_bool,
                       metavar='LIST', help=help)
    parser.set_defaults(**{dest: default})


def _per_solve(convert, s, name):
    """A single value, or a list (a Python list in text) with None allowed per entry."""
    if isinstance(s, str) and s.strip().startswith('['):
        try:
            v = ast.literal_eval(s.strip())
        except (ValueError, SyntaxError):
            raise argparse.ArgumentTypeError('"{}" is not a list'.format(s))
        if not isinstance(v, list):
            raise argparse.ArgumentTypeError('"{}" is not a list'.format(s))
        try:
            return [None if x is None else convert(x) for x in v]
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError('"{}" is not a list of {}'.format(s, name))
    try:
        return convert(s)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('"{}" is not {} or a list'.format(s, name))


def _as_float(x):
    if isinstance(x, str) and x.strip().lower() == 'none':
        return None
    if isinstance(x, bool):
        raise ValueError(x)
    return float(x)


def _as_int(x):
    if isinstance(x, bool) or float(x) != int(float(x)):
        raise ValueError(x)
    return int(float(x))


def _as_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, str) and x.strip().lower() in ('true', 'false'):
        return x.strip().lower() == 'true'
    raise ValueError(x)


def per_solve_float(s):
    """A number (or None), or a list with one per --soltype-list entry."""
    return _per_solve(_as_float, s, 'a number')


def per_solve_int(s):
    """A whole number, or a list with one per --soltype-list entry."""
    return _per_solve(_as_int, s, 'a whole number')


def per_solve_str(s):
    """Text, or a list with one per --soltype-list entry."""
    return _per_solve(str, s, 'text')


def per_solve_bool(s):
    """True/False, or a list with one per --soltype-list entry."""
    return _per_solve(_as_bool, s, 'True/False')


def _tcp_port(value):
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def arg_as_list(s):
    """
    Parse a string containing a Python list and reject other values.

    Parameters
    ----------
    s : str
        String representation of a list.

    Returns
    -------
    list
        Parsed list.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not a list.
    """
    v = ast.literal_eval(s)
    if type(v) is not list:
        raise argparse.ArgumentTypeError("Argument \"%s\" is not a list" % (s))
    return v


def arg_as_str_or_list(s):
    """
    Parse a string as either a plain string or a list.

    Parameters
    ----------
    s : str
        String value or string representation of a list.

    Returns
    -------
    str or list
        Parsed string or list.

    Raises
    ------
    argparse.ArgumentTypeError
        If a bracketed value is not a list.
    """
    if "[" not in s and "]" not in s:
        return str(s)

    v = ast.literal_eval(s)
    if isinstance(v, list):
        return v

    raise argparse.ArgumentTypeError(f'Argument "{s}" is not a string or list')


def arg_as_float_or_list(s):
    """
    Parse a string as either a floating-point value or a list.

    Parameters
    ----------
    s : str
        String representation of a float or list.

    Returns
    -------
    float or list
        Parsed float or list.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is neither a float nor a list.
    """
    try:
        return float(s)
    except ValueError:
        v = ast.literal_eval(s)
        if isinstance(v, list):
            return v
        raise argparse.ArgumentTypeError(f'Argument "{s}" is not a float or list')


def str_or_int(arg):
    """
    Parse an argument as an integer, falling back to a string.

    Parameters
    ----------
    arg : str
        Value to parse.

    Returns
    -------
    int or str
        Parsed integer or original string.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is neither an integer nor a string.
    """
    try:
        return int(arg)  # try convert to int
    except ValueError:
        pass
    if isinstance(arg, str):
        return arg
    raise argparse.ArgumentTypeError("Input must be an int or string")


def str_or_float(arg):
    """
    Parse an argument as a float, falling back to a string.

    Parameters
    ----------
    arg : str
        Value to parse.

    Returns
    -------
    float or str
        Parsed float or original string.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is neither a float nor a string.
    """
    try:
        return float(arg)  # try convert to float
    except ValueError:
        pass
    if isinstance(arg, str):
        return arg
    raise argparse.ArgumentTypeError("Input must be a float or string")


def int_or_intlist(argin):
    """
    Parse an argument as an integer or a list of integers.

    Parameters
    ----------
    argin : str or int
        String representation of an integer or a list of integers.

    Returns
    -------
    int or list of int
        Parsed value.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not an integer or a list of integers.
    """
    if isinstance(argin, int):
        return argin
    try:
        arg = ast.literal_eval(str(argin))
    except (ValueError, SyntaxError):
        raise argparse.ArgumentTypeError("Argument \"%s\" is not an integer or a list of integers" % (argin))
    if isinstance(arg, int) and not isinstance(arg, bool):
        return arg
    if isinstance(arg, list) and len(arg) > 0 and all(isinstance(item, int) and not isinstance(item, bool) for item in arg):
        return arg
    raise argparse.ArgumentTypeError("Argument \"%s\" is not an integer or a list of integers" % (argin))


def floatlist_or_float(argin):
    """
    Parse an argument as a float or a list of numeric values.

    Parameters
    ----------
    argin : str or None
        String representation of a float or numeric list.

    Returns
    -------
    float, list, or None
        Parsed value.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not a float or numeric list.
    """
    if argin is None:
        return argin
    try:
        return float(argin)  # try convert to float
    except ValueError:
        pass

    arg = ast.literal_eval(argin)

    if type(arg) is not list:
        raise argparse.ArgumentTypeError("Argument \"%s\" is not a list" % (argin))

    # check for float list
    if all([(isinstance(item, float) or isinstance(item, int)) for item in arg]):
        return arg
    else:
        raise argparse.ArgumentTypeError("This needs to be a float or list of floats")


def uvcut_value(argin):
    """
    Parse a uv-cut of the solves: a float, or a list with one value (a number or None) per solve.

    Parameters
    ----------
    argin : str or None
        String representation of a float or a list of numbers and None.

    Returns
    -------
    float, list, or None
        Parsed value.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not a float or such a list.
    """
    if argin is None:
        return argin
    try:
        return float(argin)
    except ValueError:
        pass
    try:
        arg = ast.literal_eval(argin)
    except (ValueError, SyntaxError):
        raise argparse.ArgumentTypeError("Argument \"%s\" is not a number or a list" % (argin))
    if type(arg) is not list or not all(item is None or (isinstance(item, (int, float)) and not isinstance(item, bool))
                                        for item in arg):
        raise argparse.ArgumentTypeError("Argument \"%s\" needs to be a number or a list of numbers and None" % (argin))
    return arg


def check_strlist_or_intlist(argin):
    """
    Check a list of positive integers or formatted time strings.

    Parameters
    ----------
    argin : str
        String representation of the list to check.

    Returns
    -------
    list
        Parsed list of positive integers or formatted time strings.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not a valid list.
    """

    # check if input is a list and make proper list format
    arg = ast.literal_eval(argin)
    if type(arg) is not list:
        raise argparse.ArgumentTypeError("Argument \"%s\" is not a list" % (argin))
    if not arg:
        raise argparse.ArgumentTypeError("solint_list cannot be empty")

    # check for integer list
    if all([isinstance(item, int) for item in arg]):
        if np.min(arg) < 1:
            raise argparse.ArgumentTypeError("solint_list cannot contain values smaller than 1")
        else:
            return arg
    # so not an integer list, so now check for string list
    if all([isinstance(item, str) for item in arg]):
        # check if string contains numbers
        for item2 in arg:
            if not any([ch.isdigit() for ch in item2]):
                raise argparse.ArgumentTypeError("solint_list needs to contain some number characters, not only units")
            # check in the number in there is smaller than 1
            # print(re.findall(r'[+-]?\d+(?:\.\d+)?',item2)[0])
            if float(re.findall(r'[+-]?\d+(?:\.\d+)?', item2)[0]) <= 0.0:
                raise argparse.ArgumentTypeError("numbers in solint_list cannot be smaller than zero")
            # check if string contains proper time formatting
            if ('hr' in item2) or ('min' in item2) or ('sec' in item2) or ('h' in item2) or ('m' in item2) or (
                    's' in item2) or ('hour' in item2) or ('minute' in item2) or ('second' in item2):
                pass
            else:
                raise argparse.ArgumentTypeError(
                    "solint_list needs to have proper time formatting (h(r), m(in), s(ec))")
        return arg
    else:
        raise argparse.ArgumentTypeError(
            "solint_list must be a list of positive integers or a list of properly formatted strings")
