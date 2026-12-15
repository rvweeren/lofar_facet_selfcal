"""
Polarisation-angle alignment (soltype 'polalign') in a facetselfcal run: polarised model, solve and
common gauge over all Measurement Sets.

One polalign solve does, for all MSs together:

0. Groups: the MSs of one observation (split in time or frequency) form a group, which shares psi0
   (observation_groups).
1. Q/U model: WSClean image in Stokes Q and U on a channel grid shared by all MSs (channels equally
   spaced in lambda^2 over the frequency range of all MSs). The first polalign cycle images one group
   (that of the --polalign-reference MS, or of the first MS), later cycles image all MSs together, from the
   column that the Stokes I imaging uses (calibrated with the solutions of the previous cycle,
   polalign included).
2. Off-axis exclusion: model pixels outside a radius from the phase centre, or outside a DS9 region,
   are set to zero, as are non-finite pixels (output channels without data). Zero Stokes I and V model
   images are written next to the Q and U ones.
3. Per MS: WSClean -predict -pol iquv into a scratch column, corrupted with the solutions solved
   earlier in the same cycle (as DDECal sees MODEL_DATA), then the PolAlign DP3 step (polalign.py)
   on DATA, which accumulates the sums of the fit.
4. Fit of psi0 + RM(t) lambda^2 per group (polalign_fit.py): psi0 per group (or per psi0 interval),
   RM per solution interval of each MS (shared by MSs of the group that cover the same time); the
   common gauge over all groups (weighted mean, or the group of a reference MS), and one h5parm per
   MS: rotation000 for linear feeds, phase000 (RR = +beta, LL = -beta) for circular feeds.
"""
import ast
import glob
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from casacore.tables import table

from submods.polalign_fit import C_LIGHT, align_and_write, mean_rm, parameter_maps

MODEL_COLUMN = 'MODEL_POLALIGN'  # scratch column of the polarised model (not matched by MODEL_DATA*)
# default largest |Faraday depth| (rad/m^2) of the polarised sources the model channels represent
PHIMAX_MODEL = 100.
# phimax * (lambda^2 width of a model channel): 0.5 rad depolarises a source at phimax by 4% within a
# model channel; the fitted rotation is not biased by the channel width
PHI_DLAM2 = 0.5
# default model radius in units of the primary-beam HPBW (half-power beam width)
DEFAULT_RADIUS_HPBW = 0.3
# most multiscale scales in the Q/U model
MULTISCALE_MAXSCALES = 4
# automatic groups: MSs with the same observation metadata belong to one observation unless their data
# are further apart in time than this (seconds)
GROUP_MAXGAP = 6 * 3600.
# Q/U model image: width over the model diameter, and smallest size (pixels)
MODEL_IMSIZE_MARGIN = 1.25
MODEL_IMSIZE_MIN = 256
# main-table keyword of an MS whose DATA contain a polalign correction, and the root attribute of an
# h5parm that contains polalign solutions
APPLIED_KEYWORD = 'POLALIGN_APPLIED'
H5_ATTRIBUTE = 'polalign'
# --auto (MeerKAT): polalign in the last AUTO_NCYCLES cycles, RM solution interval per band (S-band:
# one RM per MS, see auto_solint)
AUTO_NCYCLES = 2
AUTO_SOLINT = {'UHF': '10min', 'L': '20min'}


def parse_duration(value):
    """
    Duration in seconds from a number of minutes or a string with a unit ('60min', '1h', '900s');
    None, 'none' or '' give None.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) * 60.
    text = str(value).strip().lower()
    if text in ('', 'none'):
        return None
    match = re.fullmatch(r'([0-9.]+(?:e[-+]?[0-9]+)?)\s*(s|sec|min|m|h|hr)?', text)
    if match is None:
        raise ValueError('cannot read the duration ' + repr(value) + " (use for example 60, '60min', '1h')")
    number, unit = float(match.group(1)), match.group(2) or 'min'
    return number * {'s': 1., 'sec': 1., 'min': 60., 'm': 60., 'h': 3600., 'hr': 3600.}[unit]


def _observation_key(ms):
    """Observation metadata of an MS (OBSERVATION table, first row) that identifies an observation."""
    key = []
    try:
        with table(ms + '::OBSERVATION', ack=False) as t:
            for col in ('TELESCOPE_NAME', 'PROJECT', 'OBSERVER', 'SCHEDULE', 'LOFAR_OBSERVATION_ID'):
                if col in t.colnames() and t.nrows() > 0:
                    try:
                        value = t.getcell(col, 0)
                    except RuntimeError:  # undefined cell
                        value = ''
                    key.append(str(list(value) if isinstance(value, (list, np.ndarray, dict)) else value))
                else:
                    key.append('')
    except RuntimeError:
        key = ['']
    return tuple(key)


def _time_range(ms):
    """First and last time (s) of the data of an MS."""
    with table(ms, ack=False) as t:
        n = t.nrows()
        first, last = t.getcell('TIME', 0), t.getcell('TIME', n - 1)
    return min(first, last), max(first, last)


def observation_groups(mslist, groups='auto', maxgap=GROUP_MAXGAP):
    """
    Group of every MS: the MSs of one observation (split in time or in frequency) form one group.

    Parameters
    ----------
    mslist : list of str
        Measurement Sets.
    groups : str or list, optional
        'auto' (default): MSs with the same telescope, project, observer and schedule (and LOFAR
        observation ID) in their OBSERVATION table are one group, unless their data are more than
        maxgap apart in time. 'ms': every MS its own group. A list (or its string form) with one
        label per MS: MSs with the same label are one group.
    maxgap : float, optional
        Largest time gap (s) within one automatic group.

    Returns
    -------
    list of int
        Group number of every MS, numbered in order of the first MS of each group.
    """
    n = len(mslist)
    if isinstance(groups, str) and groups.strip().startswith('['):
        groups = ast.literal_eval(groups.strip())
    if groups is None or (isinstance(groups, str) and groups.lower() == 'auto'):
        keys = [_observation_key(ms) for ms in mslist]
        ranges = [_time_range(ms) for ms in mslist]
        labels = [None] * n
        cluster = 0
        for key in dict.fromkeys(keys):
            members = sorted((ranges[i][0], i) for i in range(n) if keys[i] == key)
            end = None
            for start, i in members:
                if end is None or start > end + maxgap:
                    cluster += 1
                    end = ranges[i][1]
                else:
                    end = max(end, ranges[i][1])
                labels[i] = cluster
    elif isinstance(groups, str) and groups.lower() == 'ms':
        labels = list(range(n))
    else:
        labels = list(groups)
        if len(labels) != n:
            raise ValueError('--polalign-groups has %d entries for %d MSs' % (len(labels), n))
    order = {}
    for label in labels:
        order.setdefault(label, len(order))
    return [order[label] for label in labels]


def changes_nothing(nintervals, time_ranges, msgroup):
    """
    Whether the alignment is zero by construction: all MSs form one group and together give one RM
    (one solution interval per MS, and MSs that cover the same time), hence also one psi0. The
    absolute frame sets the angle offset and the time-averaged RM of the only group to zero.

    Parameters
    ----------
    nintervals : list of int
        Number of RM solution intervals of every MS.
    time_ranges : list of tuple
        First and last time (s) of the data of every MS.
    msgroup : list of int
        Group of every MS.

    Returns
    -------
    bool
    """
    if len(set(msgroup)) != 1 or max(nintervals) > 1:
        return False
    times = [np.array([0.5 * (a + b)]) for a, b in time_ranges]
    durations = [np.array([max(b - a, 1.)]) for a, b in time_ranges]
    rm_of_row, _, _ = parameter_maps(times, durations, [np.ones(1)] * len(time_ranges), msgroup)
    return all(int(r[0]) == 0 for r in rm_of_row)


def ms_channel_frequencies(mslist):
    """Channel frequencies (Hz) of each Measurement Set of a list (one array per MS)."""
    freqs = []
    for ms in mslist:
        with table(ms + '/SPECTRAL_WINDOW', ack=False) as t:
            freqs.append(np.sort(np.ravel(t.getcol('CHAN_FREQ'))))
    return freqs


def channel_grid(chan_freqs, channelsout=None, phimax=PHIMAX_MODEL):
    """
    Output channels of the polarised model, shared by all MSs.

    The channels are equally spaced in lambda^2 between the lowest and highest channel frequency of
    all MSs, with every division moved to the nearest boundary between channels of the MSs (duplicates
    dropped). So no output channel is without data (WSClean refuses one), and where the lambda^2 steps
    are narrower than the channels of the data (low frequencies, a large phimax) every channel is an
    output channel of its own. A channel needs channels of one MS only: the imaging and each predict
    use the part of the grid their MSs cover (subgrid, predict_model_links).

    Parameters
    ----------
    chan_freqs : list of array_like
        Channel frequencies (Hz), one array per MS.
    channelsout : int or None, optional
        Number of lambda^2 steps before the divisions are moved to channel boundaries; None sets it from
        phimax.
    phimax : float, optional
        Largest |Faraday depth| (rad/m^2) of the model sources, when channelsout is None: the output
        channels are at most PHI_DLAM2 / phimax wide in lambda^2 where the channels of the data allow.

    Returns
    -------
    tuple
        (division frequencies in Hz, ascending, for -channel-division-frequencies; number of channels).
    """
    allfreqs = np.unique(np.concatenate([np.asarray(f, dtype=float) for f in chan_freqs]))
    if len(allfreqs) < 2:
        return [], 1
    lam2_lo, lam2_hi = (C_LIGHT / allfreqs[-1]) ** 2, (C_LIGHT / allfreqs[0]) ** 2
    if channelsout is None:
        channelsout = max(2, math.ceil((lam2_hi - lam2_lo) * phimax / PHI_DLAM2))
    channelsout = int(channelsout)
    if channelsout < 2:
        return [], 1
    targets = np.sort(C_LIGHT / np.sqrt(np.linspace(lam2_lo, lam2_hi, channelsout + 1)[1:-1]))
    boundaries = 0.5 * (allfreqs[1:] + allfreqs[:-1])  # between consecutive channels of the MSs
    above = np.clip(np.searchsorted(boundaries, targets), 0, len(boundaries) - 1)
    below = np.clip(above - 1, 0, len(boundaries) - 1)
    nearest = np.where(np.abs(targets - boundaries[below]) <= np.abs(boundaries[above] - targets), below, above)
    if len(targets) <= len(boundaries):
        # as many output channels as asked: the nearest free boundary, in order
        for t in range(len(targets)):
            low = nearest[t - 1] + 1 if t > 0 else 0
            nearest[t] = min(max(nearest[t], low), len(boundaries) - (len(targets) - t))
    snapped = boundaries[nearest]
    divfreqs = [float(f) for f in np.unique(snapped)]
    return divfreqs, len(divfreqs) + 1


def subgrid(divfreqs, chan_freqs):
    """
    The part of the shared grid that a set of MSs covers: the shared channels that hold their
    channels, and the divisions between those channels. Shared channels without channels of these
    MSs (outside their band, or in a gap) are added to the channel below them (the lowest one to the
    channel above), so that WSClean gets no output channel without data.

    Parameters
    ----------
    divfreqs : list of float
        Division frequencies (Hz) of the shared grid (channel_grid).
    chan_freqs : list of array_like
        Channel frequencies (Hz) of the MSs, one array per MS.

    Returns
    -------
    tuple
        (division frequencies (Hz) for these MSs, list with the shared channel of each of their output
        channels).
    """
    freqs = np.unique(np.concatenate([np.asarray(f, dtype=float) for f in chan_freqs]))
    used = np.unique(np.searchsorted(divfreqs, freqs, side='right'))
    # the division below every used channel after the first: its lower edge in the shared grid
    return [float(divfreqs[u - 1]) for u in used[1:]], [int(u) for u in used]


def model_file(name, channel, nchan, pol):
    """Name of a WSClean model image: with the channel number when there is more than one channel."""
    if nchan > 1:
        return '%s-%04d-%s-model.fits' % (name, channel, pol)
    return '%s-%s-model.fits' % (name, pol)


def predict_model_links(name, imaged, chan_freqs, linkname):
    """
    Model images for the predict into one MS: the imaged model channels that its channels need,
    renumbered from 0 as symbolic links linkname-NNNN-<pol>-model.fits, with the division frequencies
    and number of output channels of that predict.

    Parameters
    ----------
    name : str
        WSClean -name of the imaged model.
    imaged : tuple
        (shared division frequencies, shared channel of every imaged output channel): the shared grid
        and subgrid(...)[1] of the imaging.
    chan_freqs : array_like
        Channel frequencies (Hz) of the MS.
    linkname : str
        -name for the predict; links with this name are replaced.

    Returns
    -------
    tuple
        (division frequencies (Hz) of the predict, number of output channels).

    Notes
    -----
    A shared channel that was not imaged (outside the band of the imaged MSs, or in a gap) uses the
    nearest imaged channel. Outside the imaged band the solve leaves these frequencies out
    (model_freqrange).
    """
    divfreqs, imaged_channels = imaged
    pred_div, pred_channels = subgrid(divfreqs, [chan_freqs])
    nimg, npred = len(imaged_channels), len(pred_channels)
    imaged_channels = np.asarray(imaged_channels)
    for f in glob.glob(linkname + '-*-model.fits'):
        os.remove(f)
    for k, shared in enumerate(pred_channels):
        src = int(np.argmin(np.abs(imaged_channels - shared)))  # the imaged channel, or the nearest one
        for pol in ('I', 'Q', 'U', 'V'):
            target = model_file(name, src, nimg, pol)
            link = model_file(linkname, k, npred, pol)
            os.symlink(os.path.relpath(target, os.path.dirname(link) or '.'), link)
    return pred_div, npred


def grid_options(divfreqs, channelsout):
    """WSClean options of the shared channel grid."""
    if channelsout < 2:
        return ''
    if len(divfreqs) == 0:
        return '-channels-out ' + str(channelsout) + ' '
    return ('-channel-division-frequencies ' + ','.join(str(int(round(f))) for f in divfreqs)
            + ' -channels-out ' + str(channelsout) + ' ')


def wsclean_has_option(option):
    """Whether the WSClean on the path lists option (for example '-rm-deconvolution') in its help."""
    if option not in _WSCLEAN_OPTIONS:
        import subprocess
        try:
            text = subprocess.run(['wsclean', '--help'], capture_output=True, text=True, timeout=60)
            _WSCLEAN_OPTIONS[option] = (option + '\n') in (text.stdout + text.stderr) or \
                (option + ' ') in (text.stdout + text.stderr)
        except (OSError, subprocess.SubprocessError):
            _WSCLEAN_OPTIONS[option] = False
    return _WSCLEAN_OPTIONS[option]


_WSCLEAN_OPTIONS = {}

# WSClean -rm-deconvolution (CLEAN peaks found in Faraday depth) is not used, because of two bugs in
# WSClean 3.8 (Radler):
# - Without -multiscale, the RM minor loop subtracts components only from its own RM cube, not from the
#   residual images. With -auto-mask (and the default -major-iteration-mode dual), the repeated clean pass
#   of every major iteration therefore starts from the old residual and adds the same components to the
#   model a second time.
# - With -multiscale and -parallel-deconvolution together, the inner multiscale algorithm keeps the
#   iteration limit 0 of the peak-finding pass, so the minor loop never finishes.
# Set to True for a WSClean version in which both are fixed. Note that -rm-deconvolution also switches
# on WSClean's RM spectral fitting of the components (as -fit-rm does), which the Q/U model otherwise
# does not use.
USE_RM_DECONVOLUTION = False


def rm_deconvolution_available():
    """Whether the Q/U imaging uses WSClean -rm-deconvolution (see USE_RM_DECONVOLUTION)."""
    return USE_RM_DECONVOLUTION and wsclean_has_option('-rm-deconvolution')


def model_imaging_command(mslist, name, divfreqs, channelsout, imsize, pixelscale, robust, niter,
                          datacolumn, fitsmask=None, uvmin=None, uvmax=None, ncpu=None, multiscale=False,
                          multiscale_bias=0.6, multiscale_maxscales=MULTISCALE_MAXSCALES, rm_deconvolution=False,
                          parallel_deconvolution=0, parallel_gridding=1):
    """
    WSClean command for the Q/U model (no primary-beam correction: the model is predicted as imaged).
    With several output channels, the channels are joined (peaks found in the sum of the squared Q and U
    channel images), and each CLEAN component has a free value per channel and polarisation: no spectral
    fitting (no -fit-rm). With rm_deconvolution the peaks are found in Faraday depth (-rm-deconvolution),
    except with multiscale and parallel_deconvolution together.
    With multiscale, at most multiscale_maxscales scales are used: the large scales of a polarised
    model are poorly constrained.
    parallel_deconvolution (sub-image size in pixels, 0 = off) and parallel_gridding follow the
    Stokes-I imaging (--paralleldeconvolution, --parallelgridding).
    """
    cmd = 'wsclean -no-update-model-required -reorder -parallel-reordering 4 -pol QU -join-polarizations '
    if channelsout > 1:
        # no -fit-rm: a free value per channel, so the model is not restricted to Faraday-thin spectra
        cmd += '-join-channels -squared-channel-joining '
        # peak finding in Faraday depth (WSClean versions that have it); WSClean 3.8 does not finish
        # with -rm-deconvolution, -multiscale and -parallel-deconvolution together
        if rm_deconvolution and not (multiscale and parallel_deconvolution > 0):
            cmd += '-rm-deconvolution '
    cmd += grid_options(divfreqs, channelsout)
    cmd += '-niter ' + str(int(niter)) + ' -mgain 0.8 -auto-threshold 3 -auto-mask 5 '
    if multiscale:
        cmd += ('-multiscale -multiscale-scale-bias ' + str(multiscale_bias)
                + ' -multiscale-max-scales ' + str(int(multiscale_maxscales)) + ' ')
    if parallel_deconvolution > 0:
        cmd += '-parallel-deconvolution ' + str(int(parallel_deconvolution)) + ' '
    if parallel_gridding > 1:
        cmd += '-parallel-gridding ' + str(int(parallel_gridding)) + ' '
    cmd += '-size ' + str(int(imsize)) + ' ' + str(int(imsize)) + ' -scale ' + str(pixelscale) + 'arcsec '
    if isinstance(robust, str):
        cmd += '-weight ' + robust + ' '
    else:
        cmd += '-weight briggs ' + str(robust) + ' '
    if uvmin is not None:
        cmd += '-minuv-l ' + str(uvmin) + ' '
    if uvmax is not None:
        cmd += '-maxuv-l ' + str(uvmax) + ' '
    if fitsmask is not None:
        cmd += '-fits-mask ' + fitsmask + ' '
    if ncpu is not None:
        cmd += '-j ' + str(ncpu) + ' '
    cmd += '-gridder wgridder -data-column ' + datacolumn + ' -name ' + name + ' ' + ' '.join(mslist)
    return cmd


def model_radius(radius=None, radius_hpbw=None, region=None, hpbw=None):
    """
    Radius (degrees) within which the Q/U model is kept, and a description for the log.

    Parameters
    ----------
    radius : float, optional
        Radius in degrees (--polalign-radius).
    radius_hpbw : float, optional
        Radius in units of the primary-beam HPBW (--polalign-radius-hpbw).
    region : str, optional
        DS9 region (--polalign-region). Without a radius option it alone selects the model.
    hpbw : float, optional
        Primary-beam HPBW in degrees (the smallest of the MSs, at their central frequencies).

    Returns
    -------
    tuple
        (radius in degrees or None, description)
    """
    if radius is not None:
        return radius, '%.3f deg' % radius
    if radius_hpbw is None:
        if region is not None:
            return None, 'the region'
        radius_hpbw = DEFAULT_RADIUS_HPBW
    return radius_hpbw * hpbw, '%.3f deg (%.2f x HPBW %.3f deg)' % (radius_hpbw * hpbw, radius_hpbw, hpbw)


def model_imsize(radius, pixelscale, imsize_max, margin=MODEL_IMSIZE_MARGIN):
    """
    Size (pixels) of the Q/U model image: the model circle (diameter 2 * radius) times margin, at the
    pixel scale of the Stokes I image, even, at most the Stokes I image size. The model outside the
    radius is set to zero after the imaging, so the full Stokes I field does not have to be imaged.

    Parameters
    ----------
    radius : float or None
        Model radius in degrees (model_radius); None (region only) gives imsize_max.
    pixelscale : float
        Pixel scale in arcsec.
    imsize_max : int
        Stokes I image size (--imsize).
    margin : float, optional
        Image width over the model diameter.

    Returns
    -------
    int
    """
    if radius is None:
        return int(imsize_max)
    n = int(math.ceil(2. * radius * 3600. * margin / float(pixelscale)))
    n += n % 2
    return int(min(max(n, MODEL_IMSIZE_MIN), int(imsize_max)))


def last_cycles_start(stop, cycle, current_start, ncycles=AUTO_NCYCLES):
    """
    First polalign cycle when polalign is solved in the last ncycles cycles of a run (--auto).

    --stop can change during a run (raised for high dynamic range data, misc/stop requests), so the
    first cycle is derived again before every solve, as long as polalign has not been solved yet.
    Once started it is kept: the first polalign cycle images the model from one group, later cycles
    from all MSs. Cycle 0 is never used (its model would come from data without any self-calibration).

    Parameters
    ----------
    stop : int
        Number of cycles of the run (--stop; cycles 0 .. stop-1).
    cycle : int
        Current cycle, before its solve.
    current_start : int
        First polalign cycle so far.
    ncycles : int, optional
        Number of final cycles with polalign.

    Returns
    -------
    int
    """
    if cycle > current_start:  # polalign already solved in an earlier cycle
        return int(current_start)
    return int(max(1, cycle, int(stop) - int(ncycles)))


def auto_solint(freq, durations):
    """
    --solint-list entry of polalign in --auto (MeerKAT): the RM solution interval per band.

    UHF and L: intervals that follow the change of the ionospheric RM during the observation. S-band:
    that change rotates the angle by less than about a degree (lambda^2 ~ 0.01 m^2), so one RM per MS
    (an interval longer than the longest MS): polalign then aligns the observations with each other.

    Parameters
    ----------
    freq : float
        Central frequency (Hz).
    durations : list of float
        Time span (s) of every MS.

    Returns
    -------
    str
    """
    if freq < 1.0e9:
        return AUTO_SOLINT['UHF']
    if freq < 1.7e9:
        return AUTO_SOLINT['L']
    return '%dmin' % (int(math.ceil(max(durations) / 60.)) + 1)


def auto_blocker(args, mslist, freq, telescope, hpbw, solint, forced=False):
    """
    Reason why --auto does not add polalign to a run, or None.

    Parameters
    ----------
    args : dict
        facetselfcal options, after the --auto settings (imsize, pixelscale, stop).
    mslist : list of str
        Measurement Sets.
    freq : float
        Central frequency (Hz).
    telescope : str or None
        Telescope of the run (None for a run that combines telescopes).
    hpbw : float
        Primary-beam HPBW in degrees (the smallest of the MSs, at their central frequencies).
    solint : str
        --solint-list entry polalign would get (auto_solint).
    forced : bool, optional
        --auto-polalign given: the checks that polalign was not applied to the data before and that
        the image covers the model radius are skipped.

    Returns
    -------
    str or None
    """
    from submods.solints import format_solint
    from submods.telescopes import meerkatcal_angle_calibrated

    if telescope != 'MeerKAT':
        return 'only for MeerKAT data (one telescope)'
    if args['DDE']:
        return 'not with --DDE (polalign is direction independent)'
    if args['bandpass']:
        return 'not with --bandpass'
    if args['stack']:
        return 'not with --stack'
    if args['docircular'] or args['dolinear']:
        return 'not with --docircular or --dolinear'
    if args['stop'] is None or int(args['stop']) < 2:
        return '--stop is below 2 (polalign is solved from cycle 1 on)'
    for ms in mslist:
        if not meerkatcal_angle_calibrated(ms):
            return (os.path.basename(ms) + ' is not a --meerkatcal output with a calibrated polarisation angle '
                    '(MEERKATCAL_APPLIED does not list the cross-hand phase table)')
        with table(ms, ack=False) as t:
            frame = t.getkeyword('MEERKATCAL_FRAME') if 'MEERKATCAL_FRAME' in t.keywordnames() else 'sky'
        if frame != 'sky':
            return os.path.basename(ms) + ' is not in the sky frame (MEERKATCAL_FRAME=' + str(frame) + ')'
        with table(ms + '/POLARIZATION', ack=False) as t:
            if len(t.getcol('CORR_TYPE')[0]) != 4:
                return os.path.basename(ms) + ' does not have all four correlations'
    msgroup = observation_groups(mslist, args.get('polalign_groups', 'auto'))
    if freq >= 1.7e9 and len(set(msgroup)) < 2:
        return ('S-band data of one observation: the change of the ionospheric RM during the observation '
                'rotates the angle by less than about a degree')
    nintervals = []
    for ms in mslist:
        size, ntimes = format_solint(solint, ms, return_ntimes=True)
        nintervals.append(int(math.ceil(ntimes / max(int(size), 1))))
    if changes_nothing(nintervals, [_time_range(ms) for ms in mslist], msgroup):
        return 'one observation not longer than the polalign solution interval (' + solint + ')'
    if forced:
        return None
    for ms in mslist:
        value = polalign_applied(ms)
        if value is not None:
            return 'polalign was already applied to the data of ' + os.path.basename(ms) + ' (' + value + ')'
    for h5 in args.get('preapplyH5_list') or []:
        value = h5_polalign(h5) if h5 is not None and os.path.isfile(h5) else None
        if value is not None:
            return '--preapplyH5-list ' + os.path.basename(h5) + ' contains polalign solutions (' + value + ')'
    radius, radius_text = model_radius(args['polalign_radius'], args['polalign_radius_hpbw'],
                                       args['polalign_region'], hpbw)
    if radius is not None:
        halfwidth = 0.5 * float(args['imsize']) * float(args['pixelscale']) / 3600.
        if halfwidth < radius:
            return ('the image (half width %.3f deg) does not cover the radius of the polarised model, %s'
                    % (halfwidth, radius_text))
    return None


def polalign_applied(ms):
    """POLALIGN_APPLIED keyword of an MS (its DATA contain a polalign correction), or None."""
    try:
        with table(str(ms), ack=False) as t:
            if APPLIED_KEYWORD in t.keywordnames():
                return str(t.getkeyword(APPLIED_KEYWORD))
    except RuntimeError:
        pass
    return None


def mark_polalign_applied(ms, value):
    """
    Write the POLALIGN_APPLIED keyword in the main table of an MS: its DATA contain a polalign
    correction. DP3 copies main-table keywords to the MSs it writes (averaged and extracted copies).
    """
    with table(str(ms), ack=False, readonly=False) as t:
        t.putkeyword(APPLIED_KEYWORD, str(value))


def h5_polalign(h5parm):
    """The polalign root attribute of an h5parm (it contains polalign solutions), or None."""
    import tables
    try:
        with tables.open_file(h5parm, mode='r') as h5:
            if H5_ATTRIBUTE in h5.root._v_attrs._f_list():
                value = h5.root._v_attrs[H5_ATTRIBUTE]
                return value.decode() if isinstance(value, bytes) else str(value)
    except (OSError, tables.exceptions.HDF5ExtError):
        pass
    return None


def set_h5_polalign(h5parm, value):
    """Mark an h5parm as containing polalign solutions (root attribute)."""
    import tables
    with tables.open_file(h5parm, mode='a') as h5:
        h5.root._v_attrs[H5_ATTRIBUTE] = str(value)


def predict_command(ms, name, divfreqs, channelsout, ncpu=None, storagemanager=None):
    """
    WSClean predict of the I, Q, U, V model images (I and V zero) into MODEL_COLUMN.
    storagemanager: WSClean -model-storage-manager of a new MODEL_COLUMN (for example 'sisco'),
    None for the WSClean default.
    """
    cmd = 'wsclean -predict -pol iquv ' + grid_options(divfreqs, channelsout)
    if ncpu is not None:
        cmd += '-j ' + str(ncpu) + ' '
    if storagemanager is not None:
        cmd += '-model-storage-manager ' + storagemanager + ' '
    cmd += '-model-column ' + MODEL_COLUMN + ' -gridder wgridder -name ' + name + ' ' + ms
    return cmd


def solve_command(ms, h5parm, solint, nchan, rmmax, numthreads=None, freqrange=None, uvlambdamin=None,
                  uvlambdamax=None, rmrate=None):
    """
    DP3 command of the PolAlign step on DATA against MODEL_COLUMN (nothing is written to the MS).
    freqrange (Hz, Hz): solve only on the channels inside it, the band covered by the model.
    uvlambdamin, uvlambdamax (wavelengths, None for no cut): the uv cut of the solve, as for DDECal.
    rmrate (rad/m^2 per hour, None for the step's default): random-walk prior of the time-resolved fit.
    """
    cmd = 'DP3 msin=' + ms + ' msin.datacolumn=DATA msout= steps=[pa] '
    if numthreads is not None:
        cmd += 'numthreads=' + str(numthreads) + ' '
    cmd += ('pa.type=PythonDPPP pa.python.module=polalign pa.python.class=PolAlign '
            'pa.h5parm=' + h5parm + ' pa.modelcolumn=' + MODEL_COLUMN + ' pa.solint=' + str(solint)
            + ' pa.nchan=' + str(nchan) + ' pa.rmmax=' + str(rmmax))
    if freqrange is not None:
        cmd += ' pa.freqmin=%.1f pa.freqmax=%.1f' % (freqrange[0], freqrange[1])
    if uvlambdamin is not None and uvlambdamin > 0:
        cmd += ' pa.uvlambdamin=' + str(uvlambdamin)
    if uvlambdamax is not None:
        cmd += ' pa.uvlambdamax=' + str(uvlambdamax)
    if rmrate is not None:
        cmd += ' pa.rmrate=' + str(rmrate)
    return cmd


def model_freqrange(chan_freqs_list):
    """
    Frequency range (Hz) of the MSs a Q/U model is imaged from, extended by half a channel at both
    ends. Outside it the predict extrapolates the outer model channel, so it is left out of the solve.
    """
    lo, hi = [], []
    for f in chan_freqs_list:
        f = np.sort(np.asarray(f, dtype=float))
        half = 0.5 * (f[1] - f[0]) if len(f) > 1 else 0.
        half_hi = 0.5 * (f[-1] - f[-2]) if len(f) > 1 else 0.
        lo.append(f[0] - half)
        hi.append(f[-1] + half_hi)
    return min(lo), max(hi)


def _model_images(name):
    """Q and U model images of a WSClean run (with and without output channels)."""
    files = []
    for pol in ('Q', 'U'):
        files += sorted(glob.glob(name + '-[0-9][0-9][0-9][0-9]-' + pol + '-model.fits'))
        if not glob.glob(name + '-[0-9][0-9][0-9][0-9]-' + pol + '-model.fits'):
            files += glob.glob(name + '-' + pol + '-model.fits')
    return files


def mask_model(name, center, radius=None, region=None):
    """
    Keep the Q/U model only inside a radius from a centre and/or inside a DS9 region, set non-finite
    pixels to zero, and write zero Stokes I and V model images next to the Q and U ones.

    Parameters
    ----------
    name : str
        WSClean image name of the Q/U model.
    center : tuple of float
        (RA, Dec) in degrees of the centre of the radius.
    radius : float or None, optional
        Radius in degrees; None keeps all pixels (unless region is given).
    region : str or None, optional
        DS9 region file; only pixels inside it are kept (together with the radius when both are given).

    Returns
    -------
    float
        Fraction of the pixels kept.
    """
    files = _model_images(name)
    if not files:
        raise RuntimeError('polalign: no Q/U model images found for ' + name)
    hdr = fits.getheader(files[0])
    ny, nx = fits.getdata(files[0]).shape[-2:]
    keep = np.ones((ny, nx), dtype=bool)
    if radius is not None:
        wcs = WCS(hdr).celestial
        y, x = np.mgrid[0:ny, 0:nx]
        ra, dec = wcs.pixel_to_world_values(x, y)
        ra0, dec0 = np.radians(center[0]), np.radians(center[1])
        cosd = (np.sin(dec0) * np.sin(np.radians(dec))
                + np.cos(dec0) * np.cos(np.radians(dec)) * np.cos(np.radians(ra) - ra0))
        keep &= np.degrees(np.arccos(np.clip(cosd, -1., 1.))) <= radius
    if region is not None:
        import pyregion
        keep &= pyregion.open(region).as_imagecoord(hdr).get_mask(shape=(ny, nx))
    for f in files:
        with fits.open(f, mode='update') as h:
            h[0].data[~np.isfinite(h[0].data)] = 0.  # output channel without data
            h[0].data[..., ~keep] = 0.
        with fits.open(f) as h:
            h[0].data[...] = 0.
            for pol in ('I', 'V'):
                out = f.replace('-Q-model.fits', '-' + pol + '-model.fits').replace('-U-model.fits', '-' + pol + '-model.fits')
                h.writeto(out, overwrite=True)
    return float(keep.mean())


def summarise(mslist, fits_, gauge, outfile, groupfits=None, psi0_solint=None, settings=None):
    """
    Write the fit results (before the gauge shift) and the gauge offsets to a json file: per MS and,
    with groupfits, per group. settings (a json-serialisable dict, optional) records how the step ran
    (model image, channels, model area, solve options), for the report.
    """
    def num(x):
        return None if x is None or not np.isfinite(x) else float(x)

    out = {'gauge_psi0_deg': float(np.degrees(gauge[0])), 'gauge_rm': float(gauge[1]),
           'psi0_solint_s': psi0_solint, 'ms': {}, 'groups': {}}
    if settings:
        out['settings'] = settings
    for ms, fit in zip(mslist, fits_):
        rm_mean, rm_mean_err = mean_rm(fit)
        entry = {
            'group': int(fit.get('group', 0)),
            'psi0_deg': num(np.degrees(fit['psi0'])), 'psi0_err_deg': num(np.degrees(fit['psi0_err'])),
            'rm_mean': num(rm_mean), 'rm_mean_err': num(rm_mean_err),
            'rm': [num(r) for r in fit['rm']],
            'rm_err': [num(r) for r in fit['rm_err']],
            'chi2_over_chi2_free': float(fit['chi2'] / fit['chi2_free']) if fit['chi2_free'] > 0 else None,
            'err_scale_psi0': float(fit['err_scale_psi0']),
            'err_scale': [float(x) for x in fit['err_scale']],
            'downweighted': float(fit['downweighted'])}
        if fit.get('leakage') is not None:
            entry['leakage'] = [num(x) for x in fit['leakage']]
        if fit.get('track'):
            entry.update(rmrate=float(fit['rmrate']),
                         interval_weight=[float(x) for x in fit['interval_weight']],
                         contamination=[num(x) for x in fit['contamination']],
                         contaminated=[bool(x) for x in fit['contaminated']],
                         rm_own=[num(x) for x in fit['rm_own']],
                         innovation=[num(x) for x in fit['innovation']],
                         fallback=bool(np.any(fit['fallback'])))
        if 'psi0_t' in fit:
            entry['psi0_t_deg'] = [num(np.degrees(x)) for x in fit['psi0_t']]
            entry['psi0_err_t_deg'] = [num(np.degrees(x)) for x in fit['psi0_err_t']]
            entry['n_psi0'] = int(fit.get('n_psi0', 1))
        out['ms'][os.path.basename(ms)] = entry
    for g, gf in (groupfits or {}).items():
        rm_mean, rm_mean_err = mean_rm(gf)
        out['groups'][str(g)] = {
            'ms': [os.path.basename(mslist[m]) for m in gf['members']],
            'psi0_deg': num(np.degrees(gf['psi0'])), 'psi0_err_deg': num(np.degrees(gf['psi0_err'])),
            'n_psi0': int(gf['n_psi0']), 'psi0_t_deg': [num(np.degrees(x)) for x in gf['psi0_t']],
            'psi0_err_t_deg': [num(np.degrees(x)) for x in gf['psi0_err_t']],
            'rm_mean': num(rm_mean), 'rm_mean_err': num(rm_mean_err)}
    with open(outfile, 'w') as f:
        json.dump(out, f, indent=1)
    return out


TIME_LABEL = 'time since the start of the observation (h)'


def _plot_times(sums, t0=None):
    """
    Centre, and start and end, of every solution interval of a sums file in hours since t0 (MJD seconds;
    default: the start of the first interval). The edges come from time_edges, else from the spacing.
    """
    times = np.asarray(sums['time'], dtype=float)
    if 'time_edges' in sums.files:
        edges = np.asarray(sums['time_edges'], dtype=float)
    else:
        half = 0.5 * (np.median(np.diff(times)) if len(times) > 1 else 3600.)
        edges = np.stack([times - half, times + half], axis=1)
    if t0 is None:
        t0 = edges.min()
    return (times - t0) / 3600., (edges - t0) / 3600.


def _fit_title(fig, lines, top=0.06, maxsize=11., minsize=6.):
    """
    Title lines at the top of the figure, each in the largest font size (up to maxsize) that fits the
    figure width, so that long MS names are not cut off. top is the margin above them in inches.

    Returns
    -------
    float
        Height (inches) taken by the title, for tight_layout(rect=...).
    """
    renderer = fig.canvas.get_renderer()
    width = 0.97 * fig.get_figwidth() * fig.dpi
    y = 1. - top / fig.get_figheight()
    for k, line in enumerate(lines):
        size = maxsize if k == 0 else maxsize - 2.
        text = fig.text(0.5, y, line, ha='center', va='top', fontsize=size)
        while text.get_window_extent(renderer).width > width and size > minsize:
            size -= 0.5
            text.set_fontsize(size)
        y -= 1.35 * size / 72. / fig.get_figheight()
    return (1. - y) * fig.get_figheight() + 0.05


def plot_name(ms):
    """Name of an MS in plot titles: its base name, without the trailing '.copy' and '.avg' of
    facetselfcal's working copies (as in the calibration report)."""
    name = os.path.basename(os.path.normpath(ms))
    return re.sub(r'(?:\.(?:copy|avg))+$', '', name, flags=re.IGNORECASE)


def plot_solutions(sumsfile, fit, gauge, outfile, title='', t0=None):
    """
    RM(t) and psi0(t) corrections (after the gauge shift) with their errors, and the rotation at the band
    edges, of one MS. Time is in hours since t0 (MJD seconds; default: the start of the first interval);
    the horizontal bars give the solution intervals.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(sumsfile)
    t, tedges = _plot_times(d, t0)
    xerr = np.abs(np.stack([t - tedges[:, 0], tedges[:, 1] - t]))
    rm = fit['rm'] - gauge[1]
    psi0_t = np.asarray(fit.get('psi0_t', np.full(len(t), fit['psi0'])), dtype=float) - gauge[0]
    psi0_err_t = np.asarray(fit.get('psi0_err_t', np.full(len(t), fit['psi0_err'])), dtype=float)
    psi0_t = np.where(np.isfinite(rm), psi0_t, np.nan)
    wint = np.asarray(fit.get('interval_weight', np.ones(len(t))), dtype=float)
    bridged = wint == 0
    fig, ax = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    rm_err = np.asarray(fit['rm_err'], dtype=float)
    line = ax[0].errorbar(t[~bridged], rm[~bridged], xerr=xerr[:, ~bridged], yerr=rm_err[~bridged], fmt='o', ms=3)
    if np.any(bridged):
        colour = line[0].get_color()
        ax[0].errorbar(t[bridged], rm[bridged], xerr=xerr[:, bridged], yerr=rm_err[bridged], fmt='o', ms=4,
                       mfc='none', color=colour, label='left out, bridged by the RM track')
        own = np.asarray(fit.get('rm_own', np.full(len(t), np.nan)), dtype=float) - gauge[1]
        ax[0].plot(t[bridged], own[bridged], 'x', ms=5, color='tab:red', label='interval alone')
        ax[0].legend(fontsize=8)
    ax[0].set_ylabel(r'$\Delta$RM (rad m$^{-2}$)')
    ngroup = fit.get('n_ms_group', 1)
    ax[1].errorbar(t, np.degrees(psi0_t), xerr=xerr, yerr=np.degrees(psi0_err_t), fmt='o', ms=3)
    ax[1].set_ylabel(r'$\Delta\psi_0$ (deg)')
    lam2 = (C_LIGHT / np.array([d['chan_freqs'].min(), d['chan_freqs'].max()])) ** 2
    for l2 in lam2:
        ax[2].errorbar(t, np.degrees(psi0_t + rm * l2), xerr=xerr, fmt='o', ms=3,
                       label='%.0f MHz' % (C_LIGHT / np.sqrt(l2) / 1e6))
    ax[2].set_ylabel('correction (deg)')
    ax[2].set_xlabel(TIME_LABEL)
    ax[2].margins(y=0.3)  # room for the legend
    ax[2].legend()
    pad = 0.02 * max(tedges.max() - tedges.min(), 1e-3)
    ax[2].set_xlim(tedges.min() - pad, tedges.max() + pad)
    for a in ax:
        a.tick_params(direction='in', top=True, right=True)
    head = _fit_title(fig, [title] + (['group of %d MSs' % ngroup] if ngroup > 1 else []))
    fig.tight_layout(rect=(0, 0, 1, 1. - head / fig.get_figheight()))
    fig.savefig(outfile, dpi=100)
    plt.close(fig)


def _scistyle(ax):
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.minorticks_on()


def plot_lambda2(sumsfile, fit, outfile, title='', maxpanels=32, t0=None):
    """
    Measured rotation against lambda^2 per solution interval, per frequency group of the robust fit,
    with the fit psi0 + RM_t lambda^2 (relative to the model, before the frame shift). Down-weighted
    groups are open symbols. With more intervals than maxpanels, evenly spaced intervals are shown.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(sumsfile)
    t, _ = _plot_times(d, t0)
    res, w, gfreq = fit['group_residual'], fit['group_weight'], fit['group_freq']
    glam2 = (C_LIGHT / gfreq) ** 2
    nt = len(t)
    blocks = np.arange(nt) if nt <= maxpanels else np.unique(np.round(np.linspace(0, nt - 1, maxpanels)).astype(int))
    ncol = min(8, len(blocks))
    nrow = int(np.ceil(len(blocks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(max(2.2 * ncol + 0.6, 7.5), 1.9 * nrow + 1.0), sharex=True,
                             sharey=True, squeeze=False)
    l2 = np.linspace(glam2.min(), glam2.max(), 50)
    rm = fit['rm']
    psi0_t = np.asarray(fit.get('psi0_t', np.full(nt, fit['psi0'])), dtype=float)
    ylo, yhi = 0., 0.
    for k, ax in enumerate(axes.flat):
        if k >= len(blocks):
            ax.axis('off')
            continue
        b = blocks[k]
        _scistyle(ax)
        if not np.isfinite(rm[b]):
            ax.set_title('%.2f h: no solution' % t[b], fontsize=8)
            continue
        model = np.degrees(psi0_t[b] + rm[b] * l2)
        ax.plot(l2, model, '-', color='tab:red', lw=1)
        meas = np.degrees(psi0_t[b] + rm[b] * glam2 + res[b])
        ok = np.isfinite(res[b]) & (fit['group_info'][b] > 0)
        kept = ok & (w[b] >= 0.5)
        ax.plot(glam2[kept], meas[kept], 'o', ms=3, color='tab:blue')
        ax.plot(glam2[ok & ~kept], meas[ok & ~kept], 'o', ms=3, mfc='none', color='tab:blue')
        ax.set_title('%.2f h  RM %.2f' % (t[b], rm[b]), fontsize=8)
        ylo, yhi = min(ylo, np.nanmin(meas[ok]) if ok.any() else 0.), max(yhi, np.nanmax(meas[ok]) if ok.any() else 0.)
        ax.tick_params(labelsize=7)
    pad = 0.1 * (yhi - ylo) + 2.
    axes.flat[0].set_ylim(ylo - pad, yhi + pad)
    for ax in axes[-1]:
        ax.set_xlabel(r'$\lambda^2$ (m$^2$)', fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel('rotation (deg)', fontsize=8)
    psi0_text = (r'$\psi_0$ = %.2f$^\circ$' % np.degrees(fit['psi0']) if fit.get('n_psi0', 1) == 1
                 else r'$\psi_0$ per interval')
    head = _fit_title(fig, [title, 'rotation relative to the model per frequency group; open symbols: down-weighted',
                            r'red: fit $\psi_0$ + RM $\lambda^2$ (' + psi0_text + ')'], maxsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 1. - head / fig.get_figheight()))
    fig.savefig(outfile, dpi=90)
    plt.close(fig)


def plot_weights(sumsfile, fit, outfile, title='', t0=None):
    """
    Robust weights per solution interval and frequency group (top) and the angle residual per
    frequency group, averaged over time with the robust weights (bottom). Both panels share the
    frequency axis; time is in hours since t0 (MJD seconds; default: the start of the first interval).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(sumsfile)
    _, tedges = _plot_times(d, t0)
    res, w, gfreq = fit['group_residual'], fit['group_weight'], fit['group_freq']
    fmhz = np.asarray(gfreq, dtype=float) / 1e6
    df = np.median(np.diff(fmhz)) if len(fmhz) > 1 else 1.
    fedges = np.concatenate([[fmhz[0] - 0.5 * df], 0.5 * (fmhz[1:] + fmhz[:-1]), [fmhz[-1] + 0.5 * df]])
    has_data = (fit['group_info'] > 0) & np.isfinite(fit['rm'])[:, None]
    show = np.ma.masked_invalid(np.where(has_data, w, np.nan))

    fig = plt.figure(figsize=(8, 6.5))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.3, 1), width_ratios=(1, 0.03), hspace=0.08, wspace=0.03)
    top = fig.add_subplot(grid[0, 0])
    bottom = fig.add_subplot(grid[1, 0], sharex=top)
    cax = fig.add_subplot(grid[0, 1])
    top.set_facecolor('0.85')  # no data
    # one row of cells per interval, from its start to its end (gaps between intervals stay grey)
    for k in range(show.shape[0]):
        im = top.pcolormesh(fedges, tedges[k], show[k:k + 1], vmin=0, vmax=1, cmap='viridis', shading='flat')
    top.set_ylim(tedges.min(), tedges.max())
    fig.colorbar(im, cax=cax, label='robust weight')
    top.set_ylabel('time since start (h)')  # the full TIME_LABEL is longer than this panel
    top.tick_params(labelbottom=False)

    ok = np.isfinite(res) & has_data
    for weighted, style, label in ((False, 'o', 'all intervals'), (True, 's', 'robust weights')):
        ww = np.where(ok, w if weighted else 1., 0.)
        z = np.sum(ww * np.exp(2j * np.where(ok, res, 0.)), axis=0)
        mean = np.where(np.abs(z) > 0, np.degrees(0.5 * np.angle(z)), np.nan)
        bottom.plot(fmhz, mean, style, ms=4, mfc='none' if not weighted else None, label=label)
    bottom.axhline(0, color='0.5', lw=0.8)
    nchan = len(d['freqs'])
    bottom.set_xlabel('frequency (MHz): %d groups of the robust fit, about %d of the %d channels each'
                      % (len(fmhz), int(round(nchan / max(len(fmhz), 1))), nchan))
    bottom.set_ylabel('mean residual (deg)')
    bottom.legend(fontsize=8)
    bottom.set_xlim(fedges[0], fedges[-1])
    for a in (top, bottom):
        _scistyle(a)
    cax.tick_params(direction='in')
    head = _fit_title(fig, [title, 'down-weighted: %.0f%% of the weight' % (100. * fit['downweighted'])])
    fig.subplots_adjust(left=0.1, right=0.9, bottom=0.09, top=1. - head / fig.get_figheight())
    fig.savefig(outfile, dpi=90, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)


def _time_ranges(t0, t1, mask):
    """Time ranges (hours) of the runs of True in mask, as text: '0.50-1.50 h, 7.75-8.00 h'."""
    out, k = [], 0
    while k < len(mask):
        if mask[k]:
            e = k
            while e + 1 < len(mask) and mask[e + 1]:
                e += 1
            out.append('%.2f-%.2f h' % (t0[k], t1[e]))
            k = e + 1
        else:
            k += 1
    return ', '.join(out)


def track_messages(name, sumsfile, fit):
    """
    Log lines of the time-resolved fit of one MS (time ranges in hours since the start of the MS): the
    intervals dominated by a peak of their RM spectrum away from the track, the intervals left out of
    the fit and bridged by the RM track, a track that fell back to one RM, and the range of the
    leakage of Stokes I into Q + iU at Faraday depth 0.
    """
    lines = []
    d = np.load(sumsfile)
    _, tedges = _plot_times(d)
    rm = np.asarray(fit['rm'], dtype=float)
    leak = fit.get('leakage')
    if leak is not None:
        leak = np.asarray(leak, dtype=float)
        ok = np.isfinite(leak) & np.isfinite(rm)
        if np.any(ok):
            lines.append('polalign: %s leakage of Stokes I into Q+iU at Faraday depth 0: median %.2f%%, highest '
                         '%.2f%% (%.2f-%.2f h)' % (name, 100. * np.median(leak[ok]), 100. * np.max(leak[ok]),
                                                   tedges[ok][np.argmax(leak[ok]), 0], tedges[ok][np.argmax(leak[ok]), 1]))
    if not fit.get('track'):
        return lines
    if np.any(fit['fallback']):
        lines.append('polalign: WARNING %s: the RM track of the intervals does not follow the polarised signal '
                     'that is coherent over the observation, or all intervals are dominated by something else '
                     '(for example instrumental leakage): one RM for the whole observation' % name)
        return lines
    out = np.isfinite(rm) & (np.asarray(fit['interval_weight'], dtype=float) == 0)
    bad = np.isfinite(rm) & np.asarray(fit.get('contaminated', np.zeros(len(rm), bool)), dtype=bool)
    if np.any(bad):
        lines.append('polalign: %s: %d of %d intervals dominated by a peak of their RM spectrum away from the track '
                     '(for example instrumental leakage), not used to choose the track, %d of them used in the fit '
                     'because they agree with the others: %s'
                     % (name, int(np.sum(bad)), int(np.sum(np.isfinite(rm))), int(np.sum(bad & ~out)),
                        _time_ranges(tedges[:, 0], tedges[:, 1], bad)))
    if np.any(out):
        lines.append('polalign: %s: %d of %d intervals left out of the fit and bridged by the RM track (they '
                     'disagree with the other intervals): %s'
                     % (name, int(np.sum(out)), int(np.sum(np.isfinite(rm))),
                        _time_ranges(tedges[:, 0], tedges[:, 1], out)))
    return lines


def plot_quality(sumsfile, fit, outfile, title='', t0=None):
    """
    Diagnostics of the time-resolved fit of one MS against time: the leakage of Stokes I into Q + iU
    at Faraday depth 0 (when the sums have it), the contamination index (the strongest peak of the RM
    spectrum away from the track relative to the track; intervals at 1 or above are left out), and the
    interval weights of the fit. Time is in hours since t0 (MJD seconds; default: the start of the first
    interval).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(sumsfile)
    t, tedges = _plot_times(d, t0)
    xerr = np.abs(np.stack([t - tedges[:, 0], tedges[:, 1] - t]))
    has = np.isfinite(np.asarray(fit['rm'], dtype=float))
    leak = fit.get('leakage')
    panels = (['leak'] if leak is not None else []) + ['contamination', 'weight']
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 2.2 * len(panels) + 1.2), sharex=True, squeeze=False)
    axes = axes[:, 0]
    wint = np.asarray(fit['interval_weight'], dtype=float)
    bridged = has & (wint == 0)
    bad = has & np.asarray(fit.get('contaminated', np.zeros(len(t), bool)), dtype=bool)
    for ax, panel in zip(axes, panels):
        if panel == 'leak':
            y = 100. * np.asarray(leak, dtype=float)
            ax.errorbar(t[has], y[has], xerr=xerr[:, has], fmt='o', ms=3)
            ax.set_ylabel('leakage at\nFaraday depth 0 (%)')
            ax.set_ylim(bottom=0)
        elif panel == 'contamination':
            y = np.asarray(fit['contamination'], dtype=float)
            ax.errorbar(t[has & ~bad], y[has & ~bad], xerr=xerr[:, has & ~bad], fmt='o', ms=3)
            if np.any(bad):
                ax.errorbar(t[bad], y[bad], xerr=xerr[:, bad], fmt='o', ms=4, mfc='none', color='tab:red',
                            label='significantly above 1: not used to choose the track')
                ax.legend(fontsize=8)
            ax.axhline(1., color='tab:red', lw=0.8, ls='--')
            ax.set_ylabel('strongest other peak /\npeak at the track')
            ax.set_ylim(bottom=0)
        else:
            ax.errorbar(t[has & ~bridged], wint[has & ~bridged], xerr=xerr[:, has & ~bridged], fmt='o', ms=3)
            if np.any(bridged):
                ax.errorbar(t[bridged], wint[bridged], xerr=xerr[:, bridged], fmt='o', ms=4, mfc='none',
                            color='tab:red', label='left out, bridged by the RM track')
                ax.legend(fontsize=8)
            ax.set_ylabel('interval weight')
            ax.set_ylim(-0.05, 1.05)
        _scistyle(ax)
    axes[-1].set_xlabel(TIME_LABEL)
    pad = 0.02 * max(tedges.max() - tedges.min(), 1e-3)
    axes[-1].set_xlim(tedges.min() - pad, tedges.max() + pad)
    head = _fit_title(fig, [title, 'time-resolved fit: RM random walk %g rad/m$^2$ per hour' % fit['rmrate']])
    fig.tight_layout(rect=(0, 0, 1, 1. - head / fig.get_figheight()))
    fig.savefig(outfile, dpi=100)
    plt.close(fig)


def short_ms_labels(names):
    """
    Short labels of MS names for a plot axis: the names without the start and end they all share,
    cut at '_' or '.' (e.g. the observation IDs of MSs named after one field). Full names when the
    names do not differ, or when only one name is given.
    """
    names = [plot_name(name) for name in names]
    if len(names) < 2 or len(set(names)) < len(names):
        return names
    prefix = os.path.commonprefix(names)
    suffix = os.path.commonprefix([name[::-1] for name in names])[::-1]
    cut = max(prefix.rfind('_'), prefix.rfind('.')) + 1  # keep a separator-delimited word whole
    end = min(i for i in (suffix.find('_'), suffix.find('.'), len(suffix)) if i >= 0)
    labels = [name[cut:len(name) - (len(suffix) - end)] for name in names]
    return labels if all(labels) and len(set(labels)) == len(labels) else names


def plot_solutions_per_ms(mslist, sumsfiles, fits, gauge, outfile, msgroup=None):
    """
    The corrections of all MSs in one plot, with the MSs along the x axis: for runs where every MS has
    a single solution interval, so that a time axis per MS would show one point. Panels: the RM
    correction, the angle offset psi0 (after the gauge shift) and the rotation at the band edges.
    MSs of one group (observation) are next to each other, groups are separated by dashed lines.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(mslist)
    groups = list(msgroup) if msgroup is not None else list(range(n))
    order = sorted(range(n), key=lambda i: (groups[i], i))
    labels = short_ms_labels([mslist[i] for i in order])
    x = np.arange(n)
    rm, rm_err, psi0, psi0_err, rot_lo, rot_hi, f_lo, f_hi = ([] for _ in range(8))
    for i in order:
        fit = fits[i]
        r = float(np.asarray(fit['rm'], dtype=float)[0]) - gauge[1]
        p = float(np.asarray(fit.get('psi0_t', [fit['psi0']]), dtype=float)[0]) - gauge[0]
        freqs = np.load(sumsfiles[i])['chan_freqs']
        lam2 = (C_LIGHT / np.array([freqs.min(), freqs.max()])) ** 2
        rm.append(r)
        rm_err.append(float(np.asarray(fit['rm_err'], dtype=float)[0]))
        psi0.append(np.degrees(p) if np.isfinite(r) else np.nan)
        psi0_err.append(np.degrees(float(np.asarray(fit.get('psi0_err_t', [fit['psi0_err']]), dtype=float)[0])))
        rot_lo.append(np.degrees(p + r * lam2[0]))
        rot_hi.append(np.degrees(p + r * lam2[1]))
        f_lo.append(freqs.min() / 1e6)
        f_hi.append(freqs.max() / 1e6)
    fig, ax = plt.subplots(3, 1, figsize=(max(6., 1.6 + 0.55 * n), 8), sharex=True)
    ax[0].errorbar(x, rm, yerr=rm_err, fmt='o', ms=4, capsize=3)
    ax[0].set_ylabel(r'$\Delta$RM (rad m$^{-2}$)')
    ax[1].errorbar(x, psi0, yerr=psi0_err, fmt='o', ms=4, capsize=3)
    ax[1].set_ylabel(r'$\Delta\psi_0$ (deg)')
    same_band = np.ptp(f_lo) < 0.5 and np.ptp(f_hi) < 0.5
    ax[2].plot(x, rot_lo, 'o', ms=4, label='%.0f MHz' % f_lo[0] if same_band else 'lowest frequency')
    ax[2].plot(x, rot_hi, 's', ms=4, label='%.0f MHz' % f_hi[0] if same_band else 'highest frequency')
    ax[2].set_ylabel('correction (deg)')
    ax[2].margins(y=0.3)  # room for the legend
    ax[2].legend(fontsize=9)
    sorted_groups = [groups[i] for i in order]
    for k in range(1, n):
        if sorted_groups[k] != sorted_groups[k - 1]:
            for a in ax:
                a.axvline(k - 0.5, color='0.6', ls='--', lw=0.8)
    for a in ax:
        a.axhline(0, color='0.8', lw=0.8, zorder=0)
        a.tick_params(direction='in', top=True, right=True)
    ax[2].set_xticks(x)
    rotate = n > 6 or max(len(label) for label in labels) > 12
    ax[2].set_xticklabels(labels, rotation=30 if rotate else 0, ha='right' if rotate else 'center', fontsize=9)
    ax[2].set_xlim(-0.5, n - 0.5)
    ax[2].set_xlabel('measurement set')
    head = _fit_title(fig, ['polalign corrections per measurement set',
                            'one solution interval per measurement set; dashed lines separate the observations'
                            if len(set(groups)) > 1 else 'one solution interval per measurement set'])
    fig.tight_layout(rect=(0, 0, 1, 1. - head / fig.get_figheight()))
    fig.savefig(outfile, dpi=100)
    plt.close(fig)


def gauge_and_write(mslist, h5parms, reference='mean', rmmax=10., summaryfile=None, plotdir=None, msgroup=None,
                    psi0_solint=None, overviewfile=None, settings=None, rmrate=None):
    """
    Fit the MSs from the sums of their PolAlign runs per group, fix the common gauge and write the
    h5parms.

    Parameters
    ----------
    mslist : list of str
        Measurement Sets, in the order of h5parms.
    h5parms : list of str
        h5parms of the PolAlign runs (<h5parm>.sums.npz next to each); overwritten with the aligned
        solutions.
    reference : str, optional
        'mean' or the name (or base name) of the reference MS.
    rmmax : float, optional
        RM search range of the fits (rad/m^2).
    summaryfile : str or None, optional
        json file for the fit summary.
    plotdir : callable or None, optional
        Function of an MS that gives the plot file of its solutions; None makes no plots.
    msgroup : list of int or None, optional
        Group of every MS (observation_groups); None: every MS its own group.
    psi0_solint : float or None, optional
        psi0 interval in seconds; None gives one psi0 per group.
    overviewfile : str or None, optional
        Plot file for the corrections of all MSs together (plot_solutions_per_ms), made in place of the
        per-MS time plots when every MS has a single solution interval. None: always the per-MS plots.
    settings : dict or None, optional
        How the step ran, stored in the summary file (see summarise).
    rmrate : float or None, optional
        Random-walk prior of the time-resolved fit (rad/m^2 per hour, polalign_fit.fit_joint); None or
        0: every interval on its own.

    Returns
    -------
    dict
        The summary (see summarise).
    """
    ref = 'mean' if reference == 'mean' else reference_index(mslist, reference)
    sums = [h5 + '.sums.npz' for h5 in h5parms]
    fits_, gauge, groupfits = align_and_write(sums, h5parms, reference=ref, rmmax=rmmax, direction='[MODEL_DATA]',
                                              msgroup=msgroup, psi0_solint=psi0_solint, rmrate=rmrate)
    for ms, sumsfile, fit in zip(mslist, sums, fits_):
        for line in track_messages(plot_name(ms), sumsfile, fit):
            print(line, flush=True)
    out = summarise(mslist, fits_, gauge, summaryfile, groupfits=groupfits, psi0_solint=psi0_solint,
                    settings=settings) if summaryfile is not None else None
    if plotdir is not None:
        # time axis from the start of the observation: the first time of the MSs of each group
        groups = list(msgroup) if msgroup is not None else list(range(len(mslist)))
        tstart = {}
        for g, sumsfile in zip(groups, sums):
            data = np.load(sumsfile)
            first = float(np.min(data['time_edges'] if 'time_edges' in data.files else data['time']))
            tstart[g] = min(tstart.get(g, first), first)
        # one interval per MS: a time axis per MS would show one point, all MSs in one plot instead
        per_ms = overviewfile is not None and all(len(np.atleast_1d(fit['rm'])) == 1 for fit in fits_)
        if per_ms:
            plot_solutions_per_ms(mslist, sums, fits_, gauge, overviewfile, msgroup=groups)
        elif overviewfile is not None:
            Path(overviewfile).unlink(missing_ok=True)
        for ms, sumsfile, fit, g in zip(mslist, sums, fits_, groups):
            plotfile = plotdir(ms)
            name = plot_name(ms)
            if per_ms:
                Path(plotfile).unlink(missing_ok=True)
            else:
                plot_solutions(sumsfile, fit, gauge, plotfile, title=name, t0=tstart[g])
            base = plotfile[:-len('_nolosoto.png')] if plotfile.endswith('_nolosoto.png') else plotfile[:-4]
            plot_lambda2(sumsfile, fit, base + '_lambda2_nolosoto.png', title=name, t0=tstart[g])
            plot_weights(sumsfile, fit, base + '_weights_nolosoto.png', title=name, t0=tstart[g])
            quality = base + '_quality_nolosoto.png'
            if fit.get('track') and not per_ms:
                plot_quality(sumsfile, fit, quality, title=name, t0=tstart[g])
            else:
                Path(quality).unlink(missing_ok=True)
    return out


def input_ms_name(ms, inputs):
    """
    Base name of the input MS that a working MS was made from.

    The working copies keep the input base name and add to it: '.<suffix>' (.regularised, .copy, .avg,
    .phaseup, ...) or '_chunk_NNN.ms' (time splits). Of the input names that fit, the longest is taken,
    so that an input whose name starts with the name of another input is not mistaken for it.

    Parameters
    ----------
    ms : str
        Working MS.
    inputs : list of str
        Input MSs (paths or base names).

    Returns
    -------
    str or None
        Base name of the input MS, None when no input name fits.
    """
    name = os.path.basename(os.path.normpath(ms))
    fits = [b for b in (os.path.basename(os.path.normpath(x)) for x in inputs)
            if name == b or name.startswith(b + '.') or name.startswith(b + '_')]
    return max(fits, key=len) if fits else None


def reference_index(mslist, reference, inputs=None):
    """
    Index of the reference MS in mslist.

    Parameters
    ----------
    mslist : list of str
        Working MSs.
    reference : str
        The reference MS (full path or base name), as an input MS or as a working MS.
    inputs : list of str, optional
        Input MSs of the run, to find the working MSs made from the reference. Default: the
        reference only.

    Returns
    -------
    int
        Index of the first MS of mslist that is the reference or was made from it.
    """
    ref = os.path.basename(os.path.normpath(reference))
    for i, ms in enumerate(mslist):
        if os.path.normpath(ms) == os.path.normpath(reference) or os.path.basename(os.path.normpath(ms)) == ref:
            return i
    inputs = list(inputs) + [reference] if inputs is not None else [reference]
    for i, ms in enumerate(mslist):
        if input_ms_name(ms, inputs) == ref:
            return i
    raise ValueError('--polalign-reference ' + reference + ' is not one of the MSs')
