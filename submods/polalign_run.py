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
    all MSs. WSClean refuses an output channel without channels of the MS (in imaging and in a
    predict), so output channels that miss the channels of one of the MSs (band edges of an MS with
    a smaller band, a gap, or output channels narrower than the MS channels) are merged with a
    neighbour.

    Parameters
    ----------
    chan_freqs : list of array_like
        Channel frequencies (Hz), one array per MS.
    channelsout : int or None, optional
        Number of output channels before merging; None sets it from phimax, at most the largest number
        of channels of one MS.
    phimax : float, optional
        Largest |Faraday depth| (rad/m^2) of the model sources, when channelsout is None: the output
        channels are PHI_DLAM2 / phimax wide in lambda^2.

    Returns
    -------
    tuple
        (division frequencies in Hz, ascending, for -channel-division-frequencies; number of channels).
    """
    chan_freqs = [np.unique(np.asarray(f, dtype=float)) for f in chan_freqs]
    fmin = min(f.min() for f in chan_freqs)
    fmax = max(f.max() for f in chan_freqs)
    lam2_lo, lam2_hi = (C_LIGHT / fmax) ** 2, (C_LIGHT / fmin) ** 2
    if channelsout is None:
        nchanmax = max(len(f) for f in chan_freqs)
        channelsout = int(min(max(2, math.ceil((lam2_hi - lam2_lo) * phimax / PHI_DLAM2)), nchanmax))
    channelsout = int(channelsout)
    if channelsout < 2:
        return [], 1
    lam2_edges = np.linspace(lam2_lo, lam2_hi, channelsout + 1)[1:-1]
    divfreqs = list(np.sort(C_LIGHT / np.sqrt(lam2_edges)))
    while divfreqs:  # merge output channels that miss the channels of an MS
        empty = set()
        for f in chan_freqs:
            counts = np.bincount(np.searchsorted(divfreqs, f, side='right'), minlength=len(divfreqs) + 1)
            empty.update(np.flatnonzero(counts == 0).tolist())
        if not empty:
            break
        k = min(empty)
        del divfreqs[k if k < len(divfreqs) else k - 1]
    if not divfreqs:
        return [], 1
    return [float(f) for f in divfreqs], len(divfreqs) + 1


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
# Set to True for a WSClean version in which both are fixed.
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
    With several output channels, each CLEAN component gets a Faraday-thin spectrum (-fit-rm), and with
    rm_deconvolution the peaks are found in Faraday depth (-rm-deconvolution), except with multiscale
    and parallel_deconvolution together.
    With multiscale, at most multiscale_maxscales scales are used: the large scales of a polarised
    model are poorly constrained.
    parallel_deconvolution (sub-image size in pixels, 0 = off) and parallel_gridding follow the
    Stokes-I imaging (--paralleldeconvolution, --parallelgridding).
    """
    cmd = 'wsclean -no-update-model-required -reorder -parallel-reordering 4 -pol QU -join-polarizations '
    if channelsout > 1:
        # -fit-rm: the spectrum of each component is a Faraday-thin lambda^2 sinusoid
        cmd += '-join-channels -squared-channel-joining -fit-rm '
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


def solve_command(ms, h5parm, solint, nchan, rmmax, numthreads=None, freqrange=None):
    """
    DP3 command of the PolAlign step on DATA against MODEL_COLUMN (nothing is written to the MS).
    freqrange (Hz, Hz): solve only on the channels inside it, the band covered by the model.
    """
    cmd = 'DP3 msin=' + ms + ' msin.datacolumn=DATA msout= steps=[pa] '
    if numthreads is not None:
        cmd += 'numthreads=' + str(numthreads) + ' '
    cmd += ('pa.type=PythonDPPP pa.python.module=polalign pa.python.class=PolAlign '
            'pa.h5parm=' + h5parm + ' pa.modelcolumn=' + MODEL_COLUMN + ' pa.solint=' + str(solint)
            + ' pa.nchan=' + str(nchan) + ' pa.rmmax=' + str(rmmax))
    if freqrange is not None:
        cmd += ' pa.freqmin=%.1f pa.freqmax=%.1f' % (freqrange[0], freqrange[1])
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


def summarise(mslist, fits_, gauge, outfile, groupfits=None, psi0_solint=None):
    """
    Write the fit results (before the gauge shift) and the gauge offsets to a json file: per MS and,
    with groupfits, per group.
    """
    def num(x):
        return None if x is None or not np.isfinite(x) else float(x)

    out = {'gauge_psi0_deg': float(np.degrees(gauge[0])), 'gauge_rm': float(gauge[1]),
           'psi0_solint_s': psi0_solint, 'ms': {}, 'groups': {}}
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


def plot_solutions(sumsfile, fit, gauge, outfile, title=''):
    """RM(t) and psi0(t) (after the gauge shift) with their errors, and beta at the band edges, of one MS."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(sumsfile)
    t = (d['time'] - d['time'][0]) / 3600.
    rm = fit['rm'] - gauge[1]
    psi0_t = np.asarray(fit.get('psi0_t', np.full(len(t), fit['psi0'])), dtype=float) - gauge[0]
    psi0_err_t = np.asarray(fit.get('psi0_err_t', np.full(len(t), fit['psi0_err'])), dtype=float)
    psi0_t = np.where(np.isfinite(rm), psi0_t, np.nan)
    fig, ax = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    ax[0].errorbar(t, rm, yerr=fit['rm_err'], fmt='o', ms=3)
    ax[0].set_ylabel('RM (rad m$^{-2}$)')
    ngroup = fit.get('n_ms_group', 1)
    ax[0].set_title(title + ('  (group of %d MSs)' % ngroup if ngroup > 1 else ''))
    ax[1].errorbar(t, np.degrees(psi0_t), yerr=np.degrees(psi0_err_t), fmt='o', ms=3)
    ax[1].set_ylabel(r'$\psi_0$ (deg)')
    lam2 = (C_LIGHT / np.array([d['chan_freqs'].min(), d['chan_freqs'].max()])) ** 2
    for l2 in lam2:
        ax[2].plot(t, np.degrees(psi0_t + rm * l2), 'o', ms=3,
                   label='%.0f MHz' % (C_LIGHT / np.sqrt(l2) / 1e6))
    ax[2].set_ylabel('rotation (deg)')
    ax[2].set_xlabel('time (h)')
    ax[2].legend()
    for a in ax:
        a.tick_params(direction='in', top=True, right=True)
    fig.tight_layout()
    fig.savefig(outfile, dpi=100)
    plt.close(fig)


def _scistyle(ax):
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.minorticks_on()


def plot_lambda2(sumsfile, fit, outfile, title='', maxpanels=32):
    """
    Measured rotation against lambda^2 per solution interval, per frequency group of the robust fit,
    with the fit psi0 + RM_t lambda^2 (relative to the model, before the frame shift). Down-weighted
    groups are open symbols. With more intervals than maxpanels, evenly spaced intervals are shown.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(sumsfile)
    t = (d['time'] - d['time'][0]) / 3600.
    res, w, gfreq = fit['group_residual'], fit['group_weight'], fit['group_freq']
    glam2 = (C_LIGHT / gfreq) ** 2
    nt = len(t)
    blocks = np.arange(nt) if nt <= maxpanels else np.unique(np.round(np.linspace(0, nt - 1, maxpanels)).astype(int))
    ncol = min(8, len(blocks))
    nrow = int(np.ceil(len(blocks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol + 0.6, 1.9 * nrow + 0.8), sharex=True, sharey=True,
                             squeeze=False)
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
    fig.suptitle(title + r'  rotation w.r.t. the model per frequency group and fit $\psi_0$ + RM(t) $\lambda^2$ '
                 + (r'($\psi_0$ = %.2f$^\circ$)' % np.degrees(fit['psi0']) if fit.get('n_psi0', 1) == 1
                    else r'($\psi_0$ per interval)') + '; open: down-weighted', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(outfile, dpi=90)
    plt.close(fig)


def plot_weights(sumsfile, fit, outfile, title=''):
    """
    Robust weights per solution interval and frequency group (top) and the angle residual per
    frequency group, averaged over time with the robust weights (bottom).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(sumsfile)
    t = (d['time'] - d['time'][0]) / 3600.
    res, w, gfreq = fit['group_residual'], fit['group_weight'], fit['group_freq']
    fig, ax = plt.subplots(2, 1, figsize=(8, 6.5), gridspec_kw=dict(height_ratios=(1.3, 1)))
    dt = np.median(np.diff(t)) if len(t) > 1 else 1.
    df = np.median(np.diff(gfreq)) if len(gfreq) > 1 else 1.
    extent = (gfreq[0] / 1e6 - 0.5 * df / 1e6, gfreq[-1] / 1e6 + 0.5 * df / 1e6, t[0] - 0.5 * dt, t[-1] + 0.5 * dt)
    has_data = (fit['group_info'] > 0) & np.isfinite(fit['rm'])[:, None]
    show = np.where(has_data, w, np.nan)
    im = ax[0].imshow(show, aspect='auto', origin='lower', extent=extent, vmin=0, vmax=1, cmap='viridis',
                      interpolation='nearest')
    ax[0].set_facecolor('0.85')  # no data
    fig.colorbar(im, ax=ax[0], label='robust weight')
    ax[0].set_ylabel('time (h)')
    ax[0].set_title(title + '  down-weighted: %.0f%% of the weight' % (100. * fit['downweighted']))
    ok = np.isfinite(res) & has_data
    for weighted, style, label in ((False, 'o', 'all intervals'), (True, 's', 'robust weights')):
        ww = np.where(ok, w if weighted else 1., 0.)
        z = np.sum(ww * np.exp(2j * np.where(ok, res, 0.)), axis=0)
        mean = np.where(np.abs(z) > 0, np.degrees(0.5 * np.angle(z)), np.nan)
        ax[1].plot(gfreq / 1e6, mean, style, ms=4, mfc='none' if not weighted else None, label=label)
    ax[1].axhline(0, color='0.5', lw=0.8)
    ax[1].set_xlabel('frequency (MHz)')
    ax[1].set_ylabel('mean residual (deg)')
    ax[1].legend(fontsize=8)
    ax[1].set_xlim(extent[0], extent[1])
    for a in ax:
        _scistyle(a)
    fig.tight_layout()
    fig.savefig(outfile, dpi=90)
    plt.close(fig)


def gauge_and_write(mslist, h5parms, reference='mean', rmmax=10., summaryfile=None, plotdir=None, msgroup=None,
                    psi0_solint=None):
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

    Returns
    -------
    dict
        The summary (see summarise).
    """
    ref = 'mean' if reference == 'mean' else reference_index(mslist, reference)
    sums = [h5 + '.sums.npz' for h5 in h5parms]
    fits_, gauge, groupfits = align_and_write(sums, h5parms, reference=ref, rmmax=rmmax, direction='[MODEL_DATA]',
                                              msgroup=msgroup, psi0_solint=psi0_solint)
    out = summarise(mslist, fits_, gauge, summaryfile, groupfits=groupfits, psi0_solint=psi0_solint) \
        if summaryfile is not None else None
    if plotdir is not None:
        for ms, sumsfile, fit in zip(mslist, sums, fits_):
            plotfile = plotdir(ms)
            plot_solutions(sumsfile, fit, gauge, plotfile, title=os.path.basename(ms))
            base = plotfile[:-len('_nolosoto.png')] if plotfile.endswith('_nolosoto.png') else plotfile[:-4]
            plot_lambda2(sumsfile, fit, base + '_lambda2_nolosoto.png', title=os.path.basename(ms))
            plot_weights(sumsfile, fit, base + '_weights_nolosoto.png', title=os.path.basename(ms))
    return out


def reference_index(mslist, reference):
    """Index of the reference MS (full path or base name) in mslist."""
    for i, ms in enumerate(mslist):
        if os.path.normpath(ms) == os.path.normpath(reference) or os.path.basename(os.path.normpath(ms)) == os.path.basename(os.path.normpath(reference)):
            return i
    raise ValueError('--polalign-reference ' + reference + ' is not one of the MSs')
