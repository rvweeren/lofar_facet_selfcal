"""Settings of --auto for direction-independent self-calibration of uGMRT data."""
import copy
import math
import os
import re

import numpy as np

from submods.h5_helpers.solution_flagging import typical_noise
from submods.runtime_utils import get_logger, terminal_print

AUTO_IMSIZE = 9600  # with the default pixel scales a bit more than twice the FWHM of the primary beam
NCYCLES = 8
SMOOTH_START = 6  # first cycle with a smoothness constraint
MAX_NOISE = 0.05  # typical variance (radian squared) of the phase solutions from which the solution intervals are increased
# number of scalarphase and complexgain solutions along frequency below which the frequency intervals are made smaller, and
# the time intervals longer by the same factor; at most by MAX_NARROWING, to follow the changes in time
NARROW_SOLUTIONS = (20, 7)
MAX_NARROWING = 2.
MIN_SOLUTIONS = 20  # along frequency, for the recognition of bad solutions
INPUT_AOFLAGGER_STRATEGY = 'bandpass1GMRT_StokesI.lua'
AOFLAGGER_STRATEGY = 'spikyGMRT_RRLL.lua'
START_MODELS = ('startfromtgss', 'startfromvlass', 'startfromgsm', 'startfromsurveys', 'startfromimage', 'skymodel',
                'skymodelpointsource', 'wscleanskymodel', 'skymodelsetjy', 'startfromcorrecteddata')


def smoothness_mhz(freq):
    """Frequency smoothness (MHz) of the solves for a central frequency (Hz): bands 2, 3, 4 and 5."""
    for upper, smoothness in ((250e6, 15.), (500e6, 30.), (900e6, 50.)):
        if freq < upper:
            return smoothness
    return 75.


def free_widths(smoothness, bandwidth=None):
    """
    Frequency intervals of the scalarphase and complexgain solves without a smoothness constraint.

    Narrow-band data get smaller intervals, because bad solutions are recognised from the solutions along frequency.

    Parameters
    ----------
    smoothness : float
        Smoothness (MHz) of the band, see smoothness_mhz.
    bandwidth : float, optional
        Bandwidth of the data in Hz.

    Returns
    -------
    list of (float, float)
        For both solves the interval in MHz, and the factor by which it is smaller than for wide-band data.
    """
    widths = []
    for normal, number in ((smoothness / 13, NARROW_SOLUTIONS[0]), (smoothness / 4.3, NARROW_SOLUTIONS[1])):
        factor = 1. if bandwidth is None else min(max(normal * number / (bandwidth / 1e6), 1.), MAX_NARROWING)
        widths.append((normal / factor, factor))
    return widths


def free_nchan(smoothness, bandwidth=None):
    """The frequency intervals of free_widths in the form of --nchan-list."""
    return [f'{width:.1f}MHz' for width, _ in free_widths(smoothness, bandwidth)]


# settings of the last cycles, filled in by auto_settings if the user leaves the solves to --auto
_SMOOTH = {}


def solution_intervals(freq, bandwidth=None):
    """
    Time intervals of the scalarphase and complexgain solves: longer in band 5 (weaker sources, slower ionosphere).

    With the smaller frequency intervals of narrow-band data (see free_widths) they are longer by the same factor, which
    keeps the signal per solution the same.
    """
    intervals = ['16s', '1min'] if freq < 900e6 else ['32s', '2min']
    factors = [factor for _, factor in free_widths(smoothness_mhz(freq), bandwidth)]
    return [interval if factor == 1 else f'{factor * _seconds(interval):.0f}s' for interval, factor in zip(intervals, factors)]


def _double(interval):
    number, unit = re.fullmatch(r'([0-9.]+) *([A-Za-z]*)', str(interval)).groups()
    return f'{2 * float(number):g}{unit}'


def _seconds(interval):
    number, unit = re.fullmatch(r'([0-9.]+) *([a-z]*)', str(interval)).groups()
    return float(number) * {'s': 1, 'sec': 1, 'm': 60, 'min': 60, 'h': 3600, 'hr': 3600}[unit]


def _double_all(intervals):
    for solve in intervals:
        solve[:] = [_double(interval) for interval in solve]


def adapt_intervals(cycle, mslist, bandwidth, nchan_list, solint_list):
    """
    Double the solution intervals if the phase solutions of the previous cycle were too noisy.

    The intervals balance the signal per solution against how fast the solutions change. The frequency intervals
    are doubled as long as enough solutions are left to recognise bad ones, then the time intervals. The lists of
    the solves (per solve and per MS) are changed in place. In a restarted run the intervals of the previous cycle
    are taken over first.

    Parameters
    ----------
    cycle : int
        Selfcal cycle that starts now.
    mslist : list of str
        Measurement Sets of the solves.
    bandwidth : float
        Bandwidth in Hz.
    nchan_list, solint_list : list
        Intervals per solve and per MS.

    Returns
    -------
    str or None
        What was doubled because of the noise: 'frequency', 'time' or None.
    """
    if not _SMOOTH or _SMOOTH['done'] or cycle < 1:
        return None
    files = [f'h5_solutions/scalarphase0_selfcalcycle{cycle - 1:03d}_{os.path.basename(ms)}.h5' for ms in mslist]
    found = [typical_noise(name) for name in files if os.path.isfile(name)]
    found = [f for f in found if f is not None]
    if not found:
        return None
    noise, seconds, width = (float(np.median(column)) for column in zip(*found))
    smooth = cycle > _SMOOTH['start']  # the previous cycle had a smoothness constraint
    while seconds > 1.5 * _seconds(solint_list[0][0]):
        _double_all(solint_list)
    while not smooth and width > 1.5e6 * _megahertz(nchan_list[0][0]):
        _double_all(nchan_list)
    if smooth or noise < MAX_NOISE:
        return None
    if bandwidth / (2e6 * _megahertz(nchan_list[0][0])) >= MIN_SOLUTIONS:
        changed, intervals = 'frequency', nchan_list
    else:
        changed, intervals = 'time', solint_list
    _double_all(intervals)
    terminal_print(f'--auto: the phase solutions are noisy (typically {math.degrees(math.sqrt(noise)):.0f} deg): the {changed} '
                   f'intervals of the solves are doubled to {[solve[0] for solve in intervals]}')
    return changed


def _megahertz(interval):
    return float(str(interval).replace('MHz', ''))


def smooth_start(start, stop):
    """First cycle with a smoothness constraint: the last two cycles of a short run, but not before cycle 3."""
    if stop is None or start >= SMOOTH_START:
        return SMOOTH_START
    return min(SMOOTH_START, max(3, stop - 2))


def cycle_settings(cycle, args, nchan_list, smoothnessconstraint_list):
    """
    Change the solves to a smoothness constraint in the last cycles of an --auto uGMRT run.

    The first cycles have independent solutions in frequency, in which bad data are recognised and flagged
    (--flag-noisy-solutions). The lists of the solves (per solve and per MS) are changed in place.
    """
    if not _SMOOTH or cycle < _SMOOTH['start'] or _SMOOTH['done']:
        return
    for k, smoothness in enumerate(_SMOOTH['smoothness']):
        nchan_list[k][:] = [1] * len(nchan_list[k])
        smoothnessconstraint_list[k][:] = [smoothness] * len(smoothnessconstraint_list[k])
    # the outlier test takes real changes for errors now that there are many frequencies
    args['doflagging'] = False
    _SMOOTH['done'] = True
    terminal_print(f'--auto: from cycle {cycle} the solves have a smoothness constraint of {_SMOOTH["smoothness"]} MHz')


def update_solves(cycle, mslist, bandwidth, args, nchan_list, solint_list, smoothnessconstraint_list):
    """
    Settings of the solves of a cycle of an --auto uGMRT run: adapt_intervals and cycle_settings.

    Lists that changed are written to the log in the form that the HTML report reads (as in submods/solints.py).
    """
    settings = dict(solint=solint_list, nchan=nchan_list, smoothnessconstraint=smoothnessconstraint_list)
    before = copy.deepcopy(settings)
    adapt_intervals(cycle, mslist, bandwidth, nchan_list, solint_list)
    cycle_settings(cycle, args, nchan_list, smoothnessconstraint_list)
    for name, values in settings.items():
        if values != before[name]:
            get_logger().info('%s: %s', name, values)


def auto_settings(args, freq, applied, defaults, phases=False, bandwidth=None):
    """
    Fill in the --auto settings for a direction-independent uGMRT run.

    Options that the user gave win: a setting is only changed if it still has its default value. If the
    user gave --soltype-list, none of the lists of the solves are changed.

    Parameters
    ----------
    args : dict
        facetselfcal options, changed in place.
    freq : float
        Central frequency (Hz).
    applied : bool
        True if all input MSs are --gmrtcal target outputs. They are bandpass calibrated and flagged, so the
        first AOFlagger pass is left out.
    defaults : callable
        Gives the default of an option from its name (ArgumentParser.get_default).
    phases : bool, optional
        True if the phases of a phase calibrator were applied to all input MSs. The run then starts from an image
        of the data, which has the positions of the phase calibrator, and not from the low-resolution sky model.
    bandwidth : float, optional
        Smallest bandwidth (Hz) of the input MSs, for the solution intervals of narrow-band data.

    Returns
    -------
    list of str
        Names of the changed settings.
    """
    changed = []
    _SMOOTH.clear()

    def setting(name, value):
        if args[name] in (None, defaults(name)) and args[name] != value:
            args[name] = value
            changed.append(name)

    if args['soltype_list'] == defaults('soltype_list'):
        setting('soltype_list', ['scalarphase', 'complexgain'])
        setting('soltypecycles_list', [0, 2])
        smoothness = smoothness_mhz(freq)
        free = args['nchan_list'] == defaults('nchan_list') and \
            args['smoothnessconstraint_list'] == defaults('smoothnessconstraint_list')
        setting('solint_list', solution_intervals(freq, bandwidth if free else None))
        if free:
            # independent solutions first, for the flagging; the width is a compromise between signal and detail
            setting('nchan_list', free_nchan(smoothness, bandwidth))
            args['smoothnessconstraint_list'] = [0., 0.]
            setting('doflagslowphases', False)
            setting('flag_noisy_solutions', True)
        else:
            setting('nchan_list', [1, 1])
            setting('smoothnessconstraint_list', [smoothness] * 2)
    if args['nchan_list'] == free_nchan(smoothness_mhz(freq), bandwidth) and args['smoothnessconstraint_list'] == [0., 0.]:
        _SMOOTH.update(start=smooth_start(args['start'], args['stop'] or (NCYCLES if args['start'] == 0 else None)),
                       smoothness=[smoothness_mhz(freq)] * 2, done=False)
    if not phases and not any(args[name] for name in START_MODELS):
        setting('startfromsurveys', True)
    setting('multiscale', True)
    setting('multiscalemaxscales', 6)
    # amplitude solutions far from 1 are bad data
    if args['clipsolutions'] == defaults('clipsolutions'):
        setting('clipsolutions', True)
        setting('clipsolhigh', 2.0)
        setting('clipsollow', 0.5)
        if not _SMOOTH:
            setting('doflagging', False)
    setting('removemostlyflaggedstations', True)
    if args['aoflagger'] is None:
        setting('aoflagger', not applied)
    setting('aoflagger_strategy', INPUT_AOFLAGGER_STRATEGY)
    setting('preapplybandpassH5_updateweights', False)
    if not applied and args['preapplybandpassH5_list'][0] is not None:
        setting('aoflagger_afterbandpassapply', True)
        setting('aoflagger_strategy_afterbandpassapply', 'defaultGMRT_RRLL.lua')
    # AOFlagger during the self-calibration only if the user asks for it: it can remove a large part of the good data
    # on short baselines
    for column, cycle in (('correcteddata', 3), ('residualdata', 4)):  # after the first amplitude solves
        if args['aoflagger_' + column]:
            setting('aoflagger_strategy_' + column, AOFLAGGER_STRATEGY)
            setting('aoflagger_' + column + '_selfcalcycle_list', [cycle])
    setting('flag_constant_interference', True)
    if args['start'] == 0:
        setting('stop', NCYCLES)
    # the weights of uGMRT data come from the noise, measured on the residual data after the last cycle
    setting('compute_weightspectrum', True)
    if args['compute_weightspectrum']:
        args['createresidualdatacolumn'] = True
    return changed


def report(args, changed, applied, phases=False):
    """Print what --auto does for these data."""
    if applied:
        terminal_print('--auto: all input MSs are --gmrtcal outputs (bandpass calibrated and flagged): the fixed list of '
                       'bad frequency ranges and the first AOFlagger pass are left out (use --aoflagger to run it anyway)')
    elif args['preapplybandpassH5_list'][0] is None:
        terminal_print('WARNING: --auto needs uGMRT data with a bandpass and flux scale calibration: use --gmrtcal, or '
                       'give the bandpass with --preapplybandpassH5-list. Continuing with the data as they are')
    if phases and not any(args[name] for name in START_MODELS):
        terminal_print('--auto: the phases of a phase calibrator were applied to all input MSs: the starting model is '
                       'the first image of the data')
    terminal_print('--auto settings for the GMRT: ' + ', '.join(f'{name}={args[name]}' for name in changed))
    if _SMOOTH:
        terminal_print(f'--auto: independent solutions in frequency before cycle {_SMOOTH["start"]}, and from that cycle a '
                       f'smoothness constraint of {_SMOOTH["smoothness"]} MHz')
