"""How deep WSClean cleaned each selfcal image, and the niter that would have been needed.

After each imaging cycle, the WSClean log of the selfcal image (written by ``run(...,
logfile=...)`` in ``makeimage``) is read to find out why CLEAN stopped: at the final threshold, at
the iteration limit (``-niter``), at the major-iteration limit (``-nmiter``) or at WSClean's limit on the
major iterations after the auto-mask threshold (``-auto-mask-nmiter``, default 2, not set by
facetselfcal). When niter was the
limit, the number of iterations needed to reach the final threshold is estimated from the
iterations and thresholds of the earlier major cycles of the same run, with a power law
n ~ T**(-beta) in two stages: down to the auto-mask threshold (T_am, ``-auto-mask`` times the noise)
CLEAN works on the whole image, below it only inside the mask, where the number of iterations
grows more slowly (beta 0.4-0.6 measured on completed runs, against 1.1-1.5 above T_am):

    n_needed  = iterations_used * (T_last / T_am) ** beta_unmasked * (T_am / T_end) ** beta_masked
                (only the masked factor, with T_last instead of T_am, for a stop below T_am)
    suggested = 1.25 * n_needed, rounded up to a multiple of 1000, between 1.5x and 8x niter

T_end is the final threshold (``-auto-threshold`` times the noise WSClean estimated), T_last the
residual peak at the stop, and each beta the slope of log(cumulative iterations) against
log(major-cycle threshold), fitted over the last major cycles of that stage (a default with too
few cycles). The result is logged
(``NITER_CHECK_MARKER`` line in selfcal.log), stored per cycle in ``misc/auto_niter.json`` and shown
in the HTML report. With parallel deconvolution, each sub-image has its own iteration count and
-niter limits each of them; WSClean prints "maximum number of iterations was reached" also for
sub-images below their threshold, so the largest count and the "sub-images finished, but nr. of
iterations reached at least once" message, not that message, decide whether niter was the limit.

The check always reports. With ``--auto-niter``, niter is raised to the suggested value for the
next cycle (see :func:`decide_next`): only when niter stopped CLEAN more than 1.15x above the final
threshold, never lowered, not when the noise rose by more than 5% since the previous cycle, and at
most ``--auto-niter-max`` (by default 10x the starting niter). On a restart (``--start``), the
grown niter is kept only when the CLEAN settings of the first image are the same as in the earlier
run (:func:`restart_niter`, :func:`restart_settings_check`); otherwise niter is reset to its
starting value.
"""
import json
import math
import os
import re
import shlex

from submods.runtime_utils import COMMAND_LOG_HEADER, _track_resource_step, get_logger, terminal_print

# selfcal.log line with the result for a cycle; must match NITER_CHECK_MARKER and the regex in
# facetselfcal/report.py
NITER_CHECK_MARKER = 'niter check:'
STATE_FILE = os.path.join('misc', 'auto_niter.json')
LOG_DIR = os.path.join('misc', 'wsclean_logs')

# niter counts as the limit from this fraction of niter (parallel deconvolution can stop a little
# short of the exact count)
NITER_REACHED_FRACTION = 0.98
# update only when the residual peak at the stop is more than this factor above the final threshold
MIN_RATIO = 1.15
# margin on the extrapolated number of iterations
MARGIN = 1.25
# limits on one update, relative to the niter used
MIN_GROWTH = 1.5
MAX_GROWTH = 8.0
# power-law slope per stage (above / below the auto-mask threshold): fit over this many major
# cycles of the stage (at least MIN_FIT_POINTS), clipped to [BETA_MIN, BETA_MAX]; the default with
# too few cycles (BETA_DEFAULT above the auto-mask threshold, BETA_MASKED_DEFAULT below it; 0.7 errs
# a little high, measured 0.4-0.6); below BETA_GUARD the iterations do not lower the peak (cleaning
# noise or sidelobes) and niter is not raised
FIT_POINTS = 3
MIN_FIT_POINTS = 3
BETA_MIN, BETA_MAX, BETA_DEFAULT, BETA_MASKED_DEFAULT, BETA_GUARD = 0.5, 1.5, 1.0, 0.7, 0.3
ROUND_TO = 1000
# --auto-niter: niter is not raised when the noise WSClean estimated rose by more than this factor
# since the previous cycle (calibration or CLEAN diverging), and by default not beyond this factor
# times the starting niter (--auto-niter-max)
NOISE_GUARD = 1.05
MAX_TOTAL_GROWTH = 10

# CLEAN settings stored per image, compared on a restart: a change resets niter to its starting value
SETTINGS_OPTIONS = ('-size', '-scale', '-weight', '-minuv-l', '-maxuv-l', '-taper-gaussian', '-taper-tukey',
                    '-taper-inner-tukey', '-parallel-deconvolution', '-multiscale', '-multiscale-scale-bias',
                    '-multiscale-max-scales', '-multiscale-scales', '-channels-out', '-fit-spectral-pol',
                    '-mgain', '-gain', '-auto-mask', '-auto-threshold', '-threshold', '-local-rms',
                    '-local-rms-window', '-iuwt')

_UNITS = {'nJy': 1e-9, 'µJy': 1e-6, 'μJy': 1e-6, 'uJy': 1e-6, 'mJy': 1e-3, 'Jy': 1.0, 'kJy': 1e3, 'KJy': 1e3}
_NUM = r'([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)'
_UNIT = r'\s*(nJy|µJy|μJy|uJy|mJy|kJy|KJy|Jy)'
_RE_DECONV = re.compile(r'== Deconvolving \((\d+)\) ==')
_RE_ITER = re.compile(r'(?:\((\d+)\)\s*)?Iteration (\d+)\s*[,:]\s*(?:scale \d+ px\s*:\s*)?' + _NUM + _UNIT)
_RE_START = re.compile(r'Start peak=' + _NUM + _UNIT + r',\s*major iteration threshold=' + _NUM + _UNIT
                       + r'(\s*\(final\))?')
_RE_SIGMA = re.compile(r'Estimated standard deviation of background noise:\s*' + _NUM + _UNIT)
_RE_STOPPED = re.compile(r'Stopped on peak ' + _NUM + _UNIT + r',\s*because (.*)')
_RE_FINISHED = re.compile(r'Cleaning finished because (.*)')
_RE_PERFORMED = re.compile(r'Performed (\d+) iterations in total(?:,\s*(\d+) in this major iteration)?')
# Hogbom clean (WSClean 3.8) prints these instead of 'Start peak=..., major iteration threshold=...'
_RE_INITIAL = re.compile(r'Initial peak:\s*' + _NUM + _UNIT)
_RE_NEXT_MAJOR = re.compile(r'Next major iteration at:\s*' + _NUM + _UNIT)
# WSClean 3.8 timing table: '  invert   72   12.031   68.970   1.118' (wall time in the first column)
_RE_JOB_TIME = re.compile(r'^\s*(invert|predict|deconvolution)\s+\d+\s+([0-9.]+)\s+[0-9.]+\s+[0-9.]+\s*$')
_RE_MAJOR_DONE = re.compile(r'(\d+) major iterations were performed')
_RE_TIMES = re.compile(r'Inversion:\s*([0-9:.]+),\s*prediction:\s*([0-9:.]+),\s*deconvolution:\s*([0-9:.]+)')
_RE_SUBIMAGES = re.compile(r'\d+ / \d+ sub-images finished(,? but nr\. of iterations reached at least once)?:\s*(.*)')


def wsclean_logfile(imageout):
    """Path of the copy of the WSClean output for the image ``imageout`` (the WSClean -name)."""
    return os.path.join(LOG_DIR, os.path.basename(str(imageout)) + '.log')


def _jy(value, unit):
    return float(value) * _UNITS[unit]


def _seconds(text):
    try:
        parts = [float(p) for p in text.split(':')]
    except ValueError:
        return None
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60.0 + p
    return seconds


def _threshold_value(text):
    """WSClean -threshold value in Jy ('0.001', '1mJy', '50uJy')."""
    m = re.fullmatch(_NUM + r'\s*(nJy|µJy|μJy|uJy|mJy|kJy|KJy|Jy)?', str(text).strip())
    if not m:
        return None
    return float(m.group(1)) * (_UNITS[m.group(2)] if m.group(2) else 1.0)


def command_settings(command):
    """
    Deconvolution settings from a WSClean command line (tolerant: no Measurement Sets needed).

    Returns
    -------
    dict
        ``niter``, ``nmiter`` (int or None), ``auto_threshold``, ``auto_mask``, ``threshold`` (float
        or None), and the flags ``local_rms``, ``parallel``, ``multiscale``, ``predict``,
        ``make_psf_only``.
    """
    try:
        tokens = shlex.split(command or '')
    except ValueError:
        tokens = (command or '').split()

    def value(opt):
        val = None
        for i, tok in enumerate(tokens[:-1]):
            if tok == opt:
                val = tokens[i + 1]
        return val

    def number(opt, kind=float):
        val = value(opt)
        try:
            return kind(val) if val is not None else None
        except ValueError:
            return None

    return {
        'niter': number('-niter', int),
        'nmiter': number('-nmiter', int),
        'auto_threshold': number('-auto-threshold'),
        'auto_mask': number('-auto-mask'),
        'threshold': _threshold_value(value('-threshold')) if value('-threshold') is not None else None,
        'local_rms': '-local-rms' in tokens or '-local-rms-window' in tokens,
        'parallel': (number('-parallel-deconvolution', int) or 0) > 0,
        'multiscale': '-multiscale' in tokens,
        'predict': '-predict' in tokens,
        'make_psf_only': '-make-psf-only' in tokens,
    }


def _new_cycle(index, iterations):
    return {'index': index, 'thresholds': [], 'final': False, 'start_peaks': [], 'idle_peaks': [],
            'iter_start': iterations, 'iter_end': iterations, 'last_peak': None, 'stopped_peak': None,
            'sigma': None}


def parse_wsclean_log(text):
    """
    Read a WSClean log (the output of one imaging run).

    Parameters
    ----------
    text : str
        The log. A first line starting with ``COMMAND_LOG_HEADER`` gives the WSClean command.

    Returns
    -------
    dict
        ``command`` (str or None); ``iterations`` (the largest iteration count; with parallel
        deconvolution each sub-image has its own count, carried over between major cycles, and
        -niter limits each of them); ``cycles`` (one dict per major cycle, ``== Deconvolving (k)
        ==``, with ``thresholds``, ``final``, ``start_peaks``, ``idle_peaks`` (start peaks of
        sub-images that stopped at niter without iterating: their residual peaks), ``iter_start``,
        ``iter_end``, ``last_peak``, ``stopped_peak``, ``sigma``, values in Jy); ``events`` (the
        order of the stopping messages: 'final', 'minor', 'niter', 'automask_continue',
        'subimages_continue', 'subimages_finished', 'subimages_niter', 'max_minor', 'max_major',
        'automask_nmiter');
        ``n_major``; ``sigma`` (last noise estimate, Jy); ``times`` (inversion, prediction,
        deconvolution in seconds) or None.
    """
    command = None
    cycles = []
    events = []
    iterations = 0
    n_major_done = None
    times = None
    sigma = None
    current = None
    pending_start = None  # start peak of a (sub-image) minor loop that has not iterated yet
    job_times = {}
    for line in re.split(r'[\r\n]+', text):
        if command is None and line.startswith(COMMAND_LOG_HEADER):
            command = line[len(COMMAND_LOG_HEADER):].strip()
            continue
        m = _RE_DECONV.search(line)
        if m:
            current = _new_cycle(int(m.group(1)), iterations)
            cycles.append(current)
            continue
        m = _RE_ITER.search(line)
        if m:
            n = int(m.group(2))
            iterations = max(iterations, n)
            if current is None:
                current = _new_cycle(len(cycles) + 1, 0)
                cycles.append(current)
            current['iter_end'] = max(current['iter_end'], n)
            current['last_peak'] = abs(_jy(m.group(3), m.group(4)))
            pending_start = None
            continue
        m = _RE_START.search(line)
        if m:
            if current is None:
                current = _new_cycle(len(cycles) + 1, iterations)
                cycles.append(current)
            pending_start = abs(_jy(m.group(1), m.group(2)))
            current['start_peaks'].append(pending_start)
            current['thresholds'].append(_jy(m.group(3), m.group(4)))
            current['final'] = current['final'] or bool(m.group(5))
            continue
        m = _RE_INITIAL.search(line)
        if m:
            if current is None:
                current = _new_cycle(len(cycles) + 1, iterations)
                cycles.append(current)
            pending_start = abs(_jy(m.group(1), m.group(2)))
            current['start_peaks'].append(pending_start)
            continue
        m = _RE_NEXT_MAJOR.search(line)
        if m:
            if current is not None:
                current['thresholds'].append(_jy(m.group(1), m.group(2)))
            continue
        m = _RE_SIGMA.search(line)
        if m:
            sigma = _jy(m.group(1), m.group(2))
            if current is not None:
                current['sigma'] = sigma
            continue
        m = _RE_STOPPED.search(line)
        if m:
            reason = m.group(3)
            if current is not None:
                current['stopped_peak'] = abs(_jy(m.group(1), m.group(2)))
            if 'maximum number of iterations' in reason:
                events.append('niter')
            elif 'minor-loop threshold' in reason:
                events.append('minor')
            elif 'threshold' in reason:
                events.append('final')
            continue
        m = _RE_FINISHED.search(line)
        if m:
            reason = m.group(1)
            if 'maximum number of iterations' in reason:
                events.append('niter')
                if pending_start is not None and current is not None:
                    current['idle_peaks'].append(pending_start)
            elif 'threshold' in reason:
                events.append('final')
            continue
        if 'Minor loop finished, continuing cleaning' in line:
            events.append('minor')
            continue
        if 'Auto-masking threshold reached; continuing' in line:
            events.append('automask_continue')
            continue
        # -auto-mask-nmiter: 'Performed 2 major iterations after reaching the auto-mask threshold. The
        # stopping criterion is 2: not continuing deconvolution.'
        if 'major iterations after reaching the auto-mask threshold' in line:
            events.append('automask_nmiter')
            continue
        if 'Maximum number of minor deconvolution iterations was reached' in line:
            events.append('max_minor')
            continue
        if re.search(r'[Mm]aximum number of major (deconvolution )?iterations', line):
            events.append('max_major')
            continue
        m = _RE_SUBIMAGES.search(line)
        if m:
            if m.group(1):
                events.append('subimages_niter')
            events.append('subimages_continue' if 'Continue' in m.group(2) else 'subimages_finished')
            continue
        m = _RE_PERFORMED.search(line)
        if m:
            iterations = max(iterations, int(m.group(1)))
            if current is not None:
                current['iter_end'] = max(current['iter_end'], int(m.group(1)))
            if m.group(2) is None or int(m.group(2)) > 0:
                pending_start = None
            continue
        m = _RE_JOB_TIME.search(line)
        if m:
            key = {'invert': 'inversion', 'predict': 'prediction', 'deconvolution': 'deconvolution'}[m.group(1)]
            job_times[key] = float(m.group(2))
            continue
        m = _RE_MAJOR_DONE.search(line)
        if m:
            n_major_done = int(m.group(1))
            continue
        m = _RE_TIMES.search(line)
        if m and times is None:
            times = {'inversion': _seconds(m.group(1)), 'prediction': _seconds(m.group(2)),
                     'deconvolution': _seconds(m.group(3))}
    if times is None and job_times:
        times = {k: job_times.get(k) for k in ('inversion', 'prediction', 'deconvolution')}
    return {'command': command, 'iterations': iterations, 'cycles': cycles, 'events': events,
            'n_major': n_major_done if n_major_done is not None else len(cycles), 'sigma': sigma,
            'times': times}


def _fit_beta(points):
    """Slope beta of log(n) = c - beta log(T) by least squares; None for fewer than 2 distinct T."""
    if len(points) < 2:
        return None
    xs = [math.log(t) for t, _ in points]
    ys = [math.log(n) for _, n in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    return -sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def diagnose(parsed, settings=None):
    """
    Why CLEAN stopped, how far from the final threshold, and the niter that would be needed.

    Parameters
    ----------
    parsed : dict
        Output of :func:`parse_wsclean_log`.
    settings : dict or None
        Output of :func:`command_settings`; taken from the logged command if None.

    Returns
    -------
    dict
        Diagnostics (JSON-serialisable): ``niter``, ``nmiter``, ``iterations``, ``reason`` ('threshold',
        'niter', 'nmiter', 'auto-mask-nmiter' or 'unknown'), ``n_major``, ``sigma``, ``auto_threshold``, ``t_end``,
        ``t_last``, ``ratio``, ``t_automask`` (auto-mask threshold, or None), ``beta_unmasked`` /
        ``beta_masked`` (used per stage) with ``beta_unmasked_fit`` / ``beta_masked_fit`` (fitted, or
        None), ``beta`` / ``beta_fit`` / ``n_fit_points`` (of the stage where CLEAN stopped),
        ``points`` ([threshold, cumulative iterations] per major cycle), ``n_needed``,
        ``n_automask`` (iterations at the auto-mask threshold, for the chart),
        ``suggested`` (or None), ``rule`` (what decided the suggestion), ``times``,
        ``extra_deconvolution_time``, ``parallel``, ``multiscale``, ``local_rms``.
    """
    if settings is None:
        settings = command_settings(parsed.get('command'))
    niter = settings.get('niter') or 0
    nmiter = settings.get('nmiter')
    iterations = parsed['iterations']
    parallel = settings.get('parallel', False)
    events = parsed['events']

    # last stopping message; the sub-image "maximum number of iterations" messages of parallel
    # deconvolution are not reliable (also printed by sub-images below their threshold) and are left
    # out; "sub-images finished, but nr. of iterations reached at least once" is reliable
    significant = {'final', 'minor', 'automask_continue', 'subimages_continue', 'max_minor', 'automask_nmiter'}
    if not parallel:
        significant.add('niter')
    last_event = next((e for e in reversed(events) if e in significant), None)
    niter_hit = niter > 0 and (iterations >= NITER_REACHED_FRACTION * niter or 'subimages_niter' in events
                               or (not parallel and ('max_minor' in events or last_event == 'niter')))
    if niter_hit:
        reason = 'niter'
    elif last_event == 'final':
        reason = 'threshold'
    elif last_event == 'automask_nmiter':
        reason = 'auto-mask-nmiter'
    elif nmiter and parsed['n_major'] >= nmiter:
        reason = 'nmiter'
    else:
        reason = 'unknown'

    # residual peak at the stop, from the last major cycle: the start peaks of (sub-)images that
    # stopped at niter without iterating (after a stop at niter, multi-scale clean starts one more
    # major cycle that stops at once; with parallel deconvolution, sub-images that used up their
    # iterations), and the peak where CLEAN stopped ('Stopped on peak', else the last printed peak)
    t_last = None
    cycles = [c for c in parsed['cycles'] if c['start_peaks'] or c['last_peak'] is not None
              or c['stopped_peak'] is not None]
    if cycles:
        last = cycles[-1]
        values = list(last['idle_peaks'])
        if last['stopped_peak'] is not None:
            values.append(last['stopped_peak'])
        elif last['last_peak'] is not None:
            values.append(last['last_peak'])
        if not values and last['start_peaks']:
            values = last['start_peaks']
        t_last = max(values) if values else None

    sigma = parsed['sigma']
    auto_threshold = settings.get('auto_threshold')
    candidates = []
    if auto_threshold and sigma:
        candidates.append(auto_threshold * sigma)
    if settings.get('threshold'):
        candidates.append(settings['threshold'])
    t_end = max(candidates) if candidates else None
    if reason == 'threshold':
        # WSClean prints a peak only now and then, so the last one printed is above the final
        # residual peak; the final threshold was reached, so no ratio
        t_last = None
    ratio = t_last / t_end if (t_last is not None and t_end) else None

    # (threshold, cumulative iterations) at the end of each major cycle that did iterations and
    # ended at its threshold (not at niter); the deepest threshold of the cycle (a major cycle can
    # run several rounds with lower thresholds, e.g. after "Continuing image-based deconvolution with
    # auto-mask", and with parallel deconvolution WSClean prints the counts of one sub-image only,
    # whose last round is the deepest)
    points = []
    for c in parsed['cycles']:
        threshold = min(c['thresholds']) if c['thresholds'] else None
        if threshold is None or threshold <= 0 or c['iter_end'] <= c['iter_start'] or c['iter_end'] <= 0:
            continue
        if niter > 0 and c['iter_end'] >= NITER_REACHED_FRACTION * niter:
            continue
        points.append([threshold, c['iter_end']])
    # two stages: above and below the auto-mask threshold (CLEAN of the whole image, then only
    # inside the mask)
    auto_mask = settings.get('auto_mask')
    t_automask = (auto_mask * sigma if (auto_mask and sigma and auto_threshold and auto_mask > auto_threshold)
                  else None)

    def stage_beta(stage_points, default):
        use = stage_points[-FIT_POINTS:]
        fit = _fit_beta(use) if len(use) >= MIN_FIT_POINTS else None
        used = min(max(fit, BETA_MIN), BETA_MAX) if fit is not None else default
        return used, fit, len(use)

    if t_automask:
        unmasked = [p for p in points if p[0] >= 0.999 * t_automask]
        masked = [p for p in points if p[0] < 0.999 * t_automask]
    else:
        unmasked, masked = points, []
    beta_unmasked, beta_unmasked_fit, n_unmasked = stage_beta(unmasked, BETA_DEFAULT)
    beta_masked, beta_masked_fit, n_masked = stage_beta(masked, BETA_MASKED_DEFAULT)
    # the stage where CLEAN stopped (for the guard and the summary)
    in_masked = bool(t_automask and t_last is not None and t_last <= t_automask)
    beta, beta_fit, n_fit = ((beta_masked, beta_masked_fit, n_masked) if in_masked
                             else (beta_unmasked, beta_unmasked_fit, n_unmasked))

    times = parsed.get('times')
    diag = {'niter': niter, 'nmiter': nmiter, 'iterations': iterations, 'reason': reason,
            'n_major': parsed['n_major'], 'sigma': sigma, 'auto_threshold': auto_threshold,
            't_end': t_end, 't_last': t_last, 'ratio': ratio, 't_automask': t_automask,
            'beta': beta, 'beta_fit': beta_fit, 'n_fit_points': n_fit,
            'beta_unmasked': beta_unmasked, 'beta_unmasked_fit': beta_unmasked_fit,
            'beta_masked': beta_masked if t_automask else None,
            'beta_masked_fit': beta_masked_fit if t_automask else None,
            'points': points, 'n_needed': None, 'n_automask': None, 'suggested': None,
            'rule': None, 'times': times, 'extra_deconvolution_time': None, 'parallel': parallel,
            'multiscale': settings.get('multiscale', False), 'local_rms': settings.get('local_rms', False)}
    suggested, rule, n_needed = suggest_niter(diag)
    diag['suggested'], diag['rule'], diag['n_needed'] = suggested, rule, n_needed
    if n_needed and t_automask and t_last and t_last > t_automask:
        diag['n_automask'] = iterations * (t_last / t_automask) ** beta_unmasked
    if suggested and times and times.get('deconvolution') and iterations > 0:
        diag['extra_deconvolution_time'] = times['deconvolution'] * (suggested / float(iterations) - 1.0)
    return diag


def suggest_niter(diag):
    """
    The niter needed to reach the final threshold, from :func:`diagnose` values.

    Returns
    -------
    tuple
        (suggested niter or None, rule as text, n_needed or None).
    """
    niter, iterations = diag['niter'], diag['iterations']
    if diag['reason'] != 'niter':
        return None, 'stopped at %s' % diag['reason'], None
    if diag['t_end'] is None:
        return None, 'no threshold: niter is the stopping criterion', None
    if diag['local_rms']:
        return None, 'local-rms threshold: final threshold not known', None
    if diag['ratio'] is None:
        return None, 'residual peak at the stop not found', None
    if diag['ratio'] <= MIN_RATIO:
        return None, 'residual peak within %.2fx the final threshold' % MIN_RATIO, None
    if diag['beta_fit'] is not None and diag['beta_fit'] < BETA_GUARD:
        return None, 'guard: iterations did not lower the peak (beta %.2f)' % diag['beta_fit'], None
    t_last, t_end, t_am = diag['t_last'], diag['t_end'], diag.get('t_automask')
    n = max(iterations, 1)
    defaults = []
    if t_am and t_last > t_am:  # still above the auto-mask threshold: two stages to go
        n_needed = n * (t_last / t_am) ** diag['beta_unmasked'] * (t_am / t_end) ** diag['beta_masked']
        if diag['beta_unmasked_fit'] is None:
            defaults.append('beta %.1f' % diag['beta_unmasked'])
        if diag['beta_masked_fit'] is None:
            defaults.append('masked beta %.1f' % diag['beta_masked'])
    elif t_am:
        n_needed = n * (t_last / t_end) ** diag['beta_masked']
        if diag['beta_masked_fit'] is None:
            defaults.append('masked beta %.1f' % diag['beta_masked'])
    else:
        n_needed = n * (t_last / t_end) ** diag['beta_unmasked']
        if diag['beta_unmasked_fit'] is None:
            defaults.append('beta %.1f' % diag['beta_unmasked'])
    value = int(math.ceil(MARGIN * n_needed / ROUND_TO) * ROUND_TO)
    rule = 'formula' + (' (default %s)' % ', '.join(defaults) if defaults else '')
    lower, upper = int(math.ceil(MIN_GROWTH * niter)), int(MAX_GROWTH * niter)
    if value < lower:
        value, rule = lower, 'x%.1f minimum' % MIN_GROWTH
    elif value > upper:
        value, rule = upper, 'x%.0f maximum' % MAX_GROWTH
    return value, rule, n_needed


def check_image(imageout):
    """Diagnostics for the image ``imageout`` from its WSClean log; a dict with ``reason`` 'no log' if absent."""
    logfile = wsclean_logfile(imageout)
    base = {'image': os.path.basename(str(imageout)), 'log': logfile}
    if not os.path.isfile(logfile):
        return dict(base, reason='no log')
    try:
        with open(logfile, encoding='utf-8', errors='replace') as f:
            parsed = parse_wsclean_log(f.read())
        diag = diagnose(parsed)
        diag['settings'] = clean_settings(parsed.get('command'))
    except Exception as exc:  # never stop the run because a log could not be read
        get_logger().warning('Deconvolution depth: could not read %s: %s' % (logfile, exc))
        return dict(base, reason='unknown', error=str(exc))
    return dict(base, **diag)


_REASON_RANK = {'niter': 0, 'nmiter': 1, 'auto-mask-nmiter': 1, 'unknown': 2, 'no log': 3, 'threshold': 4}


def _summary(images):
    """The image that matters most for the cycle: stopped at a limit first, then the largest ratio."""
    return min(images, key=lambda d: (_REASON_RANK.get(d.get('reason'), 5), -(d.get('ratio') or 0.0)))


def _write_state(state):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    tmp = STATE_FILE + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE_FILE)  # atomic: the live report may read the file during the run


def read_state():
    """``misc/auto_niter.json`` as a dict (an empty state if missing or unreadable)."""
    try:
        with open(STATE_FILE) as f:
            state = json.load(f)
        if isinstance(state, dict) and isinstance(state.get('cycles'), dict):
            return state
    except (OSError, ValueError):
        pass
    return {'version': 1, 'cycles': {}}


def drop_cycles(start):
    """
    Remove the entries of cycle ``start`` and later from ``misc/auto_niter.json``: a run from cycle
    ``start`` replaces them (the report would otherwise show them until the cycle is redone).

    Returns
    -------
    int
        Number of entries removed.
    """
    if not os.path.isfile(STATE_FILE):
        return 0
    state = read_state()
    stale = [key for key in state['cycles'] if key.isdigit() and int(key) >= start]
    for key in stale:
        del state['cycles'][key]
    if stale:
        _write_state(state)
    return len(stale)


def _fmt(value, spec='%.2f'):
    return '-' if value is None else spec % value


def clean_settings(command, wrnnls=None):
    """
    The CLEAN settings of a WSClean command that decide how many iterations are needed.

    Parameters
    ----------
    command : str
        WSClean command line (with or without the Measurement Sets).
    wrnnls : bool or None
        Whether WR-NNLS-CLEAN was on (not visible in the command); None leaves it out.

    Returns
    -------
    dict or None
        {option: value string, or True for a flag} for the options in ``SETTINGS_OPTIONS`` that are
        present, plus ``facets`` (``-facet-regions`` present) and ``wrnnls``; None without a command.
    """
    from submods.wsclean_cmdline import FIXED_ARITY, is_option
    if not command:
        return None
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    settings = {}
    for i, tok in enumerate(tokens):
        if tok not in SETTINGS_OPTIONS:
            continue
        n = FIXED_ARITY.get(tok)
        if n is None:
            values = []
            for value in tokens[i + 1:]:
                if is_option(value):
                    break
                values.append(value)
        else:
            values = tokens[i + 1:i + 1 + n]
        settings[tok] = ' '.join(values) if values else True
    settings['facets'] = '-facet-regions' in tokens
    if wrnnls is not None:
        settings['wrnnls'] = bool(wrnnls)
    return settings


def _automatic_change(key, old, new, args, same_cycle):
    """True if facetselfcal's own automatic upgrades can explain the change of ``key``."""
    if key in ('-taper-tukey', '-maxuv-l'):
        return bool(args.get('auto_tapertukey'))
    if key == '-parallel-deconvolution':  # smaller sub-images for -dd-psf-grid
        return bool(args.get('auto_ddpsfgrid') or args.get('auto_wrnnls'))
    if key.startswith('-multiscale'):  # switched on for a large island in the mask
        return bool(new.get('-multiscale')) and not old.get('-multiscale')
    if key == '-channels-out':
        return bool(args.get('update_channelsout'))
    if key == '-fit-spectral-pol':
        return bool(args.get('update_fitspectralpol'))
    if key == 'wrnnls':
        return bool(new.get('wrnnls')) and not old.get('wrnnls') and bool(args.get('auto_wrnnls'))
    if key in ('-auto-mask', '-auto-threshold'):  # the auto-mask value can differ per cycle
        return not same_cycle
    return False


def settings_changes(old, new, args, same_cycle=True):
    """
    CLEAN settings that differ between an earlier image and a new one.

    Parameters
    ----------
    old, new : dict
        Output of :func:`clean_settings`.
    args : dict
        Parsed facetselfcal options (which automatic upgrades are on).
    same_cycle : bool
        True if both images belong to the same selfcal cycle. Otherwise the earlier image is from the
        previous cycle, and a per-cycle auto-mask value may differ.

    Returns
    -------
    list of str
        One 'option: old -> new' text per change that the automatic upgrades cannot explain.
    """
    changes = []
    for key in sorted(set(old) | set(new)):
        if key == 'wrnnls' and (key not in old or key not in new):
            continue  # not known for one of the two
        a, b = old.get(key), new.get(key)
        if a == b or _automatic_change(key, old, new, args, same_cycle):
            continue
        changes.append('%s: %s -> %s' % (key, 'off' if a in (None, False) else a, 'off' if b in (None, False) else b))
    return changes


def niter_max(args):
    """Upper limit of --auto-niter: --auto-niter-max, by default ``MAX_TOTAL_GROWTH`` x the starting niter."""
    if args.get('auto_niter_max'):
        return int(args['auto_niter_max'])
    return int(MAX_TOTAL_GROWTH * (args.get('niter_start') or args.get('niter') or 0))


def decide_next(entry, prev_entry, niter_cap):
    """
    The niter for the next image with --auto-niter.

    Parameters
    ----------
    entry : dict
        Cycle entry of the state file (``niter`` used and the per-image diagnostics).
    prev_entry : dict or None
        Entry of the previous cycle (for the noise guard).
    niter_cap : int
        Upper limit (:func:`niter_max`).

    Returns
    -------
    tuple
        (next niter, rule as text). The next niter is never below the niter used.
    """
    used = entry.get('niter') or 0
    prev_images = (prev_entry or {}).get('images') or []
    candidates = []
    kept = []
    for k, image in enumerate(entry.get('images') or []):
        reason = image.get('reason')
        if reason != 'niter':
            kept.append({'threshold': 'final threshold reached', 'nmiter': 'nmiter was the limit',
                         'auto-mask-nmiter': 'WSClean -auto-mask-nmiter was the limit',
                         'no log': 'no WSClean log'}.get(reason, 'stop reason %s' % reason))
            continue
        if not image.get('suggested'):
            kept.append(image.get('rule') or 'no estimate')
            continue
        prev = prev_images[k] if k < len(prev_images) else None
        sigma, prev_sigma = image.get('sigma'), (prev or {}).get('sigma')
        if sigma and prev_sigma and sigma > NOISE_GUARD * prev_sigma:
            kept.append('guard: noise rose %.0f%% since the previous cycle' % (100.0 * (sigma / prev_sigma - 1.0)))
            continue
        candidates.append((image['suggested'], image.get('rule') or 'formula'))
    if not candidates:
        return used, (kept[0] if kept else 'no image checked')
    value, rule = max(candidates)
    if used >= niter_cap:
        return used, 'at the --auto-niter-max limit %d' % niter_cap
    if value > niter_cap:
        return niter_cap, '--auto-niter-max limit %d' % niter_cap
    if value <= used:
        return used, 'never lowered'
    return value, rule


def _selfcal_image(imageout, selfcalcycle, args):
    """True if ``imageout`` is the selfcal image of the cycle (with --stack: one of them)."""
    base = os.path.basename(str(args.get('imagename', ''))) + str(selfcalcycle).zfill(3)
    name = os.path.basename(str(imageout))
    return name == base or (name.startswith(base + '_stack'))


def _log_settings(image):
    """CLEAN settings of a stored image: from the state file, else from the command in its WSClean log."""
    if image.get('settings'):
        return image['settings']
    try:
        with open(wsclean_logfile(image.get('image', '')), encoding='utf-8', errors='replace') as f:
            first = f.readline()
    except OSError:
        return None
    if first.startswith(COMMAND_LOG_HEADER):
        return clean_settings(first[len(COMMAND_LOG_HEADER):].strip())
    return None


def restart_niter(start, args):
    """
    On a restart with --auto-niter, take up the niter the earlier run had grown to.

    The niter for cycle ``start`` is the next value of cycle ``start`` - 1 in ``misc/auto_niter.json``.
    It is set provisionally: :func:`restart_settings_check` compares the CLEAN settings of the first
    image of the cycle with those of the earlier run and resets niter to its starting value if they
    differ. Nothing is kept when the starting niter differs from the earlier run (a new --niter) or
    nothing is stored.

    Parameters
    ----------
    start : int
        First cycle of this run (--start).
    args : dict
        Parsed facetselfcal options; ``niter`` (the starting niter, also in ``niter_start``) may be
        raised and ``auto_niter_restart`` is set for :func:`restart_settings_check`.
    """
    if not args.get('auto_niter') or start <= 0:
        return
    state = read_state()
    prev = state['cycles'].get(str(start - 1))
    if not prev or not prev.get('images'):
        _note('--auto-niter: nothing stored for cycle %d in %s; niter starts at %d'
              % (start - 1, STATE_FILE, args['niter']))
        return
    # the starting niter of the run that decided the value (the top-level value is that of the latest run)
    stored_start = prev.get('niter_start') or state.get('niter_start')
    if stored_start and stored_start != args.get('niter_start'):
        _note('--auto-niter: the starting niter changed since the earlier run (%d, now %d); %d is the new '
              'starting value' % (stored_start, args.get('niter_start'), args.get('niter_start')))
        return
    if prev.get('next'):
        value = min(int(prev['next']), niter_max(args))
    else:  # the earlier run did not use --auto-niter
        value = decide_next(prev, state['cycles'].get(str(start - 2)), niter_max(args))[0]
    if not value or value <= args['niter']:
        return
    # compare with the image of the same cycle if the earlier run made it with this niter (the same
    # automatic upgrades were applied), else with the image of the previous cycle, for which the
    # value was derived (an image of the same cycle made after a reset, or with another niter, does
    # not show the settings the value belongs to)
    same = state['cycles'].get(str(start))
    if same and same.get('images') and not same.get('reset') and same.get('niter') == value:
        reference, reference_cycle = same, start
    else:
        reference, reference_cycle = prev, start - 1
    settings = _log_settings(reference['images'][0])
    if settings is None:
        _note('--auto-niter: the CLEAN settings of cycle %d are not known; niter starts at %d'
              % (reference_cycle, args['niter']))
        return
    args['auto_niter_restart'] = {'cycle': start, 'value': value, 'settings': settings,
                                  'reference_cycle': reference_cycle, 'same_cycle': reference_cycle == start}
    args['niter'] = value


def restart_settings_check(command, imageout, selfcalcycle, niter, args):
    """
    Keep or reset the niter taken up by :func:`restart_niter`, at the first selfcal image after a restart.

    Called in ``makeimage`` with the WSClean command before ``-niter`` is added, so the automatic
    upgrades re-applied by the restart are included.

    Returns
    -------
    int
        The niter for this image.
    """
    pending = args.get('auto_niter_restart')
    if not pending or selfcalcycle != pending['cycle'] or not _selfcal_image(imageout, selfcalcycle, args):
        return niter
    args.pop('auto_niter_restart')
    new = clean_settings(command, wrnnls=args.get('wrnnls_active', False))
    changes = settings_changes(pending['settings'], new or {}, args, same_cycle=pending['same_cycle'])
    if changes:
        args['niter'] = args.get('niter_start') or niter
        args['auto_niter_reset'] = {'cycle': selfcalcycle, 'changed': changes}
        msg = ('--auto-niter: CLEAN settings changed since cycle %d of the earlier run (%s); niter is reset to '
               'its starting value %d' % (pending['reference_cycle'], '; '.join(changes), args['niter']))
        terminal_print(msg)
        get_logger().warning(msg)
        return args['niter']
    _note('--auto-niter: CLEAN settings as in cycle %d of the earlier run; niter %d is kept'
          % (pending['reference_cycle'], niter))
    return niter


def update_niter(selfcalcycle, args):
    """With --auto-niter, set ``args['niter']`` to the next value decided by :func:`niter_check` for the cycle."""
    pending = args.get('auto_niter_next')
    if not args.get('auto_niter') or not pending or pending.get('cycle') != selfcalcycle:
        return
    value = pending.get('next')
    if value and value > args['niter']:
        msg = '--auto-niter: niter %d -> %d (%s)' % (args['niter'], value, pending.get('rule'))
        if pending.get('extra_time'):
            msg += '; about %.0f s more deconvolution per image if all iterations are used' % pending['extra_time']
        args['niter'] = value
    else:
        msg = '--auto-niter: niter stays %d (%s)' % (args['niter'], pending.get('rule'))
    _note(msg)


def _note(msg):
    terminal_print(msg)
    get_logger().info(msg)


@_track_resource_step("CLEAN depth check (niter)")
def niter_check(selfcalcycle, mslist, args, images=None):
    """
    Check how deep the selfcal image(s) of a cycle were cleaned; log and store the result.

    Writes one ``NITER_CHECK_MARKER`` line to selfcal.log for the cycle, the per-image diagnostics
    to ``misc/auto_niter.json`` (entries of later cycles, from an earlier run, are dropped), and a
    WARNING when niter or nmiter stopped CLEAN short of the final threshold (only when the result
    differs from the previous warning). With --auto-niter, the next niter (:func:`decide_next`) is
    stored in the entry and in ``args['auto_niter_next']``, for :func:`update_niter`; the WARNING for a
    niter stop is then given only at the --auto-niter-max limit. ``args['niter']`` is not changed here.

    Parameters
    ----------
    selfcalcycle : int
        Selfcal cycle of the image(s).
    mslist : list of str
        Measurement Sets of the run (for the image names with --stack).
    args : dict
        Parsed facetselfcal options.
    images : list of str or None
        WSClean -name of the image(s) of the cycle; by default ``imagename`` + cycle (+ the stack
        suffix with --stack).

    Returns
    -------
    dict or None
        The cycle entry written to the state file, None if not checked (not WSClean).
    """
    if args.get('imager', 'WSCLEAN') != 'WSCLEAN':
        return None
    if images is None:
        from submods.ms_operations import nested_mslistforimaging  # casacore; the parser works without it
        groups = nested_mslistforimaging(mslist, stack=args.get('stack', False), announce=False)
        images = [args['imagename'] + str(selfcalcycle).zfill(3)
                  + ('_stack' + str(msim_id).zfill(2) if args.get('stack') else '')
                  for msim_id, _ in enumerate(groups)]
    images = [check_image(imageout) for imageout in images]
    for image in images:
        if image.get('settings') is not None:
            image['settings']['wrnnls'] = bool(args.get('wrnnls_active', False))
    summary = _summary(images)
    used = summary.get('niter') or args.get('niter') or 0
    entry = {'cycle': selfcalcycle, 'niter': used, 'niter_start': args.get('niter_start'), 'images': images,
             'reason': summary.get('reason'), 'suggested': max((d.get('suggested') or 0 for d in images),
                                                              default=0) or None}
    reset = args.get('auto_niter_reset')
    if reset and reset.get('cycle') == selfcalcycle:
        entry['reset'] = reset['changed']
        args.pop('auto_niter_reset')
    try:
        state = read_state()
    except Exception:  # read_state does not raise; be safe anyway
        state = {'version': 1, 'cycles': {}}
    # after a reset (CLEAN settings changed at a restart) the noise of the earlier run is not comparable
    prev_entry = None if entry.get('reset') else state['cycles'].get(str(selfcalcycle - 1))
    if args.get('auto_niter'):
        cap = niter_max(args)
        entry['next'], entry['next_rule'] = decide_next(entry, prev_entry, cap)
        extra = None
        times, iterations = summary.get('times') or {}, summary.get('iterations')
        if entry['next'] > used and times.get('deconvolution') and iterations:
            extra = times['deconvolution'] * (entry['next'] / float(iterations) - 1.0)
        args['auto_niter_next'] = {'cycle': selfcalcycle, 'next': entry['next'], 'rule': entry['next_rule'],
                                   'extra_time': extra}
    try:
        state['cycles'] = {k: v for k, v in state['cycles'].items() if int(k) < selfcalcycle}
        state['cycles'][str(selfcalcycle)] = entry
        state['niter_start'] = args.get('niter_start')
        state['auto_niter'] = bool(args.get('auto_niter'))
        state['niter_max'] = niter_max(args) if args.get('auto_niter') else None
        _write_state(state)
    except Exception as exc:  # reporting only, never stop the run
        get_logger().warning('Deconvolution depth: could not write %s: %s' % (STATE_FILE, exc))

    marker = ('%s cycle %d, used %d, iterations %s, reason %s, ratio %s, suggested %s'
              % (NITER_CHECK_MARKER, selfcalcycle, used, _fmt(summary.get('iterations'), '%d'),
                 summary.get('reason'), _fmt(summary.get('ratio')), _fmt(entry['suggested'], '%d')))
    if 'next' in entry:
        marker += ', next %d' % entry['next']
    if entry.get('reset'):
        marker += ', reset'
    get_logger().info(marker)

    reason = summary.get('reason')
    warn = None
    key = (reason, used)
    if args.get('auto_niter') and reason == 'niter':
        # --auto-niter raises niter itself; warn only when it cannot
        if 'limit' in entry['next_rule'] and entry['next'] <= used:
            warn = ('Deconvolution depth: CLEAN of the image of cycle %d stopped at niter %d, the --auto-niter-max '
                    'limit; niter is not raised further. Consider a larger --auto-niter-max.' % (selfcalcycle, used))
            key = ('cap', used)
    elif reason == 'niter' and summary.get('t_end') is not None and (summary.get('ratio') or 0) > MIN_RATIO:
        advice = (' A niter of about %d would be needed (--niter %d, or --auto-niter).'
                  % (entry['suggested'], entry['suggested']) if entry['suggested'] else ' %s.' % summary.get('rule'))
        warn = ('Deconvolution depth: CLEAN of the image of cycle %d stopped at niter %d, with the residual peak %.2fx '
                'the final threshold.%s' % (selfcalcycle, used, summary['ratio'], advice))
    if reason == 'nmiter':
        warn = ('Deconvolution depth: CLEAN of the image of cycle %d stopped at nmiter (%d major iterations) before the '
                'final threshold. Consider a larger --nmiter.' % (selfcalcycle, summary.get('n_major') or 0))
    if warn and args.get('niter_check_warned') != key:
        args['niter_check_warned'] = key
        terminal_print(warn)
        get_logger().warning(warn)
    return entry
