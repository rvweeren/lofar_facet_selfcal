"""facetselfcal --gmrtcal: calibration of a multi-source uGMRT Measurement Set (CASA importgmrt),
parallel hands only.

Stages (each is skipped when it finished in an earlier run in the same directory):
discover   band, correlations and field roles
prepare    split the flux calibrator scans, repair them, select the usable channels and flag
"""
import json
import os
import re

from submods.gmrt_cal.discover import ROLES, discover
from submods.gmrt_cal.prepare import prepare_scans
from submods.runtime_utils import terminal_print

STAGES = ['discover', 'prepare']
DISCOVERY = 'misc/gmrtcal_discovery.json'
# options that change the prepared scans
PREPARE_OPTIONS = ('gmrtcal_freqrange', 'gmrtcal_flag_antennas', 'gmrtcal_quack')


def _marker(stage):
    return f'misc/gmrtcal_{stage}.done'


def _done(stage):
    return os.path.isfile(_marker(stage))


def _finish(stage, summary):
    with open(_marker(stage), 'w') as f:
        json.dump(summary, f, indent=1, default=str)
    terminal_print(f'gmrtcal: stage {stage} finished')


def _scan_ms(name, scan):
    return f"cal/{re.sub('[^A-Za-z0-9+_-]', '_', name)}.scan{scan:03d}.ms"


def _prepare(info, args):
    """The preparation, or that of an earlier run if the flux calibrators and the options are the same."""
    request = dict(ms=info['ms'], fluxcal=info['roles']['fluxcal'], **{k: args[k] for k in PREPARE_OPTIONS})
    if _done('prepare'):
        with open(_marker('prepare')) as f:
            result = json.load(f)
        if result['request'] == request:
            terminal_print('gmrtcal: stage prepare was finished before')
            return result
        os.remove(_marker('prepare'))
    scans = {_scan_ms(name, scan): (name, info['fields'][name]['field_id'], scan)
             for name in info['roles']['fluxcal'] for scan in info['fields'][name]['scans']}
    result = prepare_scans(info['ms'], scans, args)
    result['request'] = request
    _finish('prepare', result)
    return result


def write_report_json(info):
    """Write what the HTML report shows to misc/gmrtcal_report.json."""
    report = dict(telescope='GMRT', band='band ' + info['band'], level=None,
                  roles=dict(fluxcal=info['roles']['fluxcal'], phasecal=info['roles']['phasecal'],
                             targets=info['roles']['targets']), pairing=info['pairing'])
    with open('misc/gmrtcal_report.json', 'w') as f:
        json.dump(report, f, indent=1)


def _discover(ms, args):
    """The discovery, or that of an earlier run if the MS and the field role options are the same."""
    request = dict(ms=ms, **{role: args['gmrtcal_' + role] for role in ROLES})
    if _done('discover'):
        with open(DISCOVERY) as f:
            info = json.load(f)
        if info['request'] == request:
            terminal_print('gmrtcal: stage discover was finished before')
            return info
    info = discover(ms, args, outfile=DISCOVERY)
    info['request'] = request
    with open(DISCOVERY, 'w') as f:
        json.dump(info, f, indent=1)
    _finish('discover', dict(roles=info['roles'], unused=info['unused']))
    return info


def run_gmrtcal(mslist, args):
    """
    Run the uGMRT calibrator-based calibration on a multi-source MS. The input MS is not modified.

    Parameters
    ----------
    mslist : list of str
        The importgmrt Measurement Set (one MS).
    args : dict
        facetselfcal options.
    """
    if len(mslist) != 1:
        raise ValueError('--gmrtcal expects one MS with all fields')
    for d in ('misc', 'cal', 'h5_solutions', 'plots'):
        os.makedirs(d, exist_ok=True)
    info = _discover(os.path.abspath(mslist[0].rstrip('/')), args)
    write_report_json(info)
    if args['gmrtcal_stopafter'] == 'discover':
        return
    # DP3 is linked against MKL: the container's OMP_NUM_THREADS (the core count) would start that many
    # threads inside each DP3 thread
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    _prepare(info, args)
    terminal_print('gmrtcal: the calibration stages after prepare are not available yet')
