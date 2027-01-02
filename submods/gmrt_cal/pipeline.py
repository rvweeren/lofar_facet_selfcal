"""facetselfcal --gmrtcal: calibration of a multi-source uGMRT Measurement Set (CASA importgmrt),
parallel hands only.

Stages (each is skipped when it finished in an earlier run in the same directory):
discover   band, correlations and field roles
prepare    split the flux calibrator scans, repair them, select the usable channels and flag
fluxcal    bandpass and flux scale from the flux calibrators
phasecal   gains of the phase calibrators (only with --gmrtcal-transfer amplitude or full)
targets    apply the solutions to the targets, flag, and write one MS per target
"""
import json
import os
import re

from submods.gmrt_cal.discover import ROLES, discover
from submods.gmrt_cal.fluxcal import TELESCOPE, calibrate
from submods.gmrt_cal.phasecal import calibrate_phasecals, check_pairing
from submods.gmrt_cal.prepare import prepare_scans
from submods.gmrt_cal.targets import calibrate_target
from submods.h5_helpers.h5_info import set_refant
from submods.ms_info import choose_refant_from_ms
from submods.runtime_utils import terminal_print

STAGES = ['discover', 'prepare', 'fluxcal', 'phasecal', 'targets']
DISCOVERY = 'misc/gmrtcal_discovery.json'
TARGETS = 'misc/gmrtcal_targets.json'
# options that change the prepared scans
PREPARE_OPTIONS = ('gmrtcal_freqrange', 'gmrtcal_flag_antennas', 'gmrtcal_quack')
# phase calibrator gains that are applied to the targets, per --gmrtcal-transfer
TRANSFER = {'none': (), 'amplitude': ('amplitude',), 'full': ('amplitude', 'phase')}


def _marker(stage):
    return f'misc/gmrtcal_{stage}.done'


def _done(stage):
    return os.path.isfile(_marker(stage))


def _finish(stage, summary):
    with open(_marker(stage), 'w') as f:
        json.dump(summary, f, indent=1, default=str)
    terminal_print(f'gmrtcal: stage {stage} finished')


def _invalidate(stage):
    """Remove the markers of a stage that runs again and of all later stages, which used its result."""
    for name in STAGES[STAGES.index(stage):]:
        if _done(name):
            os.remove(_marker(name))


def _scan_ms(name, scan):
    return f"cal/{re.sub('[^A-Za-z0-9+_-]', '_', name)}.scan{scan:03d}.ms"


def _calibrator_scans(info, role):
    """(field name, field id, scan number) per output MS of the calibrators with this role."""
    return {_scan_ms(name, scan): (name, info['fields'][name]['field_id'], scan)
            for name in info['roles'][role] for scan in info['fields'][name]['scans']}


def _prepare(info, args):
    """The preparation, or that of an earlier run if the flux calibrators and the options are the same."""
    request = dict(ms=info['ms'], fluxcal=info['roles']['fluxcal'], **{k: args[k] for k in PREPARE_OPTIONS})
    if _done('prepare'):
        with open(_marker('prepare')) as f:
            result = json.load(f)
        if result['request'] == request:
            terminal_print('gmrtcal: stage prepare was finished before')
            return result
    _invalidate('prepare')
    result = prepare_scans(info['ms'], _calibrator_scans(info, 'fluxcal'), args)
    result['request'] = request
    _finish('prepare', result)
    return result


def _setup_refant(mslist, args):
    """Fix one reference antenna for all solves: --refant, or the one with the least flagged data."""
    refant = args['refant'] or choose_refant_from_ms(mslist, TELESCOPE)
    set_refant(refant)
    terminal_print('Reference antenna for all solves:', refant)
    return refant


def _fluxcal(prepared, args):
    """The bandpass and flux scale, or that of an earlier run."""
    if _done('fluxcal'):
        with open(_marker('fluxcal')) as f:
            result = json.load(f)
        if args['refant'] in (None, result['refant']):
            terminal_print('gmrtcal: stage fluxcal was finished before')
            set_refant(result['refant'])  # the later stages use the same one
            return result
    _invalidate('fluxcal')
    mslist = list(prepared['scans'])
    refant = _setup_refant(mslist, args)
    result = dict(calibrate(mslist), refant=refant)
    _finish('fluxcal', result)
    return result


def _phasecal(info, prepared, fluxcal, args):
    """The gains of the phase calibrators, or those of an earlier run. They do not depend on
    --gmrtcal-transfer, which selects what is applied to the targets."""
    request = dict(phasecal=info['roles']['phasecal'], bandpass_time=os.path.getmtime(fluxcal['bandpass']),
                   refant=fluxcal['refant'], **{k: args[k] for k in PREPARE_OPTIONS})
    if _done('phasecal'):
        with open(_marker('phasecal')) as f:
            result = json.load(f)
        if result['request'] == request:
            terminal_print('gmrtcal: stage phasecal was finished before')
            return result
    _invalidate('phasecal')
    result = dict(request=request, phasecals=calibrate_phasecals(
        info['ms'], _calibrator_scans(info, 'phasecal'), prepared, fluxcal, args))
    _finish('phasecal', result)
    return result


def _targets(info, prepared, fluxcal, args, phasecal=None):
    """The calibrated target MSs; targets that were finished in an earlier run are kept. With phasecal the
    gains of the phase calibrator of each target are applied as well."""
    chain = [fluxcal['bandpass']]
    request = dict(chain=chain, bandpass_time=os.path.getmtime(fluxcal['bandpass']),
                   **{k: args[k] for k in ('gmrtcal_flag_antennas', 'gmrtcal_quack')},
                   dysco=args['dysco_databitrate'] if args['dysco'] else None, chanwidth=args['gmrtcal_chanwidth'])
    transfer = {name: [] for name in info['roles']['targets']}
    if phasecal is not None:
        for name in transfer:
            h5 = phasecal['phasecals'][info['pairing'][name]]['h5']
            transfer[name] = [h5[kind] for kind in TRANSFER[args['gmrtcal_transfer']]]
        request['transfer'] = {h: os.path.getmtime(h) for h5s in transfer.values() for h in h5s}
        request['pairing'] = info['pairing']
    result = {}
    if os.path.isfile(TARGETS):
        with open(TARGETS) as f:
            result = json.load(f)
    # targets of a version that did not store the compression or the averaging are kept as they are
    if {**{k: request[k] for k in ('dysco', 'chanwidth')}, **result.get('request', {})} != request:
        result = dict(request=request, targets={})
    os.makedirs('targets', exist_ok=True)
    for name in info['roles']['targets']:
        if name in result['targets'] and os.path.isdir(result['targets'][name]['ms']):
            terminal_print(f'gmrtcal: target {name} was finished before')
            continue
        result['targets'][name] = calibrate_target(info, name, (prepared['startchan'], prepared['nchan']),
                                                   chain, args, transfer[name])
        with open(TARGETS, 'w') as f:
            json.dump(result, f, indent=1, default=str)
    _finish('targets', result)
    return result


def write_report_json(info, fluxcal=None, transfer=None, phasecal=None):
    """Write what the HTML report shows to misc/gmrtcal_report.json."""
    report = dict(telescope='GMRT', band='band ' + info['band'], level=None,
                  roles=dict(fluxcal=info['roles']['fluxcal'], phasecal=info['roles']['phasecal'],
                             targets=info['roles']['targets']), pairing=info['pairing'])
    if fluxcal is not None:
        report.update(refant=fluxcal['refant'], bandpass_h5=fluxcal['bandpass'], transfer=transfer)
    if phasecal is not None:
        report['flux_density'] = {name: dict(jy=p['flux_density'], mhz=p['frequency'])
                                  for name, p in phasecal['phasecals'].items()}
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
    transfer = args['gmrtcal_transfer']
    # also without a transfer if the run stops there, to look at the gains first
    use_phasecal = transfer != 'none' or args['gmrtcal_stopafter'] == 'phasecal'
    if use_phasecal and not info['roles']['phasecal']:
        raise ValueError(f"--gmrtcal{'-transfer ' + transfer if transfer != 'none' else '-stopafter phasecal'}: there "
                         'is no phase calibrator in the MS, set --gmrtcal-phasecal or use --gmrtcal-transfer none')
    if args['gmrtcal_stopafter'] == 'discover':
        return
    # DP3 is linked against MKL: the container's OMP_NUM_THREADS (the core count) would start that many
    # threads inside each DP3 thread
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    prepared = _prepare(info, args)
    if args['gmrtcal_stopafter'] == 'prepare':
        return
    fluxcal = _fluxcal(prepared, args)
    write_report_json(info, fluxcal, transfer)
    if args['gmrtcal_stopafter'] == 'fluxcal':
        return
    phasecal = None
    if use_phasecal:
        check_pairing(info)
        phasecal = _phasecal(info, prepared, fluxcal, args)
        write_report_json(info, fluxcal, transfer, phasecal)
        if args['gmrtcal_stopafter'] == 'phasecal':
            return
    targets = _targets(info, prepared, fluxcal, args, phasecal)
    terminal_print('gmrtcal: calibrated targets: ' + ', '.join(t['ms'] for t in targets['targets'].values()))
