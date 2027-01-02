"""Settings of --auto for uGMRT direction-independent selfcal, and the recognition of --gmrtcal outputs."""
import os
import sys

import pytest

pytest.importorskip('casacore')
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, 'facetselfcal')]
from casacore.tables import makescacoldesc, maketabdesc, table  # noqa: E402

from arguments import build_parser, option_parser  # noqa: E402,F401
from submods.auto_gmrt import adapt_intervals, auto_settings, cycle_settings, report, smooth_start, smoothness_mhz, update_solves  # noqa: E402
from submods.telescopes import gmrtcal_applied  # noqa: E402

PARSER = build_parser()


def options(*cmdline):
    return vars(PARSER.parse_args(['--auto', *cmdline, 'target.ms']))


def run(args, applied=True, freq=400e6):
    return auto_settings(args, freq, applied, PARSER.get_default)


def test_smoothness_per_band():
    assert [smoothness_mhz(f) for f in (185e6, 400e6, 650e6, 1250e6)] == [15., 30., 50., 75.]


def test_gmrtcal_output():
    args = options()
    run(args)
    assert args['aoflagger'] is False and not args['aoflagger_afterbandpassapply']
    assert args['soltype_list'] == ['scalarphase', 'complexgain'] and args['smoothnessconstraint_list'] == [0., 0.]
    assert args['nchan_list'] == ['2.3MHz', '7.0MHz'] and args['flag_noisy_solutions'] and args['doflagging']
    assert args['flag_constant_interference']
    assert args['startfromsurveys'] and not args['startfromgsm'] and args['multiscale'] and args['stop'] == 8
    assert not args['aoflagger_correcteddata'] and not args['aoflagger_residualdata']
    assert args['compute_weightspectrum'] and args['createresidualdatacolumn']
    lists = ('soltype_list', 'solint_list', 'nchan_list', 'soltypecycles_list', 'smoothnessconstraint_list')
    assert {len(args[name]) for name in lists} == {2}
    before = dict(args)
    assert run(args) == [] and args == before


@pytest.mark.parametrize('freq, bandwidth, nchan, solint', [
    (400e6, 175e6, ['2.3MHz', '7.0MHz'], ['16s', '1min']), (650e6, 88e6, ['3.8MHz', '11.6MHz'], ['16s', '1min']),
    (322e6, 29.2e6, ['1.5MHz', '4.2MHz'], ['25s', '100s']), (610e6, 29.2e6, ['1.9MHz', '5.8MHz'], ['32s', '120s']),
    (1280e6, 29.2e6, ['2.9MHz', '8.7MHz'], ['64s', '240s'])])
def test_narrow_band(freq, bandwidth, nchan, solint):
    args = options()
    for _ in range(2):  # the settings are made twice in a run
        auto_settings(args, freq, True, PARSER.get_default, bandwidth=bandwidth)
        assert args['nchan_list'] == nchan and args['solint_list'] == solint and args['flag_noisy_solutions']
        assert bandwidth / (float(nchan[0][:-3]) * 1e6) >= 10  # enough for the recognition of noisy solutions
    intervals, smoothness = [[n] for n in nchan], [[0.], [0.]]
    cycle_settings(6, args, intervals, smoothness)
    assert intervals == [[1], [1]] and smoothness[0][0] == smoothness_mhz(freq)
    args = options("--nchan-list=['2MHz','4MHz']")
    auto_settings(args, freq, True, PARSER.get_default, bandwidth=bandwidth)
    assert args['solint_list'] == solutions_of_wide_band(freq) and args['nchan_list'] == ['2MHz', '4MHz']


def solutions_of_wide_band(freq):
    return ['16s', '1min'] if freq < 900e6 else ['32s', '2min']


def test_start_from_the_data_with_transferred_phases():
    args = options()
    assert 'startfromsurveys' not in auto_settings(args, 400e6, True, PARSER.get_default, phases=True)
    assert not args['startfromsurveys'] and args['stop'] == 8
    args = options('--startfromgsm')
    auto_settings(args, 400e6, True, PARSER.get_default, phases=True)
    assert args['startfromgsm'] and not args['startfromsurveys']


def test_smoothness_in_the_last_cycles():
    assert [smooth_start(0, 8), smooth_start(0, 10), smooth_start(0, 5), smooth_start(0, 2), smooth_start(7, 8)] == [6, 6, 3, 3, 6]
    args = options()
    run(args)
    run(args)  # the settings are made twice in a run
    nchan, smoothness = [['2.3MHz'] * 3, ['7.0MHz'] * 3], [[0.] * 3, [0.] * 3]
    cycle_settings(5, args, nchan, smoothness)
    assert nchan[0][0] == '2.3MHz' and args['doflagging']
    cycle_settings(6, args, nchan, smoothness)
    assert nchan == [[1] * 3] * 2 and smoothness == [[30.] * 3] * 2 and not args['doflagging']
    args = options('--smoothnessconstraint-list=[20.,20.]')  # the solves of the user are not changed later
    run(args)
    nchan = [[1], [1]]
    smoothness = [[20.], [20.]]
    cycle_settings(7, args, nchan, smoothness)
    assert args['nchan_list'] == [1, 1] and smoothness == [[20.], [20.]] and not args['flag_noisy_solutions']


def test_noisy_solutions_get_wider_intervals(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    os.mkdir('h5_solutions')
    found = {}
    monkeypatch.setattr('submods.auto_gmrt.typical_noise', lambda name: found['noise'])
    args = options()
    run(args, freq=1250e6)
    assert args['solint_list'] == ['32s', '2min'] and args['nchan_list'] == ['5.8MHz', '17.4MHz']
    nchan, solint = [[x] for x in args['nchan_list']], [[x] for x in args['solint_list']]
    adapt = lambda cycle: adapt_intervals(cycle, ['a.ms'], 400e6, nchan, solint)  # noqa: E731
    assert adapt(0) is None and adapt(1) is None  # no solutions yet
    for cycle in range(8):
        open(f'h5_solutions/scalarphase0_selfcalcycle{cycle:03d}_a.ms.h5', 'w').close()
    found['noise'] = (0.01, 32., 5.8e6)
    assert adapt(1) is None and nchan == [['5.8MHz'], ['17.4MHz']]
    found['noise'] = (0.2, 32., 5.8e6)
    assert adapt(1) == 'frequency' and nchan == [['11.6MHz'], ['34.8MHz']] and solint == [['32s'], ['2min']]
    found['noise'] = (0.2, 32., 11.6e6)  # not fewer than 20 solutions along frequency
    assert adapt(2) == 'time' and nchan == [['11.6MHz'], ['34.8MHz']] and solint == [['64s'], ['4min']]
    # a restarted run takes over the intervals
    run(args, freq=1250e6)
    nchan, solint = [['5.8MHz'], ['17.4MHz']], [['32s'], ['2min']]
    found['noise'] = (0.01, 64.4, 11.7e6)
    assert adapt(3) is None and nchan == [['11.6MHz'], ['34.8MHz']] and solint == [['64s'], ['4min']]
    nchan, solint = [['5.8MHz'], ['17.4MHz']], [['32s'], ['2min']]
    found['noise'] = (0.01, 64.4, 0.1e6)
    assert adapt(7) is None and nchan == [['5.8MHz'], ['17.4MHz']] and solint == [['64s'], ['4min']]


def test_changed_settings_are_logged_for_the_report(caplog):
    args = options()
    run(args)
    nchan, solint, smoothness = [['2.3MHz'], ['7.0MHz']], [['16s'], ['1min']], [[0.], [0.]]
    with caplog.at_level('INFO'):
        update_solves(5, [], 170e6, args, nchan, solint, smoothness)
        assert not caplog.messages
        update_solves(6, [], 170e6, args, nchan, solint, smoothness)
    assert 'nchan: [[1], [1]]' in caplog.messages and 'smoothnessconstraint: [[30.0], [30.0]]' in caplog.messages
    assert not any(message.startswith('solint') for message in caplog.messages)


def test_other_data_are_flagged(capsys):
    args = options()
    run(args, applied=False)
    report(args, [], False)
    assert args['aoflagger'] and not args['aoflagger_afterbandpassapply'] and 'WARNING' in capsys.readouterr().out
    args = options("--preapplybandpassH5-list=['bandpass.h5']")
    run(args, applied=False)
    assert args['aoflagger'] and args['aoflagger_afterbandpassapply'] and not args['preapplybandpassH5_updateweights']


def test_options_of_the_user_win():
    args = options('--aoflagger', '--no-aoflagger-correcteddata', '--stop=3', "--solint-list=['32s','4min']",
                   '--skymodel=start.skymodel', '--clipsolutions', '--clipsolhigh=3')
    run(args)
    assert args['aoflagger'] and args['aoflagger_correcteddata'] is False and args['stop'] == 3
    assert args['solint_list'] == ['32s', '4min'] and args['soltype_list'] == ['scalarphase', 'complexgain']
    args = options('--aoflagger-correcteddata')
    run(args)
    assert args['aoflagger_strategy_correcteddata'] == 'spikyGMRT_RRLL.lua'
    assert args['aoflagger_correcteddata_selfcalcycle_list'] == [3]
    args = options('--skymodel=start.skymodel', '--clipsolutions', '--clipsolhigh=3')
    run(args)
    assert not args['startfromsurveys'] and args['clipsolhigh'] == 3 and args['doflagging']


def test_solves_of_the_user():
    args = options("--soltype-list=['scalarphase']", "--solint-list=['1min']")
    default = PARSER.get_default('soltypecycles_list')
    run(args)
    assert args['soltype_list'] == ['scalarphase'] and args['solint_list'] == ['1min']
    assert args['soltypecycles_list'] == default


def test_restart_keeps_stop():
    args = options('--start=6', '--stop=8')
    run(args)
    assert args['stop'] == 8


def test_gmrtcal_keyword(tmp_path):
    ms = str(tmp_path / 'x.ms')
    with table(ms, maketabdesc(makescacoldesc('A', 0)), ack=False) as t:
        t.addrows(1)
    assert not gmrtcal_applied(ms) and not gmrtcal_applied(str(tmp_path / 'missing.ms'))
    with table(ms, ack=False, readonly=False) as t:
        t.putkeyword('GMRTCAL_APPLIED', 'gmrtcal_bandpass.h5')
    assert gmrtcal_applied(ms)
    assert not gmrtcal_applied(ms, phases=True)
    with table(ms, ack=False, readonly=False) as t:
        t.putkeyword('GMRTCAL_APPLIED', 'gmrtcal_bandpass.h5,gmrtcal_transfer_amplitude_P.h5,gmrtcal_transfer_phase_P.h5')
    assert gmrtcal_applied(ms, phases=True)
