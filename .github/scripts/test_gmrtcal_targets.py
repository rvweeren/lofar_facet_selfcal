"""Restarts and options of the target stage of --gmrtcal (submods/gmrt_cal/targets.py)."""
import json
import os
import sys

import pytest

pytest.importorskip('casacore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods import target_names  # noqa: E402
from submods.gmrt_cal import pipeline, targets  # noqa: E402

INFO = dict(ms='/data/x.ms', roles=dict(targets=['A', 'B 2']),
            fields={'A': dict(field_id=1, scans=[2, 5]), 'B 2': dict(field_id=3, scans=[4])}, band='3')
PREPARED = dict(startchan=76, nchan=1792)
ARGS = dict(gmrtcal_flag_antennas=None, gmrtcal_quack=10., gmrtcal_transfer='none', dysco=True, dysco_databitrate=10)


@pytest.fixture
def calls(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in ('misc', 'h5_solutions'):
        os.mkdir(d)
    open('h5_solutions/b.h5', 'w').close()
    monkeypatch.setattr(target_names, 'observation_date', lambda ms: '20250131')
    made = []

    def calibrate(info, name, channels, chain, args, transfer):
        assert channels == (76, 1792) and chain == ['h5_solutions/b.h5'] and not transfer
        made.append(name)
        os.makedirs(targets.target_ms(name, info), exist_ok=True)
        return dict(ms=targets.target_ms(name, info), flagged=0.1, noisy={})
    monkeypatch.setattr(pipeline, 'calibrate_target', calibrate)
    return made


def run(args=ARGS):
    return pipeline._targets(INFO, PREPARED, dict(bandpass='h5_solutions/b.h5'), args)


def test_finished_targets_are_kept(calls):
    result = run()
    assert calls == ['A', 'B 2'] and result['targets']['B 2']['ms'] == 'targets/B_2_20250131_band3.ms'
    assert os.path.isfile('misc/gmrtcal_targets.done')
    run()
    assert calls == ['A', 'B 2']
    os.rmdir('targets/A_20250131_band3.ms')     # only the missing one is made again
    run()
    assert calls == ['A', 'B 2', 'A']


def test_targets_of_an_earlier_version_are_kept(calls):
    run()
    with open('misc/gmrtcal_targets.json') as f:
        state = json.load(f)
    del state['request']['dysco']  # nor the compression
    os.rename(state['targets']['A']['ms'], 'targets/A.ms')  # a name without the date
    state['targets']['A']['ms'] = 'targets/A.ms'
    with open('misc/gmrtcal_targets.json', 'w') as f:
        json.dump(state, f)
    run()
    assert calls == ['A', 'B 2']


def test_interrupted_run(calls, monkeypatch):
    good = pipeline.calibrate_target

    def fails(info, name, *rest):
        if name != 'A':
            raise RuntimeError('stopped')
        return good(info, name, *rest)
    monkeypatch.setattr(pipeline, 'calibrate_target', fails)
    with pytest.raises(RuntimeError):
        run()
    with open('misc/gmrtcal_targets.json') as f:
        assert list(json.load(f)['targets']) == ['A']
    monkeypatch.setattr(pipeline, 'calibrate_target', good)
    run()
    assert calls == ['A', 'B 2']


@pytest.mark.parametrize('change', ['bandpass', 'option', 'compression'])
def test_new_bandpass_or_option_redoes_all(calls, change):
    run()
    if change == 'bandpass':
        os.utime('h5_solutions/b.h5', (1, 1))
        run()
    else:
        run(dict(ARGS, **(dict(dysco=False) if change == 'compression' else dict(gmrtcal_quack=30.))))
    assert calls == ['A', 'B 2'] * 2


def test_command(tmp_path, monkeypatch):
    """The bandpass is applied last, on its own channels, and never changes the weights."""
    commands = []

    class Table:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def getcolkeywords(self, column):
            return {}

        def putcolkeyword(self, column, name, value):
            assert (name, value) == ('FAKE_RLLR', False)
    monkeypatch.setattr(targets, 'run', lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(targets, 'split_raw', lambda ms, field, scan, out: os.mkdir(out))
    monkeypatch.setattr(targets, 'quack_slots', lambda ms, seconds: 2)
    monkeypatch.setattr(targets, 'table', Table)
    monkeypatch.setattr(targets, 'applycal_dp3_steps',
                        lambda ms, chain, **kwargs: (f"updateweights={kwargs['updateweights']} ", len(chain)))
    out = str(tmp_path / 'A.scan002.ms')
    targets.calibrate_target_scan('/data/x.ms', 1, 2, out, (76, 1792), ['b.h5'],
                                  dict(gmrtcal_flag_antennas=['E04'], gmrtcal_quack=10.))
    dp3 = commands[0]
    assert 'steps=[zero,quack,ant,ac0]' in dp3 and 'msin.startchan=76 msin.nchan=1792' in dp3
    assert 'quack.timeslot=[0..1]' in dp3 and 'ant.baseline=[[E04]]' in dp3 and 'updateweights=False' in dp3
    assert 'shadow_flag.py' in commands[1] and not os.path.exists(str(tmp_path / 'A.scan002.raw.ms'))
