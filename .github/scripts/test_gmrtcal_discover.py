"""Field discovery of --gmrtcal (submods/gmrt_cal/discover.py)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip('casacore')
from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods.gmrt_cal import discover as disc  # noqa: E402
from submods.gmrt_cal.pipeline import run_gmrtcal  # noqa: E402

SKY = {'3C48': (24.422081, 33.159759), '3C147': (85.650575, 49.852009), '3C138': (80.291192, 16.639459),
       '3C295': (212.836032, 52.202539), 'PHASE': (50.471264, 12.353876), 'TGT': (44.68, 13.41),
       'OTHER': (45.5, 13.6)}
DT = 60.
OPTIONS = dict(gmrtcal_fluxcal=None, gmrtcal_phasecal=None, gmrtcal_targets=None, gmrtcal_transfer='none',
               gmrtcal_stopafter='discover')
NORMAL = [('3C48', 12)] + 4 * [('PHASE', 5), ('TGT', 25)] + [('PHASE', 5), ('3C147', 10)]


@pytest.fixture(autouse=True)
def rundir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.mkdir('misc')


def make_ms(schedule, lo=300e6, width=200e6, corr=(5, 8), telescope='GMRT', one_scan=False, reverse=False):
    """MS with one baseline; schedule is a list of (field, minutes)."""
    names = list(dict.fromkeys(name for name, _ in schedule))
    fid = np.concatenate([np.full(n, names.index(name)) for name, n in schedule]).astype(np.int32)
    scan = np.concatenate([np.full(n, i + 1) for i, (_, n) in enumerate(schedule)]).astype(np.int32)
    nrow, nchan = len(fid), 16
    ms = default_ms('in.ms', maketabdesc([makearrcoldesc('DATA', 0j, ndim=2)]))
    ms.addrows(nrow)
    ms.putcol('TIME', 5.0734e9 + DT * np.arange(nrow))
    ms.putcol('INTERVAL', np.full(nrow, DT))
    ms.putcol('EXPOSURE', np.full(nrow, DT))
    ms.putcol('FIELD_ID', fid)
    ms.putcol('SCAN_NUMBER', np.ones(nrow, dtype=np.int32) if one_scan else scan)
    ms.putcol('ANTENNA2', np.ones(nrow, dtype=np.int32))
    ms.putcol('DATA', np.ones((nrow, nchan, len(corr)), dtype=np.complex64))
    ms.close()
    with table('in.ms::ANTENNA', readonly=False, ack=False) as t:
        t.addrows(2)
        t.putcol('NAME', ['C02', 'C05'])
        t.putcol('POSITION', np.array([[1657004.629, 5797894.3801, 2073303.1705], [1657054., 5797919., 2073333.]]))
    with table('in.ms::FIELD', readonly=False, ack=False) as t:
        t.addrows(len(names))
        t.putcol('NAME', names)
        t.putcol('PHASE_DIR', np.radians([[SKY[n]] for n in names]))
    freqs = lo + width * (np.arange(nchan) + 0.5) / nchan
    with table('in.ms::SPECTRAL_WINDOW', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('NUM_CHAN', 0, nchan)
        t.putcell('CHAN_FREQ', 0, freqs[::-1] if reverse else freqs)
        t.putcell('CHAN_WIDTH', 0, np.full(nchan, width / nchan))
        t.putcell('REF_FREQUENCY', 0, lo)
        t.putcell('TOTAL_BANDWIDTH', 0, width)
    with table('in.ms::POLARIZATION', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('NUM_CORR', 0, len(corr))
        t.putcell('CORR_TYPE', 0, np.array(corr, dtype=np.int32))
    with table('in.ms::DATA_DESCRIPTION', readonly=False, ack=False) as t:
        t.addrows(1)
    with table('in.ms::OBSERVATION', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcol('TELESCOPE_NAME', [telescope])
    return 'in.ms'


def run(schedule, options=None, **kwargs):
    return disc.discover(make_ms(schedule, **kwargs), dict(OPTIONS, **(options or {})))


def test_normal():
    info = run(NORMAL)
    assert info['roles'] == dict(fluxcal=['3C48', '3C147'], phasecal=['PHASE'], targets=['TGT'])
    assert info['band'] == '3' and info['corr'] == ['RR', 'LL'] and not info['crosshands']
    assert info['pairing'] == {'TGT': 'PHASE'}
    assert info['fields']['TGT']['hours'] == pytest.approx(100 / 60)
    assert info['fields']['TGT']['visit_minutes'] == pytest.approx(25)


def test_visits_do_not_need_scan_numbers():
    assert run(NORMAL, one_scan=True)['roles']['phasecal'] == ['PHASE']


def test_long_visits_make_a_listed_calibrator_a_target(capsys):
    info = run([('3C48', 10)] + 3 * [('PHASE', 40), ('OTHER', 5)])
    assert info['roles']['phasecal'] == [] and 'PHASE' in info['roles']['targets']
    assert 'PHASE is in the VLA calibrator list' in capsys.readouterr().out


def test_long_visit_split_in_short_scans_is_a_target():
    assert 'PHASE' in run([('3C48', 10)] + 8 * [('PHASE', 5)])['roles']['targets']


def test_one_long_visit_does_not_change_a_phase_calibrator():
    assert run(NORMAL + [('PHASE', 40), ('TGT', 20)])['roles']['phasecal'] == ['PHASE']


@pytest.mark.parametrize('minutes, role', [(16, 'phasecal'), (19, 'targets')])
def test_visit_length_limit(minutes, role):
    assert 'PHASE' in run([('3C48', 10), ('TGT', 60), ('PHASE', minutes)])['roles'][role]


def test_no_phase_calibrator():
    info = run([('3C48', 10), ('TGT', 60)])
    assert info['roles']['phasecal'] == [] and info['pairing'] == {'TGT': None}


def test_short_interleaved_field_is_a_target_with_warning(capsys):
    info = run([('3C48', 10)] + 4 * [('TGT', 40), ('OTHER', 4)])
    assert info['roles']['targets'] == ['TGT', 'OTHER']
    assert 'OTHER is treated as a target, but' in capsys.readouterr().out


def test_options():
    info = run(NORMAL + [('OTHER', 5)], dict(gmrtcal_fluxcal=['3C147'], gmrtcal_phasecal=['OTHER']))
    assert info['roles'] == dict(fluxcal=['3C147'], phasecal=['OTHER'], targets=['TGT'])
    assert set(info['unused']) == {'3C48', 'PHASE'}


@pytest.mark.parametrize('options, message', [
    (dict(gmrtcal_targets=['NONE']), 'has no data'),
    (dict(gmrtcal_targets=['TGT'], gmrtcal_phasecal=['TGT']), 'given in both'),
    (dict(gmrtcal_fluxcal=['PHASE']), 'no flux density model')])
def test_wrong_options(options, message):
    with pytest.raises(ValueError, match=message):
        run(NORMAL, options)


@pytest.mark.parametrize('schedule, kwargs, message', [
    ([('PHASE', 5), ('TGT', 20)], {}, 'no usable flux density calibrator'),
    ([('3C295', 5), ('TGT', 20)], {}, 'no flux density model for 3C295'),
    ([('3C138', 5), ('TGT', 20)], dict(lo=125e6, width=120e6), 'not valid at'),
    ([('3C48', 5)], {}, 'no target'),
    (NORMAL, dict(telescope='EVLA'), 'from EVLA'),
    (NORMAL, dict(width=16.7e6), 'bandwidth'),
    (NORMAL, dict(lo=2e9), 'not in a uGMRT band')])
def test_refused(schedule, kwargs, message):
    with pytest.raises(ValueError, match=message):
        run(schedule, **kwargs)


@pytest.mark.parametrize('lo, width, band', [(125e6, 120e6, '2'), (300e6, 200e6, '3'), (306e6, 33.3e6, '3'), (550e6, 300e6, '4'),
                                             (550e6, 400e6, '4'), (1060e6, 400e6, '5')])
def test_bands(lo, width, band):
    info = run(NORMAL, lo=lo, width=width, corr=(9, 12) if band == '5' else (5, 6, 7, 8), reverse=True)
    assert info['band'] == band and info['crosshands'] == (band != '5')
    assert info['spw']['minfreq'] < info['spw']['maxfreq']


def test_pipeline_restart(capsys):
    ms = make_ms(NORMAL)
    run_gmrtcal([ms], OPTIONS)
    assert os.path.isfile('misc/gmrtcal_report.json')
    capsys.readouterr()
    run_gmrtcal([ms], OPTIONS)
    assert 'was finished before' in capsys.readouterr().out
    run_gmrtcal([ms], dict(OPTIONS, gmrtcal_fluxcal=['3C48']))
    assert 'was finished before' not in capsys.readouterr().out


def test_calibrator_list():
    names, ra, dec = disc.read_vla_calibrators()
    assert len(names) > 1800 and np.all((ra >= 0) & (ra < 360)) and np.all(np.abs(dec) <= 90)
    assert disc.match_position(np.radians(SKY['PHASE']), names, ra, dec) == '0321+123'
