"""Names of the calibrated target MSs of --meerkatcal, --vlacal and --gmrtcal (submods/target_names.py)."""
import os
import sys

import pytest

tables = pytest.importorskip('casacore.tables')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from facetselfcal.report import _image_cycle_identity  # noqa: E402
from submods.gmrt_cal.targets import target_ms  # noqa: E402
from submods.meerkat_cal import pipeline  # noqa: E402
from submods.target_names import observation_date, target_basename  # noqa: E402


@pytest.fixture
def ms(tmp_path, monkeypatch):
    """A table with the times of an observation that goes on after midnight."""
    monkeypatch.chdir(tmp_path)
    os.mkdir('targets')
    description = tables.maketabdesc(tables.makescacoldesc('TIME', 0.))
    with tables.table('x.ms', description, nrow=2, ack=False) as t:
        t.putcol('TIME', [60706.99 * 86400., 60707.1 * 86400.])
    return 'x.ms'


def test_name(ms):
    assert observation_date(ms) == '20250131'
    assert target_basename('A', ms, 'UHF') == 'A_20250131_UHF'
    assert target_ms('B 2+3', dict(ms=ms, band='3')) == 'targets/B_2+3_20250131_band3.ms'
    # the report must not take the date for the number of a cycle
    assert _image_cycle_identity('merged_selfcalcycle007_A_20250131_band3.ms.copy.h5') is None


@pytest.mark.parametrize('done', ['A.scan003.cal.ms.done', 'A.cal.ms.done', 'A_spw0.ms.done'])
def test_finished_run_keeps_its_names(ms, done):
    open('targets/' + done, 'w').close()
    assert target_basename('A', ms, 'L') == 'A'
    assert target_basename('B', ms, 'L') == 'B_20250131_L'


def test_names_with_a_date_stay_the_same(ms):
    open('targets/A_20250131_L.scan003.cal.ms.done', 'w').close()
    open('targets/A_20250131_L_spw0.ms.done', 'w').close()
    assert target_basename('A', ms, 'L') == 'A_20250131_L'


def test_meerkat_scans_are_joined(ms, monkeypatch):
    info = dict(ms=ms, band='UHF', roles=dict(targets=['A', 'B']),
                fields={name: dict(field_id=k, scans=[3 + k, 5 + k]) for k, name in enumerate('AB')})
    scans = [f'targets/A_20250131_UHF.scan00{scan}.cal.ms' for scan in (3, 5)]
    for scan in scans:
        os.mkdir(scan)
    open('targets/B_20250131_UHF.cal.ms.done', 'w').close()  # joined by an earlier run
    joined = []

    def concat(name, scanms):
        joined.append((name, scanms))
        return 'A joined'
    monkeypatch.setattr(pipeline, 'concat_target', concat)
    assert pipeline.concat_target_outputs(info, scans) == ['A joined', 'targets/B_20250131_UHF.cal.ms']
    assert joined == [('A', scans)]
