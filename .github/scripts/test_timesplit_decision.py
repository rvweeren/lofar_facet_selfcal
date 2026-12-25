"""Automatic decision to split a Measurement Set at its time gaps (submods/plotting.py)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip('casacore')
from casacore.tables import makescacoldesc, maketabdesc, table  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods import ms_fixes  # noqa: E402
from submods.plotting import check_large_timegaps_ms, filled_time_fraction  # noqa: E402

STEP = 8.


def scans(lengths, gaps):
    """Times of scans with these lengths and the gaps between them (minutes)."""
    times, start = [], 5e9
    for length, gap in zip(lengths, [*gaps, 0.]):
        times.append(start + STEP * np.arange(int(length * 60 / STEP)))
        start = times[-1][-1] + STEP + gap * 60
    return np.concatenate(times)


CASES = [
    ([480.], [], False),                                        # one scan
    ([30.] * 11, [2., 2., 15., 15., 2., 30., 1., 1., 1., 1.], False),  # one gap is large, but most are small
    ([15.] * 20, [2.] * 19, False),                             # visits to a calibrator
    ([20.] * 12, [28.] * 11, True),                             # alternating with another target
    ([1.] * 20, [30.] * 19, True),                              # snapshots
    ([240., 240.], [16 * 60.], True),                           # two days
]


@pytest.mark.parametrize('lengths,gaps,split', CASES)
def test_decision(tmp_path, monkeypatch, lengths, gaps, split):
    monkeypatch.chdir(tmp_path)
    times = np.repeat(scans(lengths, gaps), 3)
    with table('x.ms', maketabdesc(makescacoldesc('TIME', 0.)), nrow=len(times), ack=False) as t:
        t.putcol('TIME', times)
    assert check_large_timegaps_ms('x.ms', skip_time_coverage_plotting=True) is split


def test_filled_fraction():
    assert filled_time_fraction(scans([30., 30.], [20.]), STEP) == pytest.approx(0.25, abs=0.01)
    assert filled_time_fraction(scans([30.], []), STEP) == 0.


@pytest.mark.parametrize('intervals,changed', [
    ([STEP], False),
    ([STEP - 1e-7], False),               # adds up to 0.4 ms
    ([STEP - 7e-6], True),                # adds up to 25 ms: DP3 would insert a time slot
    ([STEP - 7e-6, STEP, STEP + 7e-6], True),
    ([STEP - 0.01], True),
    ([STEP, 2 * STEP], False),            # baseline-dependent averaging
])
def test_interval_follows_the_time_step(tmp_path, monkeypatch, intervals, changed):
    monkeypatch.setattr(ms_fixes, 'telescope_of', lambda ms: 'GMRT')
    times = np.repeat(scans([240., 240.], [20.]), 3)
    values = np.resize(intervals, len(times))
    ms = str(tmp_path / 'x.ms')
    with table(ms, maketabdesc([makescacoldesc('TIME', 0.), makescacoldesc('INTERVAL', 0.)]),
               nrow=len(times), ack=False) as t:
        t.putcol('TIME', times)
        t.putcol('INTERVAL', values)
    ms_fixes.fix_interval_mismatch([ms])
    with table(ms, ack=False) as t:
        new = t.getcol('INTERVAL')
        assert np.array_equal(t.getcol('TIME'), times)
    assert np.allclose(new, STEP, rtol=0, atol=1e-7) if changed else np.array_equal(new, values)
