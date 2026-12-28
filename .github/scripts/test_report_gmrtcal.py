"""Tests for the --gmrtcal sections and the table of flagged solutions in the HTML report (facetselfcal/report.py)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from facetselfcal.report import _constant_interference_section, _gmrtcal_sections, _noisy_solutions_section  # noqa: E402

PREPARE = dict(freqrange=[306., 480.], nchan=1792, scans={
    'cal/3C48.scan001.ms': dict(flagged=0.2, noisy=dict(ranges=[[360., 380.]]), antennas=dict(E04='no signal'))})
FLUXCAL = dict(scans={'cal/3C48.scan001.ms': dict(
    passes=[dict(flagged_after=0.25, residual=0.05), dict(flagged_after=0.3, residual=0.04)],
    amplitude_ratios=dict(C00=1.01, W01=0.7))})
PHASECAL = dict(phasecals={'0321+123': dict(
    flux_density=2.5, frequency=395., coefficients=[0.4, -0.5], h5=dict(phase='h5_solutions/gmrtcal_transfer_phase_x.h5'),
    preparation={'cal/x.scan003.ms': dict(flagged=0.4)}, solves={'cal/x.scan003.ms': dict(flagged=0.42, residual=0.35)})})
TARGETS = dict(targets=dict(TARGET=dict(ms='targets/TARGET.ms', flagged=0.45, noisy={'2': 0.05, '5': 0.26})))


def make_run(path, **stages):
    (path / 'misc').mkdir()
    (path / 'plots').mkdir()
    for stage, result in stages.items():
        (path / 'misc' / f'gmrtcal_{stage}.done').write_text(json.dumps(result))
    for name in ('bandpass', 'transfer_phase_x', 'flags_TARGET', 'flags_3C48.scan001'):
        (path / 'plots' / f'gmrtcal_{name}.png').write_bytes(b'')
    return path


def test_all_stages(tmp_path):
    run = make_run(tmp_path, prepare=PREPARE, fluxcal=FLUXCAL, phasecal=PHASECAL, targets=TARGETS)
    html = _gmrtcal_sections(run, run / 'html_overview', dict(transfer='full'))
    assert len(html) == 3
    # the last cycle, not the first; the bad antenna and the changed gain
    assert '30.0%' in html[0] and '4.0%' in html[0] and '25.0%' not in html[0]
    assert 'E04' in html[0] and 'W01' in html[0] and 'C00' not in html[0]
    assert '2.500 Jy at 395 MHz, spectral index -0.50' in html[1] and 'amplitudes and phases are applied' in html[1]
    assert '42.0%' in html[1] and 'gmrtcal_transfer_phase_x.png' in html[1]
    assert '5.0% to 26.0%' in html[2] and 'gmrtcal_flags_TARGET.png' in html[2]


def test_unfinished_run(tmp_path):
    run = make_run(tmp_path)
    assert _gmrtcal_sections(run, run / 'html_overview', {}) == []
    (run / 'misc' / 'gmrtcal_prepare.done').write_text(json.dumps(PREPARE))
    html = _gmrtcal_sections(run, run / 'html_overview', {})
    assert len(html) == 1 and '20.0%' in html[0]


def test_flagged_solutions(tmp_path):
    assert _noisy_solutions_section(tmp_path, []) == ''
    plots = tmp_path / 'solution_plots_a.ms.avg'
    plots.mkdir()
    for cycle, result in ((0, dict(test='antennas without signal', antennas=['W03'], antennas_partly={})),
                          (2, dict(test='noisy solutions', new=0.045, antennas=[], antennas_partly=dict(S01=0.62),
                                   freqs=[[467., 469.25]], applied=True)),
                          (3, dict(test='noisy solutions', new=0., antennas=[], antennas_partly={}, freqs=[], applied=False))):
        (plots / f'noisy_solutions_scalarphase0_selfcalcycle{cycle:03d}_a.ms.avg.json').write_text(json.dumps(result))
    html = _noisy_solutions_section(tmp_path, [])
    assert html.index('W03') < html.index('S01 (62%)')
    assert '4.5%' in html and '467.0-469.2' in html and 'too many' in html


def test_constant_interference_section(tmp_path):
    assert _constant_interference_section(tmp_path, tmp_path / 'site', []) == ''
    plots = tmp_path / 'solution_plots_a.ms.copy'
    plots.mkdir()
    found = dict(threshold=4., applied=True, strong_near=0.2, strong_away=0.05, new=0.0021, baselines=[['C00-S01', 0.4]])
    for cycle, result in ((3, found), (5, dict(threshold=None, applied=False, new=0.)),
                          (6, dict(found, applied=False, new=0.))):
        (plots / f'interference_selfcalcycle{cycle:03d}.json').write_text(json.dumps(result))
    html = _constant_interference_section(tmp_path, tmp_path / 'site', [])
    assert 'C00-S01 (40%)' in html and '0.2%' in html and 'none found' in html and 'nothing (too many)' in html
