"""Tests for the --gmrtcal sections and the table of flagged solutions in the HTML report (facetselfcal/report.py)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from facetselfcal.report import (_calibration_steps_section, _constant_interference_section, _data_quality_charts,  # noqa: E402
                                 _data_quality_entry, _gmrtcal_overview_plots, _gmrtcal_sections, _noisy_solutions_section,
                                 _page_title, _stripes_content)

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
    assert 'C00-S01 (40%)' in html and '0.21%' in html and 'none found' in html and 'nothing (too many)' in html


def test_interference_at_the_end_of_the_run(tmp_path):
    plots = tmp_path / 'solution_plots_a.ms.copy'
    plots.mkdir()
    result = dict(threshold=5., strong_near=0.14, strong_away=0.016, new=0.001, applied=True, sparse=1234, final=True,
                  baselines=[['C09-C12', 0.06]])
    (plots / 'interference_selfcalcycle008.json').write_text(json.dumps(result))
    html = _constant_interference_section(tmp_path, tmp_path / 'html_overview', ['a.ms'])
    assert '>end<' in html and '1234' in html and '0.10%' in html and '>8<' not in html


def test_stripes(tmp_path):
    assert _stripes_content(tmp_path) is None
    (tmp_path / 'misc').mkdir()
    state = dict(scales=[[800., 1300.], [1300., 2900.]], cycles={'10': [2.5, None], '9': [1.1, 0.8]}, stronger=[0])
    (tmp_path / 'misc' / 'image_stripes.json').write_text(json.dumps(state))
    html = _stripes_content(tmp_path)
    assert 'image of cycle 10' in html and 'notice' in html and '<svg' in html
    assert html.index('<code>9</code>') < html.index('<code>10</code>')
    state['stronger'] = []
    (tmp_path / 'misc' / 'image_stripes.json').write_text(json.dumps(state))
    assert 'class="notice"' not in _stripes_content(tmp_path)
    (tmp_path / 'misc' / 'image_stripes.json').write_text('{"cycles": 3}')
    assert _stripes_content(tmp_path) is None


def test_data_quality():
    stage = dict(flagged=0.2, edges=[100., 1000., 10000.], flagged_length=[0.3, None], freqs=[400., 401.],
                 flagged_freq=[0.1, 0.3], antennas=['C00', 'W01'], weight_antenna=[1., 3.], weight_freq=[None, 2.])
    end = dict(stage, flagged=0.25, antennas=['W01'], weight_antenna=[4.])
    state = {'/x/a.ms.copy': dict(start=stage, end=end)}
    html = _data_quality_charts(_data_quality_entry(state, '/y/a.ms'))
    assert html.count('<svg') == 4 and '20.0% \u2192 25.0%' in html
    assert 'End, 0.1-1 k\u03bb: 30.0%' in html and ': nan' not in html and '"nan' not in html
    assert _data_quality_charts(_data_quality_entry(state, '/y/b.ms')) == ''
    assert 'at the end of the run' in _data_quality_charts(dict(end=dict(end, weight_antenna=[None], weight_freq=[])))


def test_overview_page(tmp_path):
    run = make_run(tmp_path, targets=TARGETS)
    html = _gmrtcal_overview_plots(run, run / 'html_overview')
    assert html.count('<figure') == 2 and 'gmrtcal_bandpass.png' in html and 'gmrtcal_flags_TARGET.png' in html
    config = dict(gmrtcal=True, imagename='image_', gmrtcal_targets=['A', 'B', 'C', 'D'])
    assert _page_title(config, run) == 'A, B, C and 1 more'
    assert _page_title(dict(config, imagename='my_image'), run) == 'my_image'
    assert _page_title(dict(config, gmrtcal_targets=None), run) == run.name
    assert _page_title(dict(imagename='image'), run) == 'image'


def test_calibration_steps():
    step = dict(kind='solve', name='Solve', command='DP3 msin=a.ms', timestamp=None, duration='1m', ms_key='a.ms', ms_name='a.ms')
    html = _calibration_steps_section(dict(setup_step_details=[step], setup_start_str='01/02/2026 03:04:05', setup_duration_str='5m'))
    assert 'Started 01/02/2026 03:04:05' in html and 'duration 5m' in html and 'Smoothness' not in html
