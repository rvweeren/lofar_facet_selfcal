"""Gains of the phase calibrators, and restarts with them, for --gmrtcal (submods/gmrt_cal/phasecal.py)."""
import contextlib
import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip('casacore')
tables = pytest.importorskip('tables')
pytest.importorskip('losoto')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods.gmrt_cal import phasecal, pipeline, targets  # noqa: E402

ANTS = ['C00', 'C01', 'E02', 'W03', 'S01']
FREQ = np.linspace(312e6, 478e6, 18)
SCANS = 6
TIMES = 5e9 + 3000. * np.arange(SCANS)
X = np.log10(FREQ / FREQ.mean())
BEND = 0.8 * (FREQ.mean() / FREQ - 1 + (FREQ - FREQ.mean()) / FREQ.mean())   # what a delay does not describe


def spectrum():
    return 5. * 10**(-0.7 * X - 0.3 * X**2)


def test_spectrum_ignores_changed_antennas():
    rng = np.random.default_rng(1)
    amplitude = np.sqrt(spectrum())[None, :, None, None] * (1 + 0.01 * rng.normal(size=(SCANS, 18, 20, 2)))
    amplitude[:, :, 3] *= 0.6                     # an antenna that lost gain
    amplitude[2:, :, 5, 1] *= 1.5
    amplitude[:, 4] *= 1.4                        # frequencies with a poor bandpass
    amplitude[1, :, 7] = np.nan
    flux, coefficients = phasecal.fit_spectrum(FREQ, amplitude)
    assert flux == pytest.approx(spectrum(), rel=0.01)
    assert 10**coefficients[0] == pytest.approx(5., rel=0.01) and coefficients[1] == pytest.approx(-0.7, abs=0.05)
    drift = phasecal.amplitude_drift(amplitude, flux)
    assert drift[0, 3] == pytest.approx([0.6, 0.6], rel=0.02) and drift[4, 5] == pytest.approx([1., 1.5], rel=0.02)
    assert np.isnan(drift[1, 7]).all() and np.isfinite(drift[0, 7]).all()


def test_phase_and_delay_with_gaps():
    phase = 0.7 + 2 * np.pi * 1.5e-9 * (FREQ - FREQ.mean())
    values = np.angle(np.exp(1j * phase))[None, :, None, None] * np.ones((1, 1, 2, 2))
    values[0, 4:7] = np.nan
    values[0, 2:, 1, 0] = np.nan                  # too few solutions
    offset, delay = phasecal.phase_and_delay(FREQ, values)
    assert offset[0, 0] == pytest.approx([0.7, 0.7]) and delay[0, 0] == pytest.approx([1.5e-9] * 2)
    assert np.isnan(offset[0, 1, 0]) and np.isnan(delay[0, 1, 0]) and np.isfinite(offset[0, 1, 1])


def test_phase_curves():
    curve = 2 * np.pi * 9e-9 * (FREQ - FREQ.mean()) + 6 * BEND
    values = np.angle(np.exp(1j * (3. + curve)))[None, :, None, None] * np.ones((1, 1, 2, 2))
    values[0, 5:7] = np.nan
    values[0, :, 1, 1] = np.nan
    offset, delay = phasecal.phase_and_delay(FREQ, values)
    result = phasecal.phase_curves(FREQ, values, offset, delay)[0]
    good = np.isfinite(values[0, :, 0, 0])
    total = offset[0, 0, 0] + result[:, 0, 0] - curve - 3.
    assert total[good] == pytest.approx(np.full(good.sum(), total[0]), abs=1e-6)     # no turns within the band
    assert np.isfinite(result[:, 0]).all() and np.isnan(result[:, 1, 1]).all()


def test_smoothness_only_in_the_last_cycle(monkeypatch):
    calls = []
    monkeypatch.setattr(phasecal, 'solve_ddecal', lambda ms, h5, mode, col, **k: calls.append((mode, k)))
    monkeypatch.setattr(phasecal, 'phase_blocks', lambda ms: (100, 4))
    monkeypatch.setattr(phasecal, 'reference', lambda h5, telescope: 'C00')
    monkeypatch.setattr(phasecal, 'residual_level', lambda ms: 0.1)
    monkeypatch.setattr(phasecal, 'flag_fraction', lambda ms: 0.1)
    for name in ('set_constant_model_column', '_selfapply', 'flag_hard_failures', 'clip_calibrator'):
        monkeypatch.setattr(phasecal, name, lambda *a, **k: None)
    for name in ('keep_flags', 'flag_guard'):
        monkeypatch.setattr(phasecal, name, lambda *a, **k: contextlib.nullcontext())

    class Window:
        __enter__ = lambda self: self
        __exit__ = lambda self, *a: None
        getcell = lambda self, *a: FREQ
    monkeypatch.setattr(phasecal, 'table', lambda *a, **k: Window())
    phasecal.solve_scan('cal/P.scan001.ms', 'b.h5')
    phases = [k for mode, k in calls if mode == 'phaseonly']
    assert [k['smoothness'] for k in phases] == [None, None, 30.] and [k['nchan'] for k in phases] == [100, 100, 4]
    assert not any(k.get('smoothness') for mode, k in calls if mode == 'complexgain')


def test_unwrap_scans():
    one = np.radians(np.array([170., 200., 400., 575., 760., 790.]))   # a step of 200 deg
    phase = np.full((SCANS, 3, 2), np.nan)
    phase[:, 0] = np.stack([one, one + np.radians([10., 10., -25., 10., 10., 10.])], axis=1)
    phase[:, 1, 0] = one
    phase = np.angle(np.exp(1j * phase))
    phase[3, 0, 0] = np.nan                       # one hand is missing
    result = phasecal.unwrap_scans(TIMES, phase)
    good = np.isfinite(phase)
    assert np.allclose(np.exp(1j * result[good]), np.exp(1j * phase[good]))
    assert np.isfinite(result[:, 0]).all() and np.isnan(result[:, 1, 1]).all() and np.isnan(result[:, 2]).all()
    # both hands go the same way round
    assert np.all(np.abs(result[:, 0, 1] - result[:, 0, 0]) < np.radians(40.))
    assert np.max(np.abs(np.diff(result[:, 1, 0]))) <= np.pi


def test_missing_scans_are_interpolated():
    values = np.ones((SCANS, 2, 2)) * np.arange(SCANS)[:, None, None]
    values[[0, 3], 0, 0] = np.nan
    values[:, 1, 1] = np.nan
    filled = phasecal.fill_scans(TIMES, values)
    assert filled[:, 0, 0] == pytest.approx([1, 1, 2, 3, 4, 5]) and np.isnan(filled[:, 1, 1]).all()


def write(path, soltabs, times, use=slice(None)):
    """h5parm as DP3 writes it; soltabs: name -> values (time, freq, ant, hand). The antennas that are
    not in use have no data: they are in the antenna table only."""
    with tables.open_file(path, 'w') as H:
        sol = H.create_group('/', 'sol000')
        antenna = np.array([(a, (1., 2., 3.)) for a in ANTS], dtype=[('name', 'S16'), ('position', 'f4', (3,))])
        source = np.array([('[POINTING]', (0., 0.))], dtype=[('name', 'S128'), ('dir', 'f4', (2,))])
        H.create_table(sol, 'antenna', obj=antenna)
        H.create_table(sol, 'source', obj=source)
        for name, values in soltabs.items():
            st = H.create_group(sol, name)
            st._v_attrs['TITLE'] = name[:-3]
            for axis, x in (('time', times), ('freq', FREQ), ('ant', np.array(ANTS, dtype='S16')[use]),
                            ('dir', np.array([b'[POINTING]'])), ('pol', np.array([b'RR', b'LL']))):
                H.create_array(st, axis, x)
            values = values[:, :, use, None]
            for column, x in (('val', values), ('weight', np.isfinite(values).astype(float))):
                H.create_array(st, column, x).attrs['AXES'] = b'time,freq,ant,dir,pol'
    return path


def read(path, name):
    with tables.open_file(path) as H:
        st = H.root.sol000._v_children[name]
        axes = st.val.attrs['AXES'].decode().split(',')
        assert axes == ['time', 'freq', 'ant', 'dir', 'pol']
        return st.val[:, :, :, 0], st.freq[:], st.time[:]


@pytest.fixture
def scans(tmp_path, monkeypatch):
    """Solutions of six scans: a true gain with a drift, phases and delays, and missing solutions."""
    monkeypatch.chdir(tmp_path)
    for d in ('h5_solutions', 'plots'):
        os.mkdir(d)
    result, truth = {}, {}
    drift = np.ones((SCANS, 5, 2))
    drift[:, 2, 0] = np.linspace(0.8, 1.2, SCANS)
    offset = np.zeros((SCANS, 5, 2))
    offset[:, 1] = 1.5 * np.arange(SCANS)[:, None] + [0., 0.5]
    delay = np.zeros((SCANS, 5, 2))
    delay[:, 1] = 2e-9
    for i in range(SCANS):
        gain = np.sqrt(spectrum())[:, None, None] * drift[i][None]
        gain[:, 4] = np.nan                       # never a solution
        if i == 2:
            gain[:, 1] = np.nan
        phase = offset[i][None] + 2 * np.pi * delay[i][None] * (FREQ - FREQ.mean())[:, None, None]
        phase[:, 1] += BEND[:, None]
        slots = TIMES[i] + np.array([-16., 0., 16.])
        wobble = np.array([-0.2, 0., 0.2])[:, None, None, None]
        phases = np.angle(np.exp(1j * (phase[None] + wobble * (np.arange(5) > 0)[None, None, :, None])))
        phases[:, ~np.isfinite(gain)] = np.nan
        ms = f'cal/P.scan{i:03d}.ms'
        use = [0, 1, 3, 4] if i == 4 else slice(None)
        result[ms] = dict(refant='C00',
                          phases=write(f'h5_solutions/p{i}.h5', dict(phase000=phases), slots, use),
                          gains=write(f'h5_solutions/g{i}.h5', dict(
                              amplitude000=gain[None], phase000=np.where(np.isfinite(gain), 0.3 * (-1.)**np.arange(18)[:, None, None], np.nan)[None]), TIMES[i:i + 1], use))
    truth.update(drift=drift, offset=offset, delay=delay)
    return result, truth


def test_combine_scans(scans):
    solved, truth = scans
    # the order of the scans does not matter
    result = phasecal.combine_scans('P', dict(reversed(list(solved.items()))), 'C00')
    assert result['flux_density'] == pytest.approx(5., rel=1e-3) and result['times'] == list(TIMES)
    amplitude, freq, times = read(result['h5']['amplitude'], 'amplitude000')
    assert amplitude.shape == (SCANS, 1, 5, 2) and list(times) == list(TIMES)
    assert amplitude[:, 0, :4] == pytest.approx(truth['drift'][:, :4], rel=1e-3)   # scan 2 of C01 filled
    assert np.all(amplitude[:, 0, 4] == 1.)                                        # no correction
    phase, freq, _ = read(result['h5']['phase'], 'phase000')
    assert list(freq) == list(FREQ) and np.all(phase[:, :, [0, 4]] == 0.)
    x = 2 * np.pi * (FREQ - FREQ.mean())[None, :, None]
    expected = truth['offset'][:, None, 1] + truth['delay'][:, None, 1] * x + BEND[None, :, None]
    turns = (phase[:, :, 1] - expected) / (2 * np.pi)
    assert turns == pytest.approx(np.full(turns.shape, np.round(turns[0, 0, 0])), abs=1e-3)   # scan 2 filled as well
    assert result['amplitude']['C01'][2] == [None, None] == result['amplitude']['E02'][4]
    json.dumps(result)


def test_scan_without_reference_antenna(scans):
    solved, truth = scans
    solved['cal/P.scan003.ms']['refant'] = 'C01'
    result = phasecal.combine_scans('P', solved, 'C00')
    assert result['phase_deg']['E02'][3] == [None, None] and None not in result['amplitude']['E02'][3]
    for scan in solved.values():
        scan['refant'] = 'C01'
    with pytest.raises(ValueError, match='reference antenna'):
        phasecal.combine_scans('P', solved, 'C00')


# --- the pipeline: which stages run again ---

INFO = dict(ms='/data/x.ms', band='3', roles=dict(fluxcal=['F'], phasecal=['P'], targets=['A']), pairing={'A': 'P'},
            fields={'F': dict(field_id=0, scans=[1]), 'P': dict(field_id=2, scans=[3, 5]), 'A': dict(field_id=1, scans=[4])},
            geometry={'P': [dict(time=0.), dict(time=9000.)], 'A': [dict(time=4000.)]})
ARGS = dict(gmrtcal_fluxcal=None, gmrtcal_phasecal=None, gmrtcal_targets=None, gmrtcal_flag_antennas=None,
            gmrtcal_quack=10., gmrtcal_chanwidth=None, dysco=True, dysco_databitrate=10, gmrtcal_freqrange=None, gmrtcal_transfer='none',
            gmrtcal_stopafter=None, refant=None)


@pytest.fixture
def made(tmp_path, monkeypatch):
    """The names of the stages that do their work, with the applied transfer h5parms for the targets."""
    monkeypatch.chdir(tmp_path)
    calls = []
    clock = [1000]

    def touch(path):
        clock[0] += 1
        open(path, 'w').close()
        os.utime(path, (clock[0], clock[0]))
        return path

    def prepare(ms, scans, args):
        calls.append('prepare')
        return dict(startchan=76, nchan=1792, scans={s: {} for s in scans})

    def flux(mslist):
        calls.append('fluxcal')
        return dict(bandpass=touch('h5_solutions/b.h5'))

    def phase(ms, scans, prepared, fluxcal, args):
        calls.append('phasecal')
        assert list(scans) == ['cal/P.scan003.ms', 'cal/P.scan005.ms'] and fluxcal['refant'] == 'C00'
        h5 = {k: touch(phasecal.transfer_h5('P', k)) for k in ('amplitude', 'phase')}
        return {'P': dict(h5=h5, flux_density=5., frequency=400.)}

    def target(info, name, channels, chain, args, transfer):
        calls.append([os.path.basename(h) for h in transfer])
        os.makedirs(f'targets/{name}.ms', exist_ok=True)
        return dict(ms=f'targets/{name}.ms')
    monkeypatch.setattr(pipeline, '_discover', lambda ms, args: json.loads(json.dumps(INFO)))
    monkeypatch.setattr(pipeline, 'prepare_scans', prepare)
    monkeypatch.setattr(pipeline, 'calibrate', flux)
    monkeypatch.setattr(pipeline, 'calibrate_phasecals', phase)
    monkeypatch.setattr(pipeline, 'calibrate_target', target)
    monkeypatch.setattr(pipeline, 'choose_refant_from_ms', lambda mslist, telescope: 'C00')
    monkeypatch.setattr(pipeline, 'set_refant', lambda refant: None)
    # run_gmrtcal sets these for DP3
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setenv('MKL_NUM_THREADS', '1')

    def run(**options):
        calls.clear()
        pipeline.run_gmrtcal(['x.ms'], dict(ARGS, **options))
        return list(calls)
    return run


AMPLITUDE, PHASE = 'gmrtcal_transfer_amplitude_P.h5', 'gmrtcal_transfer_phase_P.h5'


def test_transfer_option(made):
    assert made() == ['prepare', 'fluxcal', []]                      # the phase calibrator is not used
    assert made() == []
    assert made(gmrtcal_transfer='amplitude') == ['phasecal', [AMPLITUDE]]
    assert made(gmrtcal_transfer='full') == [[AMPLITUDE, PHASE]]     # only the targets change
    assert made(gmrtcal_transfer='full') == []
    assert made() == [[]]


def test_stop_after_phasecal(made):
    assert made(gmrtcal_stopafter='phasecal') == ['prepare', 'fluxcal', 'phasecal']
    assert made(gmrtcal_stopafter='phasecal') == []
    assert made() == [[]]
    assert made(gmrtcal_transfer='amplitude') == [[AMPLITUDE]]


@pytest.mark.parametrize('removed,again', [('prepare', ['prepare', 'fluxcal', 'phasecal']),
                                           ('fluxcal', ['fluxcal', 'phasecal']), ('phasecal', ['phasecal'])])
def test_a_stage_that_runs_again_redoes_the_later_ones(made, removed, again):
    made(gmrtcal_transfer='amplitude')
    os.remove(f'misc/gmrtcal_{removed}.done')
    assert made(gmrtcal_transfer='amplitude') == again + [[AMPLITUDE]]
    assert made(gmrtcal_transfer='amplitude') == []


def test_interrupted_prepare(made, monkeypatch):
    """The later markers are gone while the preparation runs again."""
    made(gmrtcal_transfer='amplitude')
    os.remove('misc/gmrtcal_prepare.done')

    def fails(*args):
        raise RuntimeError('stopped')
    monkeypatch.setattr(pipeline, 'prepare_scans', fails)
    with pytest.raises(RuntimeError):
        made(gmrtcal_transfer='amplitude')
    assert not [f for f in os.listdir('misc') if f.endswith('.done')]


def test_no_phase_calibrator(made, monkeypatch):
    info = dict(INFO, roles=dict(INFO['roles'], phasecal=[]), pairing={'A': None})
    monkeypatch.setattr(pipeline, '_discover', lambda ms, args: info)
    with pytest.raises(ValueError, match='no phase calibrator'):
        made(gmrtcal_transfer='amplitude')
    assert made() == ['prepare', 'fluxcal', []]


def test_warning_for_targets_far_from_the_scans(monkeypatch):
    messages = []
    monkeypatch.setattr(phasecal, 'warn', messages.append)
    phasecal.check_pairing(INFO)
    assert not messages
    phasecal.check_pairing(dict(INFO, geometry=dict(INFO['geometry'], A=[dict(time=9000. + 7200.)])))
    assert len(messages) == 1 and '2.0 h' in messages[0]
