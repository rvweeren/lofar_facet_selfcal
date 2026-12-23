"""Bandpass and flux scale of uGMRT data from the flux calibrator scans, for --gmrtcal."""
import contextlib
import os
import shutil

import numpy as np
import tables
from casacore.tables import table  # type: ignore

from submods.calibrator_models import setjy_dp3
from submods.gmrt_cal.discover import warn
from submods.gmrt_cal.rfi import clip_calibrator
from submods.h5_helpers.solution_qa import (_axes, _from_standard, _to_standard, flag_hard_failures,
                                            flag_isolated_solutions, merge_bandpasses, qa_gains)
from submods.meerkat_cal import plots
from submods.meerkat_cal.prepare import flag_fraction, flag_guard, snapshot_flags, time_factor
from submods.meerkat_cal.solve import solve_ddecal, unwrap_phase
from submods.merge_bandpass import _fit_phase_offset
from submods.runtime_utils import terminal_print
from submods.vla_cal.pipeline import _selfapply, reference

TELESCOPE = 'GMRT'
SNAPSHOT_STAGES = ('fluxcal', 'phasecal')
BANDPASS_H5 = 'h5_solutions/gmrtcal_bandpass.h5'
# time interval (s) of the first per-channel solve, short enough for coherent phases
START_INTERVAL = 120.
# width (MHz) of the frequency blocks of the phase solves
PHASE_BLOCK_MHZ = 10.
# solve cycles; after each one but the last, outliers in the residual are flagged. AOFlagger is only used on
# the raw data (prepare): on the calibrated data of a bright source it takes the other sources in the field
# and slow gain changes for interference
NCYCLES = 3
# warn if the amplitude ratio of an antenna between two scans differs more than this from the median
MAX_GAIN_CHANGE = 0.15


@contextlib.contextmanager
def keep_flags(ms):
    """Restore FLAG and FLAG_ROW of the MS at the end: for solutions that are only used on the way."""
    with table(ms, ack=False) as t:
        saved = {c: t.getcol(c) for c in ('FLAG', 'FLAG_ROW')}
    try:
        yield
    finally:
        with table(ms, ack=False, readonly=False) as t:
            for column, values in saved.items():
                t.putcol(column, values)


def best_interval(h5in, h5out):
    """Write the time interval with the most valid solutions of an h5parm to h5out, as its only one."""
    with tables.open_file(h5in) as H:
        st = H.root.sol000.amplitude000
        good = np.isfinite(_to_standard(st.val[:], _axes(st)))
        best = int(np.argmax(good.sum(axis=(1, 2, 3, 4))))
    shutil.copy(h5in, h5out)
    with tables.open_file(h5out, 'r+') as H:
        for name in ('amplitude000', 'phase000'):
            st = H.root.sol000._v_children[name]
            axis = _axes(st).index('time')
            for item in ('val', 'weight'):
                node = st._v_children[item]
                values, attr = np.take(node[:], [best], axis=axis), node.attrs['AXES']
                node.remove()
                H.create_array(st, item, values).attrs['AXES'] = attr
            time = st.time[:][[best]]
            st.time.remove()
            H.create_array(st, 'time', time)


def phase_block(ms):
    """Number of channels of about PHASE_BLOCK_MHZ, that divides the band in equal blocks."""
    with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
        nchan, width = len(t.getcell('CHAN_FREQ', 0)), abs(float(t.getcell('CHAN_WIDTH', 0)[0])) / 1e6
    nblock = max(1, int(round(nchan * width / PHASE_BLOCK_MHZ)))
    return int(np.ceil(nchan / nblock))


def align_scans(h5list):
    """
    Remove the phase offset and the delay of each bandpass relative to the first one, per antenna and
    polarisation: these change between scans that are hours apart, and are not part of the bandpass.

    Parameters
    ----------
    h5list : list of str
        Bandpass h5parms with one time slot and the same antennas and channels. All but the first are
        changed in place.

    Returns
    -------
    list of dict
        Per h5parm the removed delay (ns) per antenna and polarisation name.
    """
    def read(h5):
        with tables.open_file(h5) as H:
            st = H.root.sol000.phase000
            names = [a.decode() if isinstance(a, bytes) else str(a) for a in st.ant[:]]
            return _to_standard(st.val[:], _axes(st)), st.freq[:], names, _axes(st)
    first, freq, names, _ = read(h5list[0])
    f0, removed = float(np.mean(freq)), [{}]
    for h5 in h5list[1:]:
        phase, _, _, axes = read(h5)
        delays = {}
        for a, name in enumerate(names):
            for p in range(phase.shape[4]):
                diff = phase[0, :, a, 0, p] - first[0, :, a, 0, p]
                valid = np.isfinite(diff)
                if valid.sum() < 10:
                    continue
                offset, delay = _fit_phase_offset(freq, np.where(valid, diff, 0.), valid, True, f0)
                phase[0, :, a, 0, p] -= offset + 2 * np.pi * delay * (freq - f0)
                delays.setdefault(name, []).append(float(delay * 1e9))
        with tables.open_file(h5, 'r+') as H:
            H.root.sol000.phase000.val[:] = _from_standard(np.angle(np.exp(1j * phase)), axes)
        removed.append(delays)
    return removed


def amplitude_ratios(h5list):
    """Median amplitude per antenna of each bandpass divided by that of the first, over common channels."""
    amps = []
    for h5 in h5list:
        with tables.open_file(h5) as H:
            st = H.root.sol000.amplitude000
            names = [a.decode() if isinstance(a, bytes) else str(a) for a in st.ant[:]]
            amps.append(_to_standard(st.val[:], _axes(st))[0, :, :, 0])
    result = []
    for amp in amps:
        ratio = amp / amps[0]
        result.append({n: float(np.median(r[np.isfinite(r)])) for n, r in
                       ((n, ratio[:, a]) for a, n in enumerate(names)) if np.isfinite(r).any()})
    return result


def residual_level(ms):
    """Median amplitude of the calibrated data minus the model divided by that of the model."""
    with table(ms, ack=False) as t:
        step = max(1, t.nrows() // 4000)
        data, model, flag = (t.getcol(c, rowincr=step)[:, :, [0, -1]] for c in ('CORRECTED_DATA', 'MODEL_DATA', 'FLAG'))
        cross = t.getcol('ANTENNA1', rowincr=step) != t.getcol('ANTENNA2', rowincr=step)
    good = ~flag & cross[:, None, None]
    return float(np.median(np.abs(data - model)[good]) / np.median(np.abs(model)[good]))


def calibrate_scan(ms):
    """
    Bandpass of one flux calibrator scan, with cycles of solving and flagging.

    Each cycle solves a phase per time slot in frequency blocks on the data corrected with the bandpass
    of the cycle before, and then a complex gain per channel for the whole scan on the data corrected
    with these phases. The bandpass of the first cycle is that of one short interval; it takes out
    the delays and the phase offsets of the two hands.

    Returns
    -------
    (str, str, list of dict)
        Bandpass h5parm, phase h5parm, and the flagged fraction and residual level per cycle.
    """
    tag = os.path.basename(ms).removesuffix('.ms')
    snapshot_flags(ms, 'fluxcal', SNAPSHOT_STAGES)
    setjy_dp3(ms)
    start, bandpass = (f'h5_solutions/gmrtcal_{name}_{tag}.h5' for name in ('start_intervals', 'start'))
    solve_ddecal(ms, start, 'complexgain', 'DATA', solint=time_factor(ms, START_INTERVAL), nchan=1)
    reference(start, telescope=TELESCOPE)
    flag_hard_failures(start)
    best_interval(start, bandpass)
    passes, nblock = [], phase_block(ms)
    for cycle in range(NCYCLES):
        phases = f'h5_solutions/gmrtcal_phaseonly_c{cycle}_{tag}.h5'
        with keep_flags(ms):  # channels without a solution in the previous bandpass get another chance
            _selfapply(ms, [bandpass], 'DATA', 'CORRECTED_DATA')
            solve_ddecal(ms, phases, 'phaseonly', 'CORRECTED_DATA', solint=1, nchan=nblock)
        reference(phases, telescope=TELESCOPE)
        with keep_flags(ms):
            _selfapply(ms, [phases], 'DATA', 'DATA_PHASEONLY')
            bandpass = f'h5_solutions/gmrtcal_complexgain_c{cycle}_{tag}.h5'
            solve_ddecal(ms, bandpass, 'complexgain', 'DATA_PHASEONLY', solint=0, nchan=1, timeavg=True)
        reference(bandpass, telescope=TELESCOPE)
        flag_hard_failures(bandpass)
        before = flag_fraction(ms)
        last = cycle == NCYCLES - 1
        with keep_flags(ms) if last else contextlib.nullcontext():
            _selfapply(ms, [phases, bandpass], 'DATA', 'CORRECTED_DATA')
            level = residual_level(ms)
            if not last:
                with flag_guard(ms, label='outlier flagging'):
                    clip_calibrator(ms)
        passes.append(dict(cycle=cycle, flagged_before=before, flagged_after=flag_fraction(ms), residual=level))
        terminal_print(f'{ms}: cycle {cycle}: residual {100 * level:.2f}% of the model, flagged '
                       f"{100 * before:.1f}% -> {100 * passes[-1]['flagged_after']:.1f}%")
    return bandpass, phases, passes


def calibrate(mslist):
    """
    Bandpass and flux scale from all flux calibrator scans.

    Parameters
    ----------
    mslist : list of str
        Prepared flux calibrator scans.

    Returns
    -------
    dict
        Merged bandpass h5parm, and per scan the flagging passes, the solutions, the removed delays and
        the amplitude ratios to the first scan.
    """
    scans, inputs = {}, []
    for ms in mslist:
        bandpass, phases, passes = calibrate_scan(ms)
        checked = bandpass.replace('.h5', '_qa.h5')
        shutil.copy(bandpass, checked)
        qa = qa_gains(checked, along='freq')
        plots.plot_spectrum(bandpass, 'plots/' + os.path.basename(bandpass).replace('.h5', '.png'),
                            os.path.basename(ms) + ' complexgain')
        plots.plot_timeseries(phases, 'phase000', 'plots/' + os.path.basename(phases).replace('.h5', '.png'),
                              os.path.basename(ms) + ' phaseonly')
        inputs.append(checked)
        scans[ms] = dict(bandpass=bandpass, phases=phases, passes=passes, qa=qa)
    delays, ratios = align_scans(inputs), amplitude_ratios(inputs)
    for ms, delay, ratio in zip(mslist, delays, ratios):
        scans[ms].update(delays=delay, amplitude_ratios=ratio)
        middle = np.median(list(ratio.values()))
        changed = [f'{n} ({r / middle:.2f})' for n, r in ratio.items() if abs(r / middle - 1) > MAX_GAIN_CHANGE]
        terminal_print(f'{ms}: median amplitude ratio to the first scan {middle:.3f}')
        if changed:
            warn(f'{ms}: the gain amplitudes of {", ".join(changed)} changed relative to the other antennas')
    merge_bandpasses(inputs, BANDPASS_H5)
    unwrap_phase(BANDPASS_H5)
    # only after merging: a channel without solutions in one scan can have them in another
    isolated = flag_isolated_solutions(BANDPASS_H5)
    plots.plot_spectrum(BANDPASS_H5, 'plots/gmrtcal_bandpass.png', 'Bandpass (complexgain, all scans)')
    return dict(bandpass=BANDPASS_H5, scans=scans, isolated=isolated)
