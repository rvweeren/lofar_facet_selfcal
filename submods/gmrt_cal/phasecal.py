"""Gains from the phase calibrator scans of uGMRT data, transferred to the targets, for --gmrtcal."""
import os
import re

import numpy as np
import tables
from casacore.tables import table
from losoto.h5parm import h5parm

from submods.auto_gmrt import smoothness_mhz
from submods.gmrt_cal.discover import warn
from submods.gmrt_cal.fluxcal import NCYCLES, TELESCOPE, keep_flags, phase_blocks, residual_level
from submods.gmrt_cal.prepare import prepare_scans
from submods.gmrt_cal.rfi import clip_calibrator
from submods.h5_helpers.solution_qa import _axes, _to_standard, flag_hard_failures
from submods.meerkat_cal import plots
from submods.meerkat_cal.prepare import flag_fraction, flag_guard
from submods.meerkat_cal.solve import solve_ddecal
from submods.merge_bandpass import _fit_phase_offset
from submods.model_columns import set_constant_model_column
from submods.runtime_utils import terminal_print
from submods.vla_cal.pipeline import _selfapply, reference

# baselines shorter than this (wavelengths) are not used in the solves: they see the extended emission and
# most of the other sources in the field, which are not in the point source model
UVMIN = 1000.
# an antenna has a gain in a scan if at least this fraction of the frequency blocks has a solution
MIN_BLOCKS = 0.25
# warn if the amplitude of an antenna differs more than this from the flux calibrator scale, and if it
# changes more than this between two scans
MAX_DRIFT = 0.15
# warn if a target is observed longer than this (s) before the first or after the last phase calibrator scan
MAX_EXTRAPOLATION = 3600.


def transfer_h5(name, kind):
    """Name of the h5parm with the 'amplitude' or 'phase' gains of a phase calibrator."""
    return f"h5_solutions/gmrtcal_transfer_{kind}_{re.sub('[^A-Za-z0-9+_-]', '_', name)}.h5"


def solve_scan(ms, bandpass):
    """
    Gains of one phase calibrator scan against a point source of 1 Jy at the field centre.

    The bandpass is applied first. Then a phase is solved per time slot in frequency blocks, and a
    complex gain per frequency block for the whole scan on the data corrected with these phases: the
    phase changes within the scan do not lower the amplitudes. Outliers in the residual are flagged between
    the solves. The phases are solved without a frequency smoothness while bad data are still being flagged,
    so that they stay local to their block, and with it in the last cycle, which gives the phases for the targets.

    Returns
    -------
    dict
        phases and gains (h5parms), refant (of the phases), residual (relative to the model) and flagged
        fraction.
    """
    tag = os.path.basename(ms).removesuffix('.ms')
    phases, gains = (f'h5_solutions/gmrtcal_{kind}_{tag}.h5' for kind in ('phaseonly', 'complexgain'))
    set_constant_model_column(ms, 'MODEL_DATA', 1.0)
    _selfapply(ms, [bandpass], 'DATA', 'DATA_BANDPASS')
    nblock, average = phase_blocks(ms)
    with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
        smoothness = smoothness_mhz(float(np.mean(t.getcell('CHAN_FREQ', 0))))
    for cycle in range(NCYCLES):
        last = cycle == NCYCLES - 1
        solve_ddecal(ms, phases, 'phaseonly', 'DATA_BANDPASS', solint=1, nchan=average if last else nblock,
                     freqavg=average, smoothness=smoothness if last else None, uvlambdamin=UVMIN)
        refant = reference(phases, telescope=TELESCOPE)
        with keep_flags(ms):
            _selfapply(ms, [phases], 'DATA_BANDPASS', 'DATA_PHASEONLY')
            solve_ddecal(ms, gains, 'complexgain', 'DATA_PHASEONLY', solint=0, nchan=nblock, freqavg=average,
                         timeavg=True, uvlambdamin=UVMIN)
        flag_hard_failures(gains)
        with keep_flags(ms):
            _selfapply(ms, [gains], 'DATA_PHASEONLY', 'CORRECTED_DATA')
            level = residual_level(ms)
        if not last:
            with flag_guard(ms, label='outlier flagging'):
                clip_calibrator(ms)
    flagged = flag_fraction(ms)
    terminal_print(f'{ms}: residual {100 * level:.1f}% of the model, {100 * flagged:.1f}% flagged')
    return dict(phases=phases, gains=gains, refant=refant, residual=level, flagged=flagged)


def read_scan(phases, gains):
    """
    Mean gains of a scan.

    Returns
    -------
    dict
        time (s, middle of the scan), freq and phase_freq (Hz, of the amplitudes and of the phases), ants (all
        antennas of the array), amplitude and phase (frequency, antenna, hand; NaN without a solution). The phase
        is the mean over the scan of the phase solve. The phases of the complex gains are not added: these
        are close to zero, and would make steps between their frequency blocks.
    """
    with tables.open_file(gains) as H:
        st = H.root.sol000.amplitude000
        everyone = _names(H.root.sol000.antenna.col('name'))
        freq, ants = st.freq[:], _names(st.ant[:])
        amplitude = _to_standard(st.val[:], _axes(st))[0, :, :, 0]
    with tables.open_file(phases) as H:
        st = H.root.sol000.phase000
        phase_freq = st.freq[:]
        time = float((np.min(st.time[:]) + np.max(st.time[:])) / 2)
        phasor = np.exp(1j * _to_standard(st.val[:], _axes(st))[:, :, :, 0])
    good = np.isfinite(phasor)
    mean = np.where(good, phasor, 0).sum(axis=0)
    phase = np.where(good.any(axis=0), np.angle(mean), np.nan)
    amplitude = np.where(amplitude > 0, amplitude, np.nan)
    # DP3 leaves out the antennas without data in this scan
    index = [everyone.index(a) for a in ants]
    amplitude, phase = (_expand(x, index, len(everyone)) for x in (amplitude, phase))
    return dict(time=time, freq=freq, phase_freq=phase_freq, ants=everyone, amplitude=amplitude, phase=phase)


def _expand(values, index, number):
    out = np.full((values.shape[0], number) + values.shape[2:], np.nan)
    out[:, index] = values
    return out


def _names(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def _median(x, axis):
    """np.nanmedian without the warning for slices without data."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def fit_spectrum(freq, amplitude):
    """
    Flux density of the calibrator against frequency, from gains that were solved for a source of 1 Jy.

    The gain amplitudes are the square root of the flux density if the antennas did not change since the flux
    calibrator scans. The median over the antennas and the scans is not sensitive to a few antennas that did.

    Parameters
    ----------
    freq : numpy.ndarray
        Frequencies (Hz).
    amplitude : numpy.ndarray
        Gain amplitudes (scan, frequency, antenna, hand), NaN without a solution.

    Returns
    -------
    (numpy.ndarray, list of float)
        Flux density (Jy) per frequency, and the coefficients of the polynomial in log10(S) against log10 of the
        frequency relative to the middle of the band (constant term first).
    """
    values = 2 * _median(_median(np.log10(amplitude), axis=(2, 3)), axis=0)
    good = np.isfinite(values)
    if not good.any():
        raise ValueError('no solutions')
    x = np.log10(freq / np.mean(freq))
    order = 2 if good.sum() >= 8 else 1 if good.sum() >= 4 else 0
    coeffs = np.polyfit(x[good], values[good], order)
    # once more without the frequencies that deviate (a poor bandpass, interference)
    deviation = np.abs(values - np.polyval(coeffs, x))
    good &= deviation <= max(5 * np.median(deviation[good]), 1e-3)
    if good.sum() > order + 1:
        coeffs = np.polyfit(x[good], values[good], order)
    return 10**np.polyval(coeffs, x), [float(c) for c in coeffs[::-1]]


def amplitude_drift(amplitude, flux):
    """
    Gain amplitude relative to the flux calibrator scans, one value per scan, antenna and hand.

    Parameters
    ----------
    amplitude : numpy.ndarray
        Gain amplitudes for a source of 1 Jy (scan, frequency, antenna, hand).
    flux : numpy.ndarray
        Flux density (Jy) per frequency.
    """
    drift = _median(amplitude / np.sqrt(flux)[None, :, None, None], axis=1)
    return np.where(np.isfinite(amplitude).mean(axis=1) >= MIN_BLOCKS, drift, np.nan)


def phase_and_delay(freq, phase):
    """
    Phase at the middle of the band and delay of each scan, antenna and hand.

    Parameters
    ----------
    freq : numpy.ndarray
        Frequencies (Hz).
    phase : numpy.ndarray
        Phases (scan, frequency, antenna, hand), NaN without a solution.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Phase (rad) and delay (s) per scan, antenna and hand.
    """
    offset, delay = (np.full((phase.shape[0],) + phase.shape[2:], np.nan) for _ in range(2))
    for index in np.ndindex(offset.shape):
        values = phase[(index[0], slice(None)) + index[1:]]
        good = np.isfinite(values)
        if good.sum() >= max(3, MIN_BLOCKS * len(freq)):
            offset[index], delay[index] = _fit_phase_offset(freq, np.where(good, values, 0.), good, True, np.mean(freq))
    return offset, delay


def phase_curves(freq, phase, offset, delay):
    """
    Phase against frequency relative to the phase at the middle of the band, without turns.

    Parameters
    ----------
    freq : numpy.ndarray
        Frequencies (Hz).
    phase : numpy.ndarray
        Phases (scan, frequency, antenna, hand), NaN without a solution.
    offset, delay : numpy.ndarray
        Result of phase_and_delay.

    Returns
    -------
    numpy.ndarray
        Curves with the shape of phase: the delay plus what a delay does not describe. Frequencies without a
        solution are interpolated; NaN for a scan without offset and delay.
    """
    out = np.full(phase.shape, np.nan)
    for index in np.ndindex(offset.shape):
        if not np.isfinite(offset[index]):
            continue
        line = (index[0], slice(None)) + index[1:]
        good = np.isfinite(phase[line])
        slope = 2 * np.pi * delay[index] * (freq - np.mean(freq))
        rest = np.unwrap(np.angle(np.exp(1j * (phase[line][good] - offset[index] - slope[good]))))
        rest -= 2 * np.pi * np.round(np.median(rest) / (2 * np.pi))
        out[line] = slope + np.interp(freq, freq[good], rest)
    return out


def fill_scans(time, values):
    """Values (scan, antenna, hand) with the missing scans interpolated linearly in time; an antenna without any
    value stays NaN."""
    out = values.copy()
    for index in np.ndindex(values.shape[1:]):
        line = values[(slice(None),) + index]
        good = np.isfinite(line)
        if good.any():
            out[(slice(None),) + index] = np.interp(time, time[good], line[good])
    return out


def unwrap_scans(time, phase):
    """
    Phases (scan, antenna, two hands) without missing scans and without turns between scans.

    Every step in time takes the shorter way. The second hand follows the first one: their difference is
    instrumental and nearly constant, so a large step, for which the shorter way can differ between the hands,
    does not give a phase difference between them.
    """
    def unwrap(line):
        good = np.isfinite(line)
        return np.interp(time, time[good], np.unwrap(line[good])) if good.any() else line
    out = phase.copy()
    for ant in range(phase.shape[1]):
        one, two = phase[:, ant, 0], phase[:, ant, -1]
        difference = unwrap(two - one)
        if np.isfinite(difference).all():
            out[:, ant, 0] = unwrap(np.where(np.isfinite(one), one, two - difference))
            out[:, ant, -1] = out[:, ant, 0] + difference
        else:  # no scan with both hands
            out[:, ant, 0], out[:, ant, -1] = unwrap(one), unwrap(two)
    return out


def write_transfer(template, h5out, kind, time, freq, values):
    """
    Write gains to an h5parm for DP3 applycal.

    Parameters
    ----------
    template : str
        h5parm of a solve, for the antenna table and the direction.
    h5out : str
        Output h5parm.
    kind : str
        'amplitude' or 'phase'.
    time, freq : numpy.ndarray
        Times (s) and frequencies (Hz).
    values : numpy.ndarray
        Gains (time, freq, antenna, hand), without NaN, for all antennas in the antenna table.
    """
    if os.path.exists(h5out):
        os.remove(h5out)
    old, new = h5parm(template), h5parm(h5out, readonly=False)
    solset, first = new.makeSolset('sol000'), old.getSolset('sol000')
    # as tuples: the names of DP3 are shorter than the fields of the new tables
    solset.obj.antenna.append([tuple(row) for row in first.obj.antenna[:]])
    solset.obj.source.append([tuple(row) for row in first.obj.source[:]])
    soltab = first.getSoltab('amplitude000')
    axes = soltab.getAxesNames()
    values = values[:, :, :, None]
    if 'dir' not in axes:
        values = values[:, :, :, 0]
    names = [a for a in ('time', 'freq', 'ant', 'dir', 'pol') if a in axes]
    known = dict(time=time, freq=freq, ant=[row['name'] for row in solset.obj.antenna[:]])
    coordinates = [known[a] if a in known else soltab.getAxisValues(a) for a in names]
    solset.makeSoltab(kind, kind + '000', axesNames=names, axesVals=coordinates, vals=values,
                      weights=np.ones(values.shape))
    old.close()
    new.close()


def combine_scans(name, scans, refant, antennas=None):
    """
    The gains that are transferred to the targets, from all scans of a phase calibrator.

    The amplitude is one value per scan, antenna and hand, relative to the flux calibrator scans. The phase
    is a smooth curve over the band per scan, antenna and hand. A scan without a solution for an antenna gets
    the interpolation of the other scans, and an antenna without any solution gets no correction.

    Parameters
    ----------
    name : str
        Phase calibrator.
    scans : dict
        Result of solve_scan per MS.
    refant : str
        Reference antenna of the bandpass.
    antennas : list of str or None, optional
        Antennas with a bandpass: there is a warning if one of these has no gains. By default all antennas.

    Returns
    -------
    dict
        flux_density (Jy) at frequency (MHz) and coefficients (see fit_spectrum), times, h5parms (amplitude and
        phase), and per antenna the amplitude, phase (deg) and delay (ns) of each scan and hand (None without a
        solution).
    """
    order = sorted(((read_scan(s['phases'], s['gains']), ms) for ms, s in scans.items()), key=lambda x: x[0]['time'])
    data, mslist = [d for d, _ in order], [ms for _, ms in order]
    freq, phase_freq, ants = (data[0][k] for k in ('freq', 'phase_freq', 'ants'))
    time = np.array([d['time'] for d in data])
    amplitude, phase = (np.stack([d[k] for d in data]) for k in ('amplitude', 'phase'))
    for i, ms in enumerate(mslist):
        if scans[ms]['refant'] != refant:
            warn(f'{ms}: no phases, because the reference antenna {refant} has no solutions')
            phase[i] = np.nan
    if not np.isfinite(phase).any():
        raise ValueError(f'--gmrtcal: no phases relative to the reference antenna {refant} for {name}, set --refant')

    flux, coefficients = fit_spectrum(freq, amplitude)
    middle = float(10**coefficients[0])
    drift = amplitude_drift(amplitude, flux)
    offset, delay = phase_and_delay(phase_freq, phase)
    curve = phase_curves(phase_freq, phase, offset, delay)
    missing = [a for a, bad in zip(ants, ~np.isfinite(drift).any(axis=0)) if bad.any() and (antennas is None or a in antennas)]
    if missing:
        warn(f'{name}: no gains for {", ".join(missing)} (one or both hands): the targets get no correction for '
             'these antennas')
    typical = _median(drift, axis=0)
    changed = [f'{a} ({"/".join(f"{x:.2f}" for x in t)})' for a, t in zip(ants, typical)
               if np.any(np.abs(t - 1) > MAX_DRIFT)]
    if changed:
        warn(f'{name}: the gain amplitudes of {", ".join(changed)} differ from those of the flux calibrators')

    amplitude_h5, phase_h5 = transfer_h5(name, 'amplitude'), transfer_h5(name, 'phase')
    template = scans[mslist[0]]['gains']
    write_transfer(template, amplitude_h5, 'amplitude', time, freq.mean(keepdims=True),
                   np.nan_to_num(fill_scans(time, drift), nan=1.)[:, None])
    # the turns between the scans are the same for all frequencies: the interpolation in time stays smooth
    phases = unwrap_scans(time, offset)[:, None] + np.stack(
        [fill_scans(time, curve[:, i]) for i in range(len(phase_freq))], axis=1)
    write_transfer(template, phase_h5, 'phase', time, phase_freq, np.nan_to_num(phases))
    plots.plot_timeseries(amplitude_h5, 'amplitude000', 'plots/' + os.path.basename(amplitude_h5)[:-3] + '.png',
                          f'Phase calibrator {name}: amplitude relative to the flux calibrators')
    plots.plot_timeseries(phase_h5, 'phase000', 'plots/' + os.path.basename(phase_h5)[:-3] + '.png',
                          f'Phase calibrator {name}: phase')
    terminal_print(f'Phase calibrator {name}: flux density {middle:.3f} Jy at {np.mean(freq) / 1e6:.1f} MHz'
                   + (f', spectral index {coefficients[1]:.2f}' if len(coefficients) > 1 else ''))

    def table_of(values, scale=1.):
        return {a: [[float(x * scale) if np.isfinite(x) else None for x in scan] for scan in values[:, i]]
                for i, a in enumerate(ants)}
    return dict(flux_density=middle, frequency=float(np.mean(freq) / 1e6), coefficients=coefficients,
                times=[float(t) for t in time], scans=mslist, h5=dict(amplitude=amplitude_h5, phase=phase_h5),
                amplitude=table_of(drift), phase_deg=table_of(offset, 180 / np.pi), delay_ns=table_of(delay, 1e9))


def calibrate_phasecals(ms, scans, prepared, fluxcal, args):
    """
    Prepare and solve all scans of the phase calibrators.

    Parameters
    ----------
    ms : str
        The importgmrt MS (only read).
    scans : dict
        (field name, field id, scan number) per output MS.
    prepared, fluxcal : dict
        Results of the earlier stages.
    args : dict
        facetselfcal options.

    Returns
    -------
    dict
        Per phase calibrator the result of combine_scans, with the preparation and the solve of each scan.
    """
    info = prepare_scans(ms, scans, args, channels=(prepared['startchan'], prepared['nchan']))['scans']
    with tables.open_file(fluxcal['bandpass']) as H:
        st = H.root.sol000.amplitude000
        solved = np.isfinite(_to_standard(st.val[:], _axes(st))).any(axis=(0, 1, 3, 4))
        antennas = [a for a, good in zip(_names(st.ant[:]), solved) if good]
    result = {}
    for name in dict.fromkeys(field for field, _, _ in scans.values()):
        solved = {}
        for out, item in info.items():
            if item['field'] != name:
                continue
            if item['flagged'] >= 1.:
                warn(f'{out}: all data are flagged, left out')
                continue
            try:
                solved[out] = solve_scan(out, fluxcal['bandpass'])
            except RuntimeError as error:  # nearly all solutions are NaN
                warn(f'{out}: left out ({error})')
        if not solved:
            raise ValueError(f'--gmrtcal: no usable scans of phase calibrator {name}, use --gmrtcal-transfer none')
        result[name] = dict(combine_scans(name, solved, fluxcal['refant'], antennas), solves=solved,
                            preparation={out: info[out] for out in info if info[out]['field'] == name})
    return result


def check_pairing(info):
    """Warn for targets that are observed long before the first, or after the last, scan of their phase
    calibrator: the gains of that scan are used there."""
    for target, name in info['pairing'].items():
        times = [g['time'] for g in info['geometry'][name]]
        beyond = max(max(min(times) - g['time'], g['time'] - max(times)) for g in info['geometry'][target])
        if beyond > MAX_EXTRAPOLATION:
            warn(f'{target} is observed up to {beyond / 3600.:.1f} h before the first or after the last scan of the '
                 f'phase calibrator {name}: the gains of that scan are used for it')
