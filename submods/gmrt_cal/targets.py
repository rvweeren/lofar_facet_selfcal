"""Calibrated uGMRT target Measurement Sets for --gmrtcal: apply the solutions to every scan, flag, and
join the scans of a target."""
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor

from casacore.tables import table  # type: ignore

from submods.applycal import applycal_dp3_steps
from submods.flagging import aoflagger_column
from submods.gmrt_cal.discover import warn
from submods.gmrt_cal.prepare import SUBMODPATH, plot_flags, split_raw
from submods.gmrt_cal.rfi import flag_noisy_ranges
from submods.meerkat_cal.prepare import flag_fraction, nchan_divisible
from submods.meerkat_cal.solve import nthreads
from submods.ms_fixes import getVarianceRRLL, updateCrosshand
from submods.runtime_utils import run, terminal_print
from submods.target_names import target_basename
from submods.vla_cal.prepare import quack_slots

AOFLAGGER_STRATEGY = 'targetsGMRT_RRLL.lua'
APPLIED_KEYWORD = 'GMRTCAL_APPLIED'
# default maximum channel width (kHz) per band. The smearing depends on the width divided by the frequency
CHANWIDTH_KHZ = {'2': 98., '3': 98., '4': 196., '5': 196.}
# scans that are split at the same time
NSCANS = 3


def target_ms(name, info):
    """Name of the calibrated MS of a target, for example targets/TARGET_20250131_band3.ms (see target_basename)."""
    base = target_basename(re.sub('[^A-Za-z0-9+_-]', '_', name), info['ms'], 'band' + info['band'])
    return f'targets/{base}.ms'


def calibrate_target_scan(ms, field_id, scan, out, channels, chain, args, transfer=()):
    """
    One target scan with the solutions applied, and the zeros, the start of the scan, antennas and
    shadowing flagged. The weights are not changed by the solutions.

    Parameters
    ----------
    ms : str
        The importgmrt MS (only read).
    field_id, scan : int
        Field and scan.
    out : str
        Output MS.
    channels : (int, int)
        First channel and number of channels, those of the bandpass.
    chain : list of str
        h5parms to apply, in this order.
    args : dict
        facetselfcal options.
    transfer : list of str, optional
        h5parms with phase calibrator gains, applied after the chain and interpolated linearly in time.
    """
    raw = out[:-3] + '.raw.ms'
    split_raw(ms, field_id, scan, raw)
    if os.path.isdir(out):
        shutil.rmtree(out)
    applycal, count = applycal_dp3_steps(raw, chain, missingantennabehavior='flag', updateweights=False)
    if transfer:
        more, count = applycal_dp3_steps(raw, transfer, missingantennabehavior='flag', updateweights=False,
                                         start=count, interpolation='linear')
        applycal += more
    steps, cmd = ['zero'], 'zero.type=preflagger zero.amplmin=1e-30 '
    nquack = quack_slots(raw, args['gmrtcal_quack'])
    if nquack > 0:
        cmd += f'quack.type=preflagger quack.timeslot=[0..{nquack - 1}] '
        steps.append('quack')
    if args['gmrtcal_flag_antennas']:
        cmd += 'ant.type=preflagger ant.baseline=[' + ','.join(f'[{a}]' for a in args['gmrtcal_flag_antennas']) + '] '
        steps.append('ant')
    steps += [f'ac{i}' for i in range(count)]
    run(f'DP3 numthreads={max(1, nthreads() // NSCANS)} msin={raw} msin.datacolumn=DATA msin.startchan={channels[0]} '
        f'msin.nchan={channels[1]} msout={out} msout.uvwcompression=False msout.antennacompression=False '
        'msout.scalarflags=False ' + cmd + applycal + 'steps=[' + ','.join(steps) + ']', log=True)
    with table(raw, ack=False) as t:
        fake = bool(t.getcolkeywords('DATA').get('FAKE_RLLR', False))
    shutil.rmtree(raw)
    with table(out, ack=False, readonly=False) as t:
        t.putcolkeyword('DATA', 'FAKE_RLLR', fake)  # DP3 does not copy column keywords
    if fake:  # noise again: the solutions changed the scale of the filled cross-hands
        updateCrosshand(out, getVarianceRRLL(out))
    run(f'python {SUBMODPATH}/shadow_flag.py --ms={out}')
    return out


def averaging_factor(width, maxwidth):
    """
    Largest number of channels that can be averaged to one channel without exceeding a width.

    Parameters
    ----------
    width : float
        Channel width of the data (Hz).
    maxwidth : float
        Maximum width after averaging (kHz). 0 for no averaging.

    Returns
    -------
    int
        Averaging factor, 1 if the channels are wider than half the maximum already.
    """
    return max(1, int(maxwidth * 1e3 / abs(width) * (1 + 1e-6)))


def average_channels(ms, factor):
    """
    Average an MS in frequency by an integer factor, in place. Flagged data are left out of the average.

    Parameters
    ----------
    ms : str
        The MS, with a number of channels that the factor divides.
    factor : int
        Number of channels that become one channel.
    """
    out = ms[:-3] + '.avg.ms'
    if os.path.isdir(out):
        shutil.rmtree(out)
    with table(ms, ack=False) as t:
        fake = t.getcolkeyword('DATA', 'FAKE_RLLR')
    run(f'DP3 numthreads={max(1, nthreads() // NSCANS)} msin={ms} msin.datacolumn=DATA msout={out} '
        'msout.uvwcompression=False msout.antennacompression=False msout.scalarflags=False '
        f'avg.type=averager avg.freqstep={factor} avg.timestep=1 steps=[avg]', log=True)
    with table(out, ack=False, readonly=False) as t:
        t.putcolkeyword('DATA', 'FAKE_RLLR', fake)  # DP3 does not copy column keywords
    shutil.rmtree(ms)
    os.rename(out, ms)


def compress(ms, databitrate):
    """
    Dysco-compress DATA and WEIGHT_SPECTRUM of an MS in place.

    As in DP3, flagged visibilities are not kept, so that interference does not affect the accuracy of the
    other visibilities. Dysco stores one weight for all correlations.

    Parameters
    ----------
    ms : str
        The MS, which is replaced once the compressed one is complete.
    databitrate : int
        Bits per real and imaginary part of a visibility.
    """
    run(f'python {SUBMODPATH}/dysco_ms.py compress {ms} --replace --overwrite --columns=DATA,WEIGHT_SPECTRUM '
        f'--databitrate={databitrate} --weightbitrate=16 --no-scalarflags', log=True)


def calibrate_target(info, name, channels, chain, args, transfer=()):
    """
    Calibrated and flagged MS of one target, with all its scans.

    The interference is flagged after the calibration: first the frequency ranges with strong
    interference per scan and baseline, then AOFlagger. Interference on short baselines leaves the long
    ones as they are. After all flagging the channels are averaged (--gmrtcal-chanwidth), and the MS is Dysco
    compressed, unless --dysco=False.

    Parameters
    ----------
    info : dict
        Result of the discovery.
    name : str
        Field name of the target.
    channels, chain, args, transfer
        See calibrate_target_scan.

    Returns
    -------
    dict
        Output MS, flagged fraction, and per scan the fraction of the baselines and frequencies with strong
        interference.
    """
    final, field = target_ms(name, info), info['fields'][name]
    maxwidth = args['gmrtcal_chanwidth']
    factor = averaging_factor(info['spw']['chanwidth'], CHANWIDTH_KHZ[info['band']] if maxwidth is None else maxwidth)
    channels = (channels[0], nchan_divisible(channels[1], factor))
    scans = {f'{final[:-3]}.scan{scan:03d}.ms': scan for scan in field['scans']}
    with ThreadPoolExecutor(NSCANS) as pool:  # the work is done in subprocesses
        list(pool.map(lambda out: calibrate_target_scan(info['ms'], field['field_id'], scans[out], out, channels, chain, args,
                                                         transfer), scans))
    noisy = {}
    for out in list(scans):
        if flag_fraction(out) >= 1.:
            warn(f'{out}: all data are flagged, left out')
            shutil.rmtree(out)
            del scans[out]
            continue
        noisy[scans[out]] = flag_noisy_ranges(out, allbaselines=False)['fraction']
    if not scans:
        raise ValueError(f'--gmrtcal: all data of target {name} are flagged')
    aoflagger_column(list(scans), aoflagger_strategy=AOFLAGGER_STRATEGY, column='DATA')
    if factor > 1:
        terminal_print(f'{name}: {factor} channels are averaged to one: {channels[1] // factor} channels of '
                       f"{factor * abs(info['spw']['chanwidth']) / 1e3:.1f} kHz")
        with ThreadPoolExecutor(NSCANS) as pool:
            list(pool.map(lambda out: average_channels(out, factor), scans))
    if os.path.isdir(final):
        shutil.rmtree(final)
    with table(list(scans), ack=False) as t:
        t.copy(final, deep=True)
    with table(final, ack=False, readonly=False) as t, table(next(iter(scans)), ack=False) as first:
        t.putcolkeyword('DATA', 'FAKE_RLLR', first.getcolkeyword('DATA', 'FAKE_RLLR'))
        t.putkeyword(APPLIED_KEYWORD, ','.join(os.path.basename(h) for h in [*chain, *transfer]))
    for out in scans:
        shutil.rmtree(out)
    if args['dysco']:
        compress(final, args['dysco_databitrate'])
    plot_flags(final, f'plots/gmrtcal_flags_{os.path.basename(final)[:-3]}.png')
    flagged = flag_fraction(final)
    terminal_print(f'{final}: {100 * flagged:.1f}% flagged')
    return dict(ms=final, flagged=flagged, noisy=noisy)
