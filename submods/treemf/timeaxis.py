"""
Time-axis tracker of the treeMF solver (treemf.timetrack).

The solve per solution interval treats every interval on its own, with one interval length for
the whole observation. But the terms of the phase model change on different time scales: the
TEC is fast, the offset, the delay, the slow rotation measure and the third-order term are slow.
And the interval that suits a station follows from its S/N against how fast its TEC changes,
which differs per station. A weak station is caught between noise (short intervals) and smearing
(long intervals), and its failures are false peaks of the TEC likelihood (a detection problem),
which a longer coherent sum removes and a prior from noisy neighbours does not.

The tracker runs after a first solve (the first pass) and gives a solution per time slot:

1. Station spectra. Per station p, time slot t and channel block b the sum over its baselines
       z_p(t, b) = sum_q sum_channels V_pq conj(M_pq g_q) conj(d_p),    n_p = sum |M_pq|^2
   with g_q the current gains of the other stations (first the first pass, then the tracks) and
   d_p the part of the station's own gain that is taken as known: a smooth version of its TEC
   (the reference TEC), its delay and, with a tied Faraday rotation, its slow rotation measure.
   This is the sum of the mean-field step of treeMF, kept per time slot. The known part is
   taken out per channel, so the sums can use blocks of several channels (the TEC that is left
   is small) and the search for the fast TEC is cheap. z_p / n_p estimates
   exp(i (-F dTEC + offset)), with dTEC the TEC of the station minus its reference TEC and F
   the phase per TECU (K (1/nu + C3/nu^3), with a tied Faraday rotation -+ kappa lambda^2 for
   the two polarisations, which are then both channels of the spectra).
2. Window fits. In windows of L time slots (step L/2) the coherent sum
       P(TEC, r) = sum_{t, b} z(t, b) exp(+i F_b (TEC + r (t - t_c)))
   over a grid of TEC and TEC rate r. (Per window the reference TEC is put back but for the
   straight line through it, so that the fit is a straight line for the TEC of the station and
   the shape of the reference does not matter.) The rate is the dispersive form of the fringe rate: it
   removes the smearing of a long window by a TEC that changes linearly, so that the window can
   be as long as the S/N needs. The highest separate peaks of |P| are the candidates of the
   window (the offset is the phase of P). A window without signal where its weights promise
   one (its highest peak at noise level, and far below the S/N that the other windows of the
   station reach for their weights) is left out, as are time slots with a negligible weight:
   such a window, e.g. data that do not belong to the observation, holds no information on
   the TEC, and the path would put it on any peak. Its slots get the track of the windows
   around them, or no solution when no window covers them.
3. Path. One candidate per window is chosen by dynamic programming: the path with the highest
   summed |P| / noise minus a cost for the mismatch of the phase across the band where
   consecutive windows meet (one number for the continuity of TEC, rate and offset) and for the
   change of the rate. A false peak of one window is not on a continuous path, so the path
   passes it by: this turns the detection per interval into a detection over the whole series.
4. The chosen candidates are refined off the grid, and the per-slot track is the blend of the
   two windows that cover a slot.
5. Window length per station by cross-validation over the channel blocks: the track is made
   without one in four of the channel blocks, and those blocks are summed coherently with it
   (every block is left out once). The sum loses to noise (window too short) and to smearing
   (window too long) alike, so the window with the highest sum is the best compromise for the
   station, whatever its S/N and the speed of its ionosphere. The search starts from the
   window that the S/N suggests and moves to longer or shorter windows while the score
   improves. The same score tells whether the station is detected at all.
6. Slow offset. The offset of a station changes slowly, but the window fits estimate it per
   window, and TEC and offset are nearly degenerate. In a second stage the offset of a window
   is the one that maximises the sum, over the windows within a slow time scale, of the best
   Re(P e^{-i offset}) of each window (each window is free to choose its TEC and rate near its
   first fit: no decision about 2 pi is needed); every window then takes the TEC of its
   maximum at that offset. The stage is kept for a station when its cross-validated sum is
   higher than that of the window fits alone (it is lower for a strong station whose offset
   changes faster than the slow time scale).
7. Iterations. The tracks are the gains of the next iteration's station spectra, so the
   stations improve each other, as in the sweeps of treeMF.
8. Stations whose solve failed. The gain of a partner that was fitted to noise carries the noise
   of the baseline it shares with the station, so that baseline adds a term to the station's
   spectra that is coherent across the band and random in time, and the cross-validation over
   the channels cannot tell it from signal. The solutions of the solve of such a station jump
   from one to the next, where solutions that follow the ionosphere change smoothly
   (solution_continuity). A station with a low continuity does not start from its single
   solutions, and until it is detected it is a partner only with a weight: its continuity,
   then the cross-validated amplitude of its track. A track with an amplitude far above that
   of the reliable stations follows such noise and is not used.
9. Joint start of those stations. Instead of a weight they can be partners with the expected
   gain of a soft track (soft_track): the sum over all paths through the candidates gives every
   candidate of every window a probability (path_marginals, with the amplitude of the signal
   from the same sum, path_amplitude), and the expected gain sum_c p_c exp(i phase_c) has a
   modulus below 1 where the track is uncertain. This is the mean field of treeMF along the
   time axis. The gain that multiplies a channel comes from the track that was made without
   the cross-validation fold of that channel (the folds are then the same for all stations):
   it does not hold the noise of that channel, the noise of a shared baseline cannot line up
   with the solutions of both its stations, and the cross-validation stays a detection.
10. Detection per time range (lost_ranges): the cross-validated sum of a track over a time
   range, against its noise and against what the station gives on average, tells where a
   detected station is lost.
11. Slow rotation measure (rm_from_hands), for the two polarisations of a tied Faraday
   rotation: per window each polarisation is summed coherently in time with the TEC line of
   the track taken out; the product of the one with the conjugate of the other has the phase
   2 x lambda^2 of the rotation measure x that is left in the spectra, and TEC and offset
   cancel in it. Summed over many windows it gives x on a slow time scale.

The functions here work on the spectra of one station; DP3_Python_treeMF.py forms the spectra
from the measurement set, runs the stations in parallel and writes the result.
"""
from types import SimpleNamespace

import numpy as np

from submods.treemf.fitter import C_LIGHT, K_TEC

LN2 = 0.6931471805599453

# expected S/N of a window at the start of the search for the window length
SNR_START = 6.0
# a station is detected when the cross-validated coherent sum is this many times its noise
MIN_CVSNR = 5.0
# the solutions of the solve of a station are taken as a guide when their continuity in time
# (solution_continuity) is at least this
MIN_CONTINUITY = 0.5
# a time range of a track is lost when its cross-validated sum is below this many times its noise
# and this much below what the station gives on average
LOST_SIGMA = 3.0
# the slow rotation measure (rm_from_hands) is changed when its sum is this many times its noise
MIN_RMSNR = 4.0
# a window has no signal (window_candidates) when its highest peak is below this S/N and below
# EMPTY_FRAC times the S/N that its weights give at the median signal level of the station
EMPTY_SNR = 4.0
EMPTY_FRAC = 0.25
# a time slot whose summed weight is below this fraction of the median over the slots with data
# counts as a slot without data (prepare)
MIN_SLOT_WEIGHT = 1e-3


def options(**kw):
    """The tracker settings (defaults; kw overrides)."""
    o = dict(dt=1.0,          # duration of a time slot (s)
             tecrange=2.0,    # search range of the TEC around the reference TEC (TECU)
             tecstep=0.004,   # TEC grid step (TECU)
             ratemax=3e-3,    # largest TEC rate (TECU / s)
             ratespan=0.5,    # largest change of the TEC over a window by its rate (TECU)
             ratesig=1e-3,    # scale of the change of the rate between consecutive windows
             ncand=16,        # candidates per window
             ncandmax=64,     # candidates of a window with an expected S/N below SNR_START
             lam=4.0,         # weight of the phase mismatch between consecutive windows
             folds=4,         # cross-validation folds (channel blocks)
             slow=300.0,      # time scale of the offset (s); 0: the offset per window
             maxwin=256,      # longest window (slots)
             look=2,          # steps along the window ladder that the window search looks ahead
             window=0,        # fixed window length (slots); 0: by cross-validation
             foldmap=None,    # the cross-validation fold of every channel block (the same for
                              # all stations); None: counted per station over its blocks with data
             softkeep=8,      # components per window of a soft track
             flagtime=0.0)    # time range (s) of the detection per time range (lost_ranges); 0: off
    unknown = set(kw) - set(o)
    if unknown:
        raise ValueError(f"unknown tracker options {sorted(unknown)}")
    o.update(kw)
    return SimpleNamespace(**o)


def window_ladder(nmax):
    """Window lengths (slots) that are tried: 1, 2, 3, 4, 6, 8, 12, ... up to nmax (at least 2)."""
    out, k = [1, 2], 2
    while k <= nmax:
        out += [v for v in (k, k * 3 // 2) if v <= nmax]
        k *= 2
    return sorted(set(out))


def phases(nu, tec, offset, delay, c3, rm=None):
    """
    Model phase (nant, nh, nchan) at the frequencies nu (Hz):
    -K tec (1/nu + c3/nu^3) + offset + 2 pi delay nu, and with rm (rad/m^2) + rm lambda^2 for
    the first and - rm lambda^2 for the second polarisation (nh = 2; else nh = 1).
    tec (TECU), offset (rad), delay (s), rm: per antenna (or scalars); c3 in Hz^2.
    """
    tec, offset, delay = (np.atleast_1d(np.asarray(v, float)) for v in (tec, offset, delay))
    base = (-K_TEC * tec[:, None] * (1 / nu + c3 / nu ** 3)[None, :] + offset[:, None]
            + 2 * np.pi * delay[:, None] * nu[None, :])
    if rm is None:
        return base[:, None, :]
    th = np.atleast_1d(np.asarray(rm, float))[:, None] * (C_LIGHT / nu)[None, :] ** 2
    return np.stack([base + th, base - th], axis=1)


def station_sums(sl, gain, dem, unit_of, nunit, starts):
    """
    Station spectra of one time slot.

    Parameters
    ----------
    sl : dict
        The slot as msio.read_slots gives it: a1, a2, d, m ((nbl, nchan), or (2, nbl, nchan) for
        two polarisations).
    gain : numpy.ndarray
        (nant, nh, nchan) complex: the current gains of all antennas (0 for an antenna without
        a solution, which is then not used as a partner).
    dem : numpy.ndarray
        (nant, nh, nchan) complex: the conjugate of the part of the gains that is taken as known
        for the station itself.
    unit_of : numpy.ndarray
        Station (unit) index per antenna: antennas that are solved as one station share it;
        baselines within a unit are not used.
    nunit : int
        Number of units.
    starts : numpy.ndarray
        First channel of every channel block of the spectra.

    Returns
    -------
    numpy.ndarray, numpy.ndarray
        z (nunit, nh, nblk) complex and n (nunit, nh, nblk).
    """
    d, m = sl["d"], sl["m"]
    if d.ndim == 2:
        d, m = d[None], m[None]
    nh = d.shape[0]
    a1, a2 = np.asarray(sl["a1"]), np.asarray(sl["a2"])
    keep = unit_of[a1] != unit_of[a2]
    z = np.zeros((nunit, nh, len(starts)), complex)
    n = np.zeros((nunit, nh, len(starts)))
    if not np.any(keep):
        return z, n
    a1, a2 = a1[keep], a2[keep]
    x = (d * np.conj(m))[:, keep]                        # (nh, nbl, nchan)
    y = (np.abs(m) ** 2)[:, keep]
    g = np.moveaxis(gain, 1, 0)                          # (nh, nant, nchan)
    dm = np.moveaxis(dem, 1, 0)
    c1 = np.add.reduceat(x * g[:, a2] * dm[:, a1], starts, axis=2)
    c2 = np.add.reduceat(np.conj(x) * g[:, a1] * dm[:, a2], starts, axis=2)
    # a partner without a solution has gain 0: it adds nothing to z and to n
    y1 = np.add.reduceat(y * np.abs(g[:, a2]) ** 2, starts, axis=2)
    y2 = np.add.reduceat(y * np.abs(g[:, a1]) ** 2, starts, axis=2)
    np.add.at(z, unit_of[a1], np.moveaxis(c1, 0, 1))
    np.add.at(z, unit_of[a2], np.moveaxis(c2, 0, 1))
    np.add.at(n, unit_of[a1], np.moveaxis(y1, 0, 1))
    np.add.at(n, unit_of[a2], np.moveaxis(y2, 0, 1))
    return z, n


def delay_as_tec_offset(nu):
    """
    The TEC (TECU) and offset (rad) per second of delay that are closest, over the frequencies
    nu (Hz), to the phase of that delay: 2 pi nu ~ -K tec / nu + offset (least squares). A
    solution keeps its phase to this approximation when its delay changes by d and its TEC and
    offset by d times these.
    """
    nu = np.asarray(nu, float)
    A = np.column_stack([-K_TEC / nu, np.ones(len(nu))])
    (tec, off), *_ = np.linalg.lstsq(A, 2 * np.pi * nu, rcond=None)
    return float(tec), float(off)


def solution_continuity(tec, off, ok, F):
    """
    How continuous in time the solutions of the stations are, as a number between 0 and 1 per
    station: the mean over the consecutive distinct solutions k of Re mean_nu exp(i d2), with d2
    the second difference in time of the phase -F tec + offset across the band (F: phase per
    TECU of the frequencies). Solutions that follow the ionosphere change smoothly and give a
    value near 1; solutions that are fitted to noise jump from one to the next and give a value
    near 0. A fit to noise does not produce continuity, so this measure does not gain from the
    noise that the solutions were fitted to. tec, off, ok: (nt, nant) on the slot grid (a
    solution that covers several slots is repeated). Stations with fewer than 5 distinct
    solutions get 1.
    """
    tec, off, ok = np.asarray(tec, float), np.asarray(off, float), np.asarray(ok, bool)
    out = np.ones(tec.shape[1])
    for j in range(tec.shape[1]):
        idx = np.flatnonzero(ok[:, j])
        if len(idx) < 5:
            continue
        a, b = tec[idx, j], off[idx, j]
        new = np.append(True, (np.diff(a) != 0) | (np.diff(b) != 0))
        a, b = a[new], b[new]
        if len(a) < 5:
            continue
        d2 = -(a[2:] - 2 * a[1:-1] + a[:-2])[:, None] * F[None, :] + (b[2:] - 2 * b[1:-1] + b[:-2])[:, None]
        out[j] = float(np.clip(np.cos(d2).mean(), 0.0, 1.0))
    return out


def smooth_series(v, ok, tsec, width):
    """
    A slow version of the series v (nt, ncol): the median of the valid samples (ok) within
    +-width (s) of knots every `width`, linearly interpolated between the knots (held at the
    ends). Columns without valid samples give 0.
    """
    v, ok = np.asarray(v, float), np.asarray(ok, bool)
    nt = len(tsec)
    out = np.zeros(v.shape)
    if nt == 0:
        return out
    span = tsec[-1] - tsec[0]
    nk = max(1, int(np.ceil(span / width)) + 1)
    knots = tsec[0] + (np.arange(nk) * (span / (nk - 1)) if nk > 1 else np.zeros(1))
    for j in range(v.shape[1]):
        if not np.any(ok[:, j]):
            continue
        kv = np.full(nk, np.nan)
        for k, tk in enumerate(knots):
            sel = ok[:, j] & (np.abs(tsec - tk) <= width)
            if np.any(sel):
                kv[k] = np.median(v[sel, j])
        good = np.isfinite(kv)
        out[:, j] = np.interp(tsec, knots[good], kv[good])
    return out


def _coherent(zz, F, dtm, tec, rate):
    return (zz * np.exp(1j * F[None, :] * (tec + rate * dtm[:, None]))).sum()


def _refine(zz, F, dtm, tec, rate, dtec, drate, niter=4):
    """Off-grid maximum of |P| near (tec, rate): parabolic steps on a shrinking 3 x 3 stencil."""
    for _ in range(niter):
        v = np.array([[abs(_coherent(zz, F, dtm, tec + i * dtec, rate + j * drate)) for j in (-1, 0, 1)]
                      for i in (-1, 0, 1)])
        i0, j0 = np.unravel_index(np.argmax(v), v.shape)
        st, sr = i0 - 1.0, j0 - 1.0
        if i0 == 1:
            den = v[0, 1] - 2 * v[1, 1] + v[2, 1]
            st = 0.5 * (v[0, 1] - v[2, 1]) / den if den < 0 else 0.0
        if j0 == 1:
            den = v[1, 0] - 2 * v[1, 1] + v[1, 2]
            sr = 0.5 * (v[1, 0] - v[1, 2]) / den if den < 0 else 0.0
        tec += np.clip(st, -1, 1) * dtec
        rate += np.clip(sr, -1, 1) * drate
        dtec *= 0.5
        drate *= 0.5
    P = _coherent(zz, F, dtm, tec, rate)
    return tec, rate, np.angle(P), abs(P)


def _window_map(zz, Fw, dtm, rates, ET):
    """P (nrate, ntec) of one window: the coherent sum over its slots and channels."""
    P = np.empty((len(rates), ET.shape[1]), np.complex64)
    per = max(1, int(4e6 // max(zz.size, 1)))            # rates per pass (memory)
    for r0 in range(0, len(rates), per):
        ramp = np.exp(1j * rates[r0:r0 + per, None, None] * dtm[None, :, None] * Fw[None, None, :])
        P[r0:r0 + per] = (zz[None] * ramp).sum(axis=1).astype(np.complex64) @ ET
    return P


def _candidates(P, tecs, rates, ncand, scale):
    """The ncand highest separate peaks of |P|: rows (tec, rate, phase, |P| / scale)."""
    A = np.abs(P)
    A2 = A.copy()
    ex_t = max(1, int(round(0.03 / (tecs[1] - tecs[0]))))
    out = []
    for _ in range(ncand):
        ir, it = np.unravel_index(np.argmax(A2), A2.shape)
        if A2[ir, it] <= 0:
            break
        out.append((tecs[it], rates[ir], np.angle(P[ir, it]), A[ir, it] / scale))
        A2[max(0, ir - 2):ir + 3, max(0, it - ex_t):it + ex_t + 1] = 0
    return np.array(out, float)


def _window_line(ref, tsec, lo, hi, tc):
    """The straight line (value at tc, slope) through the reference TEC of the slots lo:hi."""
    if ref is None or hi - lo < 2:
        return (0.0 if ref is None else float(ref[lo]), 0.0)
    tt = tsec[lo:hi] - tc
    tm = tt.mean()
    var = ((tt - tm) ** 2).sum()
    slope = float(((tt - tm) * ref[lo:hi]).sum() / var) if var > 0 else 0.0
    return float(ref[lo:hi].mean() - slope * tm), slope


def _window_dev(ref, tsec, lo, hi, tc, line):
    """What the reference TEC of the slots lo:hi has on top of its straight line."""
    if ref is None:
        return np.zeros(hi - lo)
    return ref[lo:hi] - (line[0] + line[1] * (tsec[lo:hi] - tc))


def _window_data(z, F, ref, tsec, lo, hi, tc, line):
    """
    The spectra of a window with the phase of the TEC relative to the straight line of its
    reference (the spectra come with the TEC relative to the reference itself): the window fit
    then models the TEC of the station as a straight line, whatever the shape of the reference.
    """
    if ref is None:
        return z[lo:hi]
    return z[lo:hi] * np.exp(-1j * _window_dev(ref, tsec, lo, hi, tc, line)[:, None] * F[None, :])


def _blend(nt, tsec, dt, wins, tcs, sel, ref=None, lines=None):
    """
    Per-slot TEC (relative to the reference) and offset: the triangular blend of the windows
    that cover a slot.
    """
    tec, off, wsum = np.zeros(nt), np.zeros(nt), np.zeros(nt)
    for k, (lo, hi) in enumerate(wins):
        tt = tsec[lo:hi] - tcs[k]
        wt = np.maximum(1 - np.abs(tt) / (0.5 * (hi - lo) * dt + 1e-9), 0.05)
        dev = 0.0 if ref is None else _window_dev(ref, tsec, lo, hi, tcs[k], lines[k])
        tec[lo:hi] += wt * (sel[k, 0] + sel[k, 1] * tt - dev)
        off[lo:hi] += wt * sel[k, 2]
        wsum[lo:hi] += wt
    good = wsum > 0
    tec[good] /= wsum[good]
    off[good] /= wsum[good]
    return tec, off, good


def window_candidates(z, n, F, fi, tsec, o, L, c, ref=None, ncand=None):
    """
    The windows of L slots (step L/2) of one station and the candidates of each (the highest
    separate peaks of its coherent sum over TEC and TEC rate). Parameters as track_round;
    ncand: candidates per window (default: o.ncand, and more for a weak window, see below).

    Returns
    -------
    dict or None
        wins (list of (lo, hi)), tcs (centre times), cands (per window: rows tec, rate, phase,
        S/N, the TEC relative to the line of the window), rho (expected S/N), wkey (row of F),
        lines (value and slope of the reference's straight line), jump (difference of the lines
        of consecutive windows where they meet), L, step, drate. None: no window with data.
    """
    nt = len(tsec)
    dt = o.dt
    step = max(1, L // 2)
    Fmax = np.abs(F).max()
    # a rate that turns the phase by more than pi per slot cannot be told from a lower one
    # and a long window is for a TEC that changes slowly
    ratemax = min(o.ratemax, np.pi / (Fmax * dt), o.ratespan / (L * dt))
    drate = 0.7 / (Fmax * L * dt / 2)
    nr = int(np.ceil(ratemax / drate))
    rates = np.arange(-nr, nr + 1) * drate
    if L == 1:
        rates, drate = np.zeros(1), 0.0     # one slot has no rate
    tecs = np.arange(-o.tecrange, o.tecrange + o.tecstep / 2, o.tecstep)
    wins, tcs, cands, rho, wkey, lines = [], [], [], [], [], []
    # a weak window often has its true peak below the highest ones: it keeps more candidates.
    # The path costs (candidates)^2 per window, so fewer for the many windows of a short length
    # (ncandmax for 225 windows or fewer)
    nwin = max(1, int(np.ceil(nt / step)))
    ncweak = int(min(o.ncandmax, max(o.ncand, np.sqrt(o.ncandmax ** 2 * 225.0 / nwin))))
    key, ET = None, None
    for lo in range(0, nt if L == 1 else max(nt - 1, 1), step):
        hi = min(lo + L, nt)
        if hi - lo < (1 if L == 1 else max(2, L // 2)):
            break
        N = n[lo:hi].sum()
        if N <= 0:
            continue
        k = int(fi[(lo + hi - 1) // 2])
        if k != key:
            ET = np.exp(1j * F[k][:, None] * tecs[None, :]).astype(np.complex64)
            key = k
        tc = 0.5 * (tsec[lo] + tsec[hi - 1])
        line = _window_line(ref, tsec, lo, hi, tc)
        P = _window_map(_window_data(z, F[k], ref, tsec, lo, hi, tc, line), F[k], tsec[lo:hi] - tc, rates, ET)
        nc = ncand if ncand is not None else (ncweak if N < SNR_START ** 2 * c else o.ncand)
        cd = _candidates(P, tecs, rates, nc, np.sqrt(c * N))
        if len(cd):
            lines.append(line)
            wins.append((lo, hi))
            tcs.append(tc)
            cands.append(cd)
            rho.append(np.sqrt(N / c))
            wkey.append(k)
    if wins:
        # windows without signal where their weights promise one: the highest peak at noise level
        # and far below what the station reaches elsewhere for the same weights
        best = np.array([cd[0, 3] for cd in cands])
        q = best / np.maximum(np.array(rho), 1e-30)
        keep = ~((best < EMPTY_SNR) & (q < EMPTY_FRAC * np.median(q)))
        if not keep.all():
            idx = np.flatnonzero(keep)
            wins, tcs, cands, rho, wkey, lines = ([v[k] for k in idx] for v in (wins, tcs, cands, rho, wkey, lines))
    if not wins:
        return None
    tcs, rho, lines = np.array(tcs), np.array(rho), np.array(lines)
    # where two windows meet (half-way their centres): the difference of their lines
    hh = 0.5 * np.diff(tcs)
    jump = np.append(0.0, (lines[:-1, 0] + lines[:-1, 1] * hh) - (lines[1:, 0] - lines[1:, 1] * hh))
    return dict(wins=wins, tcs=tcs, cands=cands, rho=rho, wkey=wkey, lines=lines, jump=jump, L=L, step=step,
                drate=drate)


def _transition(W, k, F, o):
    """
    Minus the cost of going from each candidate of window k - 1 to each of window k (na, nb):
    the mismatch of the phase across the band where the two windows meet and the change of the
    rate.
    """
    ca, cb, tcs = W["cands"][k - 1], W["cands"][k], W["tcs"]
    h = 0.5 * (tcs[k] - tcs[k - 1])
    gap = (tcs[k] - tcs[k - 1]) / (W["step"] * o.dt)
    dtec = (ca[:, None, 0] + ca[:, None, 1] * h) - (cb[None, :, 0] - cb[None, :, 1] * h) + W["jump"][k]
    dph = ca[:, None, 2] - cb[None, :, 2]
    mis = (1 - np.cos(-dtec[..., None] * F[W["wkey"][k]] + dph[..., None])).mean(axis=-1)
    drt = (ca[:, None, 1] - cb[None, :, 1]) / o.ratesig
    return -((o.lam * mis + 0.5 * drt ** 2) / max(1.0, gap))


def _logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.exp(a - m).sum(axis=axis))


def _transitions(W, F, o):
    return [None] + [_transition(W, k, F, o).astype(np.float32) for k in range(1, len(W["wins"]))]


def path_amplitude(W, F, o, T=None):
    """
    The coherent amplitude A of the signal in the spectra of a station (1: the model and the
    partner gains are right; 0: no signal), as the value between 0 and 1 with the highest
    likelihood summed over all paths through the candidates W: per window a candidate has the
    log-likelihood A rho S/N - A^2 rho^2 / 2 (a signal of amplitude A gives S/N = A rho). With
    it the probabilities of path_marginals are not overconfident for a station without signal
    or with partners that are known only in part.
    """
    nw = len(W["wins"])
    T = _transitions(W, F, o) if T is None else T
    rho = W["rho"]
    s = [W["cands"][k][:, 3] for k in range(nw)]
    pen = 0.5 * float((rho ** 2).sum())

    def f(A):
        fwd = A * rho[0] * s[0]
        for k in range(1, nw):
            fwd = A * rho[k] * s[k] + _logsumexp(fwd[:, None] + T[k], 0)
        return float(_logsumexp(fwd, 0)) - A * A * pen

    lo, hi = 0.0, 1.0
    g = 0.5 * (np.sqrt(5.0) - 1)
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in range(10):
        if f1 < f2:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2)
        else:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1)
    return float(0.5 * (lo + hi))


def path_marginals(W, F, o, amp=1.0, T=None):
    """
    The probability of each candidate of each window (list of arrays), from the sum over all
    paths through the candidates (forward-backward) with the weights of the path search of
    track_round: exp(amp rho S/N) per candidate and exp(-cost) per step. amp: the coherent
    amplitude of the signal in the spectra (1: the partner gains are right; path_amplitude).
    """
    nw = len(W["wins"])
    em = [amp * W["rho"][k] * W["cands"][k][:, 3] for k in range(nw)]
    T = _transitions(W, F, o) if T is None else T
    fwd, bwd = [None] * nw, [None] * nw
    fwd[0] = em[0]
    for k in range(1, nw):
        fwd[k] = em[k] + _logsumexp(fwd[k - 1][:, None] + T[k], 0)
    bwd[-1] = np.zeros(len(em[-1]))
    for k in range(nw - 1, 0, -1):
        bwd[k - 1] = _logsumexp(T[k] + (em[k] + bwd[k])[None, :], 1)
    post = []
    for k in range(nw):
        v = fwd[k] + bwd[k]
        v = np.exp(v - v.max())
        post.append(v / v.sum())
    return post


def soft_components(z, F, tsec, W, post, o, ref=None, nkeep=8, refine=True):
    """
    The most probable candidates of every window as the components of a soft track: per window
    rows (tec, rate, offset, probability), the nkeep most probable candidates, refined off the
    grid (the TEC relative to the line of the window). The probabilities are those of
    path_marginals and are not renormalised: the probability that is left out stands for a gain
    that is not known.
    """
    out = []
    for k, (lo, hi) in enumerate(W["wins"]):
        p, cd = post[k], W["cands"][k]
        idx = np.argsort(p)[::-1][:nkeep]
        idx = idx[p[idx] > 1e-3]
        rows = np.zeros((len(idx), 4))
        if refine and len(idx):
            Fk = F[W["wkey"][k]]
            zz = _window_data(z, Fk, ref, tsec, lo, hi, W["tcs"][k], W["lines"][k])
            dtm = tsec[lo:hi] - W["tcs"][k]
        for j, i in enumerate(idx):
            if refine:
                tec, rate, ph, _ = _refine(zz, Fk, dtm, cd[i, 0], cd[i, 1], 0.5 * o.tecstep, 0.5 * W["drate"])
            else:
                tec, rate, ph = cd[i, :3]
            rows[j] = (tec, rate, ph, p[i])
        out.append(rows)
    return out


def soft_gain(W, comp, F, fi, tsec, o, ref=None):
    """
    The expected gain (nt, nf) of a soft track (soft_components) in the channels of F, relative
    to the reference TEC: per slot the blend of the windows that cover it of
    sum_c probability_c exp(i (-F TEC_c(t) + offset_c)). Its modulus is below 1 where the
    track is not certain.
    """
    nt = len(tsec)
    g = np.zeros((nt, F.shape[1]), complex)
    wsum = np.zeros(nt)
    for k, (lo, hi) in enumerate(W["wins"]):
        tt = tsec[lo:hi] - W["tcs"][k]
        wt = np.maximum(1 - np.abs(tt) / (0.5 * (hi - lo) * o.dt + 1e-9), 0.05)
        dev = 0.0 if ref is None else _window_dev(ref, tsec, lo, hi, W["tcs"][k], W["lines"][k])
        Fk = F[fi[lo:hi]]
        acc = np.zeros((hi - lo, F.shape[1]), complex)
        for tec, rate, ph, p in comp[k]:
            acc += p * np.exp(1j * (-(tec + rate * tt - dev)[:, None] * Fk + ph))
        g[lo:hi] += wt[:, None] * acc
        wsum[lo:hi] += wt
    good = wsum > 0
    g[good] /= wsum[good, None]
    return g


def track_round(z, n, F, fi, tsec, o, L, c, ref=None):
    """
    The track of one station with windows of L slots.

    Parameters
    ----------
    z, n : numpy.ndarray
        (nt, nf) station spectra and their weights (channels: the channel blocks, for two
        polarisations one after the other).
    F : numpy.ndarray
        (nF, nf) phase per TECU of the channels; fi (nt) gives the row of each time slot (the
        row of a window is that of its central slot).
    tsec : numpy.ndarray
        (nt) time of the slots (s).
    o : SimpleNamespace
        options().
    L : int
        Window length (slots).
    c : float
        Noise scale: E|z|^2 = c n without signal.
    ref : numpy.ndarray or None
        (nt) the reference TEC that was taken out of the spectra. A window fits the TEC as a
        straight line around the straight line through the reference of its slots (None: the
        TEC of the spectra as a straight line).

    Returns
    -------
    dict or None
        tec, off (nt): the track (the TEC relative to the reference); good (nt): slots covered
        by a window; per window: lohi, tcs (centre time), sel (tec and rate relative to the
        line of the window, offset, S/N), line (value and slope of the reference's straight
        line), rho (expected S/N), wkey (row of F); switched: fraction of windows where the
        path is not on the highest peak.
    """
    W = window_candidates(z, n, F, fi, tsec, o, L, c, ref)
    if W is None:
        return None
    return _track_path(z, n, F, tsec, o, c, ref, W)


def _track_path(z, n, F, tsec, o, c, ref, W):
    """The path through the candidates W (window_candidates) and the track that it gives."""
    nt, dt = len(tsec), o.dt
    wins, tcs, cands, rho, wkey, lines, jump = (W[k] for k in ("wins", "tcs", "cands", "rho", "wkey", "lines", "jump"))
    L, drate = W["L"], W["drate"]
    nw = len(wins)
    # dynamic programming over the candidates
    score, back = [None] * nw, [None] * nw
    score[0] = rho[0] * cands[0][:, 3]
    for k in range(1, nw):
        tot = score[k - 1][:, None] + _transition(W, k, F, o)
        back[k] = tot.argmax(axis=0)
        score[k] = tot.max(axis=0) + rho[k] * cands[k][:, 3]
    path = np.zeros(nw, int)
    path[-1] = int(np.argmax(score[-1]))
    for k in range(nw - 1, 0, -1):
        path[k - 1] = back[k][path[k]]
    sel = np.array([cands[k][path[k]] for k in range(nw)])     # (nw, 4): tec, rate, offset, S/N
    # the chosen candidates off the grid
    for k, (lo, hi) in enumerate(wins):
        zz = _window_data(z, F[wkey[k]], ref, tsec, lo, hi, tcs[k], lines[k])
        tec, rate, ph, amp = _refine(zz, F[wkey[k]], tsec[lo:hi] - tcs[k], sel[k, 0], sel[k, 1],
                                     0.5 * o.tecstep, 0.5 * drate)
        sel[k] = (tec, rate, ph, amp / np.sqrt(c * n[lo:hi].sum()))
    # the offsets on one branch: the mean phase across the band is continuous where two windows
    # meet
    for k in range(1, nw):
        h = 0.5 * (tcs[k] - tcs[k - 1])
        d = (-((sel[k - 1, 0] + sel[k - 1, 1] * h) - (sel[k, 0] - sel[k, 1] * h) + jump[k]) * F[wkey[k]]
             + sel[k - 1, 2] - sel[k, 2])
        sel[k, 2] += 2 * np.pi * np.round(np.mean(d) / (2 * np.pi))
    tec, off, good = _blend(nt, tsec, dt, wins, tcs, sel, ref, lines)
    return dict(tec=tec, off=off, good=good, lohi=np.array(wins), tcs=tcs, sel=sel, rho=rho, line=lines,
                wkey=np.array(wkey), L=L, drate=drate, switched=float(np.mean(path != 0)))


def slow_offset(z, F, tsec, r, o, ref=None):
    """
    Second stage of a track r (track_round) with a slow offset: per window the coherent sum P on
    a small grid of TEC and rate around its first fit; the offset of a window is the phi with the
    highest sum, over the windows within o.slow seconds, of M(phi) = max over that grid of
    Re(P e^{-i phi}). Every window then moves along the TEC-offset degeneracy to that offset,
    keeping the phase at band centre of its first fit (TEC' = TEC + wrap(phi - phi_1) / Fbar),
    and takes the maximum of Re(P e^{-i phi}) within a quarter of the TEC ambiguity of that.
    Returns the track with the new tec, off and sel.
    """
    tcs, sel, lohi, wkey, lines = r["tcs"], r["sel"].copy(), r["lohi"], r["wkey"], r["line"]
    nw, nt, dt = len(tcs), len(tsec), o.dt
    if nw < 5:
        return r
    half = max(1, int(round(o.slow / np.median(np.diff(tcs)) / 2)))
    Fbar = float(np.mean(F[wkey[nw // 2]]))
    amb = 2 * np.pi / Fbar
    dgrid = np.arange(-0.8 * amb, 0.8 * amb + 1e-9, o.tecstep / 2)
    rgrid = np.arange(-2, 3) * r["drate"] / 2
    phis = np.arange(32) * 2 * np.pi / 32
    Pk = np.zeros((nw, len(rgrid), len(dgrid)), complex)
    for k, (lo, hi) in enumerate(lohi):
        Fk = F[wkey[k]]
        zz = _window_data(z, Fk, ref, tsec, lo, hi, tcs[k], lines[k])
        dtm = tsec[lo:hi] - tcs[k]
        E = np.exp(1j * (sel[k, 0] + dgrid)[:, None] * Fk[None, :])
        for ir, rr in enumerate(sel[k, 1] + rgrid):
            Pk[k, ir] = E @ (zz * np.exp(1j * rr * dtm[:, None] * Fk[None, :])).sum(axis=0)
    flat = Pk.reshape(nw, -1)
    M = np.stack([np.real(flat * e).max(axis=1) for e in np.exp(-1j * phis)], axis=1)   # (nw, nphi)
    cs = np.vstack([np.zeros(len(phis)), np.cumsum(M, axis=0)])
    for k in range(nw):
        tot = cs[min(nw, k + half + 1)] - cs[max(0, k - half)]
        j = int(np.argmax(tot))
        y0, y1, y2 = tot[j - 1], tot[j], tot[(j + 1) % len(phis)]
        den = y0 - 2 * y1 + y2
        phi = phis[j] + (0.5 * (y0 - y2) / den if den < 0 else 0.0) * (phis[1] - phis[0])
        d0 = np.angle(np.exp(1j * (phi - sel[k, 2]))) / Fbar
        near = np.abs(dgrid - d0) <= 0.25 * amb
        v = np.where(near[None, :], np.real(Pk[k] * np.exp(-1j * phi)), -np.inf)
        ir, it = np.unravel_index(int(np.argmax(v)), v.shape)
        t0, r0 = sel[k, 0] + dgrid[it], sel[k, 1] + rgrid[ir]
        if 0 < it < len(dgrid) - 1:
            f0, f1, f2 = (np.real(Pk[k, ir, it + d] * np.exp(-1j * phi)) for d in (-1, 0, 1))
            den = f0 - 2 * f1 + f2
            if den < 0:
                t0 += np.clip(0.5 * (f0 - f2) / den, -1, 1) * (dgrid[1] - dgrid[0])
        sel[k, :3] = (t0, r0, phi)
    # offsets on one branch: the mean phase across the band is continuous where windows meet
    for k in range(1, nw):
        h = 0.5 * (tcs[k] - tcs[k - 1])
        jump = (lines[k - 1, 0] + lines[k - 1, 1] * h) - (lines[k, 0] - lines[k, 1] * h)
        d = (-((sel[k - 1, 0] + sel[k - 1, 1] * h) - (sel[k, 0] - sel[k, 1] * h) + jump) * Fbar
             + sel[k - 1, 2] - sel[k, 2])
        sel[k, 2] += 2 * np.pi * np.round(d / (2 * np.pi))
    tec, off, good = _blend(nt, tsec, dt, [tuple(w) for w in lohi], tcs, sel, ref, lines)
    out = dict(r)
    out.update(tec=tec, off=off, good=good, sel=sel)
    return out


def track_phase(r, F, fi):
    """Model phase (nt, nf) of a track: -F tec + offset."""
    return -r["tec"][:, None] * F[fi] + r["off"][:, None]


def fold_of(blk, o):
    """The cross-validation fold of every channel from its channel block (blk)."""
    if o.foldmap is not None:
        return np.asarray(o.foldmap)[np.asarray(blk)]
    return np.searchsorted(np.unique(blk), blk) % o.folds


def soft_track(z, n, F, fi, blk, tsec, o, L, c, fold=None, ref=None):
    """
    The soft track of a station with windows of L slots: per window the most probable
    candidates with their probabilities over all paths (path_marginals, soft_components), from
    the channels that are not in cross-validation fold `fold` (None: all channels). The gain
    that it gives (soft_mixture) is the expected gain: where the track is uncertain its modulus
    is below 1, so an uncertain partner adds little signal and little noise to the spectra of
    another station. Made without the channels of a fold, it does not hold the noise of those
    channels: as the partner gain for those channels it cannot line the noise of the shared
    baseline up with the station's own solution.

    Returns
    -------
    dict or None
        lohi (nw, 2), tcs, line (nw, 2), comp (per window: rows tec, rate, offset, probability;
        the TEC relative to the line of the window), amp (the amplitude of the signal,
        path_amplitude), pmax (mean over the windows of the highest probability). None: no
        window with data.
    """
    if fold is None:
        A = np.ones(z.shape[1], bool)
    else:
        A = fold_of(blk, o) != fold
    if A.sum() < 3:
        return None
    zA, nA, FA = z[:, A], n[:, A], F[:, A]
    W = window_candidates(zA, nA, FA, fi, tsec, o, L, c, ref, o.ncandmax)
    if W is None:
        return None
    T = _transitions(W, FA, o)
    amp = path_amplitude(W, FA, o, T)
    post = path_marginals(W, FA, o, amp, T)
    comp = soft_components(zA, FA, tsec, W, post, o, ref, o.softkeep)
    return dict(lohi=np.array(W["wins"]), tcs=W["tcs"], line=W["lines"], comp=comp, amp=amp,
                pmax=float(np.mean([q.max() for q in post])))


def soft_mixture(S, tsec, o):
    """
    A soft track (soft_track) per time slot: the TEC (absolute: the line of the window is put
    back), offset and weight of the components of the windows that cover the slot, the weights
    times the share of each window in the blend. Returns tec, off, w (nt, ncomp); w = 0 where
    there is no component. The expected gain of the slot is sum_c w_c exp(i phase(tec_c, off_c)).
    """
    nt = len(tsec)
    K = max([len(q) for q in S["comp"]] + [1])
    cover = np.zeros(nt, int)
    for lo, hi in S["lohi"]:
        cover[lo:hi] += 1
    M = int(max(cover.max(), 1)) * K
    tec, off, w = np.zeros((nt, M)), np.zeros((nt, M)), np.zeros((nt, M))
    wsum, used = np.zeros(nt), np.zeros(nt, int)
    for k, (lo, hi) in enumerate(S["lohi"]):
        tt = tsec[lo:hi] - S["tcs"][k]
        wt = np.maximum(1 - np.abs(tt) / (0.5 * (hi - lo) * o.dt + 1e-9), 0.05)
        wsum[lo:hi] += wt
        base = used[lo:hi] * K
        rows = np.arange(lo, hi)
        for j, (t0, rate, ph, p) in enumerate(S["comp"][k]):
            tec[rows, base + j] = S["line"][k, 0] + S["line"][k, 1] * tt + t0 + rate * tt
            off[rows, base + j] = ph
            w[rows, base + j] = wt * p
        used[lo:hi] += 1
    good = wsum > 0
    w[good] /= wsum[good, None]
    return tec, off, w


def cv_fold(z, n, F, fi, blk, tsec, o, L, c, fold, slow=False, ref=None):
    """
    One fold of the cross-validated score of window length L: the track is made without the
    channel blocks of this fold (blk: the block of each channel; one in o.folds of the blocks),
    and those blocks are summed coherently with it. Per time slot: sum Re(z e^{-i phase}); None
    when no track can be made. slow: the track with the slow-offset stage.
    """
    B = fold_of(blk, o) == fold
    A = ~B
    if A.sum() < 3:
        return None
    if not np.any(B):
        # with folds that are the same for all stations a station can be without data in one
        return np.zeros(len(tsec)) if o.foldmap is not None else None
    r = track_round(z[:, A], n[:, A], F[:, A], fi, tsec, o, L, c, ref)
    if r is None:
        return None
    if slow:
        r = slow_offset(z[:, A], F[:, A], tsec, r, o, ref)
    return np.real(z[:, B] * np.exp(-1j * track_phase(r, F[:, B], fi))).sum(axis=1)


def cv_sum(folds):
    """The cross-validated score from its folds (cv_fold, in fold order): None if one is None."""
    if any(q is None for q in folds):
        return None
    q = np.zeros(len(folds[0]))
    for v in folds:
        q += v
    return q


def cv_score(z, n, F, fi, blk, tsec, o, L, c, slow=False, ref=None):
    """
    Cross-validated score of window length L: the track is made without one in o.folds of the
    channel blocks, and those blocks are summed coherently with it, for every fold (cv_fold).
    Per time slot: sum Re(z e^{-i phase}); None when no track can be made.
    """
    folds = []
    for fold in range(o.folds):
        q = cv_fold(z, n, F, fi, blk, tsec, o, L, c, fold, slow, ref)
        if q is None:
            return None
        folds.append(q)
    return cv_sum(folds)


class WindowSearch:
    """
    The search for the window length of one station (choose_window) in steps, so that the
    cross-validation fits of all stations and lengths can run side by side: need() gives the
    window lengths whose scores the next step uses, add() takes a score, step() moves on,
    result() gives what choose_window returns. The lengths visited and the result are those of
    choose_window.
    """

    def __init__(self, n, nt, o, c, start=None):
        self.lad = window_ladder(min(o.maxwin, max(2, nt // 2)))
        ns = n.sum(axis=1)
        rho1 = np.sqrt(np.median(ns[ns > 0]) / c)
        want = (SNR_START / max(rho1, 1e-6)) ** 2 if start is None else start
        self.i = int(np.argmin(np.abs(np.log(self.lad) - np.log(max(want, 1)))))
        self.look, self.sc, self.done, self.failed, self.first = o.look, {}, False, False, True

    def _near(self):
        return [j for j in range(self.i - self.look, self.i + self.look + 1) if 0 <= j < len(self.lad)]

    def _total(self, j):
        return -np.inf if self.sc[j] is None else self.sc[j].sum()

    def need(self):
        """Window lengths (slots) whose scores are still to be given with add()."""
        if self.done:
            return []
        return [self.lad[j] for j in self._near() if j not in self.sc]

    def add(self, L, q):
        self.sc[self.lad.index(L)] = q

    def step(self):
        """After the scores of need() were added: move to the best length nearby, or finish."""
        if self.done:
            return
        if self.first:
            self.first = False
            if not np.isfinite(self._total(self.i)):
                self.done = self.failed = True
                return
        best = max(self._near(), key=self._total)
        if best == self.i:
            self.done = True
        else:
            self.i = best

    def result(self):
        if self.failed:
            return self.lad[self.i], {}
        return self.lad[self.i], {self.lad[j]: q for j, q in self.sc.items() if q is not None}


def choose_window(z, n, F, fi, blk, tsec, o, c, start=None, ref=None):
    """
    The window length (slots) with the highest cross-validated score (cv_score), by a walk over
    the window ladder from `start` (default: the window with an expected S/N of SNR_START) to a
    length that scores higher than all lengths within o.look steps on the ladder.

    Returns
    -------
    int, dict
        The length and the scores {length: per-slot score (nt)} of the lengths that were tried
        (empty when the cross-validation is not possible: the starting length is returned).
    """
    nt = len(tsec)
    lad = window_ladder(min(o.maxwin, max(2, nt // 2)))
    ns = n.sum(axis=1)
    rho1 = np.sqrt(np.median(ns[ns > 0]) / c)
    want = (SNR_START / max(rho1, 1e-6)) ** 2 if start is None else start
    i = int(np.argmin(np.abs(np.log(lad) - np.log(max(want, 1)))))
    sc = {}

    def total(j):
        if j not in sc:
            sc[j] = cv_score(z, n, F, fi, blk, tsec, o, lad[j], c, ref=ref)
        return -np.inf if sc[j] is None else sc[j].sum()

    if not np.isfinite(total(i)):
        return lad[i], {}
    while True:
        near = [j for j in range(i - o.look, i + o.look + 1) if 0 <= j < len(lad)]
        best = max(near, key=total)
        if best == i:
            break
        i = best
    return lad[i], {lad[j]: q for j, q in sc.items() if q is not None}


def lost_ranges(q, n, c, tsec, width):
    """
    Detection per time range. q (nt): the cross-validated sum per time slot of a track (cv_score),
    n (nt): the weight per slot (summed over the channels), c: the noise scale. Per slot S: the
    sum of q over the slots within +-width/2 seconds in units of its noise sqrt(c sum n / 2),
    and E: the value that the amplitude of the whole series predicts for it.

    Returns
    -------
    lost, S : numpy.ndarray (nt)
        lost: S < min(LOST_SIGMA, E - LOST_SIGMA), the track is not detected in a range where
        the station should be.
    """
    q, n = np.asarray(q, float), np.asarray(n, float)
    nt = len(tsec)
    dt = float(np.median(np.diff(tsec))) if nt > 1 else 1.0
    half = max(1, int(round(0.5 * width / dt)))
    lo = np.clip(np.arange(nt) - half, 0, nt)
    hi = np.clip(np.arange(nt) + half + 1, 0, nt)
    cq, cn = np.append(0.0, np.cumsum(q)), np.append(0.0, np.cumsum(n))
    Q, N = cq[hi] - cq[lo], cn[hi] - cn[lo]
    noise = np.sqrt(np.maximum(c * N / 2, 1e-300))
    S = np.where(N > 0, Q / noise, 0.0)
    amp = max(q.sum() / max(n.sum(), 1e-300), 0.0)
    E = amp * N / noise
    lost = (N > 0) & (S < np.minimum(LOST_SIGMA, E - LOST_SIGMA))
    return lost, S


def rm_from_hands(z, n, F, blk, pol, lam2, tsec, r, o, c, xs, width, ref=None):
    """
    The slow rotation measure from the two polarisations of the spectra of a station (a tied
    Faraday rotation). Per window k of the track r the spectra of each polarisation are summed
    coherently in time with the TEC line of the window taken out: Y_1(k, b), Y_2(k, b). The
    product D(k, b) = Y_1 conj(Y_2) has the phase 2 x lambda_b^2, with x the rotation measure
    that is left in the spectra (the true one minus the one that was taken out), whatever TEC
    and offset the window has: those are the same in both polarisations and cancel, so a
    track that is off (as it is when x is large) does no harm. D is summed over the windows
    within +-width/2 seconds, and x is the trial value with the highest
    sum_b Re(D_b exp(-2i x lambda_b^2)), taken when that sum is MIN_RMSNR times its noise.

    Parameters
    ----------
    z, n, F, tsec, o, ref : as track_round (the channels of both polarisations); r: the
        track; c: the noise scale.
    blk, pol : numpy.ndarray
        (nf) channel block and polarisation (0, 1) of every channel.
    lam2 : numpy.ndarray
        (nf) wavelength squared (m^2) of every channel.
    xs : numpy.ndarray
        The trial values (rad/m^2).

    Returns
    -------
    numpy.ndarray, numpy.ndarray
        x per time slot (nt; 0 where it is not detected) and per window.
    """
    tcs, sel, lohi, wkey, lines = r["tcs"], r["sel"], r["lohi"], r["wkey"], r["line"]
    nw, nt = len(tcs), len(tsec)
    ids = np.intersect1d(blk[pol == 0], blk[pol == 1])
    if nw < 2 or len(ids) < 3:
        return np.zeros(nt), np.zeros(nw)
    i1 = np.array([np.flatnonzero((blk == b) & (pol == 0))[0] for b in ids])
    i2 = np.array([np.flatnonzero((blk == b) & (pol == 1))[0] for b in ids])
    D, V = np.zeros((nw, len(ids)), complex), np.zeros(nw)
    for k, (lo, hi) in enumerate(lohi):
        Fk = F[wkey[k]]
        zz = _window_data(z, Fk, ref, tsec, lo, hi, tcs[k], lines[k])
        dtm = tsec[lo:hi] - tcs[k]
        Y = (zz * np.exp(1j * (sel[k, 0] + sel[k, 1] * dtm)[:, None] * Fk[None, :])).sum(axis=0)
        s2 = c * n[lo:hi].sum(axis=0)
        D[k] = Y[i1] * np.conj(Y[i2])
        V[k] = 0.5 * (np.abs(Y[i1]) ** 2 * s2[i2] + np.abs(Y[i2]) ** 2 * s2[i1]).sum()
    E = np.exp(-2j * xs[:, None] * lam2[i1][None, :])
    half = max(0, int(round(0.5 * width / max(float(np.median(np.diff(tcs))), 1e-9))))
    cs = np.vstack([np.zeros(len(ids)), np.cumsum(D, axis=0)])
    cv = np.append(0.0, np.cumsum(V))
    x = np.zeros(nw)
    for k in range(nw):
        a, b = max(0, k - half), min(nw, k + half + 1)
        S = np.real(E @ (cs[b] - cs[a]))
        j = int(np.argmax(S))
        # the windows overlap by half: the noise of the sum counts the data twice
        if S[j] < MIN_RMSNR * np.sqrt(2 * (cv[b] - cv[a])):
            continue
        x[k] = xs[j]
        if 0 < j < len(xs) - 1:
            den = S[j - 1] - 2 * S[j] + S[j + 1]
            if den < 0:
                x[k] += np.clip(0.5 * (S[j - 1] - S[j + 1]) / den, -1, 1) * (xs[1] - xs[0])
    return np.interp(tsec, tcs, x), x


def slow_rm(z, n, F, fi, blk, tsec, o, r, pol, lam2, xs, width, prior=None, ref=None):
    """
    rm_from_hands on the spectra of a station as they come (pol and lam2 per channel, before the
    channels without data are taken out) and its track r: x per time slot, or None.
    """
    valid = np.any(n > 0, axis=0)
    p = prepare(z, n, F, fi, blk, prior)
    if p is None or r is None or "lohi" not in r:
        return None
    z, n, F, blk, c = p
    return rm_from_hands(z, n, F, blk, np.asarray(pol)[valid], np.asarray(lam2)[valid], tsec, r, o, c,
                         np.asarray(xs, float), width, ref)[0]


def noise_scale(z, n, F, fi, prior=None):
    """
    The noise scale c of station spectra: E|z|^2 = c n without signal. The median of |z|^2 / n
    counts the signal as noise, which matters for a strong station. With a solution `prior`
    (tec, offset per slot, as the tracker's) the scale also follows from the differences of
    consecutive slots of z e^{-i phase} / n, in which a signal with that phase cancels; the
    lower of the two is returned (a wrong prior does not cancel the signal and gives the first).
    """
    ok = n > 0
    c = float(np.median(np.abs(z[ok]) ** 2 / n[ok]) / LN2)
    if prior is None or len(z) < 2:
        return c
    tec, off = prior
    ph = -np.nan_to_num(tec)[:, None] * F[fi] + np.nan_to_num(off)[:, None]
    y = np.where(ok, z * np.exp(-1j * ph) / np.where(ok, n, 1.0), 0.0)
    both = ok[1:] & ok[:-1]
    if both.sum() < 10:
        return c
    v = 1.0 / np.where(ok, n, 1.0)
    d2 = (np.abs(y[1:] - y[:-1]) ** 2 / (v[1:] + v[:-1]))[both]
    return min(c, float(np.median(d2) / LN2))


def prepare(z, n, F, fi, blk, prior=None):
    """
    The spectra of a station as the tracker uses them: the channels with data, in double
    precision, and the noise scale. A time slot with a negligible summed weight (below
    MIN_SLOT_WEIGHT of the median over the slots with data) counts as a slot without data.
    Returns z, n, F, blk, c, or None without (enough) data.
    """
    valid = np.any(n > 0, axis=0)
    if len(z) < 2 or valid.sum() < 3:
        return None
    z, n, F, blk = z[:, valid].astype(complex), n[:, valid].astype(float), F[:, valid], blk[valid]
    ns = n.sum(axis=1)
    has = ns > 0
    if has.any():
        tiny = has & (ns < MIN_SLOT_WEIGHT * np.median(ns[has]))
        z[tiny], n[tiny] = 0.0, 0.0
    c = noise_scale(z, n, F, fi, prior)
    if not c > 0:
        return None
    return z, n, F, blk, c


def track_station(z, n, F, fi, blk, tsec, o, start=None, prior=None, ref=None, chosen=None):
    """
    The track of one station from its spectra.

    Parameters
    ----------
    z, n : numpy.ndarray
        (nt, nf) station spectra and weights.
    F : numpy.ndarray
        (nF, nf) phase per TECU; fi (nt): the row of each slot.
    blk : numpy.ndarray
        (nf) channel block of each channel (the two polarisations of a block share it), for the
        cross-validation folds.
    tsec : numpy.ndarray
        (nt) slot times (s).
    o : SimpleNamespace
        options().
    start : int or None
        Window length where the search starts (the previous iteration's).
    prior : tuple or None
        (tec, offset) per slot of the station's current solution, for the noise scale
        (noise_scale).
    ref : numpy.ndarray or None
        (nt) the reference TEC that was taken out of the spectra (track_round).
    chosen : tuple or None
        The window length and its scores when the search was done before (WindowSearch.result),
        and as an optional third element the cross-validated score of that length with the
        slow-offset stage (cv_sum of its folds; None when it could not be made).

    Returns
    -------
    dict or None
        As track_round, plus L (window length), slow (the slow offset is used), cv ({length:
        score of the window fits relative to the best}),
        cvsnr (cross-validated coherent sum over its noise; nan without cross-validation), amp
        (coherent amplitude: 1 for a perfect model and track), snr1 (measured S/N per slot),
        c (noise scale). None: no data.
    """
    nt = len(tsec)
    p = prepare(z, n, F, fi, blk, prior)
    if p is None:
        return None
    z, n, F, blk, c = p
    ok = n > 0
    if o.window > 0:
        L, sc = int(min(o.window, max(1, nt))), {}
    elif chosen is not None:
        L, sc = chosen[0], chosen[1]
    else:
        L, sc = choose_window(z, n, F, fi, blk, tsec, o, c, start, ref)
    r = track_round(z, n, F, fi, tsec, o, L, c, ref)
    if r is None:
        return None
    tot = {k: float(q.sum()) for k, q in sc.items()}
    qslot = sc.get(L)
    r["slow"] = False
    if o.slow > 0 and len(r["tcs"]) >= 5:
        # the slow offset when the cross-validation prefers it (always without cross-validation)
        if chosen is not None and len(chosen) > 2:
            qs = chosen[2] if L in tot else None
        else:
            qs = cv_score(z, n, F, fi, blk, tsec, o, L, c, slow=True, ref=ref) if L in tot else None
        if L not in tot or (qs is not None and qs.sum() > tot[L]):
            r = slow_offset(z, F, tsec, r, o, ref)
            r["slow"] = True
            if qs is not None:
                tot[L] = float(qs.sum())
                qslot = qs
    # detection per time range (lost: the track is not detected where the station should be)
    r["lost"] = None
    if o.flagtime > 0 and qslot is not None:
        r["lost"] = lost_ranges(qslot, n.sum(axis=1), c, tsec, o.flagtime)[0]
    top = max(tot.values()) if tot else 0.0
    r["cv"] = {k: v / top for k, v in tot.items()} if top > 0 else {}
    r["cvsnr"] = tot[L] / np.sqrt(c * n.sum() / 2) if L in tot else np.nan
    # the coherent amplitude of the channels that were left out of the track (1: a perfect model,
    # track and partner gains): an estimate that the noise of the fit does not raise
    r["cvamp"] = tot[L] / n.sum() if L in tot else np.nan
    e = np.exp(1j * track_phase(r, F, fi))
    amp = max(float(np.real((z * np.conj(e))[ok].sum()) / n[ok].sum()), 0.0)
    c2 = float(np.median(np.abs((z - amp * n * e)[ok]) ** 2 / n[ok]) / LN2)
    r["amp"], r["c"] = amp, c2
    r["snr1"] = float(np.median(r["sel"][:, 3]) * np.sqrt(c / max(c2, 1e-30)) / np.sqrt(L))
    return r
