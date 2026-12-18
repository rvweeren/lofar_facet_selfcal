"""
Split of solved phases into their terms (clock, TEC, third-order term, offset) for a bright calibrator.

A tec+phase+delay solve gives the right phase, but its delay is not the clock: at low frequencies
the ionospheric phase is a little steeper than 1 / nu (the third-order term, C3 / nu^3), and a free
delay and offset per solution take that part up. The fitted delay then follows the TEC, with a
wrong mean and false drifts. Here every solution is kept as it is, as the phase function
-K T / nu + o + 2 pi tau nu that it stands for, and these functions are described together by
  - a dispersive part -K T'(t) (1 / nu + C3(t) / nu^3), T' free per solution, one C3(t) for the array,
    linear between knots;
  - a constant offset per station (instrumental; modulo 2 pi);
  - a clock per station, continuous and piecewise linear in time, with a Gaussian prior on the
    changes of its rate.
T' is eliminated per solution, which leaves two numbers per solution for the slow terms; those
follow from a robust linear fit, and C3(t) from the summed robust cost of all stations.

The error of the clock is dominated by that of C3(t) times the station's TEC. It is estimated by
giving the stations the C3(t) that other stations (the odd or the even ones) ask for.
A difference in C3 between a station and the reference times the absolute TEC is a slow term that
looks much like a clock drift. It is not fitted; each station is tested with such drifts added
(SLOW), and a station that fits them as well as none is reported: its slow clock drift is not
determined by the data.

The phases of the solve do not change; the terms go to their own table.
"""
import numpy as np

from submods.treemf.fitter import K_TEC

NS = 1e-9
SLOW = (-160.0, -120.0, -80.0, 80.0, 120.0, 160.0)  # MHz^2 TECU over the observation; 80 is about 70 ns
NCORR = 60.0  # solutions per independent one, for the cost (their errors are correlated in time)


class Metric:
    """The basis (-K / nu (TECU), 1 (rad), 2 pi nu (ns)) with channel weights."""

    def __init__(self, nu, weight=None):
        nu = np.asarray(nu, float)
        w = np.ones(len(nu)) if weight is None else np.asarray(weight, float)
        ok = np.isfinite(w) & (w > 0)
        self.nu, w = nu[ok], w[ok] / w[ok].sum()
        self.sw = np.sqrt(w)[:, None]
        self.B = np.column_stack([-K_TEC / self.nu, np.ones(len(self.nu)), 2 * np.pi * self.nu * NS]) * self.sw
        self.scale = np.linalg.norm(self.B, axis=0)
        # what 1 MHz^2 of C3 adds to the three parameters per TECU
        self.u3 = self.project(-K_TEC * 1e12 / self.nu ** 3)
        self._fac = {}

    def project(self, phase):
        """Least-squares parameters (TECU, rad, ns) of a phase function (rad) of the channels."""
        return np.linalg.lstsq(self.B / self.scale, np.asarray(phase) * self.sw[:, 0], rcond=1e-14)[0] / self.scale

    def factor(self, c3):
        """(3, 3) L with |L e|^2 the weighted mean square phase (rad^2) of e after the best TEC with
        this C3 (MHz^2), and the direction u of 1 TECU."""
        key = round(float(c3), 3)
        if key not in self._fac:
            u = np.array([1.0, 0, 0]) + key * self.u3
            v = self.B @ u
            v /= np.linalg.norm(v)
            B = self.B - np.outer(v, v @ self.B)
            self._fac[key] = np.linalg.qr(B - np.outer(v, v @ B))[1], u
        return self._fac[key]


def terms(metric, p, c3, offset, clock):
    """
    The TEC of every solution in the split: solutions p (n, 3: TECU, rad, ns) described by a
    TEC with C3 (n; MHz^2), the constant offset (rad) and the clock (n; ns). Returns the TEC
    (TECU) and the rms phase over the band between solution and split (rad).
    """
    e = p - np.column_stack([np.zeros(len(p)), np.full(len(p), offset), clock])
    U = (np.array([1.0, 0, 0])[None, :] + np.asarray(c3)[:, None] * metric.u3[None, :]) @ metric.B.T
    E = e @ metric.B.T
    one = metric.B[:, 1]
    uu = np.einsum("ni,ni->n", U, U)
    # the whole turns of the offset that fit best together with the TEC
    perp = lambda x: x - (np.einsum("ni,ni->n", x, U) / uu)[:, None] * U
    P1 = perp(np.broadcast_to(one, E.shape))
    k = np.round(-np.einsum("ni,ni->n", E, P1) / (2 * np.pi * np.einsum("ni,ni->n", P1, P1)))
    E = E + (2 * np.pi * k)[:, None] * one[None, :]
    T = np.einsum("ni,ni->n", E, U) / uu
    return T, np.sqrt(np.sum((E - T[:, None] * U) ** 2, axis=1))


def hat(t, knots):
    """(nt, nknot) matrix of linear interpolation between knots (constant outside)."""
    i = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(knots) - 2)
    f = np.clip((t - knots[i]) / (knots[i + 1] - knots[i]), 0.0, 1.0)
    H = np.zeros((len(t), len(knots)))
    H[np.arange(len(t)), i], H[np.arange(len(t)), i + 1] = 1 - f, f
    return H


class Station:
    """The solutions p (n, 3: TECU, rad, ns) at times t (s) of one station and the fit of its clock."""

    def __init__(self, metric, t, p, knots, ratesig):
        self.m, self.t, self.p, self.knots = metric, t, p, knots
        self.H = hat(t, knots)
        dt = np.diff(knots)
        n = len(knots)
        R = np.zeros((max(n - 2, 0), n))  # the change of rate at the inner knots (ns/h), over its width
        for j in range(n - 2):
            R[j, j], R[j, j + 2] = 1 / dt[j], 1 / dt[j + 1]
            R[j, j + 1] = -1 / dt[j] - 1 / dt[j + 1]
        self.R = R * 3600.0 / ratesig
        self.noise = None  # mean square phase per degree of freedom (rad^2)
        self.start = None

    def solve(self, c3, start, niter):
        """c3: C3 (MHz^2) at the times t. Returns (offset, clock at the knots, q per solution)."""
        mean = float(np.mean(c3))
        L, u = self.m.factor(mean)
        y = self.p - ((c3 - mean) * self.p[:, 0])[:, None] * self.m.u3[None, :]
        yL = y @ L.T
        lo, lc = L[:, 1], L[:, 2]
        o, c = start
        s = self.noise
        for it in range(niter):
            e = yL - o * lo[None, :] - (self.H @ c)[:, None] * lc[None, :]
            k = np.round(-(e @ lo) / (2 * np.pi * (lo @ lo)))
            e += (2 * np.pi * k)[:, None] * lo[None, :]
            q = np.einsum("ni,ni->n", e, e)
            if self.noise is None:
                s = max(np.median(q) / 1.39, 1e-12)
            if it == niter - 1:
                break
            w = 1 / (1 + q / (4 * s))
            z = yL + (2 * np.pi * k)[:, None] * lo[None, :]
            Hw = self.H * w[:, None]
            n = self.H.shape[1]
            A, b = np.zeros((n + 1, n + 1)), np.zeros(n + 1)
            A[:n, :n] = (Hw.T @ self.H) * (lc @ lc) + NCORR * s * self.R.T @ self.R
            A[:n, n] = A[n, :n] = Hw.sum(axis=0) * (lo @ lc)
            A[n, n] = w.sum() * (lo @ lo)
            b[:n], b[n] = Hw.T @ (z @ lc), w @ (z @ lo)
            d = np.sqrt(np.maximum(np.diag(A), 1e-30))
            x = np.linalg.lstsq(A / np.outer(d, d), b / d, rcond=1e-13)[0] / d
            done = np.abs(x[:n] - c).max() < 1e-3 and abs(x[n] - o) < 1e-3
            c, o = x[:n], x[n]
            if done and it < niter - 2:
                niter = it + 2
        return o, c, q, s

    def cost(self, q, s, c):
        """Robust cost, per independent solution, plus the prior on the rate changes."""
        return 2 * np.sum(np.log1p(q / (4 * s))) / NCORR + 0.5 * np.sum((self.R @ c) ** 2)

    def fit(self, c3, full=False):
        """The clock for C3 (MHz^2) at the times t; full: from several starts, else from the last fit."""
        starts = [] if self.start is None else [self.start]
        if full or self.start is None:
            mean = float(np.mean(c3))
            _, u = self.m.factor(mean)
            d = self.p[:, 2] - (c3 - mean) * self.p[:, 0] * self.m.u3[2] - u[2] / u[0] * self.p[:, 0]
            half = np.median(np.diff(self.knots))
            c0 = np.array([np.median(d[near]) if np.any(near := np.abs(self.t - x) < half) else np.median(d)
                           for x in self.knots])
            starts += [(x, c0) for x in np.arange(8) * np.pi / 4]
        best = None
        for st in starts:
            o, c, q, s = self.solve(c3, st, 40 if full else 12)
            v = self.cost(q, s if self.noise is not None else np.median(q) / 1.39 + 1e-12, c)
            if self.noise is None:  # compare the starts by the spread itself
                v = np.median(q)
            if best is None or v < best[0]:
                best = (v, o, c, q, s)
        self.start = best[1], best[2]
        return best


def _descend(stations, knots, c0, steps=(12.0, 5.0, 2.0), cmax=150.0, smooth=30.0):
    """Coordinate descent of C3 at the knots on the summed cost, with a weak prior on its changes
    between neighbouring knots (smooth, MHz^2)."""
    Hs = [hat(st.t, knots) for st in stations]

    def total(c):
        return sum(st.fit(H @ c)[0] for st, H in zip(stations, Hs)) + 0.5 * np.sum((np.diff(c) / smooth) ** 2)

    c = np.full(len(knots), float(c0)) if np.ndim(c0) == 0 else np.asarray(c0, float).copy()
    total(c)
    best = total(c)
    keep = [st.start for st in stations]
    for step in steps:
        for _ in range(6):
            old = c.copy()
            for js in [np.arange(len(c))] + [np.array([j]) for j in range(len(c))]:  # all together first
                for d in (-step, step):
                    while True:
                        n = c.copy()
                        n[js] = np.clip(n[js] + d, 0.0, cmax)
                        v = total(n) if np.any(n != c) else np.inf
                        if v >= best - 1e-3:
                            for st, x in zip(stations, keep):  # a rejected trial leaves no trace
                                st.start = x
                            break
                        best, c, keep = v, n, [st.start for st in stations]
            if np.all(old == c):
                break
    return c


def split(nu, times, tec, offset, delay, weight, names, ref, c3=None, chanweight=None, knot=1800.0,
          c3knot=3600.0, ratesig=10.0, nmax=1800, log=print):
    """
    The clock of every station from the solutions of a solve.

    Parameters
    ----------
    nu, chanweight : numpy.ndarray
        Channel frequencies (Hz) and the weight of each in the solve (None: equal).
    times : numpy.ndarray
        Solution times (s).
    tec, offset, delay, weight : numpy.ndarray
        (nt, nant): TECU, rad, s, weight (0: no solution).
    names, ref : list, int
        Station names and the reference station.
    c3 : numpy.ndarray or None
        C3 (Hz^2) that the solve had in its model, per solution time.
    knot, c3knot : float
        Knot spacing (s) of the clocks and of C3(t).
    ratesig : float
        Width (ns/h) of the prior on a change of clock rate from one knot interval to the next.
    nmax : int
        Solutions per station used to find C3(t) (the clocks use all).

    Returns
    -------
    dict
        clock (nt, nant; s), clock_knots (s), clock_at_knots (nknot, nant; s), clock_err (nant; s:
        the rms change of the clock when C3(t) comes from the other half of the stations),
        offset (nant; rad), c3_knots (s), c3_at_knots (Hz^2), c3_odd, c3_even, rms (nant; rad, the
        mean in-band phase difference between the solutions and the split), tec (nt, nant; TECU, the
        TEC of the split) and residual (nt, nant; rad), used (nant), unsure (nant:
        the slow drift of the clock is not told from an ionospheric drift).
    """
    times = np.asarray(times, float)
    nt, nant = tec.shape
    t = times - times[0]
    metric = Metric(nu, chanweight)
    grid = lambda sp: np.linspace(t[0], max(t[-1], 1.0), max(2, int(np.rint((t[-1] - t[0]) / sp)) + 1))
    tk, tc = grid(knot), grid(c3knot)
    P = np.stack([tec - tec[:, [ref]], offset - offset[:, [ref]], (delay - delay[:, [ref]]) / NS], axis=2)
    if c3 is not None and np.any(c3):
        P = P + ((np.asarray(c3, float) / 1e12)[:, None] * P[:, :, 0])[:, :, None] * metric.u3[None, None, :]
    good = (weight > 0) & (weight[:, [ref]] > 0) & np.all(np.isfinite(P), axis=2)
    # stations solved as one with the reference (a tied core) have its clock: nothing to fit
    tied = [a for a in range(nant) if np.any(good[:, a]) and not np.any(P[good[:, a], a])]
    ants = [a for a in range(nant) if a not in tied and good[:, a].sum() >= 50]
    full = {a: Station(metric, t[good[:, a]], P[good[:, a], a], tk, ratesig) for a in ants}
    thin = {}
    for a in ants:
        k = max(1, int(np.ceil(good[:, a].sum() / nmax)))
        thin[a] = Station(metric, full[a].t[::k], full[a].p[::k], tk, ratesig)
    if not ants:
        return None
    # start: the best constant C3, then the noise of every station there
    trial = np.arange(0.0, 121.0, 10.0)
    med = [np.sum([np.log(max(np.median(thin[a].fit(np.full(len(thin[a].t), c), full=True)[3]), 1e-12)) for a in ants])
           for c in trial]
    c0 = trial[int(np.argmin(med))]
    for a in ants:
        st = thin[a]
        st.start = None
        st.noise = max(np.median(st.fit(np.full(len(st.t), c0), full=True)[3]) / 1.39, 1e-10)
    c_all = _descend([thin[a] for a in ants], tc, c0)
    # stations without much TEC say little about C3: order by TEC range so that both halves have both
    order = sorted(ants, key=lambda a: -np.ptp(np.percentile(thin[a].p[:, 0], [2, 98])))
    half = {}
    for j, k in ((0, "odd"), (1, "even")):
        half[k] = _descend([thin[a] for a in order[j::2]], tc, c_all) if len(order) > 3 else c_all
    out = dict(clock=np.zeros((nt, nant)), clock_knots=times[0] + tk, clock_at_knots=np.zeros((len(tk), nant)),
               clock_err=np.zeros(nant), offset=np.zeros(nant), c3_knots=times[0] + tc, c3_at_knots=c_all * 1e12,
               c3_odd=half["odd"] * 1e12, c3_even=half["even"] * 1e12, rms=np.zeros(nant),
               used=np.zeros(nant, bool), unsure=np.zeros(nant, bool),
               c3=hat(t, tc) @ c_all * 1e12, tec=np.full((nt, nant), np.nan), residual=np.full((nt, nant), np.nan))
    out["used"][tied] = True
    out["tec"][:, tied + [ref]] = out["residual"][:, tied + [ref]] = 0.0
    for a in ants:
        st = full[a]
        st.noise, st.start = thin[a].noise, thin[a].start
        H = hat(st.t, tc)
        v, o, c, q, s = st.fit(H @ c_all, full=True)
        g = good[:, a]
        out["tec"][g, a], out["residual"][g, a] = terms(metric, st.p, H @ c_all, o, hat(st.t, tk) @ c)
        other = half["even" if a in order[0::2] else "odd"]
        co = st.fit(H @ other)[2]
        all_t = hat(t, tk)
        out["clock"][:, a], out["clock_at_knots"][:, a] = all_t @ c * NS, c * NS
        out["clock_err"][a] = np.sqrt(np.mean((all_t @ (co - c)) ** 2)) * NS
        # the same solutions with a slow third-order drift taken out: no worse (2 in log likelihood)?
        drift = []
        for e in SLOW if len(tk) > 2 else ():
            alt = Station(metric, st.t, st.p - (e * (st.t / t[-1] - 0.5))[:, None] * metric.u3[None, :], tk, ratesig)
            alt.noise = st.noise
            drift.append(alt.fit(H @ c_all, full=True)[0])
        out["unsure"][a] = bool(drift) and min(drift) < v + 2.0
        out["offset"][a], out["rms"][a], out["used"][a] = (o + np.pi) % (2 * np.pi) - np.pi, np.sqrt(np.median(q)), True
    if log:
        log(f"clock split: {len(ants)} stations against {names[ref]}; third-order term C3 (MHz^2) at "
            + " ".join(f"{x / 3600:.1f}" for x in tc) + " h: " + " ".join(f"{x:.0f}" for x in c_all)
            + "; from one half of the stations " + " ".join(f"{x:.0f}" for x in half["odd"]) + ", the other half "
            + " ".join(f"{x:.0f}" for x in half["even"]))
        log("  station: clock at the knots (ns) | its error from C3 | largest rate (ns/h) | the solve's median delay | "
            "rms phase between solve and split (rad)")
        for a in ants:
            c = out["clock_at_knots"][:, a] / NS
            log(f"  {names[a]:10} " + " ".join(f"{x:6.1f}" for x in c) + f" | {out['clock_err'][a] / NS:5.1f} | "
                f"{np.abs(np.diff(c) / np.diff(tk)).max() * 3600:5.1f} | {np.median(full[a].p[:, 2]):7.1f} | {out['rms'][a]:.3f}"
                + (" | slow drift not determined" if out["unsure"][a] else ""))
    return out
