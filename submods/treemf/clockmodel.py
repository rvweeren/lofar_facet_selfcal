"""
Clock model of a station's delay for the treeMF solver.

Once the large offsets are taken out, the delay of a station against the reference is mostly its
clock. The station clocks are rubidium clocks steered by GPS: they drift linearly and change their
rate now and then. The delay is therefore continuous and piecewise linear in time, its rate is
bounded, and the rate changes are few. The TEC changes from one solution interval to the next, so
a delay that follows this model can be estimated from the whole observation, also where one
interval or one block of intervals cannot set it.

The model: knots on a regular time grid (clock_minseg apart), the delay linear between two knots
and continuous at the knots, the rate in every knot interval at most clock_ratemax, and a penalty
(clock_kinkpenalty, in log likelihood) for every knot at which the rate changes. The fit maximises
the sum over the time blocks of the block profiles S_b(tau) along the model minus the penalties,
by dynamic programming over (delay at the knot, rate of the interval before it): the exact optimum
on the delay grid.

fit_profiles   the model from block profiles on a delay grid (the TEC-marginalised delay profiles
               of delaytrack.BlockStack)
fit_points     the same model from solved delays, with an absolute-deviation score (robust
               against solutions that are fitted to noise)
detect         fit_profiles of the data and of the shuffled profiles of the permutation test
"""
import numpy as np


def _fine(S, taus, up):
    """S (nb, ntau) linearly interpolated along tau to `up` times as many bins: (Sf, tauf)."""
    if up <= 1:
        return np.asarray(S, float), np.asarray(taus, float)
    n = len(taus)
    x = np.arange((n - 1) * up + 1) / up
    lo = np.minimum(x.astype(int), n - 2)
    fr = x - lo
    Sf = S[:, lo] * (1 - fr) + S[:, lo + 1] * fr
    return Sf, taus[0] + x * (taus[1] - taus[0])


def _segment(Sf, f, slopes):
    """
    Score of every linear piece in one knot interval: sum over the blocks of Sf[b] at index
    c + s f[b], for every start index c and slope s (bins per knot interval): (nf, ns); -inf where
    the piece leaves the grid.
    """
    nb, nf = Sf.shape
    c = np.arange(nf)[:, None]
    out = np.zeros((nf, len(slopes)))
    for b in range(nb):
        pos = c + slopes[None, :] * f[b]
        lo = np.clip(np.floor(pos).astype(int), 0, nf - 2)
        fr = np.clip(pos - lo, 0.0, 1.0)
        out += Sf[b][lo] * (1 - fr) + Sf[b][lo + 1] * fr
    end = c + slopes[None, :]
    out[(end < 0) | (end > nf - 1)] = -np.inf
    return out


def _dp(Sf, tauf, tb, knots, mhalf, kink):
    """The dynamic programme on one grid: (knot delays (s), score)."""
    nf = Sf.shape[1]
    nk = len(knots) - 1
    dT = knots[1] - knots[0]
    slopes = np.arange(-mhalf, mhalf + 1)
    ns = len(slopes)
    kb = np.clip(((tb - knots[0]) / dT).astype(int), 0, nk - 1)
    cidx = np.arange(nf)[:, None]
    back = np.zeros((nk, nf, ns), np.int16)
    acc = None
    for k in range(nk):
        sel = kb == k
        seg = _segment(Sf[sel], (tb[sel] - knots[k]) / dT, slopes) if np.any(sel) \
            else _segment(np.zeros((1, nf)), np.zeros(1), slopes)
        if acc is None:
            acc = seg
            back[k] = np.arange(ns)[None, :]
            continue
        # scores of the paths that end at index c with the last slope s: acc is indexed by the
        # start of the piece, so shift every slope column by its slope
        src = cidx - slopes[None, :]
        ok = (src >= 0) & (src < nf)
        end = np.where(ok, acc[np.clip(src, 0, nf - 1), np.arange(ns)[None, :]], -np.inf)
        jbest = np.argmax(end, axis=1)
        best = end[np.arange(nf), jbest] - kink
        change = best[:, None] > end
        back[k] = np.where(change, jbest[:, None], np.arange(ns)[None, :])
        acc = seg + np.where(change, best[:, None], end)
    c, j = np.unravel_index(int(np.argmax(acc)), acc.shape)
    score = float(acc[c, j])
    idx = np.zeros(nk + 1, int)
    idx[nk] = c + slopes[j]
    for k in range(nk - 1, -1, -1):
        idx[k] = c
        if k > 0:
            j = int(back[k, c, j])
            c = c - slopes[j]
    return tauf[np.clip(idx, 0, nf - 1)], score


def knot_grid(tmin, tmax, minseg):
    """Knot times (s): a regular grid over [tmin, tmax] with a spacing of about minseg (two
    knots when the span is shorter than 1.5 minseg)."""
    span = max(float(tmax - tmin), 1e-6)
    nk = max(1, int(np.rint(span / minseg)))
    return tmin + span * np.arange(nk + 1) / nk


def fit_profiles(S, taus, tb, ratemax, minseg=1800.0, kink=8.0, fine=1e-9, refine=True, knots=None):
    """
    The clock model that fits the block profiles best.

    Parameters
    ----------
    S : numpy.ndarray
        (nblock, ntau) log-likelihood profile of the delay per time block, up to a constant per
        block (a block without data: zeros).
    taus : numpy.ndarray
        The delays (s) of the profile bins, on a regular grid.
    tb : numpy.ndarray
        Time (s) of every block.
    ratemax : float
        Largest rate of the delay (s per s).
    minseg : float
        Knot spacing (s): the shortest time between two rate changes.
    kink : float
        Penalty per rate change (log likelihood).
    fine : float
        Delay step (s) of the second pass.
    refine : bool
        Second pass on a delay grid of step `fine`, within a band around the model of the first
        pass (which uses the grid of the profiles). The rates of a clock are smaller than a bin
        of the profiles per knot interval, so the first pass alone gives them coarsely.
    knots : numpy.ndarray or None
        Knot times (s; default: knot_grid over the block times).

    Returns
    -------
    dict
        knots (s), delay (s) at the knots, model (the delay at the block times), rate (s per s,
        per knot interval), nkink (rate changes), score (of the first pass: comparable between
        the data and the shuffled profiles) and score_fine (None without the second pass).
    """
    S, taus, tb = np.asarray(S, float), np.asarray(taus, float), np.asarray(tb, float)
    if knots is None:
        knots = knot_grid(tb.min(), tb.max(), minseg)
    dT = knots[1] - knots[0]
    binw = abs(taus[1] - taus[0]) if len(taus) > 1 else 1.0
    if len(taus) < 2:
        d = np.full(len(knots), taus[0])
        return dict(knots=knots, delay=d, model=np.full(len(tb), taus[0]), rate=np.zeros(len(knots) - 1),
                    nkink=0, score=float(S.sum()), score_fine=None)
    mhalf = max(1, int(np.floor(ratemax * dT / binw + 1e-9)))
    delay, score = _dp(S, taus, tb, knots, mhalf, kink)
    score_fine = None
    if refine and fine < binw:
        up = int(np.ceil(binw / fine))
        pad = max(3 * binw, 2 * ratemax * dT)
        lo = np.searchsorted(taus, delay.min() - pad)
        hi = np.searchsorted(taus, delay.max() + pad, side="right")
        lo, hi = max(0, lo - 1), min(len(taus), hi + 1)
        Sf, tauf = _fine(S[:, lo:hi], taus[lo:hi], up)
        mh = max(1, int(np.floor(ratemax * dT / (binw / up) + 1e-9)))
        delay, score_fine = _dp(Sf, tauf, tb, knots, mh, kink)
    rate = np.diff(delay) / dT
    tol = 0.25 * (binw if score_fine is None else binw / int(np.ceil(binw / fine))) / dT
    return dict(knots=knots, delay=delay, model=np.interp(tb, knots, delay), rate=rate,
                nkink=int(np.sum(np.abs(np.diff(rate)) > tol)), score=score, score_fine=score_fine)


def evaluate(fit, t):
    """The clock model `fit` (from fit_profiles or fit_points) at the times t (s)."""
    return np.interp(t, fit["knots"], fit["delay"])


def detect(Sall, taus, tb, ratemax, minseg=1800.0, kink=8.0, fine=1e-9):
    """
    The clock model with the permutation test: Sall (nperm + 1, nblock, ntau), index 0 the
    data and the others the block profiles from shuffled interval maps (delaytrack.BlockStack).
    The model is used only when its score beats the scores of all shuffled sets.

    Returns
    -------
    dict
        As fit_profiles, plus used (bool) and null (the largest shuffled score).
    """
    knots = knot_grid(np.min(tb), np.max(tb), minseg)
    fit = fit_profiles(Sall[0], taus, tb, ratemax, minseg, kink, fine, knots=knots)
    null = [fit_profiles(Sall[p], taus, tb, ratemax, minseg, kink, refine=False, knots=knots)["score"]
            for p in range(1, len(Sall))]
    fit["null"] = max(null) if null else 0.0
    fit["used"] = bool(fit["score"] > fit["null"])
    return fit


def _point_profiles(d, tt, taus, block, loss):
    """Block profiles (nblock, ntau) of the solved delays d at times tt: the sum over a block's
    solutions of loss(tau - d); and the block times."""
    kb = np.floor((tt - tt.min()) / block).astype(int)
    ub, inv = np.unique(kb, return_inverse=True)
    S = np.zeros((len(ub), len(taus)))
    tb = np.zeros(len(ub))
    for j in range(len(ub)):
        sel = inv == j
        tb[j] = tt[sel].mean()
        S[j] = loss(taus[None, :] - np.clip(d[sel], taus[0], taus[-1])[:, None]).sum(axis=0)
    return S, tb


def fit_points(delay, weight, t, ratemax, minseg=1800.0, kink=8.0, block=300.0, step=0.5e-9,
               window=None, nmax=4000, halves=True):
    """
    The clock model from solved delays. Part of the solutions of a weak station are fitted to
    noise and lie anywhere in the delay window, the others scatter around the clock. Two passes:
    1. block profiles from minus the summed absolute deviations (in units of a scale from the
       differences of consecutive solutions), which single solutions far off change little;
    2. from the deviations of pass 1 the width of the core of solutions around the model and
       the fraction outside it; block profiles from the log likelihood of that mixture, a
       Gaussian core plus a uniform part over the delay window.
    The profiles of pass 2 are log likelihoods, so `kink` has the same meaning as in
    fit_profiles.

    Parameters
    ----------
    delay, weight, t : numpy.ndarray
        Solved delay (s), weight (0: no solution) and time (s) per solution.
    ratemax, minseg, kink
        As fit_profiles.
    block : float
        Length (s) of the time blocks the solutions are summed over.
    step : float
        Largest step (s) of the delay grid: the step is an eighth of the scatter of consecutive
        solutions, between a tenth of this value and this value, and coarser where the range of
        the delays would need more than nmax bins.
    window : float or None
        Full width (s) of the delay window the solutions come from (the uniform part of the
        mixture; default: the range of the solutions).
    halves : bool
        Also fit the even and the odd solutions on their own: half the rms difference of the
        two models is the error estimate of the model (key err).

    Returns
    -------
    dict or None
        As fit_profiles plus core (s, the width of the core), outside (the fraction of the
        solutions in the uniform part) and err (s; None without halves); None with fewer than
        6 solutions.
    """
    delay, weight, t = (np.asarray(v, float) for v in (delay, weight, t))
    ok = (weight > 0) & np.isfinite(delay)
    if ok.sum() < 6:
        return None
    d, tt = delay[ok], t[ok]
    scale = 1.4826 * np.median(np.abs(np.diff(d))) / np.sqrt(2)
    # a finer grid for solutions that scatter by less than a few steps (high S/N)
    step = float(np.clip(scale / 8, 0.1 * step, step))
    scale = max(scale, step)
    lo, hi = np.percentile(d, [1, 99])
    pad = 5 * scale + 2 * step
    step = max(step, (hi - lo + 2 * pad) / nmax)
    taus = np.arange(lo - pad, hi + pad + step, step)
    knots = knot_grid(t.min(), t.max(), minseg)
    window = float(np.ptp(d)) + step if window is None else float(window)

    def one(sel):
        S, tb = _point_profiles(d[sel], tt[sel], taus, block, lambda x: -np.abs(x) / scale)
        fit = fit_profiles(S, taus, tb, ratemax, minseg, kink, refine=False, knots=knots)
        dev = d[sel] - evaluate(fit, tt[sel])
        # the width of the core from its central part (within 1.5 widths, where a Gaussian has
        # its median absolute value at 0.593 widths), so that the uniform part counts little
        core = scale
        for _ in range(30):
            near = np.abs(dev) < 1.5 * core
            if near.sum() < 5:
                break
            new = max(np.median(np.abs(dev[near])) / 0.593, step)
            done = abs(new - core) < 0.02 * core
            core = new
            if done:
                break
        # the fraction in the uniform part from the count within 3 widths
        inside = np.mean(np.abs(dev) < 3 * core)
        out = float(np.clip((1 - inside) / max(1 - 6 * core / window, 0.05), 0.02, 0.98))
        norm = (1 - out) / (np.sqrt(2 * np.pi) * core)
        S, tb = _point_profiles(d[sel], tt[sel], taus, block,
                                lambda x: np.log(norm * np.exp(-0.5 * (x / core) ** 2) + out / window))
        S -= np.median(S, axis=1, keepdims=True)
        fit = fit_profiles(S, taus, tb, ratemax, minseg, kink, refine=False, knots=knots)
        fit["core"], fit["outside"] = core, out
        return fit

    fit = one(np.ones(len(d), bool))
    fit["err"] = None
    if halves and len(d) >= 12:
        even = np.arange(len(d)) % 2 == 0
        a, b = one(even), one(~even)
        fit["err"] = float(np.sqrt(np.mean((evaluate(a, tt) - evaluate(b, tt)) ** 2)) / 2)
    return fit
