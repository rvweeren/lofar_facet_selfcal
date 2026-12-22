"""
Coherent fit of the TEC + offset + delay phase model to a station's coherent sum.

Model per channel (block) n, with x = nu / nu0:
    phase(x) = a / x**p + b + c * x,
    p = 1:  a = -K_TEC * TEC / nu0,   c = 2 pi delay nu0
which is DP3's tec+phase+delay convention (phase = -K_TEC TEC / nu + b + 2 pi delay nu).
With a third-order ionospheric term (eps3 > 0) the TEC basis 1 / x becomes 1 / x + eps3 / x**3,
eps3 = C3 / nu0^2: phase = -K_TEC TEC (1 / nu + C3 / nu^3) + b + 2 pi delay nu. C3 (Hz^2) is one
value for all stations: the ratio of the nu^-3 to the nu^-1 phase is C3 / nu^2, so the term ties
the higher-order phase to each station's TEC and adds no parameter.
With p = 2 the first term is a rotation measure on phase-difference (RR conj(LL)) data:
    a = 2 c^2 RM / nu0^2, i.e. phase = 2 RM lambda^2 (+ b),
the RR - LL phase of a differential Faraday rotation (scalarphasediff convention).

Ported from the DP3 delay-fitter investigation (harness.FftFitter, tecfit.vm_refine).
"""
from collections import OrderedDict

import os

import numpy as np

K_TEC = 8.44797245e9
C_LIGHT = 299792458.0


def kernel_scale(kind, nu0):
    """(power p, scale) of the first model term: a = scale * q for q in TECU or rad/m^2."""
    if kind == "rm":
        return 2, 2 * C_LIGHT ** 2 / nu0 ** 2
    return 1, -K_TEC / nu0


def wrap(p):
    """Wrap phases to [-pi, pi)."""
    return np.mod(p + np.pi, 2 * np.pi) - np.pi


def basis(x, p=1, eps3=0.0):
    """The first term's basis: 1 / x**p, plus eps3 / x**(p + 2) with a third-order term."""
    return 1.0 / x ** p + eps3 / x ** (p + 2)


def model(x, a, b, c, p=1, eps3=0.0):
    if eps3:
        return a * basis(x, p, eps3) + b + c * x
    return a / x ** p + b + c * x


def to_physical(params, nu0):
    """(a, b, c) rows -> TEC [TECU], offset [rad], delay [s]."""
    params = np.atleast_2d(params)
    return (params[:, 0] * nu0 / -K_TEC, params[:, 1],
            params[:, 2] / (2 * np.pi * nu0))


def from_physical(tec, offset, delay, nu0):
    """TEC [TECU], offset [rad], delay [s] -> (a, b, c) rows."""
    return np.stack([-K_TEC * np.asarray(tec) / nu0, np.asarray(offset),
                     2 * np.pi * np.asarray(delay) * nu0], axis=-1)


def gains(params, x, p=1, eps3=0.0):
    """Unit-modulus gains (nrow, nchan) of parameter rows (a, b, c)."""
    params = np.atleast_2d(params)
    if eps3:
        return np.exp(1j * (params[:, 0:1] * basis(x, p, eps3) + params[:, 1:2] + params[:, 2:3] * x))
    return np.exp(1j * (params[:, 0:1] / x ** p + params[:, 1:2] + params[:, 2:3] * x))


# Refinement: a row whose Gauss-Newton step is below NEWTON_AT (rad) takes the Newton step of the
# true Hessian sum w cos(r) J J^T instead, when that Hessian is positive definite and its step is
# below NEWTON_MAX. The Gauss-Newton weights w max(cos r, 0.05) overestimate the curvature when
# many channels have a residual phase beyond 90 degrees (low S/N per channel), which makes the
# iteration converge linearly; near the optimum the Newton step converges quadratically to the
# same point, so a row is done after a Newton step below NEWTON_TOL (the next step would be of
# the order of its square).
NEWTON_AT, NEWTON_MAX, NEWTON_TOL = 0.05, 0.2, 3e-6


# The compiled inner loops of the fits (module refine_nb, with numba), or False: numba not
# installed, switched off with the environment variable TREEMF_NUMBA=0, or a failure of the
# compiled code (warned once).
_REFINE_NB = None


def refine_compiled():
    """The module with the compiled loops (refine_nb), or False when it is not used. Compiles them
    on the first call (or loads them from numba's cache)."""
    global _REFINE_NB
    if _REFINE_NB is None:
        _REFINE_NB = False
        if os.environ.get("TREEMF_NUMBA", "1") != "0":
            try:
                from submods.treemf import refine_nb
                JT, one = np.ones((3, 4)), np.ones(4)
                JT[0] = np.arange(4)
                refine_nb.refine_rows(JT, np.zeros(4), one, np.zeros((1, 3)), np.arange(2), np.zeros(2),
                                      np.zeros(2), 2, NEWTON_AT, NEWTON_MAX, NEWTON_TOL)
                refine_nb.cosine_sum(one, one)
                refine_nb.pol_gains(np.zeros((1, 4)), np.zeros(1), np.zeros(1), one, one, one, one,
                                    np.empty((1, 2, 4), complex))
                _REFINE_NB = refine_nb
            except ImportError:
                pass
            except Exception as e:  # numba present but the loops do not compile or run
                _compiled_failed(e)
    return _REFINE_NB


def _compiled_failed(e):
    """Switches the compiled loops off after the exception e, with a warning."""
    global _REFINE_NB
    _REFINE_NB = False
    print(f"WARNING: treeMF compiled refinement not used ({type(e).__name__}: {e}); using the numpy "
          "loop", flush=True)


def refine_batch(J, y, w, P0, pen=None, free=None, iters=50, JT=None):
    """
    Gauss-Newton on sum w (1 - cos(y - J p)) in its sin/cos (IRLS) form, with Newton steps near
    the optimum, for several start rows at once on the same data (the candidates of a node): every
    row is updated until its step is below 1e-10 and then left as it is, or for iters iterations,
    as when refined one at a time.

    Parameters
    ----------
    J : numpy.ndarray
        (m, n) design matrix: the model phase is J p.
    y, w : numpy.ndarray
        The phase arg(z) and the weight |z| per row of J.
    P0 : array_like
        (k, n) start rows (or one row).
    pen : tuple or None
        (mean, precision) over the first len(mean) parameters: adds sum prec (p - mean)^2 / 2.
    free : sequence of bool or None
        Which parameters are refined; the others stay at their start values.
    iters : int
        Maximum number of iterations.
    JT : numpy.ndarray or None
        J.T as a C-contiguous array, when the caller has it (the compiled iteration works on it).

    Returns
    -------
    numpy.ndarray
        The refined rows (k, n).

    With numba the iteration runs compiled (refine_nb; the numbers agree with the numpy loop to
    rounding), else in numpy (_refine_numpy).
    """
    P = np.array(P0, float, ndmin=2)
    k, n = P.shape
    fr = np.ones(n, bool) if free is None else np.asarray(free, bool)
    mean, prec = _full_penalty(pen, n)
    pm, pp = mean[fr], prec[fr]
    nbm = refine_compiled() if fr.any() else False
    if nbm:
        Q = P.copy()
        try:
            JT = np.ascontiguousarray(J.T, float) if JT is None else JT
            flag = nbm.refine_rows(JT, np.ascontiguousarray(y, float),
                                   np.ascontiguousarray(w, float), Q, np.flatnonzero(fr), pm, pp,
                                   int(iters), NEWTON_AT, NEWTON_MAX, NEWTON_TOL)
        except Exception as e:
            _compiled_failed(e)
        else:
            for r in np.flatnonzero(flag):  # an exactly singular system: least squares (numpy loop)
                Q[r] = _refine_numpy(J, y, w, P[r:r + 1], fr, mean, prec, pen is not None, iters)[0]
            return Q
    return _refine_numpy(J, y, w, P, fr, mean, prec, pen is not None, iters)


def _full_penalty(pen, n):
    """(mean, precision) over all n parameters of a penalty over the first ones (None: zeros)."""
    mean, prec = np.zeros(n), np.zeros(n)
    if pen is not None:
        m = min(n, len(pen[0]))
        mean[:m], prec[:m] = pen[0][:m], pen[1][:m]
    return mean, prec


def best_refined(J, JT, y, w, starts, pen, free, a_bound, c_bound):
    """
    The best candidate of a node fit: the start rows refined (refine_batch), kept inside the bounds
    (bound_refine), and of these the first of the lowest cost
    -sum w cos(y - J p) + sum prec (p - mean)^2 / 2; None without a candidate.
    Parameters as for refine_batch (JT: J.T as a C-contiguous array) and bound_refine.
    """
    cands = refine_batch(J, y, w, starts, pen, free, JT=JT)
    if any(abs(p[0]) > a_bound or abs(p[2]) > c_bound for p in cands.tolist()):
        cands = bound_refine(J, y, w, starts, cands, pen, free, a_bound, c_bound)
    nbm = refine_compiled()
    best, bc = None, np.inf
    for p in cands:
        r = y - J @ p
        cost = -(nbm.cosine_sum(w, r) if nbm else np.sum(w * np.cos(r)))
        if pen is not None:
            cost += 0.5 * np.sum(pen[1] * (p - pen[0]) ** 2)
        if cost < bc:
            best, bc = p, cost
    return best


def _refine_numpy(J, y, w, P, fr, pm, pp, has_pen, iters):
    """refine_batch's iteration in numpy, on all rows of P (k, n) at once; P is changed."""
    k, n = P.shape
    Jf, pm, pp = np.ascontiguousarray(J[:, fr]), pm[fr], pp[fr]
    nf = Jf.shape[1]
    JT = np.ascontiguousarray(J.T)
    # the products J_a J_b per row of J: the Hessian is one matrix product of the weights with it
    JJ = (Jf[:, :, None] * Jf[:, None, :]).reshape(len(Jf), nf * nf)
    D = np.diag(pp)
    act = np.arange(k)
    for _ in range(iters):
        Pa = P[act]
        r = y - Pa @ JT
        g = (w * np.sin(r)) @ Jf
        cr = np.cos(r)
        H = ((w * np.maximum(cr, 0.05)) @ JJ).reshape(len(act), nf, nf)
        if has_pen:
            g -= pp * (Pa[:, fr] - pm)
            H += D
        try:
            step = np.linalg.solve(H, g[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:  # fewer channels with data than free parameters
            step = np.array([np.linalg.lstsq(h, gg, rcond=None)[0] for h, gg in zip(H, g)])
        size = np.max(np.abs(step), axis=1)
        tol = np.full(len(act), 1e-10)
        near = np.flatnonzero(size < NEWTON_AT)
        if len(near):
            Hn = ((w * cr[near]) @ JJ).reshape(len(near), nf, nf) + D
            try:
                ev = np.linalg.eigvalsh(Hn)
                pd = ev[:, 0] > 1e-8 * ev[:, -1]
                if pd.any():
                    near = near[pd]
                    sn = np.linalg.solve(Hn[pd], g[near][:, :, None])[:, :, 0]
                    sz = np.max(np.abs(sn), axis=1)
                    good = sz < NEWTON_MAX
                    near = near[good]
                    step[near], size[near], tol[near] = sn[good], sz[good], NEWTON_TOL
            except np.linalg.LinAlgError:
                pass
        Pa[:, fr] += step
        P[act] = Pa
        act = act[size >= tol]
        if len(act) == 0:
            break
    return P


def design(x, p=1, eps3=0.0):
    """(nchan, 3) design matrix of (a, b, c): the model phase a B(x) + b + c x."""
    return np.vstack([basis(x, p, eps3) if eps3 else 1.0 / x ** p, np.ones_like(x), x]).T


def vm_refine(x, y, w, a, b, c, iters=50, pen=None, free=(True, True, True), p=1, eps3=0.0):
    """
    Gauss-Newton on sum w (1 - cos(y - model)) in its sin/cos (IRLS) form (refine_batch for one
    start row).

    Parameters
    ----------
    x, y, w : arrays
        x = nu / nu0, the phase arg(z) and the weight |z| per channel (block).
    a, b, c : float
        Start values.
    iters : int
        Maximum number of iterations.
    pen : tuple or None
        (mean, precision) over (a, b, c): adds sum prec (p - mean)^2 / 2.
    free : tuple of bool
        Which of (a, b, c) are refined; the others stay at their start values.
    p : int
        Power of the first term (a / x**p).
    eps3 : float
        Third-order coefficient of the first term's basis (see `basis`).

    Returns
    -------
    numpy.ndarray
        The refined (a, b, c).
    """
    return refine_batch(design(x, p, eps3), y, w, [[a, b, c]], pen, free, iters)[0]


def bound_refine(J, y, w, starts, refined, pen, free, a_bound, c_bound):
    """
    The candidates of a fit inside the bounds |p[0]| <= a_bound and |p[2]| <= c_bound.

    A row that was refined to a point inside the bounds is that point. A row that was refined out
    of the bounds gives the grid point it started from and the refinements with every parameter
    that crossed a bound held at that bound (started from the grid point and from the refined
    point, each with the offset that goes with it; kept when they stay inside the bounds): the
    optimum of a fit that the bound limits lies on the bound, and it does not depend on the grid.

    Parameters
    ----------
    J, y, w, pen, free : as for refine_batch.
    starts, refined : sequences of parameter rows
        The grid points and their refinements (refine_batch).
    a_bound, c_bound : float
        Bounds on the first and the third parameter.

    Returns
    -------
    list of numpy.ndarray
    """
    free = [True] * J.shape[1] if free is None else list(free)
    # the refinements along the bounds, as one batch per set of parameters held on a bound
    rows, groups = [], {}
    for p, s in zip(refined, starts):
        out = (abs(p[0]) > a_bound, abs(p[2]) > c_bound)
        if not (out[0] or out[1]):
            rows.append([p])
            continue
        s = np.array(s, float)
        row, batch = [s], groups.setdefault(out, [])
        for q in (s.copy(), np.array(p, float)):  # from the grid point and from the refined point
            for j, bound in ((0, a_bound), (2, c_bound)):
                if out[j // 2]:
                    q[j] = np.sign(p[j]) * bound / (1 + 2e-9)
            row.append((out, len(batch)))
            batch.append(q)
        rows.append(row)
    for out, batch in groups.items():
        fr = [free[0] and not out[0], free[1], free[2] and not out[1]] + free[3:]
        Q = np.array(batch)
        if fr[1]:  # the offset that goes with the moved parameters
            Q[:, 1] = np.angle(np.exp(1j * (y - Q @ J.T + np.outer(Q[:, 1], J[:, 1]))) @ w)
        if any(fr):
            Q = refine_batch(J, y, w, Q, pen, fr)
        groups[out] = Q
    cands = []
    for row in rows:
        for q in row:
            if isinstance(q, tuple):
                q = groups[q[0]][q[1]]
                if abs(q[0]) > a_bound or abs(q[2]) > c_bound:
                    continue
            cands.append(q)
    return cands


# Grid kernels e^{-i a_i b_n} are numerically of low rank: about the range of the phase a_i b_n
# over 2 pi, plus ~15. A kernel is stored as thin factors when its rank is below KFRAC of its
# smaller side; the largest element of the error of the factors is KTOL (the single-precision
# products themselves have a relative error of ~1e-7).
KTOL, KFRAC = 3e-7, 0.6


def thin(M, phase_range=None, tol=KTOL, frac=KFRAC):
    """
    Thin factors (L, R) of a kernel M with |L R - M| <= tol in every element, from its singular
    value decomposition (the largest singular value left out bounds the error), or None when the
    rank is above frac times the smaller side of M. phase_range: the range of the kernel's phase
    (rad) when known; the decomposition is skipped when that already rules out a low rank.
    """
    small = min(M.shape)
    if small < 8 or (phase_range is not None and phase_range / (2 * np.pi) > frac * small):
        return None
    try:
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        # LAPACK gesdd (divide and conquer) can fail to converge on some kernels; gesvd does not
        # share that failure. Without factors the kernel is used as it is (exact, slower).
        try:
            from scipy.linalg import svd as _svd
            U, s, Vh = _svd(M, full_matrices=False, lapack_driver="gesvd")
        except Exception:
            return None
    r = int(np.sum(s > tol))
    if r > frac * small:
        return None
    return np.ascontiguousarray(U[:, :r] * s[:r]), np.ascontiguousarray(Vh[:r])


def grid_kernel(a, b):
    """
    The kernel e^{-i a_i b_n} (complex128) of a grid a and a basis b. For a uniform grid it is
    built by doubling, E[i + m] = E[i] e^{-i (a_m - a_0) b}, with a few rows of exponentials only.
    """
    n = len(a)
    if n < 16 or not np.allclose(np.diff(a), a[1] - a[0], rtol=1e-9, atol=0.0):
        return np.exp(-1j * a[:, None] * b[None, :])
    E = np.empty((n, len(b)), complex)
    E[0] = np.exp(-1j * a[0] * b)
    m = 1
    while m < n:
        k = min(m, n - m)
        np.multiply(E[:k], np.exp(-1j * (a[m] - a[0]) * b), out=E[m:m + k])
        m += k
    return E


class TecKernel:
    """
    The kernel E (ngrid, nblk) of the first parameter's grid in single precision, with thin
    factors L R = E when its rank is low: the products with it then cost about
    rank / nblk as much.
    """
    __slots__ = ("M", "L", "R", "RT", "nbytes")

    def __init__(self, E, phase_range=None):
        self.M = E.astype(np.complex64)
        self.L = self.R = self.RT = None
        f = thin(E, phase_range)
        if f is not None:
            self.L, self.R = f[0].astype(np.complex64), f[1].astype(np.complex64)
            self.RT = np.ascontiguousarray(self.R.T)
        self.nbytes = self.M.nbytes + (0 if f is None else self.L.nbytes + 2 * self.R.nbytes)

    def rows(self, G, rows=None):
        """E[rows] @ G (rows None: all)."""
        if self.L is None:
            return _take(self.M, rows) @ G
        return _take(self.L, rows) @ (self.R @ G)

    def rows_t(self, Q, rows=None):
        """E[rows].T @ Q (rows None: all)."""
        if self.L is None:
            return _take(self.M, rows).T @ Q
        return self.RT @ (_take(self.L, rows).T @ Q)


def _take(M, rows):
    """M[rows] (rows increasing; None: all), without a copy when the rows are consecutive."""
    if rows is None:
        return M
    if len(rows) and rows[-1] - rows[0] == len(rows) - 1:
        return M[rows[0]:rows[-1] + 1]
    return M[rows]


# Memory for the kernels of the third-order coefficients a fitter has had (MB)
KERNEL_CACHE_MB = 128.0

# A repeated fit of a node computes only the grid rows that can matter: with z_ref the coherent sum
# of an earlier fit of the node on all rows, |F - F_ref| <= sum |z - z_ref| =: delta in every cell
# (the kernels have unit modulus), so a row whose bound from the earlier fit plus delta stays
# below what is needed is left out. ROUND times sum |z| is added to delta for the rounding of the
# single-precision products. All rows are computed when more than ROWFRAC of them are needed, and
# the reference is renewed then.
ROUND, ROWFRAC = 4e-6, 0.5


def _delta(z, zref):
    return float(np.sum(np.abs(z - zref))) * (1 + 1e-6) + ROUND * float(np.sum(np.abs(z)))


def fit_rows(st, z, key, topk):
    """
    Grid rows that can hold one of the topk best rows of a hard fit of z, from the state st of
    the node's last fit on all rows (fit_store); None: all rows. The objective S of a cell
    changes by at most delta, so a row with best cell S_ref + delta below the topk-th best row's
    S_ref - delta cannot be among the topk.
    """
    if st.get("fkey") != key or st["fz"].shape != z.shape:
        return None
    d = _delta(z, st["fz"])
    need = st["fs"] >= st["fsk"] - 2 * d
    if np.count_nonzero(need) > ROWFRAC * len(need):
        return None
    return np.flatnonzero(need)


def top_rows(s, k):
    """Indices of the k largest of s, largest first and equal values in index order (the first k
    of a stable sort of -s)."""
    n = len(s)
    if n <= 4 * k:
        return np.argsort(-s, kind="stable")[:k]
    cand = np.flatnonzero(s >= np.partition(s, n - k)[n - k])
    return cand[np.argsort(-s[cand], kind="stable")][:k]


def fit_store(st, z, sbest, key, topk):
    st["fkey"], st["fz"], st["fs"] = key, np.array(z), sbest
    st["fsk"] = float(np.partition(sbest, -topk)[-topk]) if len(sbest) > topk else float(sbest.min())


def mf_rows(st, z, sig2T, key):
    """
    Grid rows that can hold a cell above the cut of cell_weights for the coherent sum z, from the
    state st of the node's last mean-field update on all rows (mf_store); None: all rows.
    """
    if st.get("mkey") != key or st["mz"].shape != z.shape:
        return None
    d = _delta(z, st["mz"])
    c = 0.0
    if st["mbes"]:
        c = 0.5 * np.log(2 * np.pi * max((st["mtop"] + d) / sig2T, 1.0)) + 1.0
    need = (st["mrow"] + d) / sig2T + st["mlprow"] >= (st["mcell"] - d) / sig2T + st["mlpcell"] - c - PCUT
    if np.count_nonzero(need) > ROWFRAC * len(need):
        return None
    return np.flatnonzero(need)


def mf_store(st, z, F, lp, key, cks=None):
    """State of a mean-field update on all rows: z, the largest objective |F| (or Re(e^{-i c} F)
    without the offset) of each row, the largest cell with its log prior, and the largest log
    prior of each row."""
    R = np.abs(F) if cks is None else np.real(F * np.exp(-1j * cks).astype(np.complex64)[None, :])
    row = R.max(axis=1).astype(float)
    i = int(np.argmax(row))
    j = int(np.argmax(R[i]))
    st["mkey"], st["mz"], st["mrow"], st["mtop"], st["mbes"] = key, np.array(z), row, float(row[i]), cks is None
    st["mcell"] = float(row[i])
    if lp is None:
        st["mlprow"], st["mlpcell"] = 0.0, 0.0
    else:
        st["mlprow"], st["mlpcell"] = lp.max(axis=1), float(lp[i, j])


class FftFitter:
    """
    Global coherent search: maximise |sum_n z_n exp(-i (a B(x_n) + c x_n))| over a TEC (or RM)
    grid and the delay bins within the delay bound, then refine the best candidates. Without the
    phase offset in the model the objective is Re(sum_n z_n exp(-i (a B(x_n) + c x_n))).
    B(x) = 1 / x**p, or 1 / x + eps3 / x**3 with a third-order term (set_c3).
    The grid of the first parameter is `tecs` (TECU, or rad/m^2 for kind 'rm').
    Solver interface: parameter rows of `npar` values, gains of shape `gshape` per row
    (faraday.FrFitter adds an RM and a polarisation axis).
    """
    npar = 3

    def __init__(self, nu, tec_range=4.0, tec_step=0.005, nfft=2048, topk=3, delay_max=20e-9,
                 fit_tec=True, fit_offset=True, fit_delay=True, kind="tec", c3=0.0):
        """
        Parameters
        ----------
        nu : numpy.ndarray
            Channel (block) frequencies in Hz, increasing, on a regular grid with gaps allowed.
        tec_range : float
            The TEC grid covers +- tec_range TECU (a hard bound on TEC relative to the reference).
        tec_step : float
            TEC grid step (TECU).
        nfft : int
            FFT length that defines the delay bins (at least twice the channel span).
        topk : int
            Number of TEC grid rows refined.
        delay_max : float
            Hard bound on |delay| (s); only the allowed delay bins are computed.
        fit_tec, fit_offset, fit_delay : bool
            Which parameters the model has; the others are fixed at 0.
        kind : str
            'tec' (first term -K_TEC TEC / nu) or 'rm' (2 RM lambda^2 on phase-difference data);
            for 'rm', tec_range and tec_step are the RM bound and grid step (rad/m^2), and a
            tec_step of None chooses the step from the band (see below).
        c3 : float
            Third-order ionospheric coefficient C3 (Hz^2; kind 'tec' only), see set_c3.
        """
        self.kind = kind
        self.p, self.scale = kernel_scale(kind, nu[0])
        self.free = (fit_tec, fit_offset, fit_delay)
        self.fit_offset = fit_offset
        if not fit_tec:
            tec_range = 0.0
        if not fit_delay:
            delay_max = 0.0
        self.topk = topk
        self.nu, self.x = nu, nu / nu[0]
        self.dnu = np.median(np.diff(nu))
        self.chan = np.rint((nu - nu[0]) / self.dnu).astype(int)
        self.nfft = max(nfft, 2 * (self.chan[-1] + 1))
        step = 0.25
        # phase change across the band of a unit step in the first parameter
        span = abs(self.scale) * (1 - self.x[-1] ** -self.p)
        if tec_step is None:
            # with the offset free it absorbs the mid-band error of a cell, so a cell may move the
            # phase by at most 0.25 rad across the band; without it, anywhere in the band
            tec_step = step / span if fit_offset else step / abs(self.scale)
        if not fit_offset:
            # without a free offset a grid cell must not move the phase by more than ~0.25 rad
            # anywhere in the band, or the cells next to the optimum score below a 2 pi alias
            # (with the offset free, it absorbs most of the cell error)
            self.nfft = max(self.nfft, int(2 ** np.ceil(np.log2(2 * np.pi * nu[-1] / (step * self.dnu)))))
            tec_step = min(tec_step, step / abs(self.scale))
        self.tecs = np.arange(-tec_range, tec_range + tec_step / 2, tec_step)
        self.a = self.scale * self.tecs
        self.c3, self.eps3 = None, 0.0
        self._kernels = OrderedDict()
        self.set_c3(c3)
        fr = np.fft.fftfreq(self.nfft, d=self.dnu)
        k = np.flatnonzero(np.abs(fr) <= delay_max)
        if len(k) == 0:
            k = np.array([0])
        # the allowed FFT bins as a matrix product: far fewer cells than the FFT. The kernel uses
        # the block frequencies themselves, which for a regular channel grid gives the values of
        # the FFT; block centres that are not on a regular grid (a channel count that nchan does
        # not divide) then still get their own delay phase
        self.taus = fr[k]
        self.Wk = np.exp(-2j * np.pi * np.outer(nu - nu[0], self.taus))
        # the delay kernel as thin factors W_k = WA WB when its rank is low (WB None: WA = W_k)
        f = thin(self.Wk, 2 * np.pi * (nu[-1] - nu[0]) * (self.taus.max() - self.taus.min()))
        self.WA, self.WB, self.WBT = self.Wk, None, None
        if f is not None:
            self.WA, self.WB = f[0], f[1].astype(np.complex64)
            self.WBT = np.ascontiguousarray(self.WB.T)
        self.cks = 2 * np.pi * self.taus * nu[0]  # c of each delay bin
        # hard bounds on (a, c): the refinement may not leave them
        self.a_bound = abs(self.scale) * tec_range * (1 + 1e-9)
        self.c_bound = 2 * np.pi * nu[0] * max(delay_max, np.abs(self.taus).max()) * (1 + 1e-9)
        self.centre = None
        self.offset_centre = None

    def set_c3(self, c3):
        """
        Third-order ionospheric coefficient C3 (Hz^2): the TEC basis 1 / x becomes
        1 / x + eps3 / x**3 with eps3 = C3 / nu0^2. The TEC grid kernel E is recomputed when C3
        changes.
        """
        c3 = float(c3 or 0.0)
        if c3 and self.kind == "rm":
            raise ValueError("a third-order term applies to TEC, not to a rotation measure")
        if c3 == self.c3:
            return
        self.c3, self.eps3 = c3, c3 / self.nu[0] ** 2
        if c3 in self._kernels:
            self._kernels.move_to_end(c3)
        else:
            self._kernels[c3] = self.tec_kernel(basis(self.x, self.p, self.eps3) if self.eps3
                                                else 1.0 / self.x ** self.p)
            while len(self._kernels) > 1 and sum(
                    k.nbytes for k in self._kernels.values()) > KERNEL_CACHE_MB * 2 ** 20:
                self._kernels.popitem(last=False)
        # the grid search in single precision (relative error ~1e-6; the refinement is double)
        self.K = self._kernels[c3]
        self.E64 = self.K.M

    def tec_kernel(self, b):
        """The grid kernel e^{-i a_i b_n} of a basis b on the channel blocks."""
        rng = (self.a.max() - self.a.min()) * (b.max() - b.min()) if len(self.a) else 0.0
        return TecKernel(grid_kernel(self.a, b), rng)

    def phase(self, params, nu, ants=None):
        """Model phase (nrow, nfreq) of parameter rows (a, b, c) at frequencies nu (Hz); ants is
        not used."""
        params = np.atleast_2d(params)
        x = np.asarray(nu, float) / self.nu[0]
        return (params[:, 0:1] * basis(x, self.p, self.eps3)[None, :] + params[:, 1:2]
                + params[:, 2:3] * x[None, :])

    def set_centre(self, centre):
        """
        Per-antenna centres (s) of the delay window, or None (0): the delay bound of antenna a then
        applies to |delay - centre[a]|. The fits demodulate z by the centre delay, so a window
        costs the same wherever it is.
        """
        self.centre = None if centre is None or not np.any(centre) else np.asarray(centre, float)

    def set_offset_centre(self, offset):
        """
        Per-antenna fixed phase offsets (rad), or None (0): the fits demodulate z by the offset
        and add it to the fitted one (for a model without a free offset: the offset is then this
        value). Used for an offset shared by several directions.
        """
        self.offset_centre = None if offset is None or not np.any(offset) else np.asarray(offset, float)

    def offset_of(self, a):
        """Fixed offset (rad) of antenna a."""
        return 0.0 if self.offset_centre is None or a is None else float(self.offset_centre[a])

    def centre_of(self, a):
        """Delay-window centre (s) of antenna a."""
        return 0.0 if self.centre is None or a is None else float(self.centre[a])

    def shift(self, a):
        """The window centre of antenna a in the units of c."""
        return 2 * np.pi * self.nu[0] * self.centre_of(a)

    @property
    def gshape(self):
        """Shape of the gains of one parameter row (the channel blocks)."""
        return (len(self.x),)

    def coherence(self, z, a=None):
        """F[i, k] = sum_n z_n exp(-i a_i B(x_n)) exp(-2 pi i k n / nfft); a is not used.
        Computed as E (z * W_k), one small matrix product in single precision."""
        return self.coherence64(z).astype(complex)

    def coherence64(self, z, rows=None):
        """The coherence map as the single-precision product itself (complex64), for the grid
        rows `rows` (None: all)."""
        return _coh(self.K, self, z, rows)

    def stacked(self, z, a=None):
        """
        A node's coherent sum as rows for a joint refinement (directions.joint_refine): (z, B, x),
        z on the channel blocks, B the first term's basis and x = nu / nu0 per row.
        """
        return z, (basis(self.x, self.p, self.eps3) if self.eps3 else 1.0 / self.x ** self.p), self.x

    def synthesis(self, Wc, rows=None):
        """Adjoint of coherence: h_n = sum_ik W_ik e^{i a_i B(x_n)} e^{2 pi i k n / nfft}
        = conj(sum_k (W_k)_nk (E^T conj(W))_nk), small matrix products in single precision.
        Wc: conj(W) in single precision; rows: the grid rows that it holds (cell_weights); None:
        all."""
        return _synth(self.K, self, Wc, rows)

    def fit(self, z, a=None, prior=None, p0=None, st=None):
        """
        Best (a, b, c) for a coherent sum z; None without data.

        With a prior (prior.Prior) the objective is sum |z| cos(arg z - model) + sigma^2 log p;
        `a` is the antenna index the prior and the delay-window centre are looked up for.
        p0 (the node's current parameters) is not used: the search is global.
        st: a dict that holds the state of the node between its fits (see fit_rows), or None.
        """
        if not np.any(np.abs(z) > 0):
            return None
        cs = self.shift(a)
        if cs:
            z = z * np.exp(-1j * cs * self.x)  # fit in the frame of the window centre
        b0 = self.offset_of(a)
        if b0:
            z = z * np.exp(-1j * b0)  # and of the fixed offset
        off_prec = 0.0
        if prior is not None and self.fit_offset and np.isfinite(prior.sig_off) and a != prior.ref:
            off_prec = prior.sig2 / prior.sig_off ** 2
        key, rows = (self.c3, cs, b0, id(prior)), None
        if st is not None and off_prec == 0:
            rows = fit_rows(st, z, key, self.topk)
        F = self.coherence64(z, rows)
        # sum_n z conj(model) = e^{-i c_k} F_ik; its modulus when the offset is free
        S = np.abs(F) if self.fit_offset else np.real(F * np.exp(-1j * self.cks)[None, :])
        pen, boff = None, None
        if prior is not None:
            if off_prec > 0:
                # zero-mean Gaussian prior on the offset b: maximise |F| cos(arg F - c - b)
                # - prec b^2 / 2 over b, linearised: b = phi |F| / (|F| + prec)
                Fd = F.astype(complex)
                phi = wrap(np.angle(Fd) - self.cks[None, :])
                boff = phi * np.abs(Fd) / (np.abs(Fd) + off_prec)
                S = np.abs(Fd) * np.cos(phi - boff) - 0.5 * off_prec * boff ** 2
            lp = prior.lp(a, self.tecs, self.taus, self.centre_of(a))
            S = S + prior.sig2 * (lp if rows is None else lp[rows])
            pen = prior.penalty(a)
            pen[0][2] -= cs
        sbest = S.max(axis=1).astype(float)
        if st is not None and off_prec == 0 and rows is None:
            fit_store(st, z, sbest, key, self.topk)
        starts = []
        for i in top_rows(sbest, self.topk):
            k = int(np.argmax(S[i]))
            c = self.cks[k]
            if boff is not None:
                b = boff[i, k]
            else:
                b = np.angle(complex(F[i, k])) - c if self.fit_offset else 0.0
            starts.append([self.a[i if rows is None else rows[i]], b, c])
        J = design(self.x, self.p, self.eps3)
        best = best_refined(J, np.ascontiguousarray(J.T), np.angle(z), np.abs(z), starts, pen, self.free,
                            self.a_bound, self.c_bound)
        if best is not None:
            best[2] += cs
            if b0:
                best[1] += b0
        return best

    def refine_local(self, z, a=None, prior=None, p0=None):
        """
        Best (a, b, c) near p0 for a coherent sum z: the refinement of fit from p0 alone, without
        the grid search; None without data. For profiles along a parameter that moves the optimum
        little from one grid value to the next (C3, the kappa factor), continued from the
        solution at the neighbouring value.
        """
        if p0 is None:
            return self.fit(z, a, prior)
        if not np.any(np.abs(z) > 0):
            return None
        cs, b0 = self.shift(a), self.offset_of(a)
        if cs:
            z = z * np.exp(-1j * cs * self.x)
        if b0:
            z = z * np.exp(-1j * b0)
        pen = None
        if prior is not None:
            pen = prior.penalty(a)
            pen[0][2] -= cs
        start = [float(p0[0]), float(p0[1]) - b0, float(p0[2]) - cs]
        best = best_local(design(self.x, self.p, self.eps3), np.angle(z), np.abs(z), start, pen,
                          self.free, self.a_bound, self.c_bound)
        best[2] += cs
        best[1] += b0
        return best

    def gains(self, params, ants=None):
        """Unit-modulus gains (nrow, nblk) of parameter rows (a, b, c); ants (the antenna of each
        row) is not used."""
        return gains(params, self.x, self.p, self.eps3)

    def physical(self, params):
        """(a, b, c) rows -> first parameter (TECU or rad/m^2), offset [rad], delay [s]."""
        params = np.atleast_2d(params)
        return (params[:, 0] / self.scale, params[:, 1],
                params[:, 2] / (2 * np.pi * self.nu[0]))


def best_local(J, y, w, start, pen, free, a_bound, c_bound):
    """The refinement of one start row kept within the bounds (bound_refine): the candidate of
    lowest cost, or the start row when no candidate is left."""
    refined = refine_batch(J, y, w, [start], pen, free)
    best, bc = np.array(start, float), np.inf
    for p in bound_refine(J, y, w, [start], refined, pen, free, a_bound, c_bound):
        cost = -np.sum(w * np.cos(y - J @ p))
        if pen is not None:
            m = min(len(p), len(pen[0]))
            cost += 0.5 * np.sum(pen[1][:m] * (p[:m] - pen[0][:m]) ** 2)
        if cost < bc:
            best, bc = np.array(p, float), cost
    return best


def _coh(K, D, z, rows=None):
    """F = E (z W_k) on the grid rows `rows` (None: all) of the kernel K (TecKernel), with the
    delay kernel of the fitter D (W_k = WA WB)."""
    P = K.rows((z[:, None] * D.WA).astype(np.complex64), rows)
    return P if D.WB is None else P @ D.WB


def _synth(K, D, Wc, rows=None):
    """conj(sum_k (W_k)_nk (E^T conj(W))_nk) for the conjugate weights Wc = conj(W) (complex64)
    on the grid rows `rows` (None: all) of the kernel K, with the delay kernel of the fitter D."""
    Q = Wc if D.WB is None else Wc @ D.WBT
    return np.conj(np.sum(D.WA * K.rows_t(Q, rows), axis=1))


# Mean-field cell weights: cells whose posterior weight is below e^-PCUT (1e-14) of the largest are
# left out. Their sum over the whole grid is below the rounding error of the single-precision grid
# products. (Kept as tiny numbers they become subnormal in single precision, which makes the
# synthesis product many times slower.)
PCUT = 32.0
# a map with every kappa = |F| / sigma^2 T below this has its weights computed in single precision
KAP_SINGLE = 32.0

# Exponentially scaled modified Bessel functions I0 and I1 for x >= 0, many times faster than
# scipy.special.i0e and i1e on large arrays. Below _BES_X: I0 e^-x as piecewise cubics
# (Hermite, from the values and derivatives on a grid of step _BES_X / _BES_N), and I1 e^-x from
# the derivative of the same cubic, d/dx (I0 e^-x) = (I1 - I0) e^-x, so that both come from one
# set of table look-ups. Above _BES_X: the asymptotic series. Relative error of I0 e^-x below
# 1e-11, absolute error of I1 e^-x below 1e-9.
# i01e32: both in single precision for x < _BES_X, by linear interpolation in tables of _BES_NL
# intervals (relative error of I0 e^-x and absolute error of I1 e^-x ~2e-7).
_BES_X, _BES_N, _BES_TERMS, _BES_NL = 32.0, 8192, 10, 65536
_BES = {}


def _bessel_tables():
    from scipy.special import i0e, i1e
    h = _BES_X / _BES_N
    x = np.arange(_BES_N + 2) * h
    f = i0e(x)
    d = h * (i1e(x) - f)
    fa, fb, da, db = f[:-1], f[1:], d[:-1], d[1:]
    # cubic in t = (x - x_j) / h through the values and derivatives at both ends of an interval:
    # c0 + c1 t + c2 t^2 + c3 t^3; its derivative over h (plus the cubic) gives I1 e^-x
    c2, c3 = 3 * (fb - fa) - 2 * da - db, 2 * (fa - fb) + da + db
    C = (fa.copy(), da.copy(), c2, c3)
    # asymptotic series: I_nu e^-x sqrt(2 pi x) = sum_n c_n / x^n,
    # c_n = c_n-1 * -(4 nu^2 - (2 n - 1)^2) / (8 n)
    A = np.ones((2, _BES_TERMS))
    for nu in (0, 1):
        for n in range(1, _BES_TERMS):
            A[nu, n] = A[nu, n - 1] * -(4 * nu ** 2 - (2 * n - 1) ** 2) / (8 * n)
    xl = np.arange(_BES_NL + 2) * (_BES_X / _BES_NL)
    v0, v1 = i0e(xl), i1e(xl)
    L = tuple(v.astype(np.float32) for v in (v0[:-1], np.diff(v0), v1[:-1], np.diff(v1)))
    _BES.update(C=C, A=A, s=1.0 / h, L=L, sl=np.float32(_BES_NL / _BES_X))


def i01e32(x):
    """(I0(x) e^-x, I1(x) e^-x) in single precision for a float32 array 0 <= x < _BES_X."""
    if not _BES:
        _bessel_tables()
    v0, d0, v1, d1 = _BES["L"]
    s = x * _BES["sl"]
    fl = np.floor(s)
    j = fl.astype(np.intp)
    s -= fl
    f0 = np.take(d0, j, mode="clip")
    f0 *= s
    f0 += np.take(v0, j, mode="clip")
    f1 = np.take(d1, j, mode="clip")
    f1 *= s
    f1 += np.take(v1, j, mode="clip")
    return f0, f1


def i01e(x):
    """(I0(x) e^-x, I1(x) e^-x) for an array x >= 0 (see _BES_X above)."""
    if not _BES:
        _bessel_tables()
    x = np.asarray(x, float)
    A = _BES["A"]

    def small(v):
        c0, c1, c2, c3 = _BES["C"]
        s = v * _BES["s"]
        j = s.astype(np.intp)
        s -= j  # t
        g3, g2, g1 = (np.take(c, j, mode="clip") for c in (c3, c2, c1))
        f0 = g3 * s
        f0 += g2
        f0 *= s
        f0 += g1
        f0 *= s
        f0 += np.take(c0, j, mode="clip")
        # the derivative of the cubic (in x: times 1 / h), plus the cubic
        g3 *= 3.0
        g3 *= s
        g2 *= 2.0
        g3 += g2
        g3 *= s
        g3 += g1
        g3 *= _BES["s"]
        g3 += f0
        return f0, g3

    def large(v):
        r = 1.0 / v
        p0, p1 = np.full(v.shape, A[0, -1]), np.full(v.shape, A[1, -1])
        for n in range(_BES_TERMS - 2, -1, -1):
            p0 *= r
            p0 += A[0, n]
            p1 *= r
            p1 += A[1, n]
        r *= 0.5 / np.pi
        np.sqrt(r, out=r)
        p0 *= r
        p1 *= r
        return p0, p1

    shape = x.shape
    x = x.ravel()
    if x.size == 0:
        return np.zeros(shape), np.zeros(shape)
    if float(x.max()) < _BES_X:
        f0, f1 = small(x)
    elif float(x.min()) >= _BES_X:
        f0, f1 = large(x)
    else:
        lo = x < _BES_X
        f0, f1 = np.empty(x.shape), np.empty(x.shape)
        f0[lo], f1[lo] = small(x[lo])
        hi = ~lo
        f0[hi], f1[hi] = large(x[hi])
    return f0.reshape(shape), f1.reshape(shape)


def cell_weights(F, sig2T, lp=None, cks=None):
    """
    Mean-field weights of the (TEC, delay) cells from a coherence map F (complex64 or complex128).

    With the offset in the model (cks None) the cell posterior is P ~ I0(kappa) p(cell),
    kappa = |F| / sig2T, and the weight W = P A(kappa) e^{i arg F}, A = I1 / I0, normalised by
    sum P. Without it (cks: c of the delay bins) P ~ exp(Re(e^{-i c} F) / sig2T) p(cell) and
    W = P e^{i c}. lp: log prior p on the grid, or None.

    Returns
    -------
    rows, Wc
        The TEC grid rows with a cell above e^-PCUT of the largest posterior weight (None: all
        rows) and the conjugate of their weights, conj(W), in single precision
        (len(rows), ndelay), as the synthesis takes it; cells below the cut are 0.
    """
    if cks is None:
        absF = np.abs(F)
        # a flat posterior (every kappa small: all cells count) in single precision, where the
        # rounding of |F| and of the Bessel functions is below that of F itself; a peaked one
        # (few cells count) in double precision
        single = absF.dtype == np.float32 and float(absF.max()) < KAP_SINGLE * sig2T * (1 - 1e-6)
        if single:
            kap = absF * np.float32(1.0 / sig2T)
            u = kap.copy() if lp is None else np.add(kap, lp, dtype=np.float32, casting="same_kind")
        else:
            if absF.dtype != float:
                absF = np.abs(F.astype(complex))
            kap = absF / sig2T
            u = kap.copy() if lp is None else kap + lp
        m = float(u.max())
        # log P = u + log(I0(kappa) e^-kappa), the last term between -c and 0
        thr = m - (0.5 * np.log(2 * np.pi * max(float(kap.max()), 1.0)) + 1.0) - PCUT
        if float(u.min()) >= thr:
            keep = None
            kk, e, Fk, ak = kap.ravel(), u.ravel(), F.ravel(), absF.ravel()
        else:
            keep = u >= thr
            kk, e, Fk, ak = kap[keep], u[keep], F[keep], absF[keep]
        b0, b1 = i01e32(kk) if single else i01e(kk)
        e -= e.dtype.type(m)
        np.exp(e, out=e)
        b0 *= e
        b1 *= e
        b1 /= np.maximum(ak, 1e-30)
        b1 *= b1.dtype.type(1.0 / float(np.sum(b0, dtype=float)))
        w = np.conj(Fk) * b1.astype(np.float32, copy=False)
    else:
        L = np.real(F * np.exp(-1j * cks)[None, :]) / sig2T
        if lp is not None:
            L = L + lp
        m = float(L.max())
        keep = L >= m - PCUT
        col = np.broadcast_to(np.exp(-1j * cks)[None, :], F.shape)
        if keep.all():
            keep = None
            e = np.exp(L.ravel() - m)
            w = e * col.ravel()
        else:
            e = np.exp(L[keep] - m)
            w = e * col[keep]
        w = w / float(np.sum(e))
    w = w.astype(np.complex64, copy=False)
    if keep is None:
        return None, w.reshape(F.shape)
    rsel = keep.any(axis=1)
    rows = np.flatnonzero(rsel)
    Wc = np.zeros((len(rows), F.shape[1]), np.complex64)
    Wc[keep[rows]] = w
    return rows, Wc


def soft_weights(st, zd, sig2T, lp, key, coh, ngrid, cks=None):
    """
    The mean-field weights of a node for its (demodulated) coherent sum zd: (rows, Wc) as
    cell_weights, from the coherence map coh(rows) computed on the grid rows that can hold a cell
    above the cut only (mf_rows, with the state st of the node; None: always all rows).
    """
    rows0 = None if st is None else mf_rows(st, zd, sig2T, key)
    F = coh(rows0)
    rows, Wc = cell_weights(F, sig2T, lp if (lp is None or rows0 is None) else lp[rows0], cks)
    if rows0 is not None:
        return (rows0 if rows is None else rows0[rows]), Wc
    if st is not None:
        if rows is not None and len(rows) <= ROWFRAC * ngrid:
            mf_store(st, zd, F, lp, key, cks)
        else:
            st.pop("mkey", None)
    return rows, Wc


def meanfield_update(z, fitter, sig2, T, a=None, prior=None, st=None):
    """
    Posterior-mean gain of one station given its coherent sum z (mean-field start-up).

    The conditional posterior over the (TEC, delay) cells is P ~ I0(kappa) p(cell),
    kappa = |F| / (sigma^2 T), F the coherence map of z and p the prior; given the cell
    the offset is von Mises. So
        h(n) = sum_cells P A(kappa) e^{i(arg F - c)} e^{i(a B(x_n) + c x_n)},  A = I1 / I0.
    Without the offset in the model, P ~ exp(Re(e^{-i c} F) / (sigma^2 T)) p(cell) and
        h(n) = sum_cells P e^{i(a B(x_n) + c x_n)}.
    The cells with a negligible posterior are left out of the sum (cell_weights).
    A fitter with its own `meanfield` method (faraday.FrFitter) computes the update itself.
    st: a dict that holds the state of the node between its updates (see mf_rows), or None.
    """
    if hasattr(fitter, "meanfield"):
        return fitter.meanfield(z, sig2, T, a, prior, st)
    cs = fitter.shift(a)
    if cs:
        z = z * np.exp(-1j * cs * fitter.x)
    b0 = fitter.offset_of(a)
    if b0:
        z = z * np.exp(-1j * b0)
    lp = None if prior is None else prior.lp(a, fitter.tecs, fitter.taus, fitter.centre_of(a))
    rows, Wc = soft_weights(st, z, sig2 * T, lp, (fitter.c3, cs, b0, id(prior)),
                            lambda r: fitter.coherence64(z, r), len(fitter.a),
                            None if fitter.fit_offset else fitter.cks)
    h = fitter.synthesis(Wc, rows)
    if b0:
        h = h * np.exp(1j * b0)
    return h * np.exp(1j * cs * fitter.x) if cs else h
