"""
The inner loops of a node fit compiled with numba (fitter.refine_batch, fitter.best_refined and
faraday.FrFitter.gains): the same Gauss-Newton / Newton iteration as fitter._refine_numpy, row by
row (the start rows of a batch are refined independently), without the per-iteration overhead of
the numpy calls on small arrays. Importing this module fails without numba; fitter then uses its
numpy code. The numbers agree with the numpy loop to rounding (the sums over the rows of J are
formed in another order).

The loops are vectorised without giving up a defined result: every operation is written out in
its order (no fastmath), so the numbers are those of the plain loop over the rows of J with the
sine and cosine of the C library. This matters because the solutions of some intervals depend on
the last bits (the start-up amplifies them). To that end
- the design matrix is held as JT, one contiguous row per parameter, and each step is a separate
  loop over the rows of J;
- a sum is a sequential one, but up to eight sums run next to each other (_sums), which costs
  about as much as one;
- sincos (sincos_glibc.py) follows the algorithm of glibc's sin and cos (2.28 and later, on a CPU with fused
  multiply-add) and gives the same doubles, without branches.
"""
import numba as nb
import numpy as np

from submods.treemf.sincos_glibc import sincos


@nb.njit(cache=True)
def _sums(T, n, out):
    """out[a] = the sum of T[a] over its elements in their order, for the first n rows of T (whose
    number of rows is a multiple of 8)."""
    for r in range(0, n, 8):
        a, b, c, d, e, f, g, h = T[r], T[r + 1], T[r + 2], T[r + 3], T[r + 4], T[r + 5], T[r + 6], T[r + 7]
        sa = sb = sc = sd = se = sf = sg = sh = 0.0
        for i in range(T.shape[1]):
            sa += a[i]
            sb += b[i]
            sc += c[i]
            sd += d[i]
            se += e[i]
            sf += f[i]
            sg += g[i]
            sh += h[i]
        out[r], out[r + 1], out[r + 2], out[r + 3] = sa, sb, sc, sd
        out[r + 4], out[r + 5], out[r + 6], out[r + 7] = se, sf, sg, sh


@nb.njit(cache=True)
def _products(u, X, T):
    """T[a] = u X[a]."""
    for a in range(X.shape[0]):
        Xa, Ta = X[a], T[a]
        for i in range(len(u)):
            Ta[i] = u[i] * Xa[i]


@nb.njit(cache=True)
def _hessian(S, pp, H):
    """The symmetric H from the sums S over the pairs (a, b >= a) of free parameters, plus the
    precision of the penalty."""
    nf, q = len(pp), 0
    for a in range(nf):
        for b in range(a, nf):
            H[a, b] = H[b, a] = S[q]
            q += 1
        H[a, a] += pp[a]


@nb.njit(cache=True)
def _solve_small(H, g):
    """x with H x = g (a few unknowns), LU with partial pivoting; ok False for an exactly
    singular H (as numpy.linalg.solve's LinAlgError)."""
    n = len(g)
    A = H.copy()
    b = g.copy()
    for col in range(n):
        piv = col
        big = abs(A[col, col])
        for r in range(col + 1, n):
            if abs(A[r, col]) > big:
                big = abs(A[r, col])
                piv = r
        if big == 0.0:
            return b, False
        if piv != col:
            for c in range(n):
                t = A[col, c]
                A[col, c] = A[piv, c]
                A[piv, c] = t
            t = b[col]
            b[col] = b[piv]
            b[piv] = t
        for r in range(col + 1, n):
            f = A[r, col] / A[col, col]
            for c in range(col, n):
                A[r, c] -= f * A[col, c]
            b[r] -= f * b[col]
    x = np.zeros(n)
    for r in range(n - 1, -1, -1):
        s = b[r]
        for c in range(r + 1, n):
            s -= A[r, c] * x[c]
        x[r] = s / A[r, r]
    return x, True


@nb.njit(cache=True)
def refine_rows(JT, y, w, P, fidx, pm, pp, iters, newton_at, newton_max, newton_tol):
    """
    fitter.refine_batch on the rows of P (k, n), in place, for the transposed design matrix
    JT (n, m). fidx: the indices of the free parameters; pm, pp: mean and precision of the penalty
    over them (zeros: none).
    Returns a flag per row: 1 where a system was exactly singular (that row is to be refined by
    the numpy loop, which then uses least squares), else 0.
    """
    n, m = JT.shape
    nf = len(fidx)
    npair = nf * (nf + 1) // 2
    flag = np.zeros(P.shape[0], np.int64)
    # the free rows of JT and their products
    JF, JJ = np.empty((nf, m)), np.empty((npair, m))
    q = 0
    for a in range(nf):
        JF[a] = JT[fidx[a]]
        for b in range(a, nf):
            Ja, Jb, Jq = JT[fidx[a]], JT[fidx[b]], JJ[q]
            for i in range(m):
                Jq[i] = Ja[i] * Jb[i]
            q += 1
    # the terms of the sums, padded with rows of zeros to a multiple of 8 (_sums)
    nrow, nrown = 8 * ((nf + npair + 7) // 8), 8 * ((npair + 7) // 8)
    T, S = np.zeros((nrow, m)), np.zeros(nrow)
    Tn, Sn = np.zeros((nrown, m)), np.zeros(nrown)
    v, s, c, u = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    g = np.empty(nf)
    H = np.empty((nf, nf))
    for row in range(P.shape[0]):
        p = P[row]
        for _ in range(iters):
            v[:] = y
            for j in range(n):
                pj, Jj = p[j], JT[j]
                for i in range(m):
                    v[i] -= pj * Jj[i]
            sincos(v, s, c)
            for i in range(m):
                u[i] = w[i] * s[i]
            _products(u, JF, T[:nf])
            for i in range(m):
                u[i] = w[i] * max(c[i], 0.05)
            _products(u, JJ, T[nf:nf + npair])
            _sums(T, nf + npair, S)
            for a in range(nf):
                g[a] = S[a] - pp[a] * (p[fidx[a]] - pm[a])
            _hessian(S[nf:], pp, H)
            step, ok = _solve_small(H, g)
            if not ok:
                flag[row] = 1
                break
            size = 0.0
            for a in range(nf):
                size = max(size, abs(step[a]))
            tol = 1e-10
            if size < newton_at:
                for i in range(m):
                    u[i] = w[i] * c[i]
                _products(u, JJ, Tn[:npair])
                _sums(Tn, npair, Sn)
                _hessian(Sn, pp, H)
                if np.all(np.isfinite(H)):
                    ev = np.linalg.eigvalsh(H)
                    if ev[0] > 1e-8 * ev[-1]:
                        sn, ok2 = _solve_small(H, g)
                        if ok2:
                            sz = 0.0
                            for a in range(nf):
                                sz = max(sz, abs(sn[a]))
                            if sz < newton_max:
                                step, size, tol = sn, sz, newton_tol
            for a in range(nf):
                p[fidx[a]] += step[a]
            if size < tol:
                break
    return flag


@nb.njit(cache=True)
def _pairwise(a):
    """The sum of a in the order of numpy.sum (pairwise, blocks of 128 with eight partial sums)."""
    n = len(a)
    if n < 8:
        t = 0.0
        for i in range(n):
            t += a[i]
        return t
    if n > 128:
        h = n // 2
        h -= h % 8
        return _pairwise(a[:h]) + _pairwise(a[h:])
    r = np.empty(8)
    for j in range(8):
        r[j] = a[j]
    k = n - n % 8
    for i in range(8, k, 8):
        for j in range(8):
            r[j] += a[i + j]
    t = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    for i in range(k, n):
        t += a[i]
    return t


@nb.njit(cache=True)
def cosine_sum(w, v):
    """numpy.sum(w * numpy.cos(v))."""
    s, c = np.empty(len(v)), np.empty(len(v))
    sincos(v, s, c)
    for i in range(len(v)):
        c[i] *= w[i]
    return _pairwise(c)


@nb.njit(cache=True)
def pol_gains(P, eta, rm, B, x, x2, lam2, out):
    """out[k] = (e^{i (h + t)}, e^{i (h - t)}) for the rows P[k] = (a, b, c, ...), with
    h = a B + b + c x and t = a eta_k / x2 + rm_k lam2; out: (nrow, 2, len(x))."""
    n = len(x)
    v, s, c = np.empty(2 * n), np.empty(2 * n), np.empty(2 * n)
    for k in range(P.shape[0]):
        a, b, d, e, r = P[k, 0], P[k, 1], P[k, 2], P[k, 0] * eta[k], rm[k]
        for i in range(n):
            h = a * B[i] + b + d * x[i]
            t = e / x2[i] + r * lam2[i]
            v[i] = h + t
            v[n + i] = h - t
        sincos(v, s, c)
        for i in range(n):
            out[k, 0, i] = complex(c[i], s[i])
        for i in range(n):
            out[k, 1, i] = complex(c[n + i], s[n + i])
