"""
fitter.refine_batch compiled with numba: the same Gauss-Newton / Newton iteration, row by row (the
start rows of a batch are refined independently), without the per-iteration overhead of the
numpy calls on small arrays. Importing this module fails without numba; fitter.refine_batch then
uses its numpy loop. The numbers agree with the numpy loop to rounding (the sums over the rows of
J are formed in another order).
"""
import numba as nb
import numpy as np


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
def refine_rows(J, y, w, P, fidx, pm, pp, iters, newton_at, newton_max, newton_tol):
    """
    fitter.refine_batch on the rows of P (k, n), in place. fidx: the indices of the free
    parameters; pm, pp: mean and precision of the penalty over them (zeros: none).
    Returns a flag per row: 1 where a system was exactly singular (that row is to be refined by
    the numpy loop, which then uses least squares), else 0.
    """
    m, n = J.shape
    k = P.shape[0]
    nf = len(fidx)
    flag = np.zeros(k, np.int64)
    for row in range(k):
        p = P[row]
        for _ in range(iters):
            g = np.zeros(nf)
            H = np.zeros((nf, nf))
            Hn = np.zeros((nf, nf))
            for i in range(m):
                v = y[i]
                for j in range(n):
                    v -= p[j] * J[i, j]
                s = np.sin(v)
                c = np.cos(v)
                ws = w[i] * s
                wc = w[i] * max(c, 0.05)
                wn = w[i] * c
                for a in range(nf):
                    ja = J[i, fidx[a]]
                    g[a] += ws * ja
                    for b in range(nf):
                        jab = ja * J[i, fidx[b]]
                        H[a, b] += wc * jab
                        Hn[a, b] += wn * jab
            for a in range(nf):
                g[a] -= pp[a] * (p[fidx[a]] - pm[a])
                H[a, a] += pp[a]
                Hn[a, a] += pp[a]
            step, ok = _solve_small(H, g)
            if not ok:
                flag[row] = 1
                break
            size = 0.0
            for a in range(nf):
                size = max(size, abs(step[a]))
            tol = 1e-10
            if size < newton_at and np.all(np.isfinite(Hn)):
                ev = np.linalg.eigvalsh(Hn)
                if ev[0] > 1e-8 * ev[-1]:
                    sn, ok2 = _solve_small(Hn, g)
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
