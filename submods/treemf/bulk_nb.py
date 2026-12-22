"""
The work per visibility of a several-direction interval of the joint Faraday rotation fit (RR/LL
axis), compiled with numba: the conversion of a linear model column to RR and LL, the coherent sums
per pair of nodes, the update of the residual, and the sums per node (_z). Importing this module
fails without numba; solver.bulk_kernels then returns None and the numpy code is used.

The kernels give the same numbers as the numpy code, bit for bit, where numpy uses its loops with
fused multiply-add (x86 with FMA; elsewhere the same up to rounding): the products and moduli are
formed with the operations of those loops (cmul, cabs). This matters because the start-up of a fit
at low S/N can end in another solution after a change of its input at the rounding level.

They are serial (one process per interval fills the cores; no kernel starts numba's thread pool,
which a process must not do before it forks) and go through the data without intermediate arrays:
with a process on every core the memory bandwidth of the node, not the arithmetic, limits the numpy
version.

Arrays: visibilities (2, nbl, nchan); gains per node (nnode, 2, nchan); complex128 except the model
(complex64 or complex128) and the raw columns.
"""
import numba as nb
import numpy as np
from numba.extending import intrinsic


@intrinsic
def fma(typingctx, a, b, c):
    """a * b + c with one rounding."""
    f8 = nb.types.float64

    def codegen(context, builder, sig, args):
        return builder.fma(*args)
    return f8(f8, f8, f8), codegen


@nb.njit(cache=True, inline="always")
def cmul(ar, ai, br, bi):
    """The complex product a b as numpy's vector loop forms it."""
    return fma(ar, br, -(ai * bi)), fma(ar, bi, ai * br)


@nb.njit(cache=True, inline="always")
def cabs(re, im):
    """|re + i im| as numpy's vector loop forms it (finite values)."""
    x, y = abs(re), abs(im)
    big, small = max(x, y), min(x, y)
    q = small / big if big > 0 else 0.0
    return np.sqrt(fma(q, q, 1.0)) * big


@nb.njit(cache=True)
def flag_nonfinite(x, bad):
    """bad[r, c] = True where any correlation of x (nrow, nchan, ncorr) is not finite."""
    nrow, nch, ncor = x.shape
    for r in range(nrow):
        for c in range(nch):
            s = np.float32(0.0)
            for k in range(ncor):  # v - v is 0 for finite v, else NaN
                v = x[r, c, k]
                s += (v.real - v.real) + (v.imag - v.imag)
            if s != 0:  # NaN
                bad[r, c] = True


@nb.njit(cache=True)
def convert_linear(x, keep, swR, swL, rows, out):
    """
    msio.circular of the rows `rows` of a linear column x (nrow, nchan, 4) complex64, times the
    square roots of the weights: out (2, len(rows), nchan) complex64, zero where not keep. The
    operations of the numpy expression one by one on the float32 components: the same numbers.
    """
    half = np.float32(0.5)
    zero = np.complex64(0)
    for i in range(len(rows)):
        r = rows[i]
        for c in range(x.shape[1]):
            if not keep[r, c]:
                out[0, i, c] = zero
                out[1, i, c] = zero
                continue
            v0, v1, v2, v3 = x[r, c, 0], x[r, c, 1], x[r, c, 2], x[r, c, 3]
            # RR = (v0 - i v1 + i v2 + v3) / 2, LL = (v0 + i v1 - i v2 + v3) / 2
            rr = half * (((v0.real + v1.imag) - v2.imag) + v3.real)
            ri = half * (((v0.imag - v1.real) + v2.real) + v3.imag)
            lr = half * (((v0.real - v1.imag) + v2.imag) + v3.real)
            li = half * (((v0.imag + v1.real) - v2.real) + v3.imag)
            out[0, i, c] = complex(rr * swR[r, c], ri * swR[r, c])
            out[1, i, c] = complex(lr * swL[r, c], li * swL[r, c])


@nb.njit(cache=True)
def model_powers(m, per_dir, per_bl):
    """Add |m|^2 of a slot, m (ndir, nhand, nbl, nchan), to per_dir (ndir) and per_bl (nbl). (For
    the order of the directions and the choice of the reference: equal to numpy up to rounding.)"""
    ndir, nh, nbl, nch = m.shape
    for d in range(ndir):
        for h in range(nh):
            for b in range(nbl):
                s = 0.0
                for c in range(nch):
                    re, im = np.float64(m[d, h, b, c].real), np.float64(m[d, h, b, c].imag)
                    s += re * re + im * im
                per_dir[d] += s
                per_bl[b] += s


@nb.njit(cache=True)
def add_sums(resid, m, g, solved, n1, n2, id1, id2, b0, b1, Yc, Ya):
    """
    The terms of one slot, baselines b0 to b1, added to the sums per pair of nodes (as
    solver.build_nodes_collapsed, one channel per block): y = (resid + g_n1 conj(g_n2) m) conj(m)
    to row id1 of Yc (nrow, 2, nchan) and conj(y) to row id2; with solved False the direction has
    no gains yet, y = resid conj(m). Ya (nrow, nchan), not empty: also |y| summed over the hands.
    """
    nh, nbl, nch = resid.shape
    absw = Ya.shape[0] > 0
    yr, yi, ar = np.zeros(nch), np.zeros(nch), np.zeros(nch)
    for b in range(b0, b1):
        p, q = id1[b], id2[b]
        if p < 0:  # a baseline within a node
            continue
        ar[:] = 0.0
        for h in range(nh):
            r, mm = resid[h, b], m[h, b]
            if solved:
                g1, g2 = g[n1[b], h], g[n2[b], h]
                for c in range(nch):
                    mr, mi = np.float64(mm[c].real), np.float64(mm[c].imag)
                    gr, gi = cmul(g1[c].real, g1[c].imag, g2[c].real, -g2[c].imag)
                    vr, vi = cmul(gr, gi, mr, mi)
                    yr[c], yi[c] = cmul(r[c].real + vr, r[c].imag + vi, mr, -mi)
            else:
                for c in range(nch):
                    yr[c], yi[c] = cmul(r[c].real, r[c].imag, np.float64(mm[c].real), -np.float64(mm[c].imag))
            y1, y2 = Yc[p, h], Yc[q, h]
            for c in range(nch):
                y1[c] += complex(yr[c], yi[c])
            for c in range(nch):
                y2[c] += complex(yr[c], -yi[c])
            if absw:
                for c in range(nch):
                    ar[c] += cabs(yr[c], yi[c])
        if absw:
            for c in range(nch):
                Ya[p, c] += ar[c]
            for c in range(nch):
                Ya[q, c] += ar[c]


@nb.njit(cache=True)
def update_resid(resid, m, gold, solved, gnew, n1, n2):
    """resid += gold_n1 conj(gold_n2) m - gnew_n1 conj(gnew_n2) m of one slot, in place (solved
    False: no old gains, only the new model is subtracted)."""
    nh, nbl, nch = resid.shape
    for h in range(nh):
        for b in range(nbl):
            r, mm = resid[h, b], m[h, b]
            f1, f2 = gnew[n1[b], h], gnew[n2[b], h]
            e1, e2 = gold[n1[b], h], gold[n2[b], h]
            if solved:
                for c in range(nch):
                    mr, mi = np.float64(mm[c].real), np.float64(mm[c].imag)
                    gr, gi = cmul(e1[c].real, e1[c].imag, e2[c].real, -e2[c].imag)
                    vr, vi = cmul(gr, gi, mr, mi)
                    gr, gi = cmul(f1[c].real, f1[c].imag, f2[c].real, -f2[c].imag)
                    wr, wi = cmul(gr, gi, mr, mi)
                    r[c] = complex((r[c].real + vr) - wr, (r[c].imag + vi) - wi)
            else:
                for c in range(nch):
                    gr, gi = cmul(f1[c].real, f1[c].imag, f2[c].real, -f2[c].imag)
                    wr, wi = cmul(gr, gi, np.float64(mm[c].real), np.float64(mm[c].imag))
                    r[c] = complex(r[c].real - wr, r[c].imag - wi)


@nb.njit(cache=True)
def node_sum(Yc, h, pc):
    """solver._z: sum over the rows j of Yc[j] h[pc[j]], (nhand, nblk)."""
    n, nh, nblk = Yc.shape
    out = np.zeros((nh, nblk), np.complex128)
    for j in range(n):
        for k in range(nh):
            y, g, o = Yc[j, k], h[pc[j], k], out[k]
            for c in range(nblk):
                vr, vi = cmul(y[c].real, y[c].imag, g[c].real, g[c].imag)
                o[c] += complex(vr, vi)
    return out


def warm_up():
    """Compile every kernel for the argument types of the solver (or load them from numba's cache),
    so that the worker processes forked later inherit them."""
    nbl, nch = 3, 8
    ids = np.arange(3)
    raw = np.ones((nbl, nch, 4), np.complex64)
    sw = np.ones((nbl, nch), np.float32)
    flag_nonfinite(raw, np.zeros((nbl, nch), bool))
    convert_linear(raw, np.ones((nbl, nch), bool), sw, sw, ids, np.zeros((2, nbl, nch), np.complex64))
    g = np.ones((3, 2, nch), complex)
    for dt in (np.complex64, complex):
        m = np.ones((2, nbl, nch), dt)
        r = np.ones((2, nbl, nch), complex)
        model_powers(m[None], np.zeros(1), np.zeros(nbl))
        add_sums(r, m, g, True, ids, ids, ids, ids, 0, nbl, np.zeros((3, 2, nch), complex),
                 np.zeros((3, nch)))
        update_resid(r, m, g, True, g, ids, ids)
    node_sum(g, g, ids)
