"""
Compiled kernels of the start-up search (search.py): the posterior of one node (a station's solution)
over its (TEC, delay) cells given the gains of the others. Importing this module fails without numba.

Channel blocks are summed in groups after the TEC phase of a grid row is taken out (`grp`: group of
each channel block; RR and LL of a block share a group); only the delay phase within a group is neglected. Single precision.
"""
import math

import numba as nb
import numpy as np

OPT = dict(cache=True, fastmath=True, nogil=True)
SAMPLE, MEAN, BEST = 0, 1, 2  # modes of station()
CUT = -16.0  # TEC rows whose best cell is this far (log) below the best cell are left out


@nb.njit(**OPT)
def fexp(x, out, bits):
    """out = exp(x) in single precision (relative error < 3e-6; 0 below -87), in a form that vectorises;
    bits: the int32 view of out"""
    for i in range(len(x)):
        v = x[i]
        v = v if v > np.float32(-87.0) else np.float32(-87.0)
        y = v * np.float32(1.4426950408889634)
        k = np.int32(y + np.float32(1024.5)) - np.int32(1024)  # nearest integer
        f = (y - np.float32(k)) * np.float32(0.6931471805599453)
        p = np.float32(1.0) + f * (np.float32(1.0) + f * (np.float32(0.5) + f * (np.float32(1 / 6) + f * (
            np.float32(1 / 24) + f * (np.float32(1 / 120) + f * np.float32(1 / 720))))))
        out[i] = p
        bits[i] += k << np.int32(23)


@nb.njit(**OPT)
def bessel(k, e, i0e, ratio):
    """
    i0e = exp(-k) I0(k) and ratio = I1(k) / I0(k), with e = exp(-2 k), from
    I0(k) = cosh(k) (1 + k^2 / 4)^(-1/4) (1 + 0.24273 k^2) / (1 + 0.43023 k^2) (Olivares et al. 2018)
    and its logarithmic derivative. Largest errors: 6e-3 (relative) and 6e-3, far below what matters for
    the weight of a cell.
    """
    for i in range(len(k)):
        x = k[i]
        x2 = x * x
        a, b, c = np.float32(1) + np.float32(0.25) * x2, np.float32(1) + np.float32(0.24273) * x2, \
            np.float32(1) + np.float32(0.43023) * x2
        i0e[i] = np.float32(0.5) * (np.float32(1) + e[i]) * b / (c * np.sqrt(np.sqrt(a)))
        ratio[i] = (np.float32(1) - e[i]) / (np.float32(1) + e[i]) - np.float32(0.125) * x / a \
            + np.float32(0.48546) * x / b - np.float32(0.86046) * x / c


@nb.njit(cache=True, nogil=True)
def seed(s):
    np.random.seed(s)


@nb.njit(**OPT)
def coherent_sum(Yk, pk, g, on, z):
    """z += sum over the rows j of a node whose partner node pk[j] is placed (on) of Yk[j] g[pk[j]]"""
    for j in range(len(pk)):
        if on[pk[j]]:
            for n in range(len(z)):
                z[n] += Yk[j, n] * g[pk[j], n]


@nb.njit(**OPT)
def station(z, isig, tecs, mu, prec, lpd, E, W, Wg, WgH, grp, mode, g):
    """
    One node given its coherent sum z: TEC prior N(mu, 1 / prec), log prior lpd per delay bin.
    SAMPLE: g = a draw from the posterior; returns (its TEC, log evidence).
    MEAN: g = the posterior mean gain; returns (the posterior mean TEC, 0).
    BEST: g = the cell of highest posterior; returns (its TEC, log prior of its delay).
    """
    nt, nk = len(tecs), len(lpd)
    G = np.zeros((nt, Wg.shape[0]), np.complex64)
    for i in range(nt):
        for n in range(E.shape[1]):
            G[i, grp[n]] += E[i, n] * z[n]
    F = np.dot(G, Wg)
    if mode == BEST:
        m, bi, bq = -1e30, 0, 0
        for i in range(nt):
            r = -0.5 * prec * (tecs[i] - mu) ** 2
            for q in range(nk):
                v = math.sqrt(F[i, q].real ** 2 + F[i, q].imag ** 2) * isig + r + lpd[q]
                if v > m:
                    m, bi, bq = v, i, q
        off, val = math.atan2(F[bi, bq].imag, F[bi, bq].real), float(lpd[bq])
    else:
        # weight of a cell: exp(L - m) i0e(k), with L = k + log prior and m its maximum
        k, L = np.empty((nt, nk), np.float32), np.empty((nt, nk), np.float32)
        m = np.float32(-1e30)
        for i in range(nt):
            r = np.float32(-0.5 * prec * (tecs[i] - mu) ** 2)
            for q in range(nk):
                k[i, q] = np.sqrt(F[i, q].real * F[i, q].real + F[i, q].imag * F[i, q].imag) * isig
                L[i, q] = k[i, q] + r + lpd[q]
                m = max(m, L[i, q])
        P, e, i0e, ratio = np.empty(nk, np.float32), np.empty(nk, np.float32), np.empty(nk, np.float32), \
            np.empty(nk, np.float32)
        Pb, eb = P.view(np.int32), e.view(np.int32)
        C = np.zeros((nt, nk), np.complex64) if mode == MEAN else np.zeros((1, 1), np.complex64)
        rowsum = np.zeros(nt)
        tot, tm = 0.0, 0.0
        for i in range(nt):
            top = L[i].max()
            if top - m < CUT:
                continue
            fexp(L[i] - m, P, Pb)
            fexp(np.float32(-2) * k[i], e, eb)
            bessel(k[i], e, i0e, ratio)
            u = np.float32(0)
            for q in range(nk):
                P[q] *= i0e[q]
                u += P[q]
            rowsum[i] = u
            tot += u
            tm += u * tecs[i]
            if mode == MEAN:
                for q in range(nk):
                    C[i, q] = F[i, q] * (P[q] * ratio[q] * isig / (k[i, q] + np.float32(1e-20)))
        if mode == MEAN:
            G = np.dot(C, WgH)
            g[:] = 0
            for i in range(nt):
                if rowsum[i] > 0:
                    for n in range(E.shape[1]):
                        g[n] += np.conj(E[i, n]) * G[i, grp[n]]
            g /= np.float32(tot)
            return tm / tot, 0.0
        u, c, bi = np.random.random() * tot, 0.0, 0
        for i in range(nt):
            if rowsum[i] > 0:
                bi = i
                if c + rowsum[i] >= u:
                    break
                c += rowsum[i]
        fexp(L[bi] - m, P, Pb)
        fexp(np.float32(-2) * k[bi], e, eb)
        bessel(k[bi], e, i0e, ratio)
        bq = nk - 1
        for q in range(nk):
            c += P[q] * i0e[q]
            if c >= u:
                bq = q
                break
        f = F[bi, bq]
        off = math.atan2(f.imag, f.real) + np.random.vonmises(0.0, max(float(k[bi, bq]), 1e-6))
        val = m + math.log(tot) + 0.5 * math.log(prec)
    r = np.complex64(complex(math.cos(off), math.sin(off)))
    for n in range(E.shape[1]):
        g[n] = np.conj(E[bi, n]) * np.conj(W[n, bq]) * r
    return tecs[bi], val


@nb.njit(**OPT)
def loglike(Yk, pk, g, k, on):
    """Re sum over the placed partners of conj(g_k) Yk[j] g[pk[j]] of node k"""
    t = 0.0
    for j in range(len(pk)):
        if on[pk[j]]:
            for n in range(Yk.shape[1]):
                t += (np.conj(g[k, n]) * Yk[j, n] * g[pk[j], n]).real
    return t
