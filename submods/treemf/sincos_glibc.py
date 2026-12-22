# Sine and cosine for the compiled fit loops of treeMF (refine_nb.py).
#
# Derived from the GNU C Library 2.28, sysdeps/ieee754/dbl-64/s_sin.c and usncs.h:
#   IBM Accurate Mathematical Library
#   written by International Business Machines Corp.
#   Copyright (C) 2001-2018 Free Software Foundation, Inc.
# Modified 2026 by Reinout van Weeren: rewritten in Python for numba, for arrays and without
# branches; the table is computed here; large arguments go to the C library.
#
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# This file is free software; you can redistribute it and/or modify it under the terms of the GNU
# Lesser General Public License as published by the Free Software Foundation; either version 2.1
# of the License, or (at your option) any later version.
#
# This file is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without
# even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License along with this file
# (COPYING.LGPL-2.1 in this directory); if not, see <https://www.gnu.org/licenses/>.
#
# These terms hold for this file only, not for the rest of the package.
"""
sincos: the sine and cosine of arrays with the algorithm of glibc's sin and cos (2.28 and later, on
a CPU with fused multiply-add). It gives the same doubles, without branches, so that the compiler
can vectorise the loops. Needs numba.

numba compiles sincos into the cached functions of refine_nb: after a change here, remove the numba
cache of refine_nb (its __pycache__ .nbi / .nbc files) or touch refine_nb.py.
"""
from decimal import Decimal, localcontext

import numba as nb
import numpy as np
from llvmlite import ir
from numba.core import types
from numba.extending import intrinsic
from numba.np.arrayobj import make_array


@intrinsic
def _fma(typingctx, a, b, c):
    """a b + c with one rounding."""
    def codegen(context, builder, sig, args):
        return builder.fma(*args)
    return types.float64(types.float64, types.float64, types.float64), codegen


@intrinsic
def _rows4(typingctx, table, k, i, out):
    """
    out[j, i + e] = table[k[i + e], j] for e, j = 0..3, with table (n, 4) and out (4, m) float64 and
    k int32, all C-contiguous: four loads of a row and a 4 x 4 transposition. Written out with
    vectors, because the compiler makes gather instructions of the plain loop, which are many times
    slower on several CPUs. No bounds check.
    """
    def codegen(context, builder, sig, args):
        tab, idx, dst = (make_array(sig.args[q])(context, builder, args[q]) for q in (0, 1, 3))
        i64, vec = ir.IntType(64), ir.VectorType(ir.DoubleType(), 4)
        pvec = vec.as_pointer()
        row = []
        for e in range(4):
            r = builder.load(builder.gep(idx.data, [builder.add(args[2], ir.Constant(i64, e))]))
            r = builder.mul(builder.sext(r, i64), ir.Constant(i64, 4))
            row.append(builder.load(builder.bitcast(builder.gep(tab.data, [r]), pvec), align=8))

        def mix(a, b, m):
            return builder.shuffle_vector(a, b, ir.Constant(ir.VectorType(ir.IntType(32), 4), m))

        lo = [mix(row[q], row[q + 1], [0, 4, 2, 6]) for q in (0, 2)]
        hi = [mix(row[q], row[q + 1], [1, 5, 3, 7]) for q in (0, 2)]
        cols = [mix(lo[0], lo[1], [0, 1, 4, 5]), mix(hi[0], hi[1], [0, 1, 4, 5]),
                mix(lo[0], lo[1], [2, 3, 6, 7]), mix(hi[0], hi[1], [2, 3, 6, 7])]
        m = builder.extract_value(dst.shape, 1)
        for j, col in enumerate(cols):
            at = builder.add(builder.mul(m, ir.Constant(i64, j)), args[2])
            builder.store(col, builder.bitcast(builder.gep(dst.data, [at]), pvec), align=8)
        return context.get_dummy_value()

    return types.void(table, k, types.int64, out), codegen


def _sincos_table(n=110):
    """sin(k / 128) and cos(k / 128), each as a double and the rest: the columns
    (sin, sin rest, cos, cos rest), (n, 4)."""
    out = np.zeros((n, 4))
    with localcontext() as ctx:
        ctx.prec = 60
        for k in range(n):
            x = Decimal(k) / 128
            term, tot = Decimal(1), [Decimal(1), Decimal(0)]  # cos, sin
            for i in range(1, 40):
                term = term * x / i
                tot[i % 2] += term if i % 4 < 2 else -term
            for j, v in ((0, tot[1]), (2, tot[0])):
                out[k, j] = float(v)
                out[k, j + 1] = float(v - Decimal(float(v)))
    return out


_TABLE = _sincos_table()

# Constants of glibc's sin and cos (sysdeps/ieee754/dbl-64/s_sin.c): the Taylor polynomial of the
# sine near 0, the polynomials of the sine and cosine of the distance to a table point, pi / 2 in
# parts, and the numbers whose addition rounds to a multiple of 1 / 128 (_BIG) and to an integer
_S1, _S2, _S3, _S4, _S5 = (float.fromhex(h) for h in (
    "-0x1.5555555555555p-3", "0x1.1111111110ECEp-7", "-0x1.A01A019DB08B8p-13", "0x1.71DE27B9A7ED9p-19",
    "-0x1.ADDFFC2FCDF59p-26"))
_SN3, _SN5 = -1.66666666666664880952546298448555e-01, 8.33333214285722277379541354343671e-03
_CS4, _CS6 = -4.16666666666664434524222570944589e-02, 1.38888874007937613028114285595617e-03
_HP0, _HP1 = float.fromhex("0x1.921FB54442D18p0"), float.fromhex("0x1.1A62633145C07p-54")
_HPINV = float.fromhex("0x1.45F306DC9C883p-1")
_MP1, _MP2 = float.fromhex("0x1.921FB58p0"), float.fromhex("-0x1.DDE973Cp-27")
_PP3, _PP4 = float.fromhex("-0x1.CB3B398p-55"), float.fromhex("-0x1.d747f23e32ed7p-83")
_BIG, _TOINT = float.fromhex("0x1.8p45"), float.fromhex("0x1.8p52")
_X1, _X2 = float.fromhex("0x1.b6p-1"), float.fromhex("0x1.368fdp1")  # ends of the ranges without reduction
_XMAX = 1.0e8  # up to this |x| the reduction holds; beyond it the C library is called


@nb.njit(cache=True, inline="always")
def _reduce(v):
    """
    (a, da, exchange, ssgn, csgn) of v, |a| < 0.8555: S = sin(a + da) and C = cos(a + da) are
    sin v and cos v, exchanged when `exchange` is 1 (else 0), times the signs ssgn and csgn (1 or
    -1). For _X1 <= |v| < _X2 (exchanged) C is to be taken as cos((_HP0 - |v|) + _HP1) instead.
    """
    av = abs(v)
    q = _fma(v, _HPINV, _TOINT) - _TOINT
    y = _fma(q, -_MP2, _fma(-q, _MP1, v))
    t2 = _fma(-q, _PP3, y)
    d = _fma(-q, _PP3, y - t2)
    a = _fma(-q, _PP4, t2)
    da = _fma(-q, _PP4, t2 - a) + d
    k = q - 4.0 * np.floor(0.25 * q)  # the quadrant
    # |v| < _X1: no reduction; from there to _X2: pi / 2 - |v|
    small, between = av < _X1, (av >= _X1) & (av < _X2)
    h = _HP0 - av
    h1 = h + _HP1
    k = 0.0 if small | between else k
    return (v if small else (h1 if between else a), 0.0 if small else ((h - h1) + _HP1 if between else da),
            1.0 if (k == 1.0) | (k == 3.0) | between else 0.0,
            -1.0 if (k >= 2.0) | (between & (v < 0.0)) else 1.0, -1.0 if (k == 1.0) | (k == 2.0) else 1.0)


@nb.njit(cache=True, inline="always")
def _sin_poly(a, da, x, sn, ssn, cs, ccs):
    """sin(a + da), with x the distance of |a| to its table point (sn + ssn, cs + ccs)."""
    t = a * a
    p = _fma(_fma(_fma(_fma(t, _S5, _S4), t, _S3), t, _S2), t, _S1)
    small = a + _fma(_fma(p, a, -(0.5 * da)), t, da)
    d = da if a > 0.0 else -da
    t = x * x
    s = _fma(x * t, _fma(t, _SN5, _SN3), d) + x
    c = _fma(d, x, _fma(_fma(t, _CS6, _CS4), t, 0.5) * t)
    r = sn + _fma(s, cs, _fma(-c, sn, _fma(s, ccs, ssn)))
    return small if abs(a) < 0.126 else (-r if a < 0.0 else r)


@nb.njit(cache=True, inline="always")
def _cos_poly(b, db, x, sn, ssn, cs, ccs):
    """cos(b + db), as _sin_poly."""
    x += -db if b < 0.0 else db
    t = x * x
    s = _fma(x * t, _fma(t, _SN5, _SN3), x)
    c = _fma(_fma(t, _CS6, _CS4), t, 0.5) * t
    return cs + _fma(-s, sn, _fma(-c, cs, _fma(-s, ssn, ccs)))


@nb.njit(cache=True)
def _look_up(a, n, x, k, T):
    """x = the distance of |a| to its table point and T (4, _NB) = the table there, for the first n
    values of a; k (_NB, int32): scratch."""
    for i in range(n):
        u = (abs(a[i]) + _BIG) - _BIG
        x[i] = abs(a[i]) - u
        k[i] = np.int32(128.0 * u if u < 0.855 else 0.0)  # not finite: any table point
    for i in range(0, n, 4):  # up to three more than n: k holds valid rows there too
        _rows4(_TABLE, k, i, T)


_NB = 128  # values per block of sincos (a multiple of 4)


@nb.njit(cache=True)
def sincos(v, s, c):
    """s = sin v, c = cos v for arrays: in blocks, the table look-up in loops of its own between
    loops that the compiler can vectorise."""
    W, T, k = np.empty((10, _NB)), np.empty((4, _NB)), np.zeros(_NB, np.int32)
    a, da, ex, sg, cg = W[0], W[1], W[2], W[3], W[4]
    b, db, S, C, x = W[5], W[6], W[7], W[8], W[9]
    sn, ssn, cs, ccs = T[0], T[1], T[2], T[3]
    for start in range(0, len(v), _NB):
        vb, sb, cb = v[start:start + _NB], s[start:start + _NB], c[start:start + _NB]
        n = len(vb)
        for i in range(n):
            a[i], da[i], ex[i], sg[i], cg[i] = _reduce(vb[i])
        big = between = 0
        for i in range(n):
            av = abs(vb[i])
            big += not av <= _XMAX
            between += (av >= _X1) & (av < _X2)
        _look_up(a, n, x, k, T)
        for i in range(n):
            S[i] = _sin_poly(a[i], da[i], x[i], sn[i], ssn[i], cs[i], ccs[i])
        if between:
            for i in range(n):
                av = abs(vb[i])
                other = (av >= _X1) & (av < _X2)
                b[i] = _HP0 - av if other else a[i]
                db[i] = _HP1 if other else da[i]
            _look_up(b, n, x, k, T)
            for i in range(n):
                C[i] = _cos_poly(b[i], db[i], x[i], sn[i], ssn[i], cs[i], ccs[i])
        else:
            for i in range(n):
                C[i] = _cos_poly(a[i], da[i], x[i], sn[i], ssn[i], cs[i], ccs[i])
        for i in range(n):
            p, q = S[i], C[i]
            sb[i] = sg[i] * (q if ex[i] > 0.5 else p)
            cb[i] = cg[i] * (p if ex[i] > 0.5 else q)
        if big:
            for i in range(n):
                if not abs(vb[i]) <= _XMAX:
                    sb[i], cb[i] = np.sin(vb[i]), np.cos(vb[i])
