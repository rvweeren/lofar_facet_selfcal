"""
Joint TEC + differential Faraday rotation fit on RR and LL (treemf key fr).

Per station p and polarisation (circular basis), with x = nu / nu0 and lambda = c / nu:
    phi_R = a B(x) + b + c x + theta_p(nu),    phi_L = a B(x) + b + c x - theta_p(nu),
    theta_p = RM_p lambda^2,
with B the TEC basis (1 / x, plus eps3 / x^3 with a third-order term) and a = -K_TEC TEC / nu0, as
in fitter.py. The data are RR and LL, each fitted against its own model correlation (RR = I + V,
LL = I - V of the model column; for a Stokes I model RR = LL = I), and the coherence of a node is
the sum over both. RR conj(LL) has the phase 2 (theta_p - theta_q): the RM has the sign of the
treemfphasediff RM, and of a rotationmeasure000 soltab applied by DP3 to linear data.

The RM of station p, relative to the reference antenna, is
  free (mode 'free'):  RM_p = rmcentre_p + r_p, with r_p a free parameter per node (the fourth
                       parameter of a row (a, b, c, r));
  tied (mode 'tied'):  RM_p = kappa_p TEC_p + rmcentre_p, with kappa_p the RM per slant TECU of
                       station p (from the geomagnetic field along its line of sight): the TEC
                       basis becomes B +- eta_p / x^2 per polarisation, eta_p = -kappa_p c^2 /
                       (K_TEC nu0), so the tie adds no parameter (r_p = 0);
rmcentre_p is a fixed RM per antenna: in a tied solve the slow RM (the part of the RM that the
absolute TEC times the difference of kappa between the stations gives, which the interferometer
cannot see) minus an RM already applied to the data.

The coherence and synthesis are small matrix products with complex64 kernels per polarisation,
F = E_R (z_R W_k) + E_L (z_L W_k) and h = sum_k conj(W_k) conj(E^T conj(W)); the refinement is
in float64.
"""
from collections import OrderedDict

import numpy as np
from submods.treemf.fitter import (C_LIGHT, K_TEC, FftFitter, TecKernel, _coh, _synth, basis,
                                   best_local, best_refined, fit_rows, fit_store, grid_kernel,
                                   refine_batch, refine_compiled, soft_weights, top_rows)

KAPPA_PER_NT = -2.62e-6  # RM (rad/m^2) per slant TECU and nT of B parallel (spinifex sign)

_RM_KERNELS = {}


def rm_grid_fit(uR, uL, lam2, rmax=0.5, step=0.002, r0=None, halfwidth=0.05, prec=0.0,
                curv=False):
    """
    argmax_r Re sum_n (uR_n e^{-i r lam2_n} + uL_n e^{+i r lam2_n}) - prec r^2 / 2: a grid over
    +-rmax (or r0 +- halfwidth), then Newton steps. With curv, also the curvature -d^2/dr^2 of the
    first term at r (<= 0: no maximum there).
    """
    if r0 is None:
        key = (rmax, step, lam2.tobytes())
        if key not in _RM_KERNELS:
            if len(_RM_KERNELS) > 16:
                _RM_KERNELS.clear()
            rs_ = np.arange(-rmax, rmax + step / 2, step)
            _RM_KERNELS[key] = (rs_, np.exp(-1j * rs_[:, None] * lam2[None, :]))
        rs, E = _RM_KERNELS[key]
    else:
        # the window around r0: the kernel of the offsets (cached) on the sums turned by r0
        key = ("win", halfwidth, step, lam2.tobytes())
        if key not in _RM_KERNELS:
            if len(_RM_KERNELS) > 16:
                _RM_KERNELS.clear()
            ds_ = np.arange(-halfwidth, halfwidth + step / 2, 2 * step)
            _RM_KERNELS[key] = (ds_, np.exp(-1j * ds_[:, None] * lam2[None, :]))
        ds, E = _RM_KERNELS[key]
        rs = r0 + ds
        e0 = np.exp(-1j * r0 * lam2)
        J = np.real(E @ (uR * e0 + np.conj(uL * np.conj(e0))))
    if r0 is None:
        J = np.real(E @ (uR + np.conj(uL)))  # Re(E uR + conj(E) uL)
    if prec > 0:
        J = J - 0.5 * prec * rs ** 2
    r = float(rs[np.argmax(J)])
    h = 0.0
    for _ in range(20):
        eR, eL = uR * np.exp(-1j * r * lam2), uL * np.exp(1j * r * lam2)
        g = np.sum(lam2 * (np.imag(eR) - np.imag(eL))) - prec * r
        h = -np.sum(lam2 ** 2 * (np.real(eR) + np.real(eL))) - prec
        if h >= 0:
            break
        dr = -g / h
        r += dr
        if abs(dr) < 1e-9:
            break
    return (r, -(h + prec)) if curv else r


def rrll_coherent(zR, zL, lam2, rmax=0.5, step=0.002):
    """
    One coherent sum from RR and LL sums with an unknown Faraday rotation: the RM r and the R - L
    phase psi from the model-free q = zR conj(zL) ~ e^{i (2 r lam2 + psi)} (r on a grid over
    +-rmax maximising |sum q e^{-2 i r lam2}|, so an R - L offset does not bias it), then
    zR e^{-i h} + zL e^{+i h} with h = r lam2 + psi / 2: the Faraday phase taken out of both
    symmetrically, so the common phase (TEC, delay, offset) is unchanged. The pi ambiguity of
    psi / 2 only flips the sign of the sum. Returns (z, r).
    """
    q = zR * np.conj(zL)
    key = ("rrll", rmax, step, lam2.tobytes())
    if key not in _RM_KERNELS:
        if len(_RM_KERNELS) > 16:
            _RM_KERNELS.clear()
        rs_ = np.arange(-rmax, rmax + step / 2, step)
        _RM_KERNELS[key] = (rs_, np.exp(-2j * rs_[:, None] * lam2[None, :]))
    rs, E = _RM_KERNELS[key]
    Q = E @ q
    j = int(np.argmax(np.abs(Q)))
    h = rs[j] * lam2 + 0.5 * np.angle(Q[j])
    return zR * np.exp(-1j * h) + zL * np.exp(1j * h), float(rs[j])


def refine(J, y, w, p0, pen=None, free=None, iters=50):
    """Gauss-Newton refinement of one start row (fitter.refine_batch)."""
    return refine_batch(J, y, w, [p0], pen, free, iters)[0]


# Memory for the per-antenna arrays kept between the fits of a FrFitter (_cached) (MB)
ARRAY_CACHE_MB = 64.0


class FrFitter(FftFitter):
    """
    FftFitter on RR and LL (see the module docstring): parameter rows (a, b, c, r), gains of shape
    (2, nblk) per row (RR, LL). The per-antenna terms (eta of the tie and the RM centre) are set
    per interval with set_fr; mode 'free' or 'tied' with set_mode.
    """
    npar = 4

    def __init__(self, nu, mode="free", rmmax=0.5, rmstep=None, kernel_mb=256.0, **kw):
        """
        Parameters
        ----------
        nu : numpy.ndarray
            Channel (block) frequencies (Hz).
        mode : str
            'free' (an RM per node) or 'tied' (RM = kappa TEC + centre).
        rmmax : float
            Bound of the RM search (rad/m^2): the free RM of a node lies within +-2 rmmax.
        rmstep : float or None
            RM grid step (rad/m^2); default min(0.002, 0.1 / lambda^2 span).
        kernel_mb : float
            Memory for the cached per-antenna TEC kernels of the tie (MB).
        Other keywords as FftFitter (kind is 'tec').
        """
        kw["kind"] = "tec"
        super().__init__(nu, **kw)
        self.lam2 = (C_LIGHT / np.asarray(nu, float)) ** 2
        self.rmmax = float(rmmax)
        span = float(self.lam2.max() - self.lam2.min())
        self.rmstep = float(rmstep) if rmstep else (min(0.002, 0.1 / span) if span > 0 else 0.002)
        self.eta, self.rmc = None, None
        self.kern = OrderedDict()
        self._arrays = {}
        self.live = {0.0}
        self.kmax = max(4, int(kernel_mb * 2 ** 20 / (2 * self.E64.size * 8)))
        self.set_mode(mode)

    def reserve_kernels(self, n, max_mb=1024.0):
        """Room in the kernel cache for n kernel pairs (one per antenna and direction of a tied
        solve), within max_mb."""
        self.kmax = max(self.kmax, min(int(n), int(max_mb * 2 ** 20 / (2 * self.E64.size * 8))))

    @property
    def gshape(self):
        return (2, len(self.x))

    def set_mode(self, mode):
        if mode not in ("free", "tied"):
            raise ValueError(f"FrFitter mode must be 'free' or 'tied', got {mode}")
        self.mode = mode

    def set_c3(self, c3):
        old = self.c3
        super().set_c3(c3)
        if self.c3 != old and hasattr(self, "kern"):
            self.kern = OrderedDict()

    def set_fr(self, eta=None, rmcentre=None):
        """Per-antenna eta of the tie (None: no tie) and RM centre (rad/m^2; None: 0)."""
        self.eta = None if eta is None or not np.any(eta) else np.asarray(eta, float)
        self.rmc = None if rmcentre is None or not np.any(rmcentre) else np.asarray(rmcentre, float)
        self.live = {0.0} if self.eta is None else set(self.eta.tolist()) | {0.0}

    def eta_from_kappa(self, kappa):
        """eta of the tie for kappa (rad/m^2 per TECU)."""
        return -np.asarray(kappa, float) * C_LIGHT ** 2 / (K_TEC * self.nu[0])

    def eta_of(self, a):
        if self.mode != "tied" or self.eta is None or a is None:
            return 0.0
        return float(self.eta[a])

    def rmc_of(self, a):
        return 0.0 if self.rmc is None or a is None else float(self.rmc[a])

    def basis2(self, a):
        """The TEC basis of RR and LL for antenna a (with the tie)."""
        b = basis(self.x, 1, self.eps3)
        e = self.eta_of(a)
        return b + e / self.x ** 2, b - e / self.x ** 2

    def kernels(self, a):
        """
        TEC-grid kernels (E_R, E_L) of antenna a (fitter.TecKernel), cached per eta. The kernels of
        the tie are kept as they are (not as thin factors: there is one pair per antenna and
        interval). When the cache is full, a kernel of an eta no longer set (set_fr) goes first,
        else the most recently used one: the sweeps visit the antennas in a fixed order, so with
        fewer places than antennas a least-recently-used rule would miss on every call.
        """
        e = self.eta_of(a)
        if e in self.kern:
            self.kern.move_to_end(e)
            return self.kern[e]
        if e == 0.0:
            k = (self.K, self.K)
        else:
            bR, bL = self.basis2(a)
            k = (TecKernel(grid_kernel(self.a, bR), np.inf),
                 TecKernel(grid_kernel(self.a, bL), np.inf))
        while len(self.kern) >= self.kmax:
            stale = next((q for q in self.kern if q not in self.live), None)
            self.kern.pop(stale if stale is not None else next(reversed(self.kern)))
        self.kern[e] = k
        return k

    def _cached(self, key, make):
        """The tuple of arrays make() for key (everything they depend on), kept for the next call.
        The sweeps fit the same antennas over and over with the same tie, centres and offsets."""
        v = self._arrays.get(key)
        if v is None:
            v = make()
            if (len(self._arrays) + 1) * sum(q.nbytes for q in v) > ARRAY_CACHE_MB * 2 ** 20:
                self._arrays.clear()
            self._arrays[key] = v
        return v

    def coherence2(self, zR, zL, a, single=False, rows=None):
        """F[i, k]: coherence of both polarisations over the (TEC, delay) grid (single: as the
        single-precision product itself, complex64), for the grid rows `rows` (None: all)."""
        ER, EL = self.kernels(a)
        if EL is ER:
            # no tie: one kernel for both polarisations, so one product of the summed data
            F = _coh(ER, self, zR + zL, rows)
        else:
            F = _coh(ER, self, zR, rows)
            F += _coh(EL, self, zL, rows)
        return F if single else F.astype(complex)

    def synth2(self, Wc, a, rows=None):
        """Adjoint of coherence2: (h_R, h_L) per channel block. Wc: the conjugate weights in
        single precision; rows: the TEC grid rows that it holds (fitter.cell_weights); None:
        all."""
        ER, EL = self.kernels(a)
        hR = _synth(ER, self, Wc, rows)
        hL = hR if EL is ER else _synth(EL, self, Wc, rows)
        return hR, hL

    def coherence(self, z, a=None):
        """Coherence over the (TEC, delay) grid of a node's sums z (2, nblk), demodulated by the
        polarisation phase of its RM centre only (the parameter r is not included; as
        FftFitter.coherence, not by the window centre or the fixed offset). A 1-D z (one
        polarisation, e.g. in fitter.meanfield_update) uses the parent's coherence."""
        if np.ndim(z) == 1:
            return super().coherence(z)
        th = self.rmc_of(a) * self.lam2
        return self.coherence2(z[0] * np.exp(-1j * th), z[1] * np.exp(1j * th), a)

    def stacked(self, z, a=None, rm=0.0):
        """Rows for a joint refinement (directions.joint_refine): z_R and z_L demodulated by the
        polarisation phase (rmcentre + rm) lambda^2, concatenated, with the bases B_R and B_L
        (with the tie) and x per row."""
        th = (self.rmc_of(a) + rm) * self.lam2
        bR, bL = self.basis2(a)
        return (np.concatenate([z[0] * np.exp(-1j * th), z[1] * np.exp(1j * th)]),
                np.concatenate([bR, bL]), np.concatenate([self.x, self.x]))

    def _demod(self, z, a, rm=0.0):
        """z (2, nblk) in the frame of the window centre, the fixed offset and the polarisation
        phase theta = (rmcentre + rm) lambda^2: (z in that frame, theta, cs, b0)."""
        cs, b0, r = self.shift(a), self.offset_of(a), self.rmc_of(a) + rm

        def turn():
            th = r * self.lam2
            pol = np.stack([np.exp(-1j * th), np.exp(1j * th)])
            return (np.exp(-1j * (cs * self.x + b0)), pol) if (cs or b0) else (pol,)

        # with a free RM (rm) the turn is another one at each call
        for f in turn() if rm else self._cached(("turn", cs, b0, r), turn):
            z = z * f
        return z, r * self.lam2, cs, b0

    def rm_start(self, z, a):
        """Free RM of a node (relative to its centre) from the model-free phase difference of its
        coherent sums, z_R conj(z_L) ~ e^{2 i theta}."""
        q = z[0] * np.conj(z[1])
        return rm_grid_fit(q, np.zeros_like(q), 2 * self.lam2, self.rmmax, self.rmstep) - self.rmc_of(a)

    def _key(self, a, cs, b0, prior):
        """What the state of a node between its fits (fitter.fit_rows, mf_rows) depends on."""
        return (self.c3, self.eta_of(a), cs, b0, id(prior))

    def meanfield(self, z, sig2, T, a=None, prior=None, st=None):
        """Posterior-mean gains (2, nblk) of a node (fitter.meanfield_update for both
        polarisations; in mode 'free' at the RM of rm_start)."""
        rm = self.rm_start(z, a) if self.mode == "free" else 0.0
        zd, th, cs, b0 = self._demod(z, a, rm)
        lp = None if prior is None else prior.lp(a, self.tecs, self.taus, self.centre_of(a))
        rows, Wc = soft_weights(st, zd, sig2 * T, lp, self._key(a, cs, b0, prior),
                                lambda r: self.coherence2(zd[0], zd[1], a, True, r), len(self.a),
                                None if self.fit_offset else self.cks)
        hR, hL = self.synth2(Wc, a, rows)
        com = np.exp(1j * (cs * self.x + b0)) if (cs or b0) else 1.0
        return np.stack([hR * np.exp(1j * th), hL * np.exp(-1j * th)]) * com

    def _design(self, a, with_rm):
        """The design matrix J (2 nblk, 3 or 4) of (a, b, c), or with_rm (a, b, c, r), for antenna a
        (the RR blocks, then the LL blocks), and its transpose, both C-contiguous."""
        def make():
            bR, bL = self.basis2(a)
            X = np.concatenate([self.x, self.x])
            cols = [np.concatenate([bR, bL]), np.ones_like(X), X]
            if with_rm:
                cols.append(np.concatenate([self.lam2, -self.lam2]))
            return np.column_stack(cols), np.stack(cols)

        return self._cached(("design", self.eta_of(a), self.eps3, with_rm), make)

    def _fit3(self, z, a, rm, prior, st=None):
        """Best (a, b, c) with the polarisation phase (rmcentre + rm) lambda^2 fixed: the global
        search over the (TEC, delay) grid and refinement of the best candidates, as
        FftFitter.fit."""
        zd, _, cs, b0 = self._demod(z, a, rm)
        key, rows = self._key(a, cs, b0, prior), None
        if st is not None:
            rows = fit_rows(st, zd, key, self.topk)
        F = self.coherence2(zd[0], zd[1], a, True, rows)
        S = np.abs(F) if self.fit_offset else np.real(F * np.exp(-1j * self.cks)[None, :])
        pen = None
        if prior is not None:
            lp = prior.lp(a, self.tecs, self.taus, self.centre_of(a))
            S = S + prior.sig2 * (lp if rows is None else lp[rows])
            pen = prior.penalty(a)
            pen[0][2] -= cs
        sbest = S.max(axis=1).astype(float)
        if st is not None and rows is None:
            fit_store(st, zd, sbest, key, self.topk)
        starts = []
        for i in top_rows(sbest, self.topk):
            k = int(np.argmax(S[i]))
            c = self.cks[k]
            starts.append([self.a[i if rows is None else rows[i]],
                           np.angle(complex(F[i, k])) - c if self.fit_offset else 0.0, c])
        J, JT = self._design(a, False)
        best = best_refined(J, JT, np.angle(zd).ravel(), np.abs(zd).ravel(), starts, pen, self.free,
                            self.a_bound, self.c_bound)
        best[2] += cs
        best[1] += b0
        return best

    def fit(self, z, a=None, prior=None, p0=None, st=None):
        """
        Best (a, b, c, r) for coherent sums z (2, nblk); None without data. Mode 'tied': r = 0.
        Mode 'free': the RM starts from p0 (the node's current parameters) or from rm_start, and
        alternates with the (a, b, c) search, then all four are refined together.
        """
        if not np.any(np.abs(z) > 0):
            return None
        if self.mode == "tied":
            p = self._fit3(z, a, 0.0, prior, st)
            return None if p is None else np.append(p, 0.0)
        if p0 is not None and len(p0) > 3 and p0[3] != 0:
            rm = float(p0[3])
        else:
            rm = self.rm_start(z, a)
        p = None
        for _ in range(3):
            p = self._fit3(z, a, rm, prior, st)
            if p is None:
                return None
            g = self.gains(np.append(p, 0.0)[None, :], [a])[0]
            rm = rm_grid_fit(z[0] * np.conj(g[0]), z[1] * np.conj(g[1]), self.lam2, self.rmmax,
                             self.rmstep, r0=rm)
        # (a, b, c, r) together, in the frame of the window centre and the fixed offset
        zd, _, cs, b0 = self._demod(z, a, 0.0)
        J, _ = self._design(a, True)
        y, w = np.angle(zd).ravel(), np.abs(zd).ravel()
        pen = None
        if prior is not None:
            pen = prior.penalty(a)
            pen[0][2] -= cs
        q = refine(J, y, w, [p[0], p[1] - b0, p[2] - cs, rm], pen, tuple(self.free) + (True,))
        if abs(q[0]) <= self.a_bound and abs(q[2]) <= self.c_bound and abs(q[3]) <= 2 * self.rmmax:
            p, rm = np.array([q[0], q[1] + b0, q[2] + cs]), q[3]
        return np.append(p, rm)

    def refine_local(self, z, a=None, prior=None, p0=None):
        """
        Best (a, b, c, r) near p0 for coherent sums z (2, nblk), without the grid searches (as
        FftFitter.refine_local); mode 'tied': r = 0, mode 'free': r refined with (a, b, c).
        None without data.
        """
        if p0 is None:
            return self.fit(z, a, prior)
        if not np.any(np.abs(z) > 0):
            return None
        tied = self.mode == "tied"
        zd, _, cs, b0 = self._demod(z, a, 0.0)
        J, _ = self._design(a, not tied)
        y, w = np.angle(zd).ravel(), np.abs(zd).ravel()
        pen = None
        if prior is not None:
            pen = prior.penalty(a)
            pen[0][2] -= cs
        start = [float(p0[0]), float(p0[1]) - b0, float(p0[2]) - cs]
        if tied:
            q = best_local(J, y, w, start, pen, self.free, self.a_bound, self.c_bound)
            return np.array([q[0], q[1] + b0, q[2] + cs, 0.0])
        r0 = float(p0[3]) if len(p0) > 3 else 0.0
        q = refine(J, y, w, start + [r0], pen, tuple(self.free) + (True,))
        if not (abs(q[0]) <= self.a_bound and abs(q[2]) <= self.c_bound and abs(q[3]) <= 2 * self.rmmax):
            q = np.array(start + [r0])
        return np.array([q[0], q[1] + b0, q[2] + cs, q[3]])

    def _rows(self, params, ants):
        P = np.atleast_2d(np.asarray(params, float))
        if P.shape[1] < 4:
            P = np.column_stack([P, np.zeros((len(P), 4 - P.shape[1]))])
        ants = [None] * len(P) if ants is None else list(ants)
        e = np.array([self.eta_of(a) for a in ants])
        rc = np.array([self.rmc_of(a) for a in ants])
        return P, e, rc

    def phase(self, params, nu, ants=None):
        """Model phase (nrow, 2, nfreq) of parameter rows at frequencies nu (Hz): RR, LL."""
        P, e, rc = self._rows(params, ants)
        nu = np.asarray(nu, float)
        x = nu / self.nu[0]
        lam2 = (C_LIGHT / nu) ** 2
        base = P[:, 0:1] * basis(x, 1, self.eps3)[None, :] + P[:, 1:2] + P[:, 2:3] * x[None, :]
        pol = P[:, 0:1] * e[:, None] / x[None, :] ** 2 + (rc + P[:, 3])[:, None] * lam2[None, :]
        return np.stack([base + pol, base - pol], axis=1)

    def gains(self, params, ants=None):
        """Unit-modulus gains (nrow, 2, nblk) of parameter rows (a, b, c, r) for antennas ants."""
        nbm = refine_compiled()
        if not nbm:
            return np.exp(1j * self.phase(params, self.nu, ants))
        P, e, rc = self._rows(params, ants)
        out = np.empty((len(P),) + self.gshape, complex)
        B, x2 = self._cached(("basis", self.eps3), lambda: (basis(self.x, 1, self.eps3), self.x ** 2))
        nbm.pol_gains(np.ascontiguousarray(P), e, rc + P[:, 3], B, self.x, x2, self.lam2, out)
        return out

    def physical(self, params):
        """(a, b, c, ...) rows -> TEC [TECU], offset [rad], delay [s]."""
        return super().physical(np.atleast_2d(params)[:, :3])

    def rm_of(self, params, ants=None):
        """Total RM (rad/m^2) of each row: rmcentre + r, plus kappa TEC in mode 'tied'."""
        P, e, rc = self._rows(params, ants)
        return rc + P[:, 3] + P[:, 0] * e * self.nu[0] ** 2 / C_LIGHT ** 2

    def slow_sums(self, z, params, a, keep=0.0):
        """
        Per-polarisation residual sums of a node without the slow RM, for the slow-RM update:
        u = z conj(g) with g the node's gains with the RM centre of antenna a replaced by `keep`
        (the centre without the slow RM: minus the applied RM, plus a fixed slow-RM centre), so
        that the slow RM S maximises Re sum (u_R e^{-i S lambda^2} + u_L e^{+i S lambda^2}).
        """
        P, _, _ = self._rows(params, [a])
        P = P[:1].copy()
        P[0, 3] += keep - self.rmc_of(a)  # the gains use rmcentre + r
        g = self.gains(P, [a])[0]
        return z[0] * np.conj(g[0]), z[1] * np.conj(g[1])


def slow_rm_blocks(sums, block_of, refs, nant, lam2, rmax=0.5, step=0.002, S_cur=None, prec=0.0,
                   sig2=None):
    """
    Slow RM per block and antenna from the per-interval residual sums.

    Per antenna a, m_a maximises Re sum over the block's intervals (u_R e^{-i S lambda^2} +
    u_L e^{+i S lambda^2}), with u the sums of FrFitter.slow_sums: the antenna's own slow RM is
    removed, its partners keep the slow RM s they were solved with. So m_a is biased by the
    partners' errors: for small errors e = S - s,
        m_a - s_a = e_a - sum_q P_aq e_q,   P_aq = h_aq / sum_q h_aq,
    with h_aq the curvature weight of the baselines between a and q (sum lambda^4 |Y|). Taking
    m_a alone (a Jacobi step) shrinks the error only by a factor of about (1 - P_a,ref) per pass,
    which is close to 1 for many stations; the joint step solves (I - P) e = m - s instead (the
    reference row and column removed, e_ref = 0).

    Parameters
    ----------
    sums : list
        Per interval None or (uR, uL, W): uR, uL (nant, nblk) (zeros where an antenna has no data),
        W (nant, nant) the curvature weights h_aq of the interval.
    block_of : numpy.ndarray
        Block index per interval.
    refs : numpy.ndarray
        Reference antenna per interval (-1 without data). Only the intervals with the block's most
        common reference enter its estimate (sums relative to another reference cannot be added).
    nant : int
        Number of antennas.
    lam2 : numpy.ndarray
        lambda^2 (m^2) of the channel blocks.
    rmax, step : float
        RM grid (rad/m^2).
    S_cur : numpy.ndarray or None
        (nblock, nant) slow RM the intervals were solved with, relative to the block reference
        (None: zeros).
    prec : float
        Precision 1 / sigma^2 (m^4 / rad^2) of a Gaussian prior on the slow RM of each antenna
        relative to the reference, centred on zero (0: none). The sums of interval i are then
        divided by its noise variance sig2[i], so that they are log likelihoods (fitter.py).
    sig2 : list or None
        Noise variance per interval (needed with prec > 0).

    Returns
    -------
    numpy.ndarray, numpy.ndarray
        S (nblock, nant) relative to the block reference, and that reference per block (-1 none).
    """
    nblock = int(np.max(block_of)) + 1
    S = np.zeros((nblock, nant)) if S_cur is None else np.array(S_cur, float)
    bref = np.full(nblock, -1)
    for b in range(nblock):
        ints = [i for i in np.flatnonzero(block_of == b) if refs[i] >= 0 and sums[i] is not None]
        if not ints:
            continue
        vals, cnt = np.unique([refs[i] for i in ints], return_counts=True)
        ref = int(vals[np.argmax(cnt)])
        bref[b] = ref
        sel = [i for i in ints if refs[i] == ref]
        sc = {i: (1.0 / sig2[i] if prec > 0 else 1.0) for i in sel}
        S[b] = joint_rm_step(sum(sc[i] * sums[i][0] for i in sel), sum(sc[i] * sums[i][1] for i in sel),
                             sum(sc[i] * sums[i][2] for i in sel), S[b] - S[b, ref], ref, lam2, rmax,
                             step, prec)
    return S, bref


def joint_rm_step(uR, uL, W, s, ref, lam2, rmax=0.5, step=0.002, prec=0.0):
    """
    New per-antenna RM centre from residual sums without the antennas' own centres (see
    slow_rm_blocks): m_a per antenna, then the joint step e = (I - P)^-1 (m - s).

    With a Gaussian prior of precision prec around zero (sums in log-likelihood units): m_a is the
    maximum of the likelihood nearest to the maximum of the posterior (the prior selects the
    peak), H_a the likelihood curvature there, and the joint step solves
    (I - P + D) e = (m - s) - D s with D = diag(prec / H_a): for one antenna without partners the
    new centre is H m / (H + prec). An antenna without a likelihood maximum moves to zero.

    Parameters
    ----------
    uR, uL : numpy.ndarray
        (nant, nblk) residual sums per antenna (FrFitter.slow_sums, summed).
    W : numpy.ndarray
        (nant, nant) curvature weights of the baselines between the antennas.
    s : numpy.ndarray
        Current centres (nant) relative to ref.
    ref : int
        Reference antenna (centre 0).
    lam2, rmax, step, prec
        As slow_rm_blocks.

    Returns
    -------
    numpy.ndarray
        New centres (nant), relative to ref; unchanged for antennas without data.
    """
    nant = len(s)
    out = np.array(s, float)
    act = [a for a in range(nant) if a != ref and np.any(np.abs(uR[a]) + np.abs(uL[a]) > 0)
           and W[a].sum() > 0]
    if act and prec > 0:
        m, D = np.zeros(len(act)), np.zeros(len(act))
        for k, a in enumerate(act):
            mp = rm_grid_fit(uR[a], uL[a], lam2, rmax, step, prec=prec)
            m[k], H = rm_grid_fit(uR[a], uL[a], lam2, rmax, step, r0=mp, halfwidth=step, curv=True)
            if not (H > 0 and np.isfinite(m[k])):
                m[k], H = 0.0, prec * 1e6
            D[k] = prec / H
        delta = m - s[act]
        P = W[act][:, act] / W[act].sum(axis=1)[:, None]
        try:
            e = np.linalg.solve(np.eye(len(act)) - P + np.diag(D), delta - D * s[act])
        except np.linalg.LinAlgError:
            e = (delta - D * s[act]) / (1 + D)
        if not np.all(np.isfinite(e)):
            e = (delta - D * s[act]) / (1 + D)
        out[act] = out[act] + e
    elif act:
        delta = np.array([rm_grid_fit(uR[a], uL[a], lam2, rmax, step) - s[a] for a in act])
        P = W[act][:, act] / W[act].sum(axis=1)[:, None]
        try:
            e = np.linalg.solve(np.eye(len(act)) - P, delta)
        except np.linalg.LinAlgError:
            e = delta
        if not np.all(np.isfinite(e)):
            e = delta
        out[act] = out[act] + e
    out[ref] = 0.0
    return out


def kappa_profile(prob, params0, fitter, sig2, prior, ref_nodes, set_terms, fgrid, k0, cgrid=None,
                  j0=0, local=False):
    """
    Log likelihood of one interval over the grid of the kappa factor f (fr_kappa=auto), or over
    C3 and f (2-D, with cgrid): hard sweeps (with the priors) at each grid value, continued from
    the solution at its neighbour; the objective without the prior penalties, as the C3 profile.

    Parameters
    ----------
    prob, params0, fitter, sig2, prior, ref_nodes
        The interval's node problem, its solution at fgrid[k0] (and cgrid[j0]), the FrFitter in
        mode 'tied', the noise variance, the prior and the reference nodes.
    set_terms : callable
        set_terms(f) sets the tie and the RM centre of factor f on the fitter.
    fgrid : numpy.ndarray
        Factor grid.
    k0 : int
        Grid index the continuation along f starts from.
    cgrid : numpy.ndarray or None
        C3 grid (Hz^2): along C3 at fgrid[k0] (up from j0, then down), then along f at each C3.
    local : bool
        The sweeps along f refine each node from its solution at the neighbouring grid value
        without the grid search (solver.converge with local). The first sweep at a new C3
        has the grid search: refinements alone favour the C3 they start from.

    Returns
    -------
    numpy.ndarray
        (nc, nf) log likelihood (up to a constant); nc = 1 without cgrid. The fitter is left at
        fgrid[k0] with its C3.
    """
    from submods.treemf.solver import array_objective, converge
    ref_set = set(ref_nodes)
    c30 = fitter.c3
    cg = [c30] if cgrid is None else list(cgrid)
    prof = np.full((len(cg), len(fgrid)), np.nan)
    for cseq in (range(j0, len(cg)), range(j0 - 1, -1, -1)):
        pc = params0
        for j in cseq:
            fitter.set_c3(cg[j])
            set_terms(fgrid[k0])
            pc, _ = converge(prob, pc, ref_set, fitter, prior, local=local,
                             nsearch=0 if cgrid is None else 1)
            for fseq in (range(k0, len(fgrid)), range(k0 - 1, -1, -1)):
                pf = pc
                for k in fseq:
                    set_terms(fgrid[k])
                    pf, _ = converge(prob, pf, ref_set, fitter, prior, local=local)
                    prof[j, k] = array_objective(prob, pf, fitter, None, ref_nodes) / sig2
    fitter.set_c3(c30)
    set_terms(fgrid[k0])
    return prof


def kappa_profile_dd(s, set_factor, fgrid, k0, sig2):
    """
    Log likelihood of one interval with several directions over the kappa-factor grid: at each
    grid value one later pass over all directions (directions.DDSolve.warm), continued from the
    solution at its neighbour (up from k0, then down); the objective is DDSolve.objective.
    set_factor(f) sets the factor used by the per-direction terms (None: back to the current
    one). Returns (nf,); the solve is restored.
    """
    snap = s.snapshot()
    prof = np.full(len(fgrid), np.nan)
    for fseq in (range(k0, len(fgrid)), range(k0 - 1, -1, -1)):
        s.restore(snap)
        for k in fseq:
            set_factor(fgrid[k])
            s.warm(sig2=sig2)
            prof[k] = s.objective(sig2)
    s.restore(snap)
    set_factor(None)
    s.finish()
    return prof


def factor_select(bprof, fgrid, sigma):
    """
    Kappa factor per block: the maximum of the block log likelihood plus a Gaussian prior around 1
    (width sigma; None: flat), refined by a parabola through the grid maximum and its neighbours.
    bprof (nblock, nf), NaN outside a profile window; a block without data (all zeros or NaN) gets
    1. Returns the factors and
    the ranges (lo, hi) where the block posterior is within 0.5 of its peak (interpolated between
    the grid points, or from the parabola when that range is narrower than a grid step).
    """
    nb = len(bprof)
    f = np.ones(nb)
    lo, hi = np.full(nb, np.nan), np.full(nb, np.nan)
    lp = np.zeros(len(fgrid)) if not sigma else -0.5 * ((fgrid - 1.0) / sigma) ** 2
    for b in range(nb):
        fin = np.isfinite(bprof[b])
        if not np.any(fin) or not np.any(bprof[b][fin]):
            continue
        post = np.where(fin, bprof[b] + lp, -np.inf)  # NaN: outside a profile window
        k = int(np.argmax(post))
        f[b] = fgrid[k]
        lo[b], hi[b] = _crossings(post, fgrid, k, post[k] - 0.5)
        if 0 < k < len(fgrid) - 1:
            y0, y1, y2 = post[k - 1], post[k], post[k + 1]
            den = y0 - 2 * y1 + y2
            if np.isfinite(den) and den < 0:  # not at a window edge
                h = fgrid[1] - fgrid[0]
                f[b] = fgrid[k] + 0.5 * (y0 - y2) / den * h
                if lo[b] >= fgrid[k - 1] and hi[b] <= fgrid[k + 1]:
                    # narrower than the grid: the width of the parabola (curvature den / h^2)
                    w = np.sqrt(-h ** 2 / den)
                    lo[b], hi[b] = f[b] - w, f[b] + w
    return f, lo, hi


def _crossings(y, x, k, level):
    """Where y falls below level left and right of its maximum at index k (linear interpolation
    between the grid points; the grid edge when it does not)."""
    out = []
    for step in (-1, 1):
        j = k
        while 0 <= j + step < len(y) and y[j + step] >= level:
            j += step
        if 0 <= j + step < len(y):
            t = (y[j] - level) / (y[j] - y[j + step])
            out.append(x[j] + t * (x[j + step] - x[j]))
        else:
            out.append(x[j])
    return out[0], out[1]


def spinifex_kappa(positions, used, times, radec, ionex_dir="./IONEXdata/", prefix="uqr",
                   server=None, height_km=None, log=print):
    """
    kappa (rad/m^2 per slant TECU), slant TEC (TECU) and RM (rad/m^2) per time and antenna towards
    radec from spinifex (IONEX map, ppigrf field), NaN for the antennas not in `used`.
    kappa = -2.62e-6 B_parallel[nT] at each station's pierce point; RM = kappa * slant TEC.

    Parameters
    ----------
    positions : numpy.ndarray
        ITRF positions (m) of all antennas.
    used : sequence of int
        Antennas to compute.
    times : numpy.ndarray
        Times (MJD seconds).
    radec : (float, float)
        Direction (rad).
    ionex_dir, prefix, server, height_km
        spinifex IONEX options (output_directory, prefix, server, single-layer height).
    """
    import astropy.units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    from spinifex.get_rm import get_rm_from_skycoord
    nant = len(positions)
    kap = np.full((len(times), nant), np.nan)
    stec = np.full((len(times), nant), np.nan)
    rmv = np.full((len(times), nant), np.nan)
    tt = Time(np.asarray(times, float) / 86400.0, format="mjd", scale="utc")
    src = SkyCoord(radec[0] * u.rad, radec[1] * u.rad)
    kw = dict(iono_model_name="ionex", prefix=prefix, output_directory=ionex_dir)
    if server:
        kw["server"] = server
    if height_km:
        kw["height"] = float(height_km) * u.km
    for a in used:
        loc = EarthLocation.from_geocentric(*positions[a], unit=u.m)
        res = get_rm_from_skycoord(loc=loc, times=tt, source=src, **kw)
        r = np.asarray(res.rm, float).reshape(len(times), -1)[:, 0]
        bpar = np.asarray(res.b_parallel, float).reshape(len(times), -1)[:, 0]
        kap[:, a] = KAPPA_PER_NT * bpar
        rmv[:, a] = r
        with np.errstate(divide="ignore", invalid="ignore"):
            stec[:, a] = r / kap[:, a]
    return kap, stec, rmv


def applied_solve_rm(kap_d, stec_d, k0, s0, tec0, ref):
    """
    RM (rad/m^2 per antenna, relative to ref) that a tie on data corrected by an earlier tied solve
    must add to kappa_d * TEC (the residual TEC it fits) to give the residual rotation in direction
    d. The earlier solve, towards its own direction 0, applied kappa_0 TEC_0 + term 2_0 (+ its slow
    RM); the rotation of direction d with the same TEC_0 is kappa_d TEC_0 + term 2_d. So the tie
    misses (kappa_d - kappa_0) TEC_0 + term 2_d - term 2_0, with term 2 = (kappa_p - kappa_ref) STEC_ref
    of each direction:

        (kap_d - k0) (tec0 - tec0[ref]) + (kap_d - kap_d[ref]) stec_d[ref] - (k0 - k0[ref]) s0[ref]

    kap_d, stec_d: kappa (rad/m^2 per TECU) and slant TEC (TECU) towards direction d; k0, s0: those
    of the earlier solve towards its direction; tec0: its TEC (TECU; any reference, it is
    re-referenced to ref here). All per antenna; NaN counts as 0.
    """
    kap_d, stec_d, k0, s0, tec0 = (np.nan_to_num(np.asarray(v, float)) for v in (kap_d, stec_d, k0, s0, tec0))
    return ((kap_d - k0) * (tec0 - tec0[ref]) + (kap_d - kap_d[ref]) * stec_d[ref]
            - (k0 - k0[ref]) * s0[ref])


def interval_means(slot_times, ts, v, solint):
    """v on times ts (NaN: no value) interpolated to slot_times (MJD s) and averaged over each
    solution interval of solint slots; NaN when v has no value at all."""
    ok = np.isfinite(v)
    if not ok.any():
        return np.full(-(-len(slot_times) // solint), np.nan)
    x = np.interp(slot_times, ts[ok], v[ok])
    return np.array([x[i:i + solint].mean() for i in range(0, len(slot_times), solint)])


def applied_solve_kappa_factor(fn, tmid, log=print):
    """
    For an fr_appliedsolve .terms.h5 or .split.h5, whose kappa is recomputed with spinifex: the
    factor of the earlier solve on the spinifex kappa (the fitted factor of fr_kappa=auto times
    fr_kappafactor) at this solve's interval centres tmid (nearest interval of the earlier solve),
    from its table sol000/treemf_kappa. Factor 1 for a file without the table (older files) and
    for an earlier solve whose kappa did not come from spinifex (with a warning; its .fr.npz holds
    the kappa it used).
    """
    from submods.treemf.h5out import read_kappa_table
    ones = np.ones(len(tmid))
    rec = read_kappa_table(fn)
    if rec is None:
        log(f"{fn}: no kappa table (sol000/treemf_kappa): kappa factor 1 assumed, which is right if "
            f"the earlier solve used fr_kappa=spinifex without a factor")
        return ones
    if rec["source"] != "spinifex":
        log(f"WARNING: {fn}: the earlier solve took kappa from {rec['source']}, not from spinifex: the "
            f"spinifex kappa recomputed towards its direction is not the kappa it applied; give its "
            f".fr.npz instead")
        return ones
    if len(rec["time"]) == 0:
        return ones
    tmid = np.asarray(tmid, float)
    idx = np.abs(tmid[:, None] - rec["time"][None, :]).argmin(axis=1)
    f = rec["factor"][idx]
    step = np.median(np.diff(rec["time"])) if len(rec["time"]) > 1 else 0.0
    outside = (tmid < rec["time"][0] - step) | (tmid > rec["time"][-1] + step)
    if outside.any():
        log(f"WARNING: {fn}: {int(outside.sum())} of {len(tmid)} intervals lie outside the time range of "
            f"the earlier solve's kappa table; the nearest factor is used")
    log(f"{fn}: kappa factor of the earlier solve ({'fitted, ' if rec['auto'] else ''}from "
        f"sol000/treemf_kappa): median {np.median(f):.3f}, range {f.min():.3f}-{f.max():.3f}")
    return f


def read_applied_solve(fn, names, slot_times, solint, tmid, log=print):
    """
    An earlier direction-independent tied solve whose corrections are in the data, for
    applied_solve_rm, on the solution intervals of this solve (nint = len(tmid), solint slots each).

    - An h5parm with a tec000 soltab (time, ant[, dir]) and one source direction, such as the
      <h5parm>.terms.h5 of a tied treemf solve or the <h5parm>.split.h5 of a solve with
      clocksplit: its TEC, averaged over the slot_times of
      each interval; kappa and slant TEC are not in it and come back as None, to be recomputed
      with spinifex towards the returned direction.
    - The <h5parm>.fr.npz of a fr=tied solve: its TEC (per time slot), kappa (times the solve's
      kappa factor) and slant TEC, at the interval centres tmid; no direction needed.

    Solutions with weight 0 are left out and interpolated over. Returns (k0, s0, tec0, direction):
    k0, s0, tec0 (nint, nant) in the antenna order of names (NaN for antennas the earlier solve
    does not have, with a warning; k0 and s0 None for an h5parm), direction (ra, dec) in rad or None.
    """
    nint = len(tmid)
    k0 = s0 = direction = None
    if fn.endswith(".npz"):
        z = np.load(fn)
        if "mode" in z.files and str(z["mode"]) != "tied":
            raise ValueError(f"{fn}: needs the .fr.npz of a fr=tied solve, got mode {z['mode']}")
        for k in ("times", "ant", "tec", "weight", "kappa", "stec", "interval_time"):
            if k not in z.files:
                raise ValueError(f"{fn}: no '{k}' (needs the .fr.npz of a fr=tied solve)")
        kap, stec, tec, w = z["kappa"], z["stec"], z["tec"], z["weight"]
        if kap.ndim != 2 or tec.ndim != 2:
            raise ValueError(f"{fn}: needs a solve with one direction")
        if stec.ndim != 2:
            raise ValueError(f"{fn}: no slant TEC (the earlier solve had no spinifex term 2); give its "
                             f".terms.h5, for which kappa and slant TEC are recomputed with spinifex")
        if "kappa_factor" in z.files and len(z["kappa_factor"]) == len(kap):
            kap = kap * np.asarray(z["kappa_factor"], float)[:, None]
        hn = [str(n) for n in z["ant"]]
        ti, ts = np.asarray(z["interval_time"], float), np.asarray(z["times"], float)
        tec = np.where(w > 0, tec, np.nan)
        k0, s0 = (np.full((nint, len(names)), np.nan) for _ in range(2))
    else:
        import h5py
        with h5py.File(fn, "r") as f:
            ss = f[sorted(f.keys())[0]]
            if "tec000" not in ss:
                raise ValueError(f"{fn}: no tec000 soltab (give the .terms.h5 or .fr.npz of a tied treemf "
                                 f"solve, or the .split.h5 of a solve with clocksplit)")
            st = ss["tec000"]
            axes = st["val"].attrs["AXES"]
            axes = (axes.decode() if isinstance(axes, bytes) else str(axes)).split(",")
            v = st["val"][()]
            w = st["weight"][()] if "weight" in st else np.ones_like(v)
            if "dir" in axes:
                if v.shape[axes.index("dir")] != 1:
                    raise ValueError(f"{fn}: needs a solve with one direction")
            for ax in [x for x in axes if x not in ("time", "ant")]:
                v, w = np.take(v, 0, axis=axes.index(ax)), np.take(w, 0, axis=axes.index(ax))
                axes.remove(ax)
            v = np.moveaxis(v, [axes.index("time"), axes.index("ant")], [0, 1])
            w = np.moveaxis(w, [axes.index("time"), axes.index("ant")], [0, 1])
            tec = np.where(w > 0, v, np.nan)
            ts = np.asarray(st["time"][()], float)
            hn = [n.decode() if isinstance(n, bytes) else str(n) for n in st["ant"][()]]
            src = ss["source"][()]
            if len(src) != 1:
                raise ValueError(f"{fn}: needs a solve with one direction, the source table has {len(src)}")
            direction = tuple(float(x) for x in np.asarray(src[0]["dir"]).ravel()[:2])
    tec0 = np.full((nint, len(names)), np.nan)
    missing = [n for n in names if n not in hn]
    if missing:
        log(f"WARNING: {fn}: {len(missing)} antennas not in the earlier solve ({', '.join(missing[:5])}"
            f"{', ...' if len(missing) > 5 else ''}); its correction there taken as 0")
    for a, n in enumerate(names):
        if n not in hn:
            continue
        j = hn.index(n)
        tec0[:, a] = interval_means(slot_times, ts, tec[:, j], solint)[:nint]
        if k0 is not None:
            if np.all(np.isfinite(kap[:, j])):
                k0[:, a] = np.interp(tmid, ti, kap[:, j])
            if np.all(np.isfinite(stec[:, j])):
                s0[:, a] = np.interp(tmid, ti, stec[:, j])
    return k0, s0, tec0, direction


def read_applied_rm(h5parms, names, times, log=print):
    """
    RM already applied to the data (rad/m^2), per time and antenna (MS order): the sum of the
    rotationmeasure soltabs of the h5parms, linearly interpolated in time (the end values outside),
    first direction and frequency. Antennas not in an h5parm get 0 from it (with a warning).
    """
    import h5py
    out = np.zeros((len(times), len(names)))
    for fn in h5parms:
        with h5py.File(fn, "r") as f:
            st = None
            for ssname in f:
                for tname in f[ssname]:
                    if tname.startswith("rotationmeasure") and isinstance(f[ssname][tname], h5py.Group):
                        st = f[ssname][tname]
                        break
                if st is not None:
                    break
            if st is None:
                raise ValueError(f"{fn} has no rotationmeasure soltab")
            ds = st["val"]
            axes = ds.attrs["AXES"]
            axes = (axes.decode() if isinstance(axes, bytes) else str(axes)).split(",")
            v = ds[()]
            for ax in [x for x in axes if x not in ("time", "ant")]:
                v = np.take(v, 0, axis=axes.index(ax))
                axes.remove(ax)
            v = np.moveaxis(v, [axes.index("time"), axes.index("ant")], [0, 1])
            ht = st["time"][:]
            hn = [n.decode() if isinstance(n, bytes) else str(n) for n in st["ant"][:]]
        missing = [n for n in names if n not in hn]
        if missing:
            log(f"WARNING: {fn}: no applied RM for {len(missing)} antennas ({', '.join(missing[:5])}"
                f"{', ...' if len(missing) > 5 else ''}); 0 assumed")
        o = np.argsort(ht)
        for j, n in enumerate(hn):
            if n in names:
                out[:, names.index(n)] += np.interp(times, ht[o], v[o, j])
    return out
