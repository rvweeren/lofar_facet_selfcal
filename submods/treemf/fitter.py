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


def refine_batch(J, y, w, P0, pen=None, free=None, iters=50):
    """
    Gauss-Newton on sum w (1 - cos(y - J p)) in its sin/cos (IRLS) form, for several start rows
    at once on the same data (the candidates of a node): every row is updated until its step is
    below 1e-10 and then left as it is, or for iters iterations, as when refined one at a time.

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

    Returns
    -------
    numpy.ndarray
        The refined rows (k, n).
    """
    P = np.array(P0, float, ndmin=2)
    k, n = P.shape
    fr = np.ones(n, bool) if free is None else np.asarray(free, bool)
    pm, pp = np.zeros(n), np.zeros(n)
    if pen is not None:
        m = min(n, len(pen[0]))
        pm[:m], pp[:m] = pen[0][:m], pen[1][:m]
    Jf, pm, pp = J[:, fr], pm[fr], pp[fr]
    D = np.diag(pp)
    act = np.arange(k)
    for _ in range(iters):
        Pa = P[act]
        r = y[None, :] - Pa @ J.T
        g = (w * np.sin(r)) @ Jf - pp * (Pa[:, fr] - pm)
        cw = w * np.maximum(np.cos(r), 0.05)
        H = np.matmul(np.swapaxes(Jf[None, :, :] * cw[:, :, None], 1, 2), Jf) + D
        try:
            step = np.linalg.solve(H, g[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:  # fewer channels with data than free parameters
            step = np.array([np.linalg.lstsq(h, gg, rcond=None)[0] for h, gg in zip(H, g)])
        sub = P[act]
        sub[:, fr] += step
        P[act] = sub
        act = act[np.max(np.abs(step), axis=1) >= 1e-10]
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
        self.set_c3(c3)
        fr = np.fft.fftfreq(self.nfft, d=self.dnu)
        k = np.flatnonzero(np.abs(fr) <= delay_max)
        if len(k) == 0:
            k = np.array([0])
        # the allowed FFT bins as a matrix product: the same values as the FFT, far fewer cells
        self.Wk = np.exp(-2j * np.pi * np.outer(self.chan, k) / self.nfft)
        self.taus = fr[k]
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
        if self.eps3:
            self.E = np.exp(-1j * self.a[:, None] * basis(self.x, self.p, self.eps3)[None, :])
        else:
            self.E = np.exp(-1j * self.a[:, None] / self.x[None, :] ** self.p)
        # the grid search in single precision (relative error ~1e-6; the refinement is double)
        self.E64 = self.E.astype(np.complex64)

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
        return (self.E64 @ (z[:, None] * self.Wk).astype(np.complex64)).astype(complex)

    def stacked(self, z, a=None):
        """
        A node's coherent sum as rows for a joint refinement (directions.joint_refine): (z, B, x),
        z on the channel blocks, B the first term's basis and x = nu / nu0 per row.
        """
        return z, (basis(self.x, self.p, self.eps3) if self.eps3 else 1.0 / self.x ** self.p), self.x

    def synthesis(self, W):
        """Adjoint of coherence: h_n = sum_ik W_ik e^{i a_i B(x_n)} e^{2 pi i k n / nfft}
        = sum_k conj(W_k)_nk conj(E^T conj(W))_nk, one small matrix product in single precision."""
        G = np.conj(self.E64.T @ np.conj(W).astype(np.complex64))
        return np.sum(np.conj(self.Wk) * G, axis=1)

    def fit(self, z, a=None, prior=None, p0=None):
        """
        Best (a, b, c) for a coherent sum z; None without data.

        With a prior (prior.Prior) the objective is sum |z| cos(arg z - model) + sigma^2 log p;
        `a` is the antenna index the prior and the delay-window centre are looked up for.
        p0 (the node's current parameters) is not used: the search is global.
        """
        if not np.any(np.abs(z) > 0):
            return None
        cs = self.shift(a)
        if cs:
            z = z * np.exp(-1j * cs * self.x)  # fit in the frame of the window centre
        b0 = self.offset_of(a)
        if b0:
            z = z * np.exp(-1j * b0)  # and of the fixed offset
        F = self.coherence(z)
        # sum_n z conj(model) = e^{-i c_k} F_ik; its modulus when the offset is free
        S = np.abs(F) if self.fit_offset else np.real(F * np.exp(-1j * self.cks)[None, :])
        pen, boff = None, None
        if prior is not None:
            off_prec = prior.sig2 / prior.sig_off ** 2 if (
                self.fit_offset and np.isfinite(prior.sig_off) and a != prior.ref) else 0.0
            if off_prec > 0:
                # zero-mean Gaussian prior on the offset b: maximise |F| cos(arg F - c - b)
                # - prec b^2 / 2 over b, linearised: b = phi |F| / (|F| + prec)
                phi = wrap(np.angle(F) - self.cks[None, :])
                boff = phi * np.abs(F) / (np.abs(F) + off_prec)
                S = np.abs(F) * np.cos(phi - boff) - 0.5 * off_prec * boff ** 2
            S = S + prior.sig2 * prior.lp(a, self.tecs, self.taus, self.centre_of(a))
            pen = prior.penalty(a)
            pen[0][2] -= cs
        kbest = np.argmax(S, axis=1)
        sbest = S[np.arange(len(self.a)), kbest]
        y, w = np.angle(z), np.abs(z)
        starts = []
        for i in np.argsort(-sbest)[:self.topk]:
            c = self.cks[kbest[i]]
            if boff is not None:
                b = boff[i, kbest[i]]
            else:
                b = np.angle(F[i, kbest[i]]) - c if self.fit_offset else 0.0
            starts.append([self.a[i], b, c])
        J = design(self.x, self.p, self.eps3)
        refined = refine_batch(J, y, w, starts, pen, self.free)
        best, bc = None, np.inf
        for p, st in zip(refined, starts):
            if abs(p[0]) > self.a_bound or abs(p[2]) > self.c_bound:
                p = np.array(st)  # refined out of the bounds: keep the grid point
            cost = -np.sum(w * np.cos(y - J @ p))
            if pen is not None:
                cost += 0.5 * np.sum(pen[1] * (p - pen[0]) ** 2)
            if cost < bc:
                best, bc = p, cost
        if best is not None:
            best[2] += cs
            if b0:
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


def meanfield_update(z, fitter, sig2, T, a=None, prior=None):
    """
    Posterior-mean gain of one station given its coherent sum z (mean-field start-up).

    The conditional posterior over the (TEC, delay) cells is P ~ I0(kappa) p(cell),
    kappa = |F| / (sigma^2 T), F the coherence map of z and p the prior; given the cell
    the offset is von Mises. So
        h(n) = sum_cells P A(kappa) e^{i(arg F - c)} e^{i(a B(x_n) + c x_n)},  A = I1 / I0.
    Without the offset in the model, P ~ exp(Re(e^{-i c} F) / (sigma^2 T)) p(cell) and
        h(n) = sum_cells P e^{i(a B(x_n) + c x_n)}.
    A fitter with its own `meanfield` method (faraday.FrFitter) computes the update itself.
    """
    if hasattr(fitter, "meanfield"):
        return fitter.meanfield(z, sig2, T, a, prior)
    from scipy.special import i0e, i1e
    cs = fitter.shift(a)
    if cs:
        z = z * np.exp(-1j * cs * fitter.x)
    b0 = fitter.offset_of(a)
    if b0:
        z = z * np.exp(-1j * b0)
    F = fitter.coherence(z)
    if fitter.fit_offset:
        kap = np.abs(F) / (sig2 * T)
        L = np.log(i0e(kap)) + kap
    else:
        L = np.real(F * np.exp(-1j * fitter.cks)[None, :]) / (sig2 * T)
    if prior is not None:
        L = L + prior.lp(a, fitter.tecs, fitter.taus, fitter.centre_of(a))
    P = np.exp(L - L.max())
    P /= P.sum()
    if fitter.fit_offset:
        W = P * (i1e(kap) / i0e(kap)) * np.exp(1j * np.angle(F))
    else:
        W = P * np.exp(1j * fitter.cks)[None, :]
    h = fitter.synthesis(W)
    if b0:
        h = h * np.exp(1j * b0)
    return h * np.exp(1j * cs * fitter.x) if cs else h
