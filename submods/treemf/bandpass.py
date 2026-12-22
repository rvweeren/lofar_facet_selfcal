"""
Amplitude template of the stations, measured from the data against the model (treemf.bandpass).

The fit uses Y = d conj(m) of the sqrt(w)-scaled data and model: a channel counts with
w |V| |M|, while for a phase fit w |V|^2 (signal power over noise) is optimal. Where the model
column lacks the amplitude response of the stations (bandpass, station sensitivity), so that
V = g_p g_q M, the weight is off by 1 / (g_p g_q): channels and stations with a low response
count too much. Here g_p(nu) is measured from the data and multiplied into the model
(m -> g_p g_q m), which gives the optimal weights and a model with the amplitude scale of the
data (the likelihood is in units of the noise, so the balance with the priors then does not
depend on the flux scale of the model).

Measurement (no significance cut, so that weak stations are not biased): per row and block of
about BLOCK_HZ (2 to BLOCK_MAX channels) S = sum d conj(m), P = sum |m|^2, D = sum |d|^2 per
hand; per baseline, hand and frequency bin the sums over the blocks of sum |S|^2, P, P^2, P^3,
P^4 and the residual D - |S|^2 / P (2 sigma^2 (n - 1) per block). The excess
E = sum |S|^2 - 2 sigma^2 sum P has expectation x_p x_q sum P^2 (x = g^2) and variance
sum (2 sigma^2 P + x_p x_q P^2)^2; the coherent sums within a block avoid the phase changes
(delay, TEC) between channels and time slots.

The template x_k(nu_b) = exp(2 (a_b + poly_k(nu_b))): an array shape a_b per frequency bin
and a polynomial in frequency per station, fitted jointly to the excesses of all baselines,
bins and hands (weighted Levenberg-Marquardt, weights from the current model). Every parameter
is then measured by many baselines (a_b by all of the bin, a station's polynomial by all of its
baselines across the band), which avoids the bias towards 0 of a product x_p x_q fitted where
both are noisy (regression dilution: per-bin fits of weak stations against each other). The
polynomial is quadratic where at least 3/4 of the bins measure the station to better than
SNR_GOOD, linear with at least 3/10, else a constant level; the coefficients of each order
average 0 over the stations that have it, so the array shape carries the common frequency
dependence. A station's frequency dependence relative to the array shape is kept within a
factor 2 of its value at the band centre. Start: per-bin fits of x per antenna (all baselines,
Levenberg-Marquardt; then the weak antennas again from their baselines to the well-measured ones
only), from which also the S/N per bin and the degrees come. An antenna without data, or without
a positive level, gets the median template.

A template can also be read from a file (load_template): the .npz that a measurement writes
(per station by name), or a text file with one amplitude curve for all stations (columns
frequency in Hz and amplitude), the international stations scaled by a factor.
"""
import numpy as np

BLOCK_HZ = 200e3   # bandwidth of a block of the coherent sums
BLOCK_MAX = 8      # most channels per block
NBIN_MAX = 24      # most frequency bins of the template
SNR_GOOD = 5.0     # a bin is well measured for a station above this S/N
NITER = 40         # Levenberg-Marquardt iterations of the per-bin and joint fits
KEYS = ("S2", "P", "P2", "P3", "P4", "R", "DOF")


def layout(nu, nant):
    """Channels per block, the block start channels and the bin of every block."""
    nch = len(nu)
    dnu = float(np.median(np.abs(np.diff(nu)))) if nch > 1 else BLOCK_HZ
    cb = int(min(BLOCK_MAX, max(2, round(BLOCK_HZ / max(dnu, 1.0)))))
    cb = min(cb, nch)
    nblk = max(1, nch // cb)
    starts = np.arange(nblk) * cb
    nbin = min(NBIN_MAX, nblk)
    bin_of = (np.arange(nblk) * nbin) // nblk
    return dict(cb=cb, starts=starts, bin_of=bin_of, nbin=nbin, nant=nant, nch=nch)


def empty(lay, nhand):
    npair = lay["nant"] * (lay["nant"] - 1) // 2
    return {k: np.zeros((nhand, npair, lay["nbin"])) for k in KEYS}


def pair_index(a1, a2, nant):
    """Index of baseline (a1, a2) among the pairs p < q."""
    p, q = np.minimum(a1, a2), np.maximum(a1, a2)
    return p * nant - p * (p + 1) // 2 + (q - p - 1)


def add_slots(acc, slots, lay):
    """Add the sums of the slots (msio.read_slots dicts; several model directions are summed)."""
    cb, st, bin_of, nant = lay["cb"], lay["starts"], lay["bin_of"], lay["nant"]
    nuse = len(st) * cb
    for sl in slots:
        if sl is None or len(sl["a1"]) == 0:
            continue
        d, m = sl["d"], sl["m"]
        # in double precision whatever the dtype of m: P^4 has the 8th power of |m|, which leaves
        # the range of single precision for a bright model with large weights (or very small ones)
        if m.ndim == d.ndim + 1:
            m = m.sum(axis=0, dtype=complex)
        elif m.dtype != complex:
            m = m.astype(complex)
        if d.ndim == 2:
            d, m = d[None], m[None]
        d, m = d[..., :nuse], m[..., :nuse]
        ok = np.abs(m) > 0
        bl = pair_index(sl["a1"], sl["a2"], nant)

        def bsum(x):
            return np.add.reduceat(x, st, axis=-1)
        S = bsum(d * np.conj(m))
        P = bsum(np.abs(m) ** 2)
        D = bsum(np.abs(d) ** 2)
        n = bsum(ok.astype(float))
        g = (n >= 2) & (P > 0)
        with np.errstate(all="ignore"):
            terms = dict(S2=np.abs(S) ** 2, P=P, P2=P ** 2, P3=P ** 3, P4=P ** 4,
                         R=D - np.abs(S) ** 2 / P, DOF=n - 1)
        bst = np.flatnonzero(np.r_[True, np.diff(bin_of) > 0])  # bins are runs of blocks
        for k, v in terms.items():
            # (hand, row, block) -> (hand, row, bin) -> (hand, pair, bin)
            np.add.at(acc[k], (slice(None), bl), np.add.reduceat(np.where(g, v, 0.0), bst, axis=-1))
    return acc


def merge(a, b):
    if a is None:
        return b
    for k in KEYS:
        a[k] += b[k]
    return a


def _fit_bin(E, P2, P3, P4, s2, p, q, nant):
    """x per antenna with E ~ x_p x_q P2 (weights 1 / variance); and its error."""
    ok = (P2 > 0) & np.isfinite(E)
    x = np.full(nant, np.nan)
    err = np.full(nant, np.inf)
    if not ok.any():
        return x, err
    E, P2, P3, P4, s2, p, q = E[ok], P2[ok], P3[ok], P4[ok], s2[ok], p[ok], q[ok]
    seen = np.zeros(nant, bool)
    seen[p] = seen[q] = True
    x0 = np.sqrt(max(E.sum() / P2.sum(), 1e-30))  # positive start: fixes the overall sign
    xv = np.full(nant, x0)

    def weights(xv):
        xx = np.maximum(xv[p] * xv[q], 0.0)  # signal part of the variance
        var = 4 * s2 ** 2 * P2 + 4 * s2 * xx * P3 + xx ** 2 * P4
        return np.where(var > 0, 1 / np.where(var > 0, var, 1.0), 0.0)

    idx = np.flatnonzero(seen)
    lam = 1e-3
    for _ in range(NITER):  # Levenberg-Marquardt, weights from the current x
        wv = weights(xv)
        jp, jq = xv[q] * P2, xv[p] * P2  # dE/dx_p, dE/dx_q
        r = E - xv[p] * xv[q] * P2
        A = np.zeros((nant, nant))
        np.add.at(A, (p, p), wv * jp ** 2)
        np.add.at(A, (q, q), wv * jq ** 2)
        np.add.at(A, (p, q), wv * jp * jq)
        np.add.at(A, (q, p), wv * jp * jq)
        b = np.bincount(p, wv * jp * r, nant) + np.bincount(q, wv * jq * r, nant)
        A, b = A[np.ix_(idx, idx)], b[idx]
        cost0 = np.sum(wv * r ** 2)
        while lam < 1e12:
            try:
                step = np.linalg.solve(A + lam * np.diag(np.diag(A)), b)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            new = xv.copy()
            new[idx] = xv[idx] + step
            if np.sum(wv * (E - new[p] * new[q] * P2) ** 2) <= cost0:
                break
            lam *= 10
        else:
            break
        rel = np.max(np.abs(new[idx] - xv[idx])) / x0
        xv, lam = new, max(lam / 10, 1e-6)
        if rel < 1e-6:
            break
    wv = weights(xv)
    jp, jq = xv[q] * P2, xv[p] * P2
    den = np.bincount(p, wv * jp ** 2, nant) + np.bincount(q, wv * jq ** 2, nant)
    err[seen & (den > 0)] = 1 / np.sqrt(den[seen & (den > 0)])
    # weak antennas again, linearly from their baselines to the well-measured ones only: fitted
    # against each other's noisy x, weak antennas are biased towards 0 (regression dilution)
    strong = seen & (xv > SNR_GOOD * err)
    if strong.any():
        num, dsum = np.zeros(nant), np.zeros(nant)
        for a_, b_ in ((p, q), (q, p)):
            sel = ~strong[a_] & strong[b_]
            jw = xv[b_[sel]] * P2[sel]
            num += np.bincount(a_[sel], wv[sel] * jw * E[sel], nant)
            dsum += np.bincount(a_[sel], wv[sel] * jw ** 2, nant)
        redo = ~strong & seen & (dsum > 0)
        xv[redo] = num[redo] / dsum[redo]
        err[redo] = 1 / np.sqrt(dsum[redo])
    x[seen] = xv[seen]
    return x, err


def array_shape(x, xe, niter=50):
    """
    Log of the array shape per bin (half the log of s, zero mean over the bins) from the weighted
    rank-1 fit x (nbin, nant) ~ s_b L_k (weights 1 / xe^2, all bins and antennas, no cut). Bins
    where s is not above 3 times its error are interpolated (in log, linear) from the others,
    beyond the first and last such bin held at their value; with fewer than 2 such bins the shape
    is flat.
    """
    ok = np.isfinite(x) & np.isfinite(xe) & (xe > 0)
    w = np.where(ok, 1 / np.where(ok, xe, 1.0) ** 2, 0.0)
    xv = np.where(ok, x, 0.0)
    nbin = x.shape[0]
    s = np.ones(nbin)
    lev = np.zeros(x.shape[1])
    for _ in range(niter):
        den = np.sum(w * s[:, None] ** 2, axis=0)
        lev = np.where(den > 0, np.sum(w * s[:, None] * xv, axis=0) / np.where(den > 0, den, 1), 0.0)
        den = np.sum(w * lev[None, :] ** 2, axis=1)
        new = np.where(den > 0, np.sum(w * lev[None, :] * xv, axis=1) / np.where(den > 0, den, 1), np.nan)
        new /= np.nanmax(new) if np.nanmax(new) > 0 else 1.0
        if np.allclose(np.nan_to_num(new), np.nan_to_num(s), rtol=0, atol=1e-8):
            s = new
            break
        s = np.nan_to_num(new)
    den = np.sum(w * lev[None, :] ** 2, axis=1)
    se = np.where(den > 0, 1 / np.sqrt(np.where(den > 0, den, 1)), np.inf)
    sig = np.isfinite(s) & (s > 3 * se)
    if sig.sum() < 2:
        return np.zeros(nbin)
    b = np.arange(nbin)
    lg = np.interp(b, b[sig], 0.5 * np.log(s[sig]))
    return lg - lg.mean()


def interp_lin(xn, xp, fp):
    """np.interp with linear extrapolation beyond the first and last points."""
    y = np.interp(xn, xp, fp)
    if len(xp) > 1:
        lo, hi = xn < xp[0], xn > xp[-1]
        y[lo] = fp[0] + (xn[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
        y[hi] = fp[-1] + (xn[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return y


def joint_fit(E, P2, P3, P4, s2, p, q, xb, a, cf, deg):
    """
    Joint fit of the array shape a (nbin) and the station polynomials cf (list of coefficient
    arrays, highest order first, as np.polyval) to the excesses E (nhand, npair, nbin):
    E ~ x_p x_q P2 with x_kb = exp(2 (a_b + poly_k(xb_b))). Constraints (soft, strong): the
    a_b average 0, the coefficients of each order >= 1 average 0 over the stations that have
    it. Returns a, cf.
    """
    nhand, npair, nbin = E.shape
    nant = len(cf)
    fitk = [k for k in range(nant) if deg[k] >= 0]
    # parameter vector: a (nbin), then per fitted station its coefficients (lowest order first)
    off = {}
    n = nbin
    for k in fitk:
        off[k] = n
        n += deg[k] + 1
    maxdeg = max([deg[k] for k in fitk], default=0)
    V = np.vander(xb, maxdeg + 1, increasing=True)  # (nbin, maxdeg + 1): 1, x, x^2

    def unpack(theta):
        aa = theta[:nbin]
        cc = [None] * nant
        for k in fitk:
            cc[k] = theta[off[k]:off[k] + deg[k] + 1]  # lowest order first
        return aa, cc

    def logx(aa, cc):
        lx = np.zeros((nbin, nant))
        lx[:] = aa[:, None]
        for k in fitk:
            lx[:, k] += V[:, :deg[k] + 1] @ cc[k]
        return 2 * lx

    # constraint rows: sum a = 0; for every order j >= 1 the coefficients average 0
    cons = [np.r_[np.ones(nbin), np.zeros(n - nbin)]]
    for j in range(1, maxdeg + 1):
        row = np.zeros(n)
        for k in fitk:
            if deg[k] >= j:
                row[off[k] + j] = 1.0
        if row.any():
            cons.append(row)
    C = np.array(cons)
    theta = np.zeros(n)
    theta[:nbin] = a
    for k in fitk:
        theta[off[k]:off[k] + deg[k] + 1] = cf[k][::-1]
    use = (P2 > 0) & np.isfinite(E) & np.isfinite(s2)

    def cost_parts(theta):
        aa, cc = unpack(theta)
        x = np.exp(logx(aa, cc))
        xx = x[:, p].T * x[:, q].T  # (npair, nbin)
        mod = xx[None] * P2
        var = 4 * s2 ** 2 * P2 + 4 * s2 * xx[None] * P3 + xx[None] ** 2 * P4
        w = np.where(use & (var > 0), 1 / np.where(var > 0, var, 1.0), 0.0)
        return mod, w

    mod, w = cost_parts(theta)
    lam = 1e-3
    for _ in range(NITER):
        r = np.where(use, E - mod, 0.0)
        cost0 = np.sum(w * r ** 2)
        # normal equations, bin by bin: d mod / d theta = 2 mod (phi_p + phi_q)
        A = np.zeros((n, n))
        bvec = np.zeros(n)
        for b in range(nbin):
            J = np.zeros((npair, n))
            J[:, b] = 4.0
            for side in (p, q):
                for k in fitk:
                    sel = side == k
                    if sel.any():
                        J[sel, off[k]:off[k] + deg[k] + 1] += 2 * V[b, :deg[k] + 1]
            for h in range(nhand):
                jm = J * mod[h, :, b][:, None]
                wb = w[h, :, b]
                A += jm.T @ (wb[:, None] * jm)
                bvec += jm.T @ (wb * r[h, :, b])
        scale = np.trace(A) / n if np.trace(A) > 0 else 1.0
        A += 1e6 * scale * C.T @ C
        bvec -= 1e6 * scale * C.T @ (C @ theta)
        A += 1e-9 * scale * np.eye(n)
        while lam < 1e10:
            try:
                step = np.linalg.solve(A + lam * np.diag(np.diag(A)), bvec)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            step = np.clip(step, -0.5, 0.5)
            new = theta + step
            mod_n, w_n = cost_parts(new)
            pen = 1e6 * scale * np.sum((C @ new) ** 2)
            pen0 = 1e6 * scale * np.sum((C @ theta) ** 2)
            if np.sum(w * np.where(use, E - mod_n, 0.0) ** 2) + pen <= cost0 + pen0:
                break
            lam *= 10
        else:
            break
        theta, lam = new, max(lam / 10, 1e-6)
        mod, w = mod_n, w_n
        if np.max(np.abs(step)) < 1e-5:
            break
    aa, cc = unpack(theta)
    return aa, [None if c is None else c[::-1] for c in cc]


def fit(acc, lay, nu):
    """
    Template g (nchan, nant) from the accumulated sums, and a summary: x and its error per bin
    and antenna, the bin frequencies, the polynomial degree and the number of well-measured bins
    per antenna. Antennas without data get the median template.
    """
    nant, nbin, cb = lay["nant"], lay["nbin"], lay["cb"]
    p, q = np.triu_indices(nant, 1)
    nhand = acc["S2"].shape[0]
    with np.errstate(all="ignore"):
        s2 = np.where(acc["DOF"] > 0, acc["R"] / (2 * acc["DOF"]), np.nan)
        E = acc["S2"] - 2 * s2 * acc["P"]
    X = np.full((nhand, nbin, nant), np.nan)
    XE = np.full((nhand, nbin, nant), np.inf)
    for h in range(nhand):
        for b in range(nbin):
            X[h, b], XE[h, b] = _fit_bin(E[h, :, b], acc["P2"][h, :, b], acc["P3"][h, :, b],
                                         acc["P4"][h, :, b], s2[h, :, b], p, q, nant)
    wh = np.where(np.isfinite(XE) & np.isfinite(X), 1 / XE ** 2, 0.0)
    wsum = wh.sum(axis=0)
    with np.errstate(all="ignore"):
        x = np.where(wsum > 0, np.sum(wh * np.nan_to_num(X), axis=0) / np.where(wsum > 0, wsum, 1), np.nan)
        xe = np.where(wsum > 0, 1 / np.sqrt(wsum), np.inf)
    # bin frequencies: the mean of the channels of their blocks
    used = np.arange(len(lay["starts"]) * cb)
    chan_bin = lay["bin_of"][used // cb]
    bnu = np.array([nu[used[chan_bin == b]].mean() for b in range(nbin)])
    good = np.isfinite(x) & (x > SNR_GOOD * xe)
    shp = array_shape(x, xe)
    span = bnu.max() - bnu.min() if nbin > 1 else 1.0
    xb = (bnu - bnu.mean()) / span
    xc = (nu - bnu.mean()) / span
    g = np.full((len(nu), nant), np.nan)
    ngood = good.sum(axis=0)
    deg = np.full(nant, -1)
    cfs = [None] * nant
    for k in range(nant):  # start values: each station against the start array shape
        ok = np.isfinite(x[:, k]) & np.isfinite(xe[:, k])
        if not ok.any():
            continue
        d = 2 if ngood[k] >= 0.75 * nbin else (1 if ngood[k] >= 0.3 * nbin else 0)
        d = min(d, max(0, ok.sum() - 1))
        V = np.vander(xb[ok], d + 1)
        sh2 = np.exp(2 * shp[ok])
        wt = 1 / xe[ok, k] ** 2
        lev = np.sum(wt * x[ok, k] * sh2) / np.sum(wt * sh2 ** 2)
        if not lev > 0:
            continue
        cf = np.zeros(d + 1)
        cf[-1] = 0.5 * np.log(lev)
        for _ in range(30):  # Gauss-Newton on x = exp(2 (shape + V cf))
            mod = sh2 * np.exp(2 * V @ cf)
            J = 2 * mod[:, None] * V
            A = J.T @ (wt[:, None] * J)
            rhs = J.T @ (wt * (x[ok, k] - mod))
            try:
                step = np.linalg.solve(A + 1e-9 * np.trace(A) / (d + 1) * np.eye(d + 1), rhs)
            except np.linalg.LinAlgError:
                break
            step = np.clip(step, -0.5, 0.5)
            cf += step
            if np.max(np.abs(step)) < 1e-6:
                break
        cfs[k], deg[k] = cf, d
    if np.any(deg >= 0):
        shp, cfs = joint_fit(E, acc["P2"], acc["P3"], acc["P4"], s2, p, q, xb, shp, cfs, deg)
    shp_ch = interp_lin(nu, bnu, shp)
    for k in range(nant):
        if deg[k] < 0:
            continue
        corr = np.polyval(cfs[k], xc)
        if deg[k] > 0:
            c0 = np.polyval(cfs[k], 0.0)
            corr = c0 + np.clip(corr - c0, -np.log(2), np.log(2))
        g[:, k] = np.exp(shp_ch + corr)
    miss = np.isnan(g[0])
    if miss.all():
        g[:] = 1.0
    elif miss.any():
        g[:, miss] = np.nanmedian(g[:, ~miss], axis=1)[:, None]
    return g, dict(x=x, xe=xe, bnu=bnu, deg=deg, ngood=ngood, cb=cb, nbin=nbin)


def apply(slots, g):
    """Multiply the model of the slots by g_p g_q per channel (in place)."""
    for sl in slots:
        if sl is not None and len(sl["a1"]):
            sl["m"] = sl["m"] * (g[:, sl["a1"]] * g[:, sl["a2"]]).T
    return slots

def is_dutch(name):
    """Core, remote and phased-up (ST001) stations."""
    return str(name)[:2] in ("CS", "RS", "ST")


def _interp_log(nu, fnu, fg):
    """Log-linear interpolation of the positive curve(s) fg (nf[, n]) at nu, held at the ends."""
    order = np.argsort(fnu)
    fnu, lg = np.asarray(fnu, float)[order], np.log(np.asarray(fg, float)[order])
    if lg.ndim == 1:
        return np.exp(np.interp(nu, fnu, lg))
    return np.exp(np.stack([np.interp(nu, fnu, lg[:, k]) for k in range(lg.shape[1])], axis=1))


def load_template(path, nu, names, intl=1.0):
    """
    Amplitude template g (nchan, nant) from a file, on the channels nu (Hz) of the stations names.

    path : an .npz with nu (Hz), ant (station names) and g (nf, nst), as a measurement writes it:
           stations matched by name, the frequencies interpolated (log-linear, held constant beyond
           the ends); a station not in the file gets the median of the others.
           Or a text file with the columns frequency (Hz) and amplitude ('#' comments): the curve
           for every station, the international stations (not CS, RS or ST) times intl.

    Returns g and a dict: kind ('npz' or 'text'), missing (stations without their own template),
    beyond (fraction of the channels outside the frequencies of the file).
    """
    nu = np.asarray(nu, float)
    names = [str(n) for n in names]
    if str(path).lower().endswith(".npz"):
        if intl != 1.0:
            raise ValueError("bandpass_intl applies to a text template, not to an .npz (which has "
                             "the level of every station)")
        z = np.load(path)
        for k in ("nu", "ant", "g"):
            if k not in z:
                raise ValueError(f"{path}: no '{k}' (expected the .npz of treemf.bandpass=measure)")
        fnu, fg, fant = np.asarray(z["nu"], float), np.asarray(z["g"], float), [str(a) for a in z["ant"]]
        if fg.shape != (len(fnu), len(fant)):
            raise ValueError(f"{path}: g has shape {fg.shape}, expected ({len(fnu)}, {len(fant)})")
        good = np.all(np.isfinite(fg) & (fg > 0), axis=0)
        col = {a: k for k, a in enumerate(fant) if good[k]}
        have = [k for k, n in enumerate(names) if n in col]
        if not have:
            raise ValueError(f"{path}: none of the stations of the data has a positive template there")
        g = np.full((len(nu), len(names)), np.nan)
        g[:, have] = _interp_log(nu, fnu, fg[:, [col[names[k]] for k in have]])
        missing = [n for n in names if n not in col]
        if missing:
            g[:, [names.index(n) for n in missing]] = np.median(g[:, have], axis=1)[:, None]
        kind = "npz"
    else:
        try:
            t = np.loadtxt(path, comments="#", ndmin=2)
        except ValueError as e:
            raise ValueError(f"{path}: not a text file with the columns frequency (Hz) and amplitude "
                             f"({e})") from None
        if t.shape[1] < 2 or len(t) < 2:
            raise ValueError(f"{path}: expected at least two rows of frequency (Hz) and amplitude")
        fnu, fa = t[:, 0], t[:, 1]
        if not np.all(np.isfinite(fa) & (fa > 0)):
            raise ValueError(f"{path}: amplitudes must be positive")
        if intl <= 0:
            raise ValueError("bandpass_intl must be > 0")
        if fnu.max() < nu.min() or fnu.min() > nu.max():
            raise ValueError(f"{path}: frequencies {fnu.min() / 1e6:.3g}-{fnu.max() / 1e6:.3g} MHz do "
                             f"not overlap the data ({nu.min() / 1e6:.3g}-{nu.max() / 1e6:.3g} MHz); "
                             f"the first column is in Hz")
        curve = _interp_log(nu, fnu, fa)
        g = curve[:, None] * np.array([1.0 if is_dutch(n) else intl for n in names])[None, :]
        missing = []
        kind = "text"
    beyond = float(np.mean((nu < fnu.min()) | (nu > fnu.max())))
    return g, dict(kind=kind, missing=missing, beyond=beyond)
