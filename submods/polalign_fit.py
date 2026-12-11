"""
Polarisation-angle and Faraday-rotation alignment (polalign), within and between observations: the
numerical part, without DP3.

An observation whose polarisation angle frame differs from that of a full-Stokes model by a rotation
that is the same for all antennas (ionospheric Faraday rotation, an absolute angle offset) has

    data:  Q + iU = exp(2i beta) (Q + iU)_model,   beta(t, nu) = psi0 + RM(t) lambda^2

with Stokes I and V unchanged. beta is the rotation of the polarisation angle of the data with
respect to the model. As a Jones matrix, the same for every antenna (V_data = J V_model J^H):

    linear feeds:   J = R(beta) = [[cos beta, -sin beta], [sin beta, cos beta]]  (DP3 rotation000)
    circular feeds: J = diag(exp(i beta), exp(-i beta))                         (DP3 phase000, RR/LL)

(the circular form is C R(beta) C^H with C the linear-to-circular conversion of polconv.py).
The data must be in the sky frame (parallactic angle corrected).

The polarised visibilities are P = Q + iU and Pbar = Q - iU:

    linear:   P = (XX - YY)/2 + i (XY + YX)/2,   Pbar = (XX - YY)/2 - i (XY + YX)/2
    circular: P = RL,                            Pbar = LR

so that P_data = exp(2i beta) P_model and Pbar_data = exp(-2i beta) Pbar_model. The least-squares
misfit of a solution cell is

    chi^2(beta) = sum w (|P_d - e^{2i beta} P_m|^2 + |Pbar_d - e^{-2i beta} Pbar_m|^2)
                = dpow + mpow - 2 Re(exp(-2i beta) S),   S = sum w (P_d conj(P_m) + conj(Pbar_d) Pbar_m)

with dpow = sum w (|P_d|^2 + |Pbar_d|^2) and mpow the same for the model. The sums S, dpow, mpow and
the number of visibilities per (time, frequency) cell are all that is needed: the best beta of one
cell is 0.5 arg S, and the joint least-squares fit of psi0 + RM(t) lambda^2 maximises
sum_cells Re(S exp(-2i beta_model)) (fit_psi0_rm).
"""
import numpy as np

C_LIGHT = 299792458.0


def feedtype_from_corrtype(corr_type):
    """'linear' or 'circular' from the MS POLARIZATION CORR_TYPE (4 correlations)."""
    corr_type = np.asarray(corr_type).ravel()
    if np.array_equal(corr_type, [5, 6, 7, 8]):
        return 'circular'
    if np.array_equal(corr_type, [9, 10, 11, 12]):
        return 'linear'
    raise ValueError('polalign needs the correlations XX,XY,YX,YY or RR,RL,LR,LL, not ' + str(corr_type))


def polarised_vis(vis, feedtype):
    """
    The polarised visibilities P = Q + iU and Pbar = Q - iU.

    Parameters
    ----------
    vis : np.ndarray
        Visibilities with the 4 correlations on the last axis (XX,XY,YX,YY or RR,RL,LR,LL).
    feedtype : str
        'linear' or 'circular'.

    Returns
    -------
    tuple of np.ndarray
        P, Pbar, with the shape of vis without the last axis.
    """
    if feedtype == 'linear':
        q = 0.5 * (vis[..., 0] - vis[..., 3])
        u = 0.5 * (vis[..., 1] + vis[..., 2])
        return q + 1j * u, q - 1j * u
    if feedtype == 'circular':
        return vis[..., 1], vis[..., 2]
    raise ValueError('feedtype should be linear or circular, not ' + str(feedtype))


def cell_terms(data, model, weights, flags, feedtype):
    """
    Per-visibility contributions to the sums of one solution cell.

    A visibility is used only when all 4 correlations are unflagged and finite (the rotation mixes
    them); its weight is the smallest of the 4 correlation weights.

    Parameters
    ----------
    data, model : np.ndarray
        Complex visibilities (..., 4).
    weights : np.ndarray
        Weights (..., 4).
    flags : np.ndarray
        Flags (..., 4), True is flagged.
    feedtype : str
        'linear' or 'circular'.

    Returns
    -------
    tuple of np.ndarray
        s (complex), dpow, mpow, n (number of visibilities used, 0 or 1), each with the shape of data
        without the last axis.
    """
    ok = ~np.any(flags, axis=-1) & np.all(np.isfinite(data), axis=-1) & np.all(np.isfinite(model), axis=-1)
    w = np.where(ok, np.min(weights, axis=-1), 0.)
    ok &= w > 0
    pd, pbd = polarised_vis(np.where(ok[..., None], data, 0.), feedtype)
    pm, pbm = polarised_vis(np.where(ok[..., None], model, 0.), feedtype)
    s = w * (pd * np.conj(pm) + np.conj(pbd) * pbm)
    dpow = w * (np.abs(pd) ** 2 + np.abs(pbd) ** 2)
    mpow = w * (np.abs(pm) ** 2 + np.abs(pbm) ** 2)
    return s, dpow, mpow, ok.astype(float)


def rotate_model(model, beta, feedtype):
    """
    Apply the common rotation beta (radians, broadcast against model[..., 0]) to model visibilities:
    J V J^H with J = R(beta) (linear) or diag(exp(i beta), exp(-i beta)) (circular). Used for tests
    and simulations.
    """
    beta = np.asarray(beta, dtype=float)
    out = np.empty(np.broadcast(model[..., 0], beta).shape + (4,), dtype=complex)
    if feedtype == 'linear':
        c, s = np.cos(beta), np.sin(beta)
        J = np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)
        V = model.reshape(model.shape[:-1] + (2, 2))
        out = np.einsum('...ij,...jk,...lk->...il', J, V, J).reshape(out.shape)
    elif feedtype == 'circular':
        g = np.exp(1j * beta)
        out[..., 0] = model[..., 0]
        out[..., 1] = g * g * model[..., 1]
        out[..., 2] = np.conj(g * g) * model[..., 2]
        out[..., 3] = model[..., 3]
    else:
        raise ValueError('feedtype should be linear or circular')
    return out


def _wrap(angle):
    """Wrap an angle (radians) to (-pi/2, pi/2]: beta is defined modulo pi."""
    return -((-np.asarray(angle) + 0.5 * np.pi) % np.pi - 0.5 * np.pi)


ROBUST_NGROUP = 24  # frequency groups of the robust weighting and of the error scaling
ROBUST_TUKEY_C = 4.685  # Tukey biweight constant, in units of the robust scatter
ROBUST_NITER = 5


def _newton(S, lam2, valid_rm, rm_of_row, psi_of_rm, psi0, rm, fitpsi0, rmstep, niter):
    """
    Newton iterations of the objective sum_rows,f Re(S_rf exp(-2i (psi0_j + RM_k lambda2_rf))), with
    k = rm_of_row[r] and j = psi_of_rm[k]. Every RM parameter belongs to one psi0 parameter, so the
    Hessian is block-arrow shaped per psi0 parameter and is solved with the Schur complement.
    Returns psi0 (J,), rm (K,), number of iterations.
    """
    rm = rm.copy()
    psi0 = psi0.copy()
    K, J = len(rm), len(psi0)
    psi_of_row = psi_of_rm[rm_of_row]
    it = 0
    for it in range(1, niter + 1):
        beta = psi0[psi_of_row][:, None] + rm[rm_of_row][:, None] * lam2
        z = S * np.exp(-2j * beta)  # Re(z) is the objective per cell
        g_cell = 2 * z.imag  # d Re(z) / d beta
        h_cell = 4 * z.real  # -d2 Re(z) / d beta2
        g_rm = np.bincount(rm_of_row, weights=np.sum(g_cell * lam2, axis=1), minlength=K)
        h_rm = np.bincount(rm_of_row, weights=np.sum(h_cell * lam2 ** 2, axis=1), minlength=K)
        h_rm = np.where(valid_rm & (h_rm > 0), h_rm, np.inf)
        if fitpsi0:
            g_p = np.bincount(psi_of_row, weights=np.sum(g_cell, axis=1), minlength=J)
            h_pp = np.bincount(psi_of_row, weights=np.sum(h_cell, axis=1), minlength=J)
            h_prm = np.bincount(rm_of_row, weights=np.sum(h_cell * lam2, axis=1), minlength=K)
            schur = h_pp - np.bincount(psi_of_rm, weights=h_prm ** 2 / h_rm, minlength=J)
            num = g_p - np.bincount(psi_of_rm, weights=h_prm * g_rm / h_rm, minlength=J)
            dpsi = np.where(schur > 0, num / np.where(schur > 0, schur, 1.), 0.)
            drm = (g_rm - h_prm * dpsi[psi_of_rm]) / h_rm
        else:
            dpsi = np.zeros(J)
            drm = g_rm / h_rm
        drm = np.clip(np.where(valid_rm, drm, 0.), -rmstep, rmstep)
        psi0 += np.clip(dpsi, -0.1, 0.1)
        rm += drm
        if np.all(np.abs(dpsi) < 1e-9) and np.all(np.abs(drm) < 1e-9):
            break
    return psi0, rm, it


def frequency_groups(lam2, ngroup=ROBUST_NGROUP, valid=None):
    """
    Group index (0 .. n-1) of every frequency block: at most ngroup groups of equal width in
    frequency over the band. lam2 may be 2-D (one row per time block); valid marks the cells with
    data (the band is taken over those), the others get group 0.
    """
    lam2 = np.asarray(lam2, dtype=float)
    valid = np.ones(lam2.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    freq = C_LIGHT / np.sqrt(np.where(valid & (lam2 > 0), lam2, np.nan))
    fv = freq[np.isfinite(freq)]
    if fv.size == 0:
        return np.zeros(lam2.shape, dtype=int), 1
    nuniq = len(np.unique(fv))
    ngroup = int(min(ngroup, nuniq))
    if ngroup < 2:
        return np.zeros(lam2.shape, dtype=int), 1
    edges = np.linspace(fv.min(), fv.max(), ngroup + 1)[1:-1]
    idx = np.searchsorted(edges, np.where(np.isfinite(freq), freq, fv.min()), side='right')
    used, inv = np.unique(idx[np.isfinite(freq)], return_inverse=True)
    out = np.zeros(lam2.shape, dtype=int)
    out[np.isfinite(freq)] = inv
    return out, len(used)


def group_residuals(S, lam2, psi0, rm, groups, ngroup):
    """
    Angle residual (rad) of every (row, frequency group) with respect to psi0 + RM lambda^2, and its
    information 4 |S_group| (the inverse variance of the residual per unit noise variance). S, lam2
    and groups are (nrow, nfreq), psi0 and rm per row (or psi0 a scalar); lam2 and groups may also be
    1-D (the same for every row).
    """
    S = np.asarray(S)
    lam2 = np.broadcast_to(np.asarray(lam2, dtype=float), S.shape)
    groups = np.broadcast_to(np.asarray(groups), S.shape)
    psi0 = np.broadcast_to(np.asarray(psi0, dtype=float), (S.shape[0],))
    z = S * np.exp(-2j * (psi0[:, None] + np.nan_to_num(rm)[:, None] * lam2))
    zg = np.zeros((S.shape[0], ngroup), dtype=complex)
    for g in range(ngroup):
        zg[:, g] = np.sum(np.where(groups == g, z, 0.), axis=1)
    return 0.5 * np.angle(zg), 4 * np.abs(zg)


def tukey_weights(u):
    """Tukey biweight of standardised residuals u (in units of the cut-off)."""
    return np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.)


def fit_joint(S, lam2, rm_of_row, psi_of_rm, mpow=None, dpow=None, nvis=None, rmmax=10., rmstep=None, niter=50,
              fitpsi0=True, psi0_init=None, robust=True, ngroup=ROBUST_NGROUP):
    """
    Joint least-squares fit of beta = psi0_j + RM_k lambda^2 to cell sums of one or more MSs.

    Every row of S is one solution interval of one MS. Row r has RM parameter k = rm_of_row[r] (rows
    of MSs that cover the same time can share one), and RM parameter k has psi0 parameter
    j = psi_of_rm[k] (one psi0 for all rows, or one per psi0 interval). Maximises
    sum Re(S exp(-2i beta)), which is the least-squares fit to all visibilities.

    With robust, the frequency blocks are combined in frequency groups (frequency_groups). The angle
    residual of every (row, group) is standardised by its noise, and groups far from the fit are
    down-weighted with Tukey's biweight (cut-off ROBUST_TUKEY_C times the robust scatter of all
    standardised residuals), iterated ROBUST_NITER times. This removes, for example, RFI that affects
    part of the band in some intervals.

    The uncertainties follow from the residual noise of the visibilities. They are scaled up when the
    group residuals scatter more than that noise (reduced chi^2 of the group residuals above 1, per RM
    parameter for RM and per psi0 parameter for psi0): structure in frequency that psi0 + RM lambda^2
    does not describe then enters the uncertainties.

    Parameters
    ----------
    S : np.ndarray
        Complex cell sums, shape (nrow, nfreq); cells without data are 0 (rows of MSs with fewer
        frequency blocks are padded with 0).
    lam2 : np.ndarray
        lambda^2 (m^2) of the cells, shape (nrow, nfreq) or (nfreq,); NaN for padding cells.
    rm_of_row : np.ndarray
        RM parameter (0 .. K-1) of every row.
    psi_of_rm : np.ndarray
        psi0 parameter (0 .. J-1) of every RM parameter, shape (K,).
    mpow, dpow, nvis : np.ndarray, optional
        Model and data power and the number of visibilities per cell (nrow, nfreq), for the residual
        chi^2 and the uncertainties. Without them no uncertainties are given.
    rmmax : float, optional
        Search range of RM (rad/m^2), the RM of the data with respect to the model. Default 10.
    rmstep : float, optional
        Grid step of the RM search, default a tenth of the RM resolution of the band.
    niter : int, optional
        Maximum number of Newton iterations. Default 50.
    fitpsi0 : bool, optional
        Fit psi0 (default); False keeps it at psi0_init (default 0).
    psi0_init : float or np.ndarray, optional
        Start (or fixed) value of psi0 in radians, one value or one per psi0 parameter.
    robust : bool, optional
        Down-weight outlying (row, frequency group) cells. Default True.
    ngroup : int, optional
        Number of frequency groups of the robust weighting and the error scaling. Default 24.

    Returns
    -------
    dict
        Per psi0 parameter: psi0 (rad), psi0_err, err_scale_psi0, valid_psi. Per RM parameter: rm
        (NaN without data), rm_err, err_scale, valid_rm. Per row: group_weight, group_residual (rad),
        group_info (4 |S_group|, 0 without data) (nrow, ngroup), beta_cell (nrow, nfreq; 0.5 arg S,
        NaN for empty cells). Overall: group_freq (ngroup,) mean frequency (Hz) of the groups, chi2,
        chi2_free (each cell its own beta), nvis, sigma2 (residual per unit weight), objective, niter,
        downweighted (fraction of the group weight removed).
    """
    S = np.asarray(S, dtype=complex)
    if S.ndim != 2:
        raise ValueError('fit_joint: S should be 2-D (rows, frequency blocks)')
    lam2 = np.array(np.broadcast_to(np.asarray(lam2, dtype=float), S.shape))
    known = np.isfinite(lam2) & (lam2 > 0)  # frequency blocks of the MSs (NaN: padding)
    rm_of_row = np.asarray(rm_of_row, dtype=int)
    psi_of_rm = np.asarray(psi_of_rm, dtype=int)
    K = len(psi_of_rm)
    J = int(psi_of_rm.max()) + 1 if K else 1
    absS = np.abs(S)
    valid_cell = np.isfinite(S) & (absS > 0) & np.isfinite(lam2)
    S = np.where(valid_cell, S, 0.)
    lam2_all = np.where(known, lam2, 0.)
    lam2 = np.where(valid_cell, lam2, 0.)
    valid_row = np.any(valid_cell, axis=1)
    valid_rm = np.bincount(rm_of_row, weights=valid_row.astype(float), minlength=K) > 0
    valid_psi = np.bincount(psi_of_rm, weights=valid_rm.astype(float), minlength=J) > 0
    lv = lam2[valid_cell]
    span = np.ptp(lv) if lv.size > 1 else 0.
    if span <= 0 and np.any(valid_row):
        raise ValueError('fit_joint: needs more than one frequency (lambda^2) to separate psi0 and RM')
    if rmstep is None:
        rmstep = 0.1 * np.pi / span  # RM resolution ~ pi / span(lambda^2) for a rotation of 2 RM lambda^2
    # within +-rmmax, symmetric around 0 and containing it (a step larger than rmmax: the start RM 0)
    if np.isfinite(rmstep) and rmstep > 0:
        m = int(np.floor(rmmax / rmstep + 1e-9))
        grid = rmstep * np.arange(-m, m + 1)
    else:  # no valid data
        grid = np.zeros(1)

    # start: per RM parameter the RM of the largest |sum S exp(-2i RM lambda^2)| (independent of psi0)
    amp = np.zeros((K, len(grid)), dtype=complex)
    for i, g in enumerate(grid):
        amp[:, i] = np.bincount(rm_of_row, weights=np.sum(S * np.exp(-2j * g * lam2), axis=1).real, minlength=K) \
            + 1j * np.bincount(rm_of_row, weights=np.sum(S * np.exp(-2j * g * lam2), axis=1).imag, minlength=K)
    rm = np.where(valid_rm, grid[np.argmax(np.abs(amp), axis=1)], 0.)
    if psi0_init is None:
        psi0 = np.zeros(J)
        if fitpsi0:
            zrow = np.sum(S * np.exp(-2j * rm[rm_of_row][:, None] * lam2), axis=1)
            psi_of_row = psi_of_rm[rm_of_row]
            zp = np.bincount(psi_of_row, weights=zrow.real, minlength=J) \
                + 1j * np.bincount(psi_of_row, weights=zrow.imag, minlength=J)
            psi0 = 0.5 * np.angle(zp)
    else:
        psi0 = np.array(np.broadcast_to(np.asarray(psi0_init, dtype=float), (J,)))
    psi0, rm, it = _newton(S, lam2, valid_rm, rm_of_row, psi_of_rm, psi0, rm, fitpsi0, rmstep, niter)

    # robust reweighting of (row, frequency group) cells
    groups, ng = frequency_groups(np.where(known, lam2_all, np.nan), ngroup, valid=known)
    nrow = S.shape[0]
    wgroup = np.ones((nrow, ng))

    def row_params(psi0, rm):
        return psi0[psi_of_rm[rm_of_row]], rm[rm_of_row]

    if robust and ng >= 4:
        for _ in range(ROBUST_NITER):
            res, info = group_residuals(S, lam2, *row_params(psi0, rm), groups, ng)
            u = res * np.sqrt(info)
            ok = info > 0
            if np.sum(ok) < 4:
                break
            scale = 1.4826 * np.median(np.abs(u[ok]))
            if not scale > 0:
                break
            wnew = np.where(ok, tukey_weights(u / (ROBUST_TUKEY_C * scale)), 0.)
            # a row keeps at least its best group (all-zero weights would drop the interval)
            for r in np.flatnonzero(valid_row & ok.any(axis=1) & (wnew.sum(axis=1) == 0)):
                wnew[r, np.argmax(np.where(ok[r], info[r], -1))] = 1.
            if np.allclose(wnew, wgroup, atol=1e-3):
                break
            wgroup = wnew
            wc = np.take_along_axis(wgroup, groups, axis=1)
            psi0, rm, it2 = _newton(S * wc, lam2, valid_rm, rm_of_row, psi_of_rm, psi0, rm, fitpsi0, rmstep, niter)
            it += it2
    wcell = np.take_along_axis(wgroup, groups, axis=1)
    Sw = S * wcell
    psi0 = _wrap(psi0)
    psi_row, rm_row = row_params(psi0, rm)
    beta = psi_row[:, None] + rm_row[:, None] * lam2
    obj = np.sum((Sw * np.exp(-2j * beta)).real)
    beta_cell = np.where(valid_cell, 0.5 * np.angle(S), np.nan)
    res, info = group_residuals(S, lam2, psi_row, rm_row, groups, ng)
    freq_cell = np.where(known, C_LIGHT / np.sqrt(np.where(known, lam2_all, 1.)), np.nan)
    group_freq = np.array([np.nanmean(np.where(groups == g, freq_cell, np.nan)) for g in range(ng)])
    wsum_all = np.sum(np.where(info > 0, info, 0.))
    downweighted = float(np.sum(np.where(info > 0, (1 - wgroup) * info, 0.)) / wsum_all) if wsum_all > 0 else 0.

    out = dict(psi0=psi0, rm=np.where(valid_rm, rm, np.nan), valid_rm=valid_rm, valid_psi=valid_psi,
               beta_cell=beta_cell, niter=it, psi0_err=np.full(J, np.nan), rm_err=np.full(K, np.nan),
               chi2=np.nan, chi2_free=np.nan, nvis=np.nan, sigma2=np.nan, objective=obj, group_weight=wgroup,
               group_residual=res, group_info=info, group_freq=group_freq, err_scale=np.ones(K),
               err_scale_psi0=np.ones(J), downweighted=downweighted)
    if mpow is not None and dpow is not None and nvis is not None:
        mpow, dpow, nvis = (np.where(valid_cell, np.asarray(a, dtype=float), 0.) * wcell for a in (mpow, dpow, nvis))
        chi2 = np.sum(dpow + mpow) - 2 * obj
        chi2_free = np.sum(dpow + mpow - 2 * np.abs(Sw))
        n = np.sum(nvis)
        # residuals P and Pbar per visibility: 4 n real numbers. With H = -Hessian of the objective,
        # the Hessian of chi^2 is 2 H, so Cov = sigma_r^2 (J^T W J)^-1 = sigma_r^2 H^-1, sigma_r^2 the
        # residual variance per real number and unit weight
        npar = int(np.sum(valid_rm)) + (int(np.sum(valid_psi)) if fitpsi0 else 0)
        sigma2_real = chi2 / max(4 * n - npar, 1)
        z = Sw * np.exp(-2j * beta)
        h_cell = 4 * z.real
        npar = K + J if fitpsi0 else K
        H = np.zeros((npar, npar))
        idx = np.arange(K)
        H[idx, idx] = np.bincount(rm_of_row, weights=np.sum(h_cell * lam2 ** 2, axis=1), minlength=K)
        if fitpsi0:
            jdx = K + np.arange(J)
            H[jdx, jdx] = np.bincount(psi_of_rm[rm_of_row], weights=np.sum(h_cell, axis=1), minlength=J)
            cross = np.bincount(rm_of_row, weights=np.sum(h_cell * lam2, axis=1), minlength=K)
            H[idx, K + psi_of_rm] = H[K + psi_of_rm, idx] = cross
        use = np.concatenate([valid_rm, valid_psi]) if fitpsi0 else valid_rm
        cov = np.full((npar, npar), np.nan)
        try:
            cov[np.ix_(use, use)] = sigma2_real * np.linalg.inv(H[np.ix_(use, use)])
        except np.linalg.LinAlgError:
            pass
        # error scaling: reduced chi^2 of the (weighted) group residuals, which are N(0, 1) in units
        # of sqrt(sigma2_real / info) when psi0 + RM lambda^2 describes the data down to the noise
        scale_k = np.ones(K)
        scale_j = np.ones(J)
        if sigma2_real > 0 and ng >= 3:
            ok = info > 0
            r2 = np.where(ok, wgroup * res ** 2 * info / sigma2_real, 0.)
            chi2_k = np.bincount(rm_of_row, weights=np.sum(r2, axis=1), minlength=K)
            dof_k = np.bincount(rm_of_row, weights=np.sum(np.where(ok, wgroup, 0.), axis=1), minlength=K) - 1.
            chi2_j = np.bincount(psi_of_rm, weights=np.where(valid_rm, chi2_k, 0.), minlength=J)
            dof_j = np.bincount(psi_of_rm, weights=np.where(valid_rm, dof_k, 0.), minlength=J) - (1. if fitpsi0 else 0.)
            scale_j = np.where(dof_j > 0, np.sqrt(np.maximum(1., chi2_j / np.maximum(dof_j, 1e-9))), 1.)
            scale_k = np.where(dof_k >= 2, np.sqrt(np.maximum(1., chi2_k / np.maximum(dof_k, 1e-9))),
                               scale_j[psi_of_rm])
        D = np.concatenate([scale_k, scale_j]) if fitpsi0 else scale_k
        cov = cov * D[:, None] * D[None, :]
        out.update(chi2=float(chi2), chi2_free=float(chi2_free), nvis=float(n), sigma2=float(2 * sigma2_real),
                   rm_err=np.sqrt(np.abs(np.diag(cov)[:K])),
                   psi0_err=np.sqrt(np.abs(np.diag(cov)[K:])) if fitpsi0 else np.zeros(J),
                   err_scale=scale_k, err_scale_psi0=scale_j)
    return out


def fit_psi0_rm(S, lam2, mpow=None, dpow=None, nvis=None, rmmax=10., rmstep=None, niter=50, fitpsi0=True,
                psi0_init=None, robust=True, ngroup=ROBUST_NGROUP):
    """
    Fit of beta(t, nu) = psi0 + RM_t lambda^2 to the cell sums of one MS: one psi0 for all time
    blocks, one RM per time block (fit_joint with one row per time block).

    Parameters
    ----------
    S : np.ndarray
        Complex cell sums, shape (ntime, nfreq).
    lam2 : np.ndarray
        lambda^2 (m^2) of the frequency blocks, shape (nfreq,).
    mpow, dpow, nvis, rmmax, rmstep, niter, fitpsi0, psi0_init, robust, ngroup
        See fit_joint.

    Returns
    -------
    dict
        As fit_joint, with psi0, psi0_err and err_scale_psi0 as numbers, rm, rm_err and err_scale per
        time block and valid (ntime,) the time blocks with data.
    """
    S = np.asarray(S, dtype=complex)
    nt = S.shape[0]
    out = fit_joint(S, lam2, np.arange(nt), np.zeros(nt, dtype=int), mpow=mpow, dpow=dpow, nvis=nvis,
                    rmmax=rmmax, rmstep=rmstep, niter=niter, fitpsi0=fitpsi0, psi0_init=psi0_init,
                    robust=robust, ngroup=ngroup)
    out['psi0'] = float(out['psi0'][0])
    out['psi0_err'] = float(out['psi0_err'][0])
    out['err_scale_psi0'] = float(out['err_scale_psi0'][0])
    out['valid'] = out.pop('valid_rm')
    out.pop('valid_psi')
    return out


def mean_rm(fit):
    """Inverse-variance weighted time-mean RM of a fit_psi0_rm result (plain mean without errors)."""
    rm, err = np.asarray(fit['rm']), np.asarray(fit['rm_err'])
    ok = np.isfinite(rm)
    if np.all(np.isfinite(err[ok])) and np.all(err[ok] > 0):
        w = 1. / err[ok] ** 2
        return float(np.sum(w * rm[ok]) / np.sum(w)), float(1. / np.sqrt(np.sum(w)))
    return float(np.mean(rm[ok])), np.nan


def gauge_offsets(fits, reference='mean'):
    """
    The common (psi0, RM) offset to subtract from every observation's fit.

    The alignment is invariant under one rotation psi0_c + RM_c lambda^2 common to all observations
    and the model; this fixes it. reference='mean': the inverse-variance weighted mean of psi0 and of
    the time-mean RM over all observations becomes 0. Otherwise reference is the index of the
    observation whose psi0 and time-mean RM become 0.

    Parameters
    ----------
    fits : list of dict
        fit_psi0_rm results, one per observation.
    reference : str or int, optional
        'mean' (default) or an index into fits.

    Returns
    -------
    tuple of float
        psi0_c (rad), rm_c (rad/m^2).
    """
    psi = np.array([f['psi0'] for f in fits])
    rms = [mean_rm(f) for f in fits]
    rmmean = np.array([r[0] for r in rms])
    if reference != 'mean':
        k = int(reference)
        return float(psi[k]), float(rmmean[k])
    perr = np.array([f['psi0_err'] for f in fits])
    rerr = np.array([r[1] for r in rms])
    wp = 1. / perr ** 2 if np.all(np.isfinite(perr) & (perr > 0)) else np.ones(len(fits))
    wr = 1. / rerr ** 2 if np.all(np.isfinite(rerr) & (rerr > 0)) else np.ones(len(fits))
    psi_c = 0.5 * np.angle(np.sum(wp * np.exp(2j * psi)))  # psi0 is defined modulo pi
    rm_c = np.sum(wr * rmmean) / np.sum(wr)
    return float(psi_c), float(rm_c)


def fill_rm_gaps(times, rm):
    """
    RM_t with the time blocks without a solution (NaN) filled by linear interpolation in time, and the
    nearest solution beyond the first and last one. DP3 applycal does not use h5parm weights: a block
    written as 0 with weight 0 would be applied as no rotation, so the h5parm writers fill the gaps.
    """
    rm = np.asarray(rm, dtype=float)
    ok = np.isfinite(rm)
    if not np.any(ok):
        raise ValueError('fill_rm_gaps: no time block has an RM solution')
    return np.interp(np.asarray(times, dtype=float), np.asarray(times, dtype=float)[ok], rm[ok])


def beta_model(psi0, rm, lam2):
    """
    beta(t, nu) = psi0 + RM_t lambda^2, shape (ntime, nfreq); psi0 one value or one per time block.
    NaN RM_t gives NaN rows.
    """
    psi0 = np.asarray(psi0, dtype=float)
    if psi0.ndim:
        psi0 = psi0[:, None]
    return psi0 + np.asarray(rm, dtype=float)[:, None] * np.asarray(lam2, dtype=float)[None, :]


def write_h5parm(h5parm, beta, times, freqs, ant_names, ant_positions, phase_center, feedtype,
                 direction='pointing'):
    """
    Write the rotation beta(t, nu) (radians, (ntime, nfreq), the same for every antenna) as an h5parm
    that DP3 applycal applies to remove it: rotation000 (linear feeds, axes time, freq, ant, dir) or
    phase000 with RR = +beta, LL = -beta (circular feeds, axes time, freq, ant, dir, pol). NaN cells get
    value 0 and weight 0; DP3 applycal ignores the weights, so fill gaps first (fill_rm_gaps).
    An existing file is overwritten.
    """
    import os
    from losoto.h5parm import h5parm as H5parm
    beta = np.asarray(beta, dtype=float)
    nant = len(ant_names)
    valid = np.isfinite(beta)
    if os.path.exists(h5parm):
        os.remove(h5parm)
    H = H5parm(h5parm, readonly=False)
    solset = H.makeSolset('sol000')
    solset.obj.antenna.append([(name, pos) for name, pos in zip(ant_names, ant_positions)])
    solset.obj.source.append([(direction, list(phase_center))])
    if feedtype == 'linear':
        vals = np.repeat(np.where(valid, beta, 0.)[:, :, None, None], nant, axis=2)
        wgt = np.repeat(valid[:, :, None, None], nant, axis=2).astype(float)
        solset.makeSoltab('rotation', 'rotation000', axesNames=['time', 'freq', 'ant', 'dir'],
                          axesVals=[times, freqs, list(ant_names), [direction]], vals=vals, weights=wgt)
    elif feedtype == 'circular':
        b = np.where(valid, beta, 0.)[:, :, None, None, None]
        vals = np.repeat(np.concatenate([b, -b], axis=4), nant, axis=2)
        wgt = np.repeat(np.repeat(valid[:, :, None, None, None], 2, axis=4), nant, axis=2).astype(float)
        solset.makeSoltab('phase', 'phase000', axesNames=['time', 'freq', 'ant', 'dir', 'pol'],
                          axesVals=[times, freqs, list(ant_names), [direction], ['RR', 'LL']], vals=vals,
                          weights=wgt)
    else:
        H.close()
        raise ValueError('feedtype should be linear or circular')
    H.close()


def fit_from_sums(sumsfile, rmmax=10., fitpsi0=True, psi0_init=None):
    """fit_psi0_rm on the sums saved by the PolAlign DP3 step (<h5parm>.sums.npz)."""
    d = np.load(sumsfile)
    lam2 = (C_LIGHT / d['freqs']) ** 2
    return fit_psi0_rm(d['sum'], lam2, mpow=d['mpow'], dpow=d['dpow'], nvis=d['nvis'], rmmax=rmmax,
                       fitpsi0=fitpsi0, psi0_init=psi0_init)


def block_durations(sums):
    """Duration (s) of every solution interval in a sums file (from time_edges, else the spacing)."""
    if 'time_edges' in sums:
        edges = np.asarray(sums['time_edges'], dtype=float)
        return edges[:, 1] - edges[:, 0]
    t = np.asarray(sums['time'], dtype=float)
    return np.full(len(t), np.median(np.diff(t)) if len(t) > 1 else 0.)


def parameter_maps(times, durations, weights, msgroup, psi0_solint=None):
    """
    RM and psi0 parameters of the solution intervals of several MSs.

    Within a group, the intervals of MSs that cover the same time (MSs split in frequency) share an
    RM: an interval joins an RM parameter whose time is within half the shorter of the two intervals,
    if that parameter has no interval of the same MS yet. Intervals of MSs at other times (MSs split
    in time) get their own RM parameters, so an RM never spans the gap between two MSs. psi0 is one
    parameter per group, or with psi0_solint (seconds) one per psi0 interval: the RM parameters of a
    group, in time order, are split into round(time span / psi0_solint) contiguous parts with equal
    amounts of data (weights), so that no psi0 interval is left with little data.

    Parameters
    ----------
    times, durations, weights : list of np.ndarray
        Per MS: centre time (s), duration (s) and amount of data (for example the number of
        visibilities) of every solution interval.
    msgroup : list of int
        Group of every MS.
    psi0_solint : float or None, optional
        psi0 interval in seconds; None gives one psi0 per group.

    Returns
    -------
    tuple
        rm_of_row (list per MS: global RM parameter of every interval), psi_of_rm (K,) global psi0
        parameter of every RM parameter, group_of_psi (J,) group of every psi0 parameter.
    """
    rm_of_row = [np.zeros(len(t), dtype=int) for t in times]
    psi_of_rm, group_of_psi = [], []
    nrm = 0
    for g in sorted(set(msgroup)):
        rows = [(float(t), float(d), float(w), m, i) for m in range(len(times)) if msgroup[m] == g
                for i, (t, d, w) in enumerate(zip(times[m], durations[m], weights[m]))]
        rows.sort()
        params = []  # [time, duration, set of MSs, weight]
        for t, d, w, m, i in rows:
            match = None
            for k in range(len(params) - 1, -1, -1):
                tp, dp, mss, _ = params[k]
                if t - tp > max(d, dp):
                    break
                if m not in mss and abs(t - tp) < 0.5 * min(d, dp):
                    match = k
                    break
            if match is None:
                params.append([t, d, {m}, w])
                match = len(params) - 1
            else:
                params[match][2].add(m)
                params[match][3] += w
            rm_of_row[m][i] = nrm + match
        tp = np.array([p[0] for p in params])
        wp = np.array([p[3] for p in params], dtype=float)
        npsi = 1
        if psi0_solint is not None and psi0_solint > 0 and len(params) > 1:
            span = (tp[-1] + 0.5 * params[-1][1]) - (tp[0] - 0.5 * params[0][1])
            npsi = max(1, int(round(span / psi0_solint)))
        if npsi > 1:
            wpos = np.where(wp > 0, wp, 0.)
            total = wpos.sum()
            if total > 0:
                mid = np.cumsum(wpos) - 0.5 * wpos
                part = np.minimum(npsi - 1, np.floor(mid / total * npsi)).astype(int)
            else:
                part = np.minimum(npsi - 1, (np.arange(len(params)) * npsi) // len(params))
            _, part = np.unique(part, return_inverse=True)
        else:
            part = np.zeros(len(params), dtype=int)
        psi_of_rm.extend(len(group_of_psi) + part)
        group_of_psi.extend([g] * (int(part.max()) + 1))
        nrm += len(params)
    return rm_of_row, np.array(psi_of_rm, dtype=int), np.array(group_of_psi, dtype=int)


def _circular_mean(psi, err):
    """Inverse-variance weighted mean of angles defined modulo pi, and its uncertainty."""
    psi, err = np.asarray(psi, dtype=float), np.asarray(err, dtype=float)
    ok = np.isfinite(psi)
    if not np.any(ok):
        return np.nan, np.nan
    if np.all(np.isfinite(err[ok]) & (err[ok] > 0)):
        w = 1. / err[ok] ** 2
        return float(0.5 * np.angle(np.sum(w * np.exp(2j * psi[ok])))), float(1. / np.sqrt(np.sum(w)))
    return float(0.5 * np.angle(np.sum(np.exp(2j * psi[ok])))), np.nan


def fit_groups(sumsfiles, msgroup, psi0_solint=None, rmmax=10., fitpsi0=True):
    """
    Fit the MSs of every group together from the sums of their PolAlign runs (fit_joint): psi0 shared
    by the group (per psi0 interval with psi0_solint), RM per solution interval, shared only by MSs
    that cover the same time (parameter_maps).

    Parameters
    ----------
    sumsfiles : list of str
        <h5parm>.sums.npz files of the PolAlign DP3 step, one per MS.
    msgroup : list of int
        Group of every MS.
    psi0_solint : float or None, optional
        psi0 interval in seconds; None gives one psi0 per group.
    rmmax : float, optional
        RM search range (rad/m^2). Default 10.
    fitpsi0 : bool, optional
        Fit psi0 (default).

    Returns
    -------
    tuple
        fits (list per MS of dicts as fit_psi0_rm, with psi0 the weighted mean over the MS's psi0
        intervals and in addition psi0_t, psi0_err_t per solution interval, group, n_psi0 and
        n_ms_group) and groupfits (dict per group: psi0, psi0_err, rm, rm_err for gauge_offsets).
    """
    sums = [np.load(f) for f in sumsfiles]
    times = [np.asarray(d['time'], dtype=float) for d in sums]
    durations = [block_durations(d) for d in sums]
    weights = [np.sum(np.asarray(d['nvis'], dtype=float), axis=1) for d in sums]
    rm_of_row, psi_of_rm, group_of_psi = parameter_maps(times, durations, weights, msgroup, psi0_solint)
    fits = [None] * len(sums)
    groupfits = {}
    for g in sorted(set(msgroup)):
        members = [m for m in range(len(sums)) if msgroup[m] == g]
        nf = max(sums[m]['sum'].shape[1] for m in members)
        nrow = sum(sums[m]['sum'].shape[0] for m in members)
        S = np.zeros((nrow, nf), dtype=complex)
        lam2 = np.full((nrow, nf), np.nan)
        mpow, dpow, nvis = np.zeros((nrow, nf)), np.zeros((nrow, nf)), np.zeros((nrow, nf))
        rows, r0 = {}, 0
        for m in members:
            d = sums[m]
            nt, f = d['sum'].shape
            S[r0:r0 + nt, :f] = d['sum']
            lam2[r0:r0 + nt, :f] = (C_LIGHT / np.asarray(d['freqs'], dtype=float)) ** 2
            mpow[r0:r0 + nt, :f], dpow[r0:r0 + nt, :f], nvis[r0:r0 + nt, :f] = d['mpow'], d['dpow'], d['nvis']
            rows[m] = slice(r0, r0 + nt)
            r0 += nt
        rm_global = np.concatenate([rm_of_row[m] for m in members])
        rm_ids = np.unique(rm_global)
        rm_local = np.searchsorted(rm_ids, rm_global)
        psi_ids = np.unique(psi_of_rm[rm_ids])
        psi_local = np.searchsorted(psi_ids, psi_of_rm[rm_ids])
        jf = fit_joint(S, lam2, rm_local, psi_local, mpow=mpow, dpow=dpow, nvis=nvis, rmmax=rmmax,
                       fitpsi0=fitpsi0)
        gpsi, gpsi_err = _circular_mean(np.where(jf['valid_psi'], jf['psi0'], np.nan), jf['psi0_err'])
        groupfits[g] = dict(psi0=gpsi, psi0_err=gpsi_err, rm=jf['rm'], rm_err=jf['rm_err'], n_psi0=len(psi_ids),
                            psi0_t=jf['psi0'], psi0_err_t=jf['psi0_err'], members=members)
        for m in members:
            sl = rows[m]
            k = rm_local[sl]
            j = psi_local[k]
            nt, f = sums[m]['sum'].shape
            used = np.unique(j[jf['valid_rm'][k]]) if np.any(jf['valid_rm'][k]) else np.unique(j)
            mpsi, mpsi_err = _circular_mean(jf['psi0'][used], jf['psi0_err'][used])
            info, wg = jf['group_info'][sl], jf['group_weight'][sl]
            isum = np.sum(np.where(info > 0, info, 0.))
            fits[m] = dict(
                psi0=mpsi, psi0_err=mpsi_err, psi0_t=jf['psi0'][j], psi0_err_t=jf['psi0_err'][j],
                rm=jf['rm'][k], rm_err=jf['rm_err'][k], valid=jf['valid_rm'][k], err_scale=jf['err_scale'][k],
                err_scale_psi0=float(np.max(jf['err_scale_psi0'][used])), group_weight=wg,
                group_residual=jf['group_residual'][sl], group_info=info, group_freq=jf['group_freq'],
                beta_cell=jf['beta_cell'][sl, :f], chi2=jf['chi2'], chi2_free=jf['chi2_free'], nvis=jf['nvis'],
                sigma2=jf['sigma2'], niter=jf['niter'], objective=jf['objective'],
                downweighted=float(np.sum(np.where(info > 0, (1 - wg) * info, 0.)) / isum) if isum > 0 else 0.,
                group=g, n_psi0=len(psi_ids), n_ms_group=len(members))
    return fits, groupfits


def _fill_psi0(times, psi0_t):
    """psi0 per solution interval with intervals without a solution filled as in fill_rm_gaps
    (interpolated as 2 psi0 unwrapped, psi0 being defined modulo pi)."""
    psi0_t = np.asarray(psi0_t, dtype=float)
    ok = np.isfinite(psi0_t)
    if np.all(ok):
        return psi0_t
    unwrapped = np.full(len(psi0_t), np.nan)
    unwrapped[ok] = 0.5 * np.unwrap(2 * psi0_t[ok])
    return fill_rm_gaps(times, unwrapped)


def align_and_write(sumsfiles, h5parms, reference='mean', rmmax=10., fitpsi0=True, direction='pointing',
                    msgroup=None, psi0_solint=None):
    """
    Fit the MSs from the sums of their PolAlign runs (fit_groups), fix the common gauge over all groups
    (gauge_offsets) and write one h5parm per MS, on the full channel grid of the MS.

    Parameters
    ----------
    sumsfiles : list of str
        <h5parm>.sums.npz files written by the PolAlign DP3 step, one per MS.
    h5parms : list of str
        Output h5parms, one per MS (may be the h5parms of the PolAlign runs).
    reference : str or int, optional
        'mean' (default): the gauge is the weighted mean over the groups. An index into sumsfiles:
        the group of that MS is the reference.
    rmmax : float, optional
        RM search range (rad/m^2) of the fits. Default 10.
    fitpsi0 : bool, optional
        Fit psi0 (default).
    direction : str, optional
        Direction name in the h5parms. Default 'pointing'.
    msgroup : list of int or None, optional
        Group of every MS (MSs of one observation); None: every MS is its own group.
    psi0_solint : float or None, optional
        psi0 interval in seconds; None gives one psi0 per group.

    Returns
    -------
    tuple
        fits per MS (fit_groups, before the gauge shift), (psi0_c, rm_c) the subtracted offsets,
        groupfits.
    """
    if msgroup is None:
        msgroup = list(range(len(sumsfiles)))
    fits, groupfits = fit_groups(sumsfiles, msgroup, psi0_solint=psi0_solint, rmmax=rmmax, fitpsi0=fitpsi0)
    order = sorted(groupfits)
    ref = 'mean' if reference == 'mean' else order.index(msgroup[int(reference)])
    psi_c, rm_c = gauge_offsets([groupfits[g] for g in order], reference=ref)
    for sumsfile, h5parm, fit in zip(sumsfiles, h5parms, fits):
        d = np.load(sumsfile)
        freqs = d['chan_freqs']
        rm = fill_rm_gaps(d['time'], fit['rm']) - rm_c
        psi0 = _fill_psi0(d['time'], np.where(fit['valid'], fit['psi0_t'], np.nan)) - psi_c
        beta = beta_model(psi0, rm, (C_LIGHT / freqs) ** 2)
        write_h5parm(h5parm, beta, d['time'], freqs, list(d['ant_names']), d['ant_positions'],
                     list(d['phase_center']), str(d['feedtype']), direction=direction)
    return fits, (psi_c, rm_c), groupfits
