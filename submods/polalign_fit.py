"""
Polarisation-angle alignment between observations (polalign): the numerical part, without DP3.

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


def _newton(S, lam2, valid, psi0, rm, fitpsi0, rmstep, niter):
    """
    Newton iterations of the objective sum_t,f Re(S_tf exp(-2i (psi0 + RM_t lambda2_f))) for psi0
    and RM_t. psi0 couples all time blocks: the Hessian is an arrow matrix, solved with the Schur
    complement. Returns psi0, rm, number of iterations.
    """
    rm = rm.copy()
    it = 0
    for it in range(1, niter + 1):
        beta = psi0 + rm[:, None] * lam2[None, :]
        z = S * np.exp(-2j * beta)  # Re(z) is the objective per cell
        g_cell = 2 * z.imag  # d Re(z) / d beta
        h_cell = 4 * z.real  # -d2 Re(z) / d beta2
        g_rm = np.sum(g_cell * lam2, axis=1)
        h_rm = np.sum(h_cell * lam2 ** 2, axis=1)
        h_rm = np.where(valid & (h_rm > 0), h_rm, np.inf)
        if fitpsi0:
            g_p = np.sum(g_cell)
            h_pp = np.sum(h_cell)
            h_prm = np.sum(h_cell * lam2, axis=1)
            schur = h_pp - np.sum(h_prm ** 2 / h_rm)
            dpsi = (g_p - np.sum(h_prm * g_rm / h_rm)) / schur if schur > 0 else 0.
            drm = (g_rm - h_prm * dpsi) / h_rm
        else:
            dpsi = 0.
            drm = g_rm / h_rm
        drm = np.clip(np.where(valid, drm, 0.), -rmstep, rmstep)
        psi0 += np.clip(dpsi, -0.1, 0.1)
        rm += drm
        if abs(dpsi) < 1e-9 and np.all(np.abs(drm) < 1e-9):
            break
    return psi0, rm, it


def frequency_groups(lam2, ngroup=ROBUST_NGROUP):
    """
    Group index (0 .. n-1) of every frequency block: at most ngroup groups of equal width in
    frequency over the band.
    """
    freq = C_LIGHT / np.sqrt(np.asarray(lam2, dtype=float))
    ngroup = int(min(ngroup, len(freq)))
    if ngroup < 2:
        return np.zeros(len(freq), dtype=int), 1
    edges = np.linspace(freq.min(), freq.max(), ngroup + 1)[1:-1]
    idx = np.searchsorted(edges, freq, side='right')
    used, idx = np.unique(idx, return_inverse=True)
    return idx, len(used)


def group_residuals(S, lam2, psi0, rm, groups, ngroup):
    """
    Angle residual (rad) of every (time block, frequency group) with respect to psi0 + RM_t lambda^2,
    and its information 4 |S_group| (the inverse variance of the residual per unit noise variance).
    """
    z = S * np.exp(-2j * (psi0 + np.nan_to_num(rm)[:, None] * lam2[None, :]))
    zg = np.zeros((S.shape[0], ngroup), dtype=complex)
    for g in range(ngroup):
        zg[:, g] = z[:, groups == g].sum(axis=1)
    return 0.5 * np.angle(zg), 4 * np.abs(zg)


def tukey_weights(u):
    """Tukey biweight of standardised residuals u (in units of the cut-off)."""
    return np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.)


def fit_psi0_rm(S, lam2, mpow=None, dpow=None, nvis=None, rmmax=10., rmstep=None, niter=50, fitpsi0=True,
                psi0_init=None, robust=True, ngroup=ROBUST_NGROUP):
    """
    Joint least-squares fit of beta(t, nu) = psi0 + RM_t lambda^2 to the cell sums.

    Maximises sum_t,f Re(S_tf exp(-2i (psi0 + RM_t lambda2_f))), which is the least-squares fit to
    all visibilities. psi0 is one value for all time blocks, RM_t one value per time block.

    With robust, the frequency blocks are combined in frequency groups (frequency_groups). The angle
    residual of every (time block, group) is standardised by its noise, and groups far from the fit
    are down-weighted with Tukey's biweight (cut-off ROBUST_TUKEY_C times the robust scatter of all
    standardised residuals), iterated ROBUST_NITER times. This removes, for example, RFI that affects
    part of the band in some time blocks.

    The uncertainties follow from the residual noise of the visibilities. They are scaled up when the
    group residuals scatter more than that noise (reduced chi^2 of the group residuals above 1, per
    time block for RM_t and over all blocks for psi0): structure in frequency that psi0 + RM lambda^2
    does not describe then enters the uncertainties.

    Parameters
    ----------
    S : np.ndarray
        Complex cell sums, shape (ntime, nfreq).
    lam2 : np.ndarray
        lambda^2 (m^2) of the frequency blocks, shape (nfreq,).
    mpow, dpow, nvis : np.ndarray, optional
        Model and data power and the number of visibilities per cell (ntime, nfreq), for the
        residual chi^2 and the uncertainties. Without them no uncertainties are given.
    rmmax : float, optional
        Search range of RM_t (rad/m^2), the RM of the data with respect to the model. Default 10.
    rmstep : float, optional
        Grid step of the RM search, default a tenth of the RM resolution of the band.
    niter : int, optional
        Maximum number of Newton iterations. Default 50.
    fitpsi0 : bool, optional
        Fit psi0 (default); False keeps it at psi0_init (default 0).
    psi0_init : float, optional
        Start (or fixed) value of psi0 in radians.
    robust : bool, optional
        Down-weight outlying (time block, frequency group) cells. Default True.
    ngroup : int, optional
        Number of frequency groups of the robust weighting and the error scaling. Default 24.

    Returns
    -------
    dict
        psi0 (rad), rm (ntime,), psi0_err, rm_err (NaN without power sums), valid (ntime,) time
        blocks with data, chi2, chi2_free (each cell its own beta), nvis, sigma2 (residual per unit
        weight), beta_cell (0.5 arg S, NaN for empty cells), niter, group_weight (ntime, ngroup)
        robust weights, group_residual (ntime, ngroup) angle residuals (rad), group_info (ntime, ngroup)
        their information 4 |S_group| (0 for groups without data), group_freq (ngroup,)
        mean frequency (Hz) of the groups, err_scale (ntime,) and err_scale_psi0 (factors applied to
        the uncertainties), downweighted (fraction of the group weight removed).
    """
    S = np.asarray(S, dtype=complex)
    lam2 = np.asarray(lam2, dtype=float)
    nt, nf = S.shape
    absS = np.abs(S)
    valid_cell = np.isfinite(S) & (absS > 0)
    S = np.where(valid_cell, S, 0.)
    valid = np.any(valid_cell, axis=1)
    span = np.ptp(lam2) if nf > 1 else 0.
    if span <= 0 and np.any(valid):
        raise ValueError('fit_psi0_rm: needs more than one frequency (lambda^2) to separate psi0 and RM')
    if rmstep is None:
        rmstep = 0.1 * np.pi / span  # RM resolution ~ pi / span(lambda^2) for a rotation of 2 RM lambda^2
    grid = np.arange(-rmmax, rmmax + 0.5 * rmstep, rmstep)

    # start: per time block the RM of the largest |sum_f S exp(-2i RM lambda^2)| (independent of psi0)
    phasor = np.exp(-2j * grid[:, None] * lam2[None, :])  # (ngrid, nf)
    amp = np.abs(S @ phasor.T)  # (nt, ngrid)
    rm = np.where(valid, grid[np.argmax(amp, axis=1)], 0.)
    psi0 = 0. if psi0_init is None else float(psi0_init)
    if fitpsi0 and psi0_init is None:
        psi0 = 0.5 * np.angle(np.sum(S * np.exp(-2j * rm[:, None] * lam2[None, :])))
    psi0, rm, it = _newton(S, lam2, valid, psi0, rm, fitpsi0, rmstep, niter)

    # robust reweighting of (time block, frequency group) cells
    groups, ng = frequency_groups(lam2, ngroup)
    wgroup = np.ones((nt, ng))
    if robust and ng >= 4:
        for _ in range(ROBUST_NITER):
            res, info = group_residuals(S, lam2, psi0, rm, groups, ng)
            u = res * np.sqrt(info)
            ok = info > 0
            if np.sum(ok) < 4:
                break
            scale = 1.4826 * np.median(np.abs(u[ok]))
            if not scale > 0:
                break
            wnew = np.where(ok, tukey_weights(u / (ROBUST_TUKEY_C * scale)), 0.)
            # a time block keeps at least its best group (all-zero weights would drop the block)
            for t in np.flatnonzero(valid & ok.any(axis=1) & (wnew.sum(axis=1) == 0)):
                wnew[t, np.argmax(np.where(ok[t], info[t], -1))] = 1.
            if np.allclose(wnew, wgroup, atol=1e-3):
                break
            wgroup = wnew
            psi0, rm, it2 = _newton(S * wgroup[:, groups], lam2, valid, psi0, rm, fitpsi0, rmstep, niter)
            it += it2
    wcell = wgroup[:, groups]
    Sw = S * wcell
    psi0 = float(_wrap(psi0))
    beta = psi0 + rm[:, None] * lam2[None, :]
    obj = np.sum((Sw * np.exp(-2j * beta)).real)
    beta_cell = np.where(valid_cell, 0.5 * np.angle(S), np.nan)
    res, info = group_residuals(S, lam2, psi0, rm, groups, ng)
    group_freq = np.array([np.mean(C_LIGHT / np.sqrt(lam2[groups == g])) for g in range(ng)])
    wsum_all = np.sum(np.where(info > 0, info, 0.))
    downweighted = float(np.sum(np.where(info > 0, (1 - wgroup) * info, 0.)) / wsum_all) if wsum_all > 0 else 0.

    out = dict(psi0=psi0, rm=np.where(valid, rm, np.nan), valid=valid, beta_cell=beta_cell, niter=it,
               psi0_err=np.nan, rm_err=np.full(nt, np.nan), chi2=np.nan, chi2_free=np.nan, nvis=np.nan,
               sigma2=np.nan, objective=obj, group_weight=wgroup, group_residual=res, group_info=info, group_freq=group_freq,
               err_scale=np.ones(nt), err_scale_psi0=1., downweighted=downweighted)
    if mpow is not None and dpow is not None and nvis is not None:
        mpow, dpow, nvis = (np.where(valid_cell, np.asarray(a, dtype=float), 0.) * wcell for a in (mpow, dpow, nvis))
        chi2 = np.sum(dpow + mpow) - 2 * obj
        chi2_free = np.sum(dpow + mpow - 2 * np.abs(Sw))
        n = np.sum(nvis)
        # residuals P and Pbar per visibility: 4 n real numbers. With H = -Hessian of the objective,
        # the Hessian of chi^2 is 2 H, so Cov = sigma_r^2 (J^T W J)^-1 = sigma_r^2 H^-1, sigma_r^2 the
        # residual variance per real number and unit weight
        npar = int(np.sum(valid)) + (1 if fitpsi0 else 0)
        sigma2_real = chi2 / max(4 * n - npar, 1)
        z = Sw * np.exp(-2j * beta)
        h_cell = 4 * z.real
        npar = nt + 1 if fitpsi0 else nt
        H = np.zeros((npar, npar))
        idx = np.arange(nt)
        H[idx, idx] = np.sum(h_cell * lam2 ** 2, axis=1)
        if fitpsi0:
            H[nt, nt] = np.sum(h_cell)
            H[idx, nt] = H[nt, idx] = np.sum(h_cell * lam2, axis=1)
        use = np.concatenate([valid, [True]]) if fitpsi0 else valid
        cov = np.full((npar, npar), np.nan)
        try:
            cov[np.ix_(use, use)] = sigma2_real * np.linalg.inv(H[np.ix_(use, use)])
        except np.linalg.LinAlgError:
            pass
        # error scaling: reduced chi^2 of the (weighted) group residuals, which are N(0, 1) in units
        # of sqrt(sigma2_real / info) when psi0 + RM lambda^2 describes the data down to the noise
        scale_t = np.ones(nt)
        scale_all = 1.
        if sigma2_real > 0 and ng >= 3:
            ok = info > 0
            r2 = np.where(ok, wgroup * res ** 2 * info / sigma2_real, 0.)
            dof_t = np.sum(np.where(ok, wgroup, 0.), axis=1) - 1.  # one RM per block
            chi2_t = np.sum(r2, axis=1)
            dof_all = np.sum(dof_t[valid]) - (1. if fitpsi0 else 0.)
            if dof_all > 0:
                scale_all = float(np.sqrt(max(1., np.sum(chi2_t[valid]) / dof_all)))
            scale_t = np.where(dof_t >= 2, np.sqrt(np.maximum(1., chi2_t / np.maximum(dof_t, 1e-9))), scale_all)
        D = np.concatenate([scale_t, [scale_all]]) if fitpsi0 else scale_t
        cov = cov * D[:, None] * D[None, :]
        out.update(chi2=float(chi2), chi2_free=float(chi2_free), nvis=float(n), sigma2=float(2 * sigma2_real),
                   rm_err=np.sqrt(np.abs(np.diag(cov)[:nt])),
                   psi0_err=float(np.sqrt(abs(cov[nt, nt]))) if fitpsi0 else 0.,
                   err_scale=scale_t, err_scale_psi0=scale_all)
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
    """beta(t, nu) = psi0 + RM_t lambda^2, shape (ntime, nfreq); NaN RM_t gives NaN rows."""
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


def align_and_write(sumsfiles, h5parms, reference='mean', rmmax=10., fitpsi0=True, direction='pointing'):
    """
    Fit every observation from the sums of its PolAlign run, fix the common gauge over all of them
    (gauge_offsets) and write one h5parm per observation, on the full channel grid of its MS.

    Parameters
    ----------
    sumsfiles : list of str
        <h5parm>.sums.npz files written by the PolAlign DP3 step, one per observation.
    h5parms : list of str
        Output h5parms, one per observation (may be the h5parms of the PolAlign runs).
    reference : str or int, optional
        'mean' (default) or the index of the reference observation, see gauge_offsets.
    rmmax : float, optional
        RM search range (rad/m^2) of the fits. Default 10.
    fitpsi0 : bool, optional
        Fit psi0 per observation (default).
    direction : str, optional
        Direction name in the h5parms. Default 'pointing'.

    Returns
    -------
    tuple
        list of fit_psi0_rm results (before the gauge shift), (psi0_c, rm_c) the subtracted offsets.
    """
    fits = [fit_from_sums(f, rmmax=rmmax, fitpsi0=fitpsi0) for f in sumsfiles]
    psi_c, rm_c = gauge_offsets(fits, reference=reference)
    for sumsfile, h5parm, fit in zip(sumsfiles, h5parms, fits):
        d = np.load(sumsfile)
        freqs = d['chan_freqs']
        rm = fill_rm_gaps(d['time'], fit['rm']) - rm_c
        beta = beta_model(fit['psi0'] - psi_c, rm, (C_LIGHT / freqs) ** 2)
        write_h5parm(h5parm, beta, d['time'], freqs, list(d['ant_names']), d['ant_positions'],
                     list(d['phase_center']), str(d['feedtype']), direction=direction)
    return fits, (psi_c, rm_c)
