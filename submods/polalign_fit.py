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


def stokes_i_vis(vis, feedtype):
    """Stokes I visibilities: (XX + YY)/2 or (RR + LL)/2."""
    if feedtype not in ('linear', 'circular'):
        raise ValueError('feedtype should be linear or circular, not ' + str(feedtype))
    return 0.5 * (vis[..., 0] + vis[..., 3])


def cell_terms(data, model, weights, flags, feedtype, leakage=False):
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
    leakage : bool, optional
        Also return the terms of the leakage of Stokes I into Q + iU of the data (leakage_fraction).

    Returns
    -------
    tuple of np.ndarray
        s (complex), dpow, mpow, n (number of visibilities used, 0 or 1), and with leakage
        lsum = w (P_d conj(I_d) + conj(Pbar_d) I_d) (complex) and ipow = 2 w |I_d|^2, each with the
        shape of data without the last axis.
    """
    ok = ~np.any(flags, axis=-1) & np.all(np.isfinite(data), axis=-1) & np.all(np.isfinite(model), axis=-1)
    w = np.where(ok, np.min(weights, axis=-1), 0.)
    ok &= w > 0
    data = np.where(ok[..., None], data, 0.)
    pd, pbd = polarised_vis(data, feedtype)
    pm, pbm = polarised_vis(np.where(ok[..., None], model, 0.), feedtype)
    s = w * (pd * np.conj(pm) + np.conj(pbd) * pbm)
    dpow = w * (np.abs(pd) ** 2 + np.abs(pbd) ** 2)
    mpow = w * (np.abs(pm) ** 2 + np.abs(pbm) ** 2)
    if not leakage:
        return s, dpow, mpow, ok.astype(float)
    i_d = stokes_i_vis(data, feedtype)
    lsum = w * (pd * np.conj(i_d) + np.conj(pbd) * i_d)
    ipow = 2 * w * np.abs(i_d) ** 2
    return s, dpow, mpow, ok.astype(float), lsum, ipow


def leakage_fraction(lsum, ipow, rm_of_row=None, K=None):
    """
    Fraction of Stokes I that appears in Q + iU of the data at Faraday depth 0, |sum lsum| / sum ipow,
    per row of the sums (nrow, nfreq), or per RM parameter with rm_of_row and K. Instrumental leakage
    is at Faraday depth 0 and follows Stokes I; polarised emission at other Faraday depths averages
    out over the band. NaN where there is no Stokes I.
    """
    lrow = np.sum(np.asarray(lsum, dtype=complex), axis=1)
    irow = np.sum(np.asarray(ipow, dtype=float), axis=1)
    if rm_of_row is not None:
        lrow = np.bincount(rm_of_row, weights=lrow.real, minlength=K) \
            + 1j * np.bincount(rm_of_row, weights=lrow.imag, minlength=K)
        irow = np.bincount(rm_of_row, weights=irow, minlength=K)
    return np.where(irow > 0, np.abs(lrow) / np.where(irow > 0, irow, 1.), np.nan)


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


RMRATE_DEFAULT = 0.3  # rad/m^2 per hour: standard deviation of the RM random walk of the time-resolved fit
TRACK_WINDOW = 8.  # the grid search of the RM track considers steps up to this many random-walk sigmas
CONTAMINATION_EXCLUDE = 2.  # RM resolutions around the track left out of the search for a competing peak
CONTAMINATION_NSIGMA = 3.  # a competing peak this many noise sigmas above the track leaves the interval out
FALLBACK_STIFFNESS = 1e6  # prior precision of a fallback track (one RM) relative to the data curvature of an interval


def rm_prior_pairs(rm_time, rm_track, rmrate):
    """
    Random-walk prior of RM(t): consecutive RM parameters (in time) of every track (observation) and
    the precision 1 / (rmrate dt)^2 of their difference, with rmrate in rad/m^2 per hour and dt in
    seconds (at least 1 s).

    Returns
    -------
    tuple
        a, b (indices of the pairs), prec (precision per pair), chains (list of index arrays: the RM
        parameters of every track in time order), pair_chain (chain of every pair).
    """
    rm_time = np.asarray(rm_time, dtype=float)
    rm_track = np.zeros(len(rm_time), dtype=int) if rm_track is None else np.asarray(rm_track, dtype=int)
    a, b, dt, chains, pair_chain = [], [], [], [], []
    for c, tr in enumerate(np.unique(rm_track)):
        idx = np.flatnonzero(rm_track == tr)
        idx = idx[np.argsort(rm_time[idx], kind='stable')]
        chains.append(idx)
        a.extend(idx[:-1])
        b.extend(idx[1:])
        dt.extend(np.diff(rm_time[idx]))
        pair_chain.extend([c] * (len(idx) - 1))
    q = rmrate * np.maximum(np.asarray(dt, dtype=float), 1.) / 3600.
    return (np.array(a, dtype=int), np.array(b, dtype=int), 1. / q ** 2, chains,
            np.array(pair_chain, dtype=int))


def _prior_grad(prior, rm):
    """L RM, the gradient of the random-walk penalty 0.5 sum prec (RM_a - RM_b)^2 = 0.5 RM^T L RM."""
    K = len(rm)
    d = prior['prec'] * (rm[prior['a']] - rm[prior['b']])
    return np.bincount(prior['a'], weights=d, minlength=K) - np.bincount(prior['b'], weights=d, minlength=K)


def _viterbi(score, grid, chain, prec):
    """
    Most probable path on the RM grid along one chain of RM parameters: maximises
    sum_i score[chain[i], g_i] - sum_i prec[i] / 2 (grid[g_i+1] - grid[g_i])^2, with prec[i] the
    precision of the step chain[i] -> chain[i+1]. Steps beyond TRACK_WINDOW random-walk sigmas are not
    considered. Returns the grid index of every chain element and the maximum.
    """
    G = len(grid)
    n = len(chain)
    step = grid[1] - grid[0] if G > 1 else 1.
    best = np.array(score[chain[0]], dtype=float)
    back = np.zeros((n, G), dtype=int)
    for i in range(1, n):
        p = prec[i - 1]
        W = G - 1 if not p > 0 else min(G - 1, int(np.ceil(TRACK_WINDOW / np.sqrt(p) / step)))
        val = np.full(G, -np.inf)
        arg = np.zeros(G, dtype=int)
        for s in range(-W, W + 1):  # from grid index g + s to g
            lo, hi = max(0, -s), min(G, G - s)
            if hi <= lo:
                continue
            c = best[lo + s:hi + s] - 0.5 * p * (s * step) ** 2
            better = c > val[lo:hi]
            val[lo:hi] = np.where(better, c, val[lo:hi])
            arg[lo:hi] = np.where(better, np.arange(lo, hi) + s, arg[lo:hi])
        best = score[chain[i]] + val
        back[i] = arg
    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(best))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path, float(best[path[-1]])


def _track_terms(S, lam2, rm_of_row, psi_of_rm, psi0, rm):
    """
    Gradient and curvature (minus the Hessian) of sum Re(S exp(-2i beta)): per RM parameter g_rm and
    h_rm, per psi0 parameter g_psi and h_psi, and per RM parameter the RM-psi0 cross term.
    """
    K, J = len(rm), len(psi0)
    psi_of_row = psi_of_rm[rm_of_row]
    beta = psi0[psi_of_row][:, None] + rm[rm_of_row][:, None] * lam2
    z = S * np.exp(-2j * beta)
    g_cell = 2 * z.imag
    h_cell = 4 * z.real
    g_rm = np.bincount(rm_of_row, weights=np.sum(g_cell * lam2, axis=1), minlength=K)
    h_rm = np.bincount(rm_of_row, weights=np.sum(h_cell * lam2 ** 2, axis=1), minlength=K)
    g_psi = np.bincount(psi_of_row, weights=np.sum(g_cell, axis=1), minlength=J)
    h_psi = np.bincount(psi_of_row, weights=np.sum(h_cell, axis=1), minlength=J)
    cross = np.bincount(rm_of_row, weights=np.sum(h_cell * lam2, axis=1), minlength=K)
    return g_rm, g_psi, h_rm, h_psi, cross


def _arrow_system(h_rm, h_psi, cross, sig2, prior, psi_of_rm, use_psi):
    """
    The posterior precision of the time-resolved fit in arrow form: the RM parameters of the active
    tracks in time order (prior['perm']) have a tridiagonal block (data curvature / sig2 plus the
    random walk), the psi0 parameters of use_psi a diagonal block, and every RM parameter is coupled
    to its psi0 parameter. Returns the diagonal and off-diagonal of the RM block, the coupling B
    (nrm, npsi), the psi0 block C, and the parameter indices of both.
    """
    K = len(h_rm)
    perm = prior['perm']
    n = len(perm)
    pos = np.full(K, -1)
    pos[perm] = np.arange(n)
    a, b, prec = prior['a'], prior['b'], prior['prec']
    pdiag = np.bincount(a, weights=prec, minlength=K) + np.bincount(b, weights=prec, minlength=K)
    ad = h_rm[perm] / sig2 + pdiag[perm]
    off = np.zeros(max(n - 1, 0))
    ok = (pos[a] >= 0) & (pos[b] >= 0)
    off[np.minimum(pos[a], pos[b])[ok]] = -prec[ok]  # consecutive in time: adjacent in perm
    jidx = np.flatnonzero(use_psi)
    jpos = np.full(len(use_psi), -1)
    jpos[jidx] = np.arange(len(jidx))
    B = np.zeros((n, len(jidx)))
    jj = jpos[psi_of_rm[perm]]
    B[np.flatnonzero(jj >= 0), jj[jj >= 0]] = cross[perm][jj >= 0] / sig2
    C = np.diag(h_psi[jidx] / sig2)
    return ad, off, B, C, perm, jidx


def _tridiag_solve(ad, off, rhs):
    """Solve A x = rhs for the symmetric positive definite tridiagonal A (LinAlgError otherwise)."""
    from scipy.linalg import solveh_banded
    ab = np.zeros((2, len(ad)))
    ab[0, 1:] = off
    ab[1] = ad
    return solveh_banded(ab, rhs)


def _tridiag_inv_diag(ad, off):
    """
    Diagonal of the inverse of a symmetric positive definite tridiagonal matrix (O(n)); entries where
    the recursion loses its precision (a stiff prior, as for a fallback track) are solved directly.
    """
    n = len(ad)
    dl, dr = np.empty(n), np.empty(n)
    dl[0] = ad[0]
    for i in range(1, n):
        dl[i] = ad[i] - off[i - 1] ** 2 / dl[i - 1]
    dr[n - 1] = ad[n - 1]
    for i in range(n - 2, -1, -1):
        dr[i] = ad[i] - off[i] ** 2 / dr[i + 1]
    denom = dl + dr - ad
    out = np.empty(n)
    ok = denom > 1e-8 * np.abs(ad)
    out[ok] = 1. / denom[ok]
    bad = np.flatnonzero(~ok)
    for start in range(0, len(bad), 256):
        cols = bad[start:start + 256]
        e = np.zeros((n, len(cols)))
        e[cols, np.arange(len(cols))] = 1.
        out[cols] = _tridiag_solve(ad, off, e)[cols, np.arange(len(cols))]
    return out


def _arrow_solve(ad, off, B, C, g_r, g_p):
    """Solve [[A, B], [B^T, C]] [x, y] = [g_r, g_p] with A tridiagonal (Schur complement of A)."""
    if B.shape[1] == 0:
        return _tridiag_solve(ad, off, g_r), np.zeros(0)
    X = _tridiag_solve(ad, off, np.column_stack([g_r, B]))
    x0, AinvB = X[:, 0], X[:, 1:]
    schur = C - B.T @ AinvB
    np.linalg.cholesky(schur)  # LinAlgError when not positive definite
    y = np.linalg.solve(schur, g_p - B.T @ x0)
    return x0 - AinvB @ y, y


def _arrow_variances(ad, off, B, C):
    """Diagonal of the inverse of the arrow matrix of _arrow_solve: (RM part, psi0 part)."""
    var_r = _tridiag_inv_diag(ad, off)
    if B.shape[1] == 0:
        return var_r, np.zeros(0)
    AinvB = _tridiag_solve(ad, off, B)
    sinv = np.linalg.inv(C - B.T @ AinvB)
    return var_r + np.einsum('ij,jk,ik->i', AinvB, sinv, AinvB), np.diag(sinv)


def _newton_track(S, lam2, rm_of_row, psi_of_rm, psi0, rm, fitpsi0, rmstep, niter, sig2, prior, active_rm):
    """
    Newton iterations of the posterior sum Re(S exp(-2i beta)) / sig2 - 0.5 RM^T L RM (L the
    random-walk prior, rm_prior_pairs) over the RM parameters of the active tracks (prior['perm']) and
    their psi0 parameters (with fitpsi0), with Levenberg damping where the posterior is not concave.
    Returns psi0, rm, number of iterations.
    """
    rm = rm.copy()
    psi0 = psi0.copy()
    J = len(psi0)
    use_psi = (np.bincount(psi_of_rm, weights=active_rm.astype(float), minlength=J) > 0) if fitpsi0 \
        else np.zeros(J, dtype=bool)
    if len(prior['perm']) == 0:
        return psi0, rm, 0
    it = 0
    for it in range(1, niter + 1):
        g_rm, g_psi, h_rm, h_psi, cross = _track_terms(S, lam2, rm_of_row, psi_of_rm, psi0, rm)
        ad, off, B, C, perm, jidx = _arrow_system(h_rm, h_psi, cross, sig2, prior, psi_of_rm, use_psi)
        g_r = (g_rm / sig2 - _prior_grad(prior, rm))[perm]
        g_p = (g_psi / sig2)[jidx]
        da = np.where(np.abs(ad) > 0, np.abs(ad), 1.)
        dc = np.where(np.abs(np.diag(C)) > 0, np.abs(np.diag(C)), 1.)
        x, y = np.zeros(len(perm)), np.zeros(len(jidx))
        mu = 0.
        for _ in range(30):
            try:
                x, y = _arrow_solve(ad + mu * da, off, B, C + mu * np.diag(dc), g_r, g_p)
                break
            except np.linalg.LinAlgError:
                mu = 1e-3 if mu == 0 else 10 * mu
        drm = np.clip(x, -rmstep, rmstep)
        dpsi = np.clip(y, -0.1, 0.1)
        rm[perm] += drm
        psi0[jidx] += dpsi
        if np.all(np.abs(drm) < 1e-9) and np.all(np.abs(dpsi) < 1e-9):
            break
    return psi0, rm, it


def contamination_index(S, lam2, rm_of_row, K, grid, amp, rm, resolution, noise=None, exclude=CONTAMINATION_EXCLUDE):
    """
    Per RM parameter: the strongest peak of its RM spectrum |sum S exp(-2i phi lambda^2)| (psi0 free)
    further than exclude RM resolutions from rm, divided by the spectrum at rm. Above 1 something
    other than the model (for example instrumental leakage at Faraday depth 0, which appears at minus
    the RM of the model) dominates the interval. 0 when the search range has nothing that far away.
    With noise (the noise standard deviation of the spectrum per RM parameter) also the excess of that
    peak over the spectrum at rm in units of the noise.
    """
    z = np.sum(S * np.exp(-2j * rm[rm_of_row][:, None] * lam2), axis=1)
    at = np.abs(np.bincount(rm_of_row, weights=z.real, minlength=K) + 1j * np.bincount(rm_of_row, weights=z.imag,
                                                                                         minlength=K))
    far = np.abs(grid[None, :] - rm[:, None]) > exclude * resolution
    comp = np.max(np.where(far, np.abs(amp), 0.), axis=1) if amp.shape[1] else np.zeros(K)
    ratio = np.where(at > 0, comp / np.where(at > 0, at, 1.), np.where(comp > 0, np.inf, 0.))
    if noise is None:
        return ratio
    noise = np.asarray(noise, dtype=float)
    return ratio, np.where(noise > 0, (comp - at) / np.where(noise > 0, noise, 1.), np.where(comp > at, np.inf, 0.))


def _fit_errors(S, lam2, valid_cell, wcell, rowscale, mpow, dpow, nvis, rm_of_row, psi_of_rm, psi0, rm,
                valid_rm, valid_psi, fitpsi0, res, info, wgroup, ng, prior=None, data_scale=None):
    """
    Residual noise, error scaling and covariance of a fit (see fit_joint).

    The visibilities enter with the weights wcell * rowscale[row] (robust group weights and interval
    weights). Without prior (no random walk) the covariance is sigma2_real H^-1 scaled by the error
    scale per parameter. With the prior (_fit_track), it is the posterior covariance
    (H_s / sigma2_real + L)^-1, with H_s the Hessian of the data weighted with data_scale (interval
    weight / err_scale^2 per row), over the RM parameters of the active tracks and their psi0.

    Returns
    -------
    dict
        chi2, chi2_free, n, sigma2_real, var (variances of RM_0..RM_K-1 and, with fitpsi0,
        psi0_0..psi0_J-1; NaN for parameters not fitted), scale_k (K,), scale_j (J,), objective.
    """
    K, J = len(rm), len(psi0)
    w = wcell * rowscale[:, None]
    Sw = S * w
    psi_row, rm_row = psi0[psi_of_rm[rm_of_row]], rm[rm_of_row]
    beta = psi_row[:, None] + rm_row[:, None] * lam2
    obj = np.sum((Sw * np.exp(-2j * beta)).real)
    mpow, dpow, nvis = (np.where(valid_cell, np.asarray(a, dtype=float), 0.) * w for a in (mpow, dpow, nvis))
    chi2 = np.sum(dpow + mpow) - 2 * obj
    chi2_free = np.sum(dpow + mpow - 2 * np.abs(Sw))
    n = np.sum(nvis)
    # residuals P and Pbar per visibility: 4 n real numbers. With H = -Hessian of the objective,
    # the Hessian of chi^2 is 2 H, so Cov = sigma_r^2 (J^T W J)^-1 = sigma_r^2 H^-1, sigma_r^2 the
    # residual variance per real number and unit weight
    npar = int(np.sum(valid_rm)) + (int(np.sum(valid_psi)) if fitpsi0 else 0)
    sigma2_real = chi2 / max(4 * n - npar, 1)
    # error scaling: reduced chi^2 of the (weighted) group residuals, which are N(0, 1) in units
    # of sqrt(sigma2_real / info) when psi0 + RM lambda^2 describes the data down to the noise
    scale_k = np.ones(K)
    scale_j = np.ones(J)
    if sigma2_real > 0 and ng >= 3:
        ok = info > 0
        r2 = np.where(ok, wgroup * res ** 2 * info / sigma2_real, 0.)
        chi2_k = np.bincount(rm_of_row, weights=np.sum(r2, axis=1), minlength=K)
        dof_k = np.bincount(rm_of_row, weights=np.sum(np.where(ok, wgroup, 0.), axis=1), minlength=K) - 1.
        wk = np.ones(K)
        if prior is not None:  # intervals left out of the fit do not count for psi0
            wk = np.bincount(rm_of_row, weights=rowscale, minlength=K) / np.maximum(np.bincount(rm_of_row, minlength=K), 1)
        chi2_j = np.bincount(psi_of_rm, weights=np.where(valid_rm, wk * chi2_k, 0.), minlength=J)
        dof_j = np.bincount(psi_of_rm, weights=np.where(valid_rm, wk * dof_k, 0.), minlength=J) - (1. if fitpsi0 else 0.)
        scale_j = np.where(dof_j > 0, np.sqrt(np.maximum(1., chi2_j / np.maximum(dof_j, 1e-9))), 1.)
        scale_k = np.where(dof_k >= 2, np.sqrt(np.maximum(1., chi2_k / np.maximum(dof_k, 1e-9))),
                           scale_j[psi_of_rm])
    npar = K + J if fitpsi0 else K
    var = np.full(npar, np.nan)
    if prior is None:
        use = np.concatenate([valid_rm, valid_psi]) if fitpsi0 else valid_rm
        cov = np.full((npar, npar), np.nan)
        z = Sw * np.exp(-2j * beta)
        h_cell = 4 * z.real
        H = np.zeros((npar, npar))
        idx = np.arange(K)
        H[idx, idx] = np.bincount(rm_of_row, weights=np.sum(h_cell * lam2 ** 2, axis=1), minlength=K)
        if fitpsi0:
            jdx = K + np.arange(J)
            H[jdx, jdx] = np.bincount(psi_of_rm[rm_of_row], weights=np.sum(h_cell, axis=1), minlength=J)
            cross = np.bincount(rm_of_row, weights=np.sum(h_cell * lam2, axis=1), minlength=K)
            H[idx, K + psi_of_rm] = H[K + psi_of_rm, idx] = cross
        try:
            cov[np.ix_(use, use)] = sigma2_real * np.linalg.inv(H[np.ix_(use, use)])
        except np.linalg.LinAlgError:
            pass
        D = np.concatenate([scale_k, scale_j]) if fitpsi0 else scale_k
        var = np.diag(cov) * D ** 2
    elif sigma2_real > 0 and len(prior['perm']):
        active_rm = np.zeros(K, dtype=bool)
        active_rm[prior['perm']] = True
        use_psi = (np.bincount(psi_of_rm, weights=active_rm.astype(float), minlength=J) > 0) if fitpsi0 \
            else np.zeros(J, dtype=bool)
        _, _, h_rm, h_psi, cross = _track_terms(S * wcell * data_scale[:, None], lam2, rm_of_row, psi_of_rm, psi0, rm)
        ad, off, B, C, perm, jidx = _arrow_system(h_rm, h_psi, cross, sigma2_real, prior, psi_of_rm, use_psi)
        try:
            var_r, var_p = _arrow_variances(ad, off, B, C)
            var[perm] = var_r
            if fitpsi0:
                var[K + jidx] = var_p
        except np.linalg.LinAlgError:
            pass
    return dict(chi2=float(chi2), chi2_free=float(chi2_free), n=float(n), sigma2_real=float(sigma2_real), var=var,
                scale_k=scale_k, scale_j=scale_j, objective=float(obj))


def _robust_group_weights(S, lam2, psi_row, rm_row, groups, ng, valid_row):
    """New Tukey weights of the (row, frequency group) cells (see fit_joint), or None to stop."""
    res, info = group_residuals(S, lam2, psi_row, rm_row, groups, ng)
    u = res * np.sqrt(info)
    ok = info > 0
    if np.sum(ok) < 4:
        return None
    scale = 1.4826 * np.median(np.abs(u[ok]))
    if not scale > 0:
        return None
    wnew = np.where(ok, tukey_weights(u / (ROBUST_TUKEY_C * scale)), 0.)
    # a row keeps at least its best group (all-zero weights would drop the interval)
    for r in np.flatnonzero(valid_row & ok.any(axis=1) & (wnew.sum(axis=1) == 0)):
        wnew[r, np.argmax(np.where(ok[r], info[r], -1))] = 1.
    return wnew


def _track_start(amp, grid, chains, chain_prec, active_chain, psi_of_rm, J, wint, sig2, fitpsi0, psi0_init,
                 constant=None):
    """
    Start of the time-resolved fit: the most probable RM track on the grid (_viterbi) with the psi0 of
    the track (score Re(spectrum exp(-2i psi0))), alternated with the psi0 update until the track no
    longer changes. The first psi0 is that of the anchor, the RM of the largest coherent sum of the
    spectra over each psi0 parameter: the model has one psi0, whereas a contamination whose phase
    changes from interval to interval (such as the image of time-variable leakage) averages out there.
    psi0 free per interval would let such a contamination win where it is stronger than the model.
    The tracks of constant (a bool per track) get one RM.
    """
    K = amp.shape[0]
    ampw = amp * wint[:, None]

    def track(score):
        out = np.zeros(K, dtype=int)
        total = 0.
        for c, chain in enumerate(chains):
            if not active_chain[c]:
                continue
            if constant is not None and constant[c]:
                total_score = np.sum(score[chain], axis=0)
                out[chain] = int(np.argmax(total_score))
                total += float(np.max(total_score))
            else:
                out[chain], value = _viterbi(score, grid, chain, chain_prec[c])
                total += value
        return out, total

    def psi_of(idx, psi0):
        if not fitpsi0:
            return psi0
        zp = np.zeros(J, dtype=complex)
        np.add.at(zp, psi_of_rm, ampw[np.arange(K), idx])
        return np.where(np.abs(zp) > 0, 0.5 * np.angle(zp), psi0)

    def refine(psi0):
        idx, value = None, -np.inf
        for _ in range(5):
            new, value = track((ampw * np.exp(-2j * psi0[psi_of_rm])[:, None]).real / sig2)
            psi0 = psi_of(new, psi0)
            if idx is not None and np.array_equal(new, idx):
                break
            idx = new
        return grid[idx], psi0, value

    if psi0_init is not None or not fitpsi0:
        return refine(np.array(np.broadcast_to(np.asarray(0. if psi0_init is None else psi0_init, dtype=float),
                                               (J,))))[:2]
    coh = np.zeros((J, ampw.shape[1]), dtype=complex)
    np.add.at(coh, psi_of_rm, ampw)
    anchor = np.argmax(np.abs(coh), axis=1)
    psi0 = np.where(np.abs(coh[np.arange(J), anchor]) > 0, 0.5 * np.angle(coh[np.arange(J), anchor]), 0.)
    return refine(psi0)[:2]


def _loo_prediction(y, var, chain, qvar):
    """
    Prediction of every element of a random-walk chain from all other elements: forward and backward
    Kalman passes with measurements y (variance var, inf for none) and step variances qvar (one per
    step, len(chain) - 1). Returns the mean and variance of the prediction (variance inf without any
    other measurement).
    """
    n = len(chain)
    yv, vv = y[chain], var[chain]
    mL, VL = np.zeros(n), np.full(n, np.inf)
    mR, VR = np.zeros(n), np.full(n, np.inf)
    m, V = 0., np.inf
    for i in range(n):  # left to right: prediction before the measurement of element i
        if i:
            V = V + qvar[i - 1]
        mL[i], VL[i] = m, V
        if np.isfinite(vv[i]):
            m, V = (yv[i], vv[i]) if not np.isfinite(V) else ((m / V + yv[i] / vv[i]) / (1. / V + 1. / vv[i]),
                                                             1. / (1. / V + 1. / vv[i]))
    m, V = 0., np.inf
    for i in range(n - 1, -1, -1):
        if i < n - 1:
            V = V + qvar[i]
        mR[i], VR[i] = m, V
        if np.isfinite(vv[i]):
            m, V = (yv[i], vv[i]) if not np.isfinite(V) else ((m / V + yv[i] / vv[i]) / (1. / V + 1. / vv[i]),
                                                             1. / (1. / V + 1. / vv[i]))
    pL = np.where(np.isfinite(VL), 1. / np.where(np.isfinite(VL), VL, 1.), 0.)
    pR = np.where(np.isfinite(VR), 1. / np.where(np.isfinite(VR), VR, 1.), 0.)
    p = pL + pR
    mean = np.where(p > 0, (pL * mL + pR * mR) / np.where(p > 0, p, 1.), np.nan)
    return mean, np.where(p > 0, 1. / np.where(p > 0, p, 1.), np.inf)


def _own_rm(S, lam2, rm_of_row, psi_of_rm, psi0, rm, rmstep, valid_rm):
    """
    The RM of every interval alone, psi0 fixed: Newton iterations of its own data, from the track.
    Returns own RM (NaN when the data of the interval have no maximum there) and the curvature h of
    its objective (sum Re(S exp(-2i beta))) at it.
    """
    K = len(rm)
    psi_row = psi0[psi_of_rm[rm_of_row]][:, None]
    own = rm.copy()
    h = np.zeros(K)
    for _ in range(10):
        z = S * np.exp(-2j * (psi_row + own[rm_of_row][:, None] * lam2))
        g = np.bincount(rm_of_row, weights=np.sum(2 * z.imag * lam2, axis=1), minlength=K)
        h = np.bincount(rm_of_row, weights=np.sum(4 * z.real * lam2 ** 2, axis=1), minlength=K)
        step = np.where(h > 0, np.clip(g / np.where(h > 0, h, 1.), -rmstep, rmstep), 0.)
        own += step
        if np.all(np.abs(step) < 1e-9):
            break
    return np.where(valid_rm & (h > 0), own, np.nan), h


def _innovations(own, h, sk, wint, sig2, valid_rm, chains, chain_prec):
    """
    Leave-one-out check of every interval against the RM track: its own RM (_own_rm, variance
    sig2 sk^2 / h) against the RM that the other intervals of its track predict for it
    (_loo_prediction, the intervals with their weights wint). Returns the innovation in units of its
    standard deviation: inf when the data of the interval have no maximum near the track, NaN without
    data or without a prediction.
    """
    K = len(own)
    good = valid_rm & np.isfinite(own) & (h > 0)
    v = np.where(good, sig2 * sk ** 2 / np.where(h > 0, h, 1.), np.inf)
    meas_var = np.where(good & (wint > 0), v / np.where(wint > 0, wint, 1.), np.inf)
    y = np.where(good, own, 0.)
    u = np.full(K, np.nan)
    for chain, prec in zip(chains, chain_prec):
        mean, var = _loo_prediction(y, meas_var, chain, 1. / np.asarray(prec, dtype=float))
        u[chain] = np.where(np.isfinite(var), (y[chain] - mean) / np.sqrt(var + v[chain]), np.nan)
    return np.where(valid_rm & ~good, np.inf, np.where(valid_rm, u, np.nan))


def _fit_track(S, lam2, valid_cell, valid_row, valid_rm, valid_psi, rm_of_row, psi_of_rm, mpow, dpow, nvis, amp,
               grid, rmstep, resolution, niter, fitpsi0, psi0_init, robust, groups, ng, rm_time, rm_track, rmrate):
    """
    Time-resolved fit of fit_joint with a random-walk prior on RM(t) (see fit_joint). Returns psi0, rm,
    wgroup, wint (interval weights), sk (error scale per RM parameter), the prior (a, b, prec of the
    pairs and perm, the RM parameters of the tracks with data in time order), niter and the track
    diagnostics.
    """
    K, J = len(psi_of_rm), len(valid_psi)
    a, b, prec, chains, pair_chain = rm_prior_pairs(rm_time, rm_track, rmrate)
    active_chain = np.array([bool(np.any(valid_rm[c])) for c in chains])
    active_rm = np.zeros(K, dtype=bool)
    for c, chain in enumerate(chains):
        active_rm[chain] = active_chain[c]
    vm, dm, nv = (np.where(valid_cell, np.asarray(x, dtype=float), 0.) for x in (mpow, dpow, nvis))
    # noise variance per real number and unit weight, from the fit of a free angle per cell
    sig2 = np.sum(dm + vm - 2 * np.abs(S)) / max(4 * np.sum(nv) - np.sum(valid_cell), 1)
    if not sig2 > 1e-12 * np.sum(dm + vm) / max(4 * np.sum(nv), 1):  # (nearly) noise-free data
        sig2 = 1e-12 * np.sum(dm + vm) / max(4 * np.sum(nv), 1) or 1e-30
    sig2_floor = 1e-12 * np.sum(dm + vm) / max(4 * np.sum(nv), 1)
    fallback = np.zeros(len(chains), dtype=bool)

    perm = np.concatenate([chain for c, chain in enumerate(chains) if active_chain[c]] + [np.zeros(0, dtype=int)])

    # largest possible curvature of the data term of every RM parameter, for the prior of a fallback
    hmax = np.bincount(rm_of_row, weights=np.sum(4 * np.abs(S) * lam2 ** 2, axis=1), minlength=K) / sig2

    def make_prior(fallback):
        p = prec.copy()
        for c in np.flatnonzero(fallback):
            p[pair_chain == c] = FALLBACK_STIFFNESS * max(float(np.max(hmax[chains[c]])), 1e-30)
        chain_prec = [p[pair_chain == c] for c in range(len(chains))]
        return dict(a=a, b=b, prec=p, perm=perm), chain_prec

    prior, chain_prec = make_prior(fallback)
    wint = np.ones(K)
    rm, psi0 = _track_start(amp, grid, chains, chain_prec, active_chain, psi_of_rm, J, wint, sig2, fitpsi0, psi0_init)
    # intervals where a peak far from the track is significantly stronger than the track: left out; a
    # track without any other interval falls back to one RM for the whole track. The noise of the
    # spectrum: Var(S) = 2 sig2 mpow per cell (complex), so sig2 sum mpow per real part
    amp_noise = np.sqrt(sig2 * np.bincount(rm_of_row, weights=np.sum(vm, axis=1), minlength=K))
    contamination, excess = contamination_index(S, lam2, rm_of_row, K, grid, amp, rm, resolution, noise=amp_noise)
    clean = ~(excess > CONTAMINATION_NSIGMA)
    for c, chain in enumerate(chains):
        data = chain[valid_rm[chain]]
        if not active_chain[c]:
            continue
        # the anchor: the RM of the largest sum of the spectra over the track, which is coherent in time
        # for the model and not for a contamination whose phase changes; a track that does not span
        # the anchor follows something else (at high S/N small RM steps can follow its phase)
        anchor = grid[np.argmax(np.abs(np.sum(amp[data], axis=0)))]
        away = (anchor < rm[data].min() - CONTAMINATION_EXCLUDE * resolution
                or anchor > rm[data].max() + CONTAMINATION_EXCLUDE * resolution)
        if away or not np.any(clean[data]):
            fallback[c] = True
            clean[chain] = True
    if np.any(fallback):
        prior, chain_prec = make_prior(fallback)
    if not np.all(clean[valid_rm]) or np.any(fallback):
        wint = clean.astype(float)
        rm, psi0 = _track_start(amp, grid, chains, chain_prec, active_chain, psi_of_rm, J, wint, sig2, fitpsi0,
                                psi0_init, constant=fallback)
        contamination, excess = contamination_index(S, lam2, rm_of_row, K, grid, amp, rm, resolution,
                                                    noise=amp_noise)
    nrow = S.shape[0]
    wgroup = np.ones((nrow, ng))
    sk = np.ones(K)
    it = 0
    u = np.full(K, np.nan)
    own = np.full(K, np.nan)

    def newton(psi0, rm):
        wcell = np.take_along_axis(wgroup, groups, axis=1)
        data_scale = (wint / sk ** 2)[rm_of_row]
        return _newton_track(S * wcell * data_scale[:, None], lam2, rm_of_row, psi_of_rm, psi0, rm, fitpsi0, rmstep,
                             niter, sig2, prior, active_rm)

    done = False
    for _ in range(ROBUST_NITER + 1):
        psi0, rm, it2 = newton(psi0, rm)
        it += it2
        wcell = np.take_along_axis(wgroup, groups, axis=1)
        data_scale = (wint / sk ** 2)[rm_of_row]
        # the frequency structure of an interval (robust group weights, error scale) is judged around
        # its own RM, so that the pull of the prior does not count as structure
        own, h = _own_rm(S * wcell, lam2, rm_of_row, psi_of_rm, psi0, rm, rmstep, valid_rm)
        psi_row, own_row = psi0[psi_of_rm[rm_of_row]], np.where(np.isfinite(own), own, rm)[rm_of_row]
        wg_new = wgroup
        if robust and ng >= 4:
            w = _robust_group_weights(S, lam2, psi_row, own_row, groups, ng, valid_row)
            wg_new = wgroup if w is None else w
            # contaminated intervals keep all their frequency groups: down-weighting would keep the
            # groups where the contamination happens to agree with the track and hide it from the
            # error scale, which is what lowers their weight
            wg_new = np.where((~clean)[rm_of_row][:, None], 1., wg_new)
        res, info = group_residuals(S, lam2, psi_row, own_row, groups, ng)
        e = _fit_errors(S, lam2, valid_cell, np.take_along_axis(wg_new, groups, axis=1), wint[rm_of_row], mpow, dpow,
                        nvis, rm_of_row, psi_of_rm, psi0, rm, valid_rm, valid_psi, fitpsi0, res, info, wg_new, ng,
                        prior=prior, data_scale=data_scale)
        sig2_new = max(e['sigma2_real'], sig2_floor)
        sk_new = e['scale_k']
        u = _innovations(own, h, sk_new, wint, sig2_new, valid_rm, chains, chain_prec)
        # interval weights: Tukey biweight of the innovation. Contaminated intervals (left out of the
        # choice of the track) come back in when their own RM near the track agrees with the others
        wint_new = clean.astype(float)
        if robust:
            ok = valid_rm & clean & np.isfinite(u)
            scale = max(1., 1.4826 * np.median(np.abs(u[ok]))) if np.any(ok) else 1.
            wint_new = np.where(np.isnan(u), clean.astype(float),
                                tukey_weights(np.nan_to_num(u, posinf=1e9) / (ROBUST_TUKEY_C * scale)))
        for c, chain in enumerate(chains):  # a track keeps at least its interval closest to the track
            data = chain[valid_rm[chain]]
            if active_chain[c] and len(data) and not np.any(wint_new[data] > 0):
                wint_new[data[np.argmin(np.where(np.isfinite(u[data]), np.abs(u[data]), np.inf))]] = 1.
        done = (np.allclose(wg_new, wgroup, atol=1e-3) and np.allclose(wint_new, wint, atol=1e-3)
                and np.allclose(sk_new, sk, rtol=1e-3))
        wgroup, wint, sk, sig2 = wg_new, wint_new, sk_new, sig2_new
        if done:
            break
    if not done:  # the fit with the last weights
        psi0, rm, it2 = newton(psi0, rm)
        it += it2
    fallback_rm = np.zeros(K, dtype=bool)
    for c, chain in enumerate(chains):
        fallback_rm[chain] = fallback[c]
    diag = dict(interval_weight=wint, contamination=contamination, contaminated=~clean & ~fallback_rm & valid_rm,
                rm_own=own, innovation=u, fallback=fallback_rm, rmrate=float(rmrate))
    return psi0, rm, wgroup, wint, sk, prior, it, diag


def fit_joint(S, lam2, rm_of_row, psi_of_rm, mpow=None, dpow=None, nvis=None, rmmax=10., rmstep=None, niter=50,
              fitpsi0=True, psi0_init=None, robust=True, ngroup=ROBUST_NGROUP, rm_time=None, rm_track=None,
              rmrate=None):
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

    Time-resolved fit (rm_time and rmrate > 0 given, more than one RM parameter, and mpow, dpow and
    nvis given): RM(t) of every track (rm_track, an observation) has a random-walk prior: the
    difference of two consecutive RM parameters has the standard deviation rmrate * dt (rmrate in
    rad/m^2 per hour, dt in hours). The fit maximises the posterior:
      - start: the most probable track on the RM grid (Viterbi), with the psi0 of the track, so that a
        single interval cannot jump to another maximum of its spectrum (a side lobe at a multiple of
        pi / mean(lambda^2), or the image of the leakage at minus the RM of the model);
      - intervals whose spectrum has a peak more than CONTAMINATION_EXCLUDE resolutions from the track
        that is stronger than the spectrum at the track by more than CONTAMINATION_NSIGMA noise sigmas
        (contamination index above 1, significantly; 'contaminated') are left out of the choice of the
        track; when no interval of a track is usable, or when the track does not span the anchor (the
        RM of the largest sum of the spectra of the track, coherent in time for the model), the track
        gets one RM;
      - Newton iterations of the posterior; intervals are weighted with the Tukey biweight of their
        innovation (own RM near the track against the RM the other intervals predict, in standard
        deviations, scaled by its robust scatter), contaminated intervals included: they count again
        when they agree with the others, else they are bridged by the prior. The data of an interval
        are weighted by 1 / err_scale^2;
      - the uncertainties are those of the posterior.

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
    rm_time : np.ndarray, optional
        Time (s) of every RM parameter, for the time-resolved fit.
    rm_track : np.ndarray, optional
        Track (observation) of every RM parameter; default one track.
    rmrate : float, optional
        Standard deviation of the RM change per hour of the random-walk prior (rad/m^2 per hour);
        None or 0: no prior, every RM parameter is fitted on its own.

    Returns
    -------
    dict
        Per psi0 parameter: psi0 (rad), psi0_err, err_scale_psi0, valid_psi. Per RM parameter: rm
        (NaN without data), rm_err, err_scale, valid_rm. Per row: group_weight, group_residual (rad),
        group_info (4 |S_group|, 0 without data) (nrow, ngroup), beta_cell (nrow, nfreq; 0.5 arg S,
        NaN for empty cells). Overall: group_freq (ngroup,) mean frequency (Hz) of the groups, chi2,
        chi2_free (each cell its own beta), nvis, sigma2 (residual per unit weight), objective, niter,
        downweighted (fraction of the group weight removed), track (time-resolved fit used). With
        track, per RM parameter: interval_weight (0: left out, bridged by the prior), contamination
        (contamination_index), contaminated (left out of the choice of the track), rm_own (the RM of the interval alone, near the track), innovation
        (standard deviations), fallback (one RM for the track); and rmrate.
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

    # RM spectrum of every RM parameter on the grid: sum S exp(-2i RM lambda^2)
    amp = np.zeros((K, len(grid)), dtype=complex)
    for i, g in enumerate(grid):
        amp[:, i] = np.bincount(rm_of_row, weights=np.sum(S * np.exp(-2j * g * lam2), axis=1).real, minlength=K) \
            + 1j * np.bincount(rm_of_row, weights=np.sum(S * np.exp(-2j * g * lam2), axis=1).imag, minlength=K)
    groups, ng = frequency_groups(np.where(known, lam2_all, np.nan), ngroup, valid=known)
    nrow = S.shape[0]
    have_errors = mpow is not None and dpow is not None and nvis is not None

    def row_params(psi0, rm):
        return psi0[psi_of_rm[rm_of_row]], rm[rm_of_row]

    track = (rm_time is not None and rmrate is not None and rmrate > 0 and K > 1 and have_errors
             and np.any(valid_row))
    wint = np.ones(K)
    if track:
        psi0, rm, wgroup, wint, sk, prior, it, track_diag = _fit_track(
            S, lam2, valid_cell, valid_row, valid_rm, valid_psi, rm_of_row, psi_of_rm, mpow, dpow, nvis, amp, grid,
            rmstep, np.pi / span, niter, fitpsi0, psi0_init, robust, groups, ng, rm_time, rm_track, rmrate)
    else:
        # start: per RM parameter the RM of the largest |sum S exp(-2i RM lambda^2)| (independent of psi0)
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
        wgroup = np.ones((nrow, ng))
        if robust and ng >= 4:
            for _ in range(ROBUST_NITER):
                wnew = _robust_group_weights(S, lam2, *row_params(psi0, rm), groups, ng, valid_row)
                if wnew is None or np.allclose(wnew, wgroup, atol=1e-3):
                    break
                wgroup = wnew
                wc = np.take_along_axis(wgroup, groups, axis=1)
                psi0, rm, it2 = _newton(S * wc, lam2, valid_rm, rm_of_row, psi_of_rm, psi0, rm, fitpsi0, rmstep,
                                        niter)
                it += it2
    wcell = np.take_along_axis(wgroup, groups, axis=1)
    Sw = S * wcell * wint[rm_of_row][:, None]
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
               err_scale_psi0=np.ones(J), downweighted=downweighted, track=bool(track))
    if have_errors:
        if track:
            own = track_diag['rm_own']
            res_own, _ = group_residuals(S, lam2, psi_row, np.where(np.isfinite(own), own, rm)[rm_of_row], groups, ng)
            e = _fit_errors(S, lam2, valid_cell, wcell, wint[rm_of_row], mpow, dpow, nvis, rm_of_row, psi_of_rm, psi0,
                            rm, valid_rm, valid_psi, fitpsi0, res_own, info, wgroup, ng, prior=prior,
                            data_scale=(wint / sk ** 2)[rm_of_row])
        else:
            e = _fit_errors(S, lam2, valid_cell, wcell, np.ones(nrow), mpow, dpow, nvis, rm_of_row, psi_of_rm, psi0,
                            rm, valid_rm, valid_psi, fitpsi0, res, info, wgroup, ng)
        var = e['var']
        out.update(chi2=e['chi2'], chi2_free=e['chi2_free'], nvis=e['n'], sigma2=2 * e['sigma2_real'],
                   rm_err=np.sqrt(np.abs(var[:K])),
                   psi0_err=np.sqrt(np.abs(var[K:])) if fitpsi0 else np.zeros(J),
                   err_scale=e['scale_k'], err_scale_psi0=e['scale_j'])
    if track:
        out.update(track_diag)
        out['rm_own'] = np.where(valid_rm, out['rm_own'], np.nan)
    return out


def fit_psi0_rm(S, lam2, mpow=None, dpow=None, nvis=None, rmmax=10., rmstep=None, niter=50, fitpsi0=True,
                psi0_init=None, robust=True, ngroup=ROBUST_NGROUP, times=None, rmrate=None):
    """
    Fit of beta(t, nu) = psi0 + RM_t lambda^2 to the cell sums of one MS: one psi0 for all time
    blocks, one RM per time block (fit_joint with one row per time block).

    Parameters
    ----------
    S : np.ndarray
        Complex cell sums, shape (ntime, nfreq).
    lam2 : np.ndarray
        lambda^2 (m^2) of the frequency blocks, shape (nfreq,).
    mpow, dpow, nvis, rmmax, rmstep, niter, fitpsi0, psi0_init, robust, ngroup, rmrate
        See fit_joint.
    times : np.ndarray, optional
        Time (s) of every time block, for the time-resolved fit (fit_joint rm_time).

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
                    robust=robust, ngroup=ngroup, rm_time=times, rmrate=rmrate)
    out['psi0'] = float(out['psi0'][0])
    out['psi0_err'] = float(out['psi0_err'][0])
    out['err_scale_psi0'] = float(out['err_scale_psi0'][0])
    out['valid'] = out.pop('valid_rm')
    out.pop('valid_psi')
    return out


def mean_rm(fit):
    """
    Inverse-variance weighted time-mean RM of a fit_psi0_rm result (plain mean without errors). The
    intervals of a time-resolved fit enter with their interval weights (bridged intervals not at all).
    """
    rm, err = np.asarray(fit['rm'], dtype=float), np.asarray(fit['rm_err'], dtype=float)
    wint = np.asarray(fit.get('interval_weight', np.ones(len(rm))), dtype=float)
    ok = np.isfinite(rm) & (wint > 0)
    if not np.any(ok):
        ok = np.isfinite(rm)
        wint = np.ones(len(rm))
    if np.all(np.isfinite(err[ok])) and np.all(err[ok] > 0):
        w = wint[ok] / err[ok] ** 2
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


def fit_groups(sumsfiles, msgroup, psi0_solint=None, rmmax=10., fitpsi0=True, rmrate=None):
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
    rmrate : float or None, optional
        Random-walk prior of the time-resolved fit (fit_joint), rad/m^2 per hour; None or 0: none.
        Every group is one track.

    Returns
    -------
    tuple
        fits (list per MS of dicts as fit_psi0_rm, with psi0 the weighted mean over the MS's psi0
        intervals and in addition psi0_t, psi0_err_t per solution interval, group, n_psi0,
        n_ms_group, leakage per solution interval (leakage_fraction of the MSs of its RM parameter,
        None for sums without the leakage terms) and the track diagnostics of fit_joint per solution
        interval) and groupfits (dict per group: psi0, psi0_err, rm, rm_err for gauge_offsets).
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
        has_leak = all('lsum' in sums[m].files and 'ipow' in sums[m].files for m in members)
        lsum, ipow = np.zeros((nrow, nf), dtype=complex), np.zeros((nrow, nf))
        rows, r0 = {}, 0
        for m in members:
            d = sums[m]
            nt, f = d['sum'].shape
            S[r0:r0 + nt, :f] = d['sum']
            lam2[r0:r0 + nt, :f] = (C_LIGHT / np.asarray(d['freqs'], dtype=float)) ** 2
            mpow[r0:r0 + nt, :f], dpow[r0:r0 + nt, :f], nvis[r0:r0 + nt, :f] = d['mpow'], d['dpow'], d['nvis']
            if has_leak:
                lsum[r0:r0 + nt, :f], ipow[r0:r0 + nt, :f] = d['lsum'], d['ipow']
            rows[m] = slice(r0, r0 + nt)
            r0 += nt
        rm_global = np.concatenate([rm_of_row[m] for m in members])
        rm_ids = np.unique(rm_global)
        rm_local = np.searchsorted(rm_ids, rm_global)
        psi_ids = np.unique(psi_of_rm[rm_ids])
        psi_local = np.searchsorted(psi_ids, psi_of_rm[rm_ids])
        # time of every RM parameter: the mean of its intervals (of the MSs that cover the same time)
        trow = np.concatenate([times[m] for m in members])
        rm_time = np.bincount(rm_local, weights=trow, minlength=len(rm_ids)) / \
            np.maximum(np.bincount(rm_local, minlength=len(rm_ids)), 1)
        jf = fit_joint(S, lam2, rm_local, psi_local, mpow=mpow, dpow=dpow, nvis=nvis, rmmax=rmmax,
                       fitpsi0=fitpsi0, rm_time=rm_time, rmrate=rmrate)
        leak = leakage_fraction(lsum, ipow, rm_local, len(rm_ids)) if has_leak else None
        gpsi, gpsi_err = _circular_mean(np.where(jf['valid_psi'], jf['psi0'], np.nan), jf['psi0_err'])
        groupfits[g] = dict(psi0=gpsi, psi0_err=gpsi_err, rm=jf['rm'], rm_err=jf['rm_err'], n_psi0=len(psi_ids),
                            psi0_t=jf['psi0'], psi0_err_t=jf['psi0_err'], members=members)
        if jf['track']:  # bridged intervals do not count for the mean RM of the gauge
            groupfits[g]['interval_weight'] = jf['interval_weight']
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
                group=g, n_psi0=len(psi_ids), n_ms_group=len(members), track=jf['track'],
                leakage=None if leak is None else leak[k])
            if jf['track']:
                fits[m].update({key: jf[key][k] for key in ('interval_weight', 'contamination', 'contaminated',
                                                            'rm_own', 'innovation', 'fallback')}, rmrate=jf['rmrate'])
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
                    msgroup=None, psi0_solint=None, rmrate=None):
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
    rmrate : float or None, optional
        Random-walk prior of the time-resolved fit (fit_groups), rad/m^2 per hour; None or 0: none.

    Returns
    -------
    tuple
        fits per MS (fit_groups, before the gauge shift), (psi0_c, rm_c) the subtracted offsets,
        groupfits.
    """
    if msgroup is None:
        msgroup = list(range(len(sumsfiles)))
    fits, groupfits = fit_groups(sumsfiles, msgroup, psi0_solint=psi0_solint, rmmax=rmmax, fitpsi0=fitpsi0,
                                 rmrate=rmrate)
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
