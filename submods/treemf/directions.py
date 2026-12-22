"""
treeMF for several directions: the data are D_pq = sum_d g_pd conj(g_qd) M_pqd, and each direction
is solved as a one-direction treeMF problem against the residual of the others,

    R_d = D - sum_(d' != d) g_pd' conj(g_qd') M_pqd',

in a Gauss-Seidel loop over the directions, brightest (largest model power) first.

Pass 0 (cold): the directions are solved one by one in that order with the mean-field start-up;
directions not solved yet are not subtracted.
Without shared terms, the later passes refine each direction with hard sweeps against the
residual of all the others, until the gains stop changing.
With a shared delay and/or a shared phase offset (one value per station and interval for all
directions; both are instrumental), pass 0 is followed by:
- joint estimates per station from all directions:
  - delay: the profile over the delay bins P(tau) = sum_(directions, nodes of the station)
    max_TEC S(TEC, tau), with S the coherent objective of the node (as in FftFitter.fit, the
    offset free) plus its TEC prior;
  - offset: the phase of sum_(directions, nodes) sum_ch z exp(-i (TEC and delay phase));
  - then a joint Gauss-Newton refinement per station of the shared terms and the TEC (and
    unshared terms) of all its nodes in all directions (`joint_refine`): offset, TEC and delay are
    strongly correlated over a band, and fitting the shared terms with the others fixed would
    crawl along that valley;
- pass 1: every direction solved again from a cold start with the shared terms fixed at those
  estimates (the mean-field start-up over the remaining parameters, TEC alone when both are
  shared), the brightest from its pass-0 solution;
- later passes: a joint update of the shared terms, then hard sweeps per direction.

The noise variance (mean-field start-up, priors) is the residual power after fitting the model
times a complex scale and slope per baseline and block of channels (solver.noise_var_scaled), so it does not depend on the
amplitude scale of the data relative to the model: in pass 0 against the sum of the uncorrupted
model columns, later against the model visibilities of all solved directions.

Third-order term (C3, see fitter.set_c3): one value per interval for all directions, set on
both fitters (the model visibilities and every fit use it). For a C3 fitted from the data, the
log likelihood per interval over a C3 grid (the prior penalties left out) comes from the
solution at the start value, either from the brightest direction alone against the residual of
the others (`c3_profile_bright`), or from all directions together, one pass over them per grid
value (`c3_profile_all`; these passes cost about as much as the rest of the solve).

Common mode: an error shared by all stations relative to the reference (as left by pass 0, where
the directions not solved yet act as noise) is removed only very slowly by sweeps over the
stations with the reference fixed: every station is held back by its partners, which share the
error. The later passes therefore also fit the reference's nodes and then express all solutions
relative to them again (see `_sweep`), which moves the common mode in one step; the shared delay
and offset are re-referenced in the same way.
"""
import numpy as np

from submods.treemf.fitter import NEWTON_AT, NEWTON_MAX, NEWTON_TOL
from submods.treemf.solver import (_gains, _z, array_objective, build_nodes, build_nodes_collapsed,
                                   build_nodes_compiled, bulk_kernels, collapsed_layout, converge,
                                   isolate, noise_var_scaled, treemf, wide)


def _npol(sl):
    """1, or 2 for slots with the RR/LL axis (joint Faraday rotation fit)."""
    return sl["d"].shape[0] if sl["d"].ndim == 3 else 1


def model_power(slots, ndir):
    """Model power sum |m_d|^2 per direction (sqrt(w)-scaled)."""
    return model_powers(slots, ndir)[0]


def model_powers(slots, ndir):
    """The model power sum |m_d|^2 (sqrt(w)-scaled) per direction, and per slot (None without data)
    the power per baseline summed over the directions."""
    pw, per_bl = np.zeros(ndir), []
    kern = bulk_kernels()
    for sl in slots:
        if sl is None:
            per_bl.append(None)
            continue
        m = sl["m"]
        if kern:
            pb = np.zeros(m.shape[-2])
            kern.model_powers(np.ascontiguousarray(m if m.ndim == 4 else m[:, None]), pw, pb)
        else:
            m2 = np.abs(wide(m, m.ndim == 4)) ** 2
            pw += np.sum(m2, axis=tuple(range(1, m.ndim)))
            pb = np.sum(m2, axis=tuple(ax for ax in range(m.ndim) if ax != m.ndim - 2))
        per_bl.append(pb)
    return pw, per_bl


def noise_var_resid(slots, resid):
    """sigma^2 per real/imag component from the residual of all directions (includes any
    amplitude mismatch between data and model; the solve uses solver.noise_var_scaled)."""
    pr = pm = n = 0.0
    for sl, r in zip(slots, resid):
        if sl is None:
            continue
        ok = sl["w"] > 0
        npol = _npol(sl)
        pr += np.sum(np.abs(r[..., ok]) ** 2) / npol
        pm += np.sum(np.abs(wide(sl["m"][..., ok], sl["m"].ndim == 4)) ** 2) / npol
        n += ok.sum()
    if n == 0:
        return 1.0
    return max(pr / n / 2, 1e-3 * pm / n)


def _dir_slots(slots, d, resid):
    """One-direction slot dicts for direction d with data resid (per slot)."""
    return [None if sl is None else dict(a1=sl["a1"], a2=sl["a2"], d=r, m=sl["m"][d], w=sl["w"])
            for sl, r in zip(slots, resid)]


def _copies(arrays):
    return [None if x is None else x.copy() for x in arrays]


def _ants(prob):
    return [nd["ant"] for nd in prob["nodes"]]


def _channel_gains(fitter, params, prob, nu):
    """Per-channel unit gains (nnode, nchan) of each node, or (nnode, 2, nchan) with the RR/LL
    axis."""
    return np.ascontiguousarray(np.exp(1j * fitter.phase(params, nu, _ants(prob))))


def _model_vis(slots, d, g, node_of):
    """Model visibilities of direction d per slot: g_p conj(g_q) m_d, g the gains per node."""
    out = []
    for t, sl in enumerate(slots):
        if sl is None:
            out.append(None)
            continue
        g1, g2 = g[node_of[t, sl["a1"]]], g[node_of[t, sl["a2"]]]
        if g1.ndim == 3:  # (nbl, 2, nchan) -> (2, nbl, nchan) as the data
            g1, g2 = np.moveaxis(g1, 1, 0), np.moveaxis(g2, 1, 0)
        out.append(g1 * np.conj(g2) * sl["m"][d])
    return out


def _block_gains(fitter, params, prob):
    """Gains on the channel blocks per (slot, antenna), as solver.treemf's hflat."""
    return _gains(fitter, params, prob["nodes"])[prob["node_of"].ravel()]


def _tec_lp(prior, a, tecs):
    """TEC part of the log prior of antenna a on a TEC grid."""
    if prior is None or a is None or not np.isfinite(prior.sig[a]):
        return np.zeros(len(tecs))
    return -0.5 * ((tecs - prior.mu[a]) / prior.sig[a]) ** 2


def delay_profile(z, fitter, sig2, a=None, prior=None):
    """
    Objective of a node over the delay bins of `fitter` (no window centre), maximised over the
    TEC grid (and the offset): max_TEC S(TEC, tau), S as in FftFitter.fit with the TEC prior
    only (the delay prior is added once per station by the caller).
    """
    F = fitter.coherence(z, a)
    S = np.abs(F) if fitter.fit_offset else np.real(F * np.exp(-1j * fitter.cks)[None, :])
    lt = _tec_lp(prior, a, fitter.tecs)
    if np.any(lt):
        S = S + sig2 * lt[:, None]
    return S.max(axis=0)


def shared_delays(probs, params, fitter, sig2, priors, group_of, ref, active, delay_mu=None,
                  delay_sig=None, use=None):
    """
    Joint delay per antenna group (one delay for all directions and sub-solutions of an
    interval) from the summed delay profiles of the nodes of the group in all directions.

    Parameters
    ----------
    probs : list
        build_nodes result per direction (None for a direction that is not solved).
    params : list
        Parameters per direction (rows (a, b, c) per node).
    fitter : fitter.FftFitter
        The tec+phase+delay fitter (its delay bins and bound).
    sig2 : float
        Noise variance per real/imaginary component.
    priors : list
        Prior per direction (TEC part used) or None.
    group_of : numpy.ndarray
        Antenna group id per antenna (antennaconstraint, tied core).
    ref : int
        Reference antenna (its group has delay 0).
    active : list of bool
        Directions that take part.
    delay_mu, delay_sig : numpy.ndarray or None
        Per-antenna Gaussian delay prior (s) relative to the reference; inf width = none.
    use : callable or None
        use(d) sets the fitters' per-direction terms (joint Faraday rotation fit) before
        direction d is used.

    Returns
    -------
    numpy.ndarray
        Delay per antenna (s), relative to the reference; 0 where no group has data.
    """
    nant = len(group_of)
    o = np.argsort(fitter.taus)
    taus = fitter.taus[o]
    prof, first = {}, {}
    for d, prob in enumerate(probs):
        if prob is None or not active[d]:
            continue
        if use is not None:
            use(d)
        nodes = prob["nodes"]
        hflat = _block_gains(fitter, params[d], prob)
        ref_nodes = set(prob["node_of"][:, ref])
        for k, nd in enumerate(nodes):
            # the reference's nodes too (prior-free): its delay against all the others gives the
            # common mode, which is removed below
            if nd["sens"] <= 0 and k not in ref_nodes:
                continue
            z = _z(nd, hflat)
            if not np.any(np.abs(z) > 0):
                continue
            g = group_of[nd["ant"]]
            pri = None if priors is None or k in ref_nodes else priors[d]
            p = delay_profile(z, fitter, sig2, nd["ant"], pri)[o]
            prof[g] = prof.get(g, 0.0) + p
            first.setdefault(g, nd["ant"])
    out = np.zeros(nant)
    gref = group_of[ref]
    for g, p in prof.items():
        a = first[g]
        if g != gref and delay_sig is not None and np.isfinite(delay_sig[a]):
            p = p - sig2 * 0.5 * ((taus - delay_mu[a]) / delay_sig[a]) ** 2
        j = int(np.argmax(p))
        tau = taus[j]
        if 0 < j < len(taus) - 1:
            # parabolic interpolation between the delay bins
            den = p[j - 1] - 2 * p[j] + p[j + 1]
            if den < 0:
                tau += 0.5 * (p[j - 1] - p[j + 1]) / den * (taus[j + 1] - taus[j])
        out[group_of == g] = tau
    # relative to the reference again (the reference's own estimate is the common mode)
    return out - out[ref]


def shared_offsets(probs, params, fitter, group_of, ref, active, tau=None, use=None):
    """
    Joint phase offset per antenna group (one offset for all directions and sub-solutions of an
    interval): the phase of the sum over the group's nodes in all directions of
    sum_ch z exp(-i (a B(x) + c x)), with each node's TEC (a) and delay (c; the shared delay tau
    per antenna when given), relative to the reference's.

    Returns
    -------
    numpy.ndarray
        Offset per antenna (rad), relative to the reference; 0 where no group has data.
    """
    nant = len(group_of)
    acc = {}
    for d, prob in enumerate(probs):
        if prob is None or not active[d]:
            continue
        if use is not None:
            use(d)
        hflat = _block_gains(fitter, params[d], prob)
        ref_nodes = set(prob["node_of"][:, ref])
        for k, nd in enumerate(prob["nodes"]):
            if nd["sens"] <= 0 and k not in ref_nodes:
                continue
            z = _z(nd, hflat)
            if not np.any(np.abs(z) > 0):
                continue
            par = params[d][k].copy()
            par[1] = 0.0
            if tau is not None:
                par[2] = 2 * np.pi * fitter.nu[0] * tau[nd["ant"]]
            g = group_of[nd["ant"]]
            acc[g] = acc.get(g, 0.0) + np.sum(z * np.conj(fitter.gains(par, [nd["ant"]])[0]))
    out = np.zeros(nant)
    for g, v in acc.items():
        out[group_of == g] = np.angle(v)
    return np.angle(np.exp(1j * (out - out[ref])))


def joint_refine(zs, starts, x, share_b, share_c, pens=None, c_pen=None, p=1, eps3=0.0,
                 iters=50, rows=None):
    """
    Joint Gauss-Newton fit (the IRLS form of fitter.vm_refine, with its Newton steps near the
    optimum) of the nodes of one station in all directions: per node i the model a_i B(x) + b + c x on the coherent sum z_i, with b and/or
    c shared by all the nodes.

    Parameters
    ----------
    zs : list of numpy.ndarray
        Coherent sums per node (on the channel blocks x).
    starts : numpy.ndarray
        (nnode, 3) start values (a, b, c); the shared ones are taken from the first row.
    x : numpy.ndarray
        nu / nu0 of the channel blocks.
    share_b, share_c : bool
        Offset and/or delay shared by the nodes.
    pens : list or None
        Per node (mean, precision) over (a, b, c) as Prior.penalty (only the a part is used).
    c_pen : tuple or None
        (mean, precision) of the shared c.
    p, eps3 : int, float
        The fitter's basis (see fitter.basis).
    rows : list or None
        Per node (B, X): the first term's basis and x per element of z (FrFitter.stacked: the
        RR and LL rows with their bases); None: B(x) and x for every node.

    Returns
    -------
    numpy.ndarray
        (nnode, 3) refined (a, b, c).
    """
    n = len(zs)
    if rows is None:
        B = 1.0 / x ** p + (eps3 / x ** (p + 2) if eps3 else 0.0)
        rows = [(B, x)] * n
    nb = 1 if share_b else n
    # parameter vector: a_0..a_n-1, b (1 or n), c (1 or n)
    par = np.concatenate([starts[:, 0], starts[:1, 1] if share_b else starts[:, 1],
                          starts[:1, 2] if share_c else starts[:, 2]]).astype(float)
    npar = len(par)
    ib = lambda i: n + (0 if share_b else i)  # noqa: E731
    ic = lambda i: n + nb + (0 if share_c else i)  # noqa: E731
    ys = [np.angle(z) for z in zs]
    ws = [np.abs(z) for z in zs]
    pm, pp = np.zeros(npar), np.zeros(npar)
    if pens is not None:
        for i, pen in enumerate(pens):
            if pen is not None:
                pm[i], pp[i] = pen[0][0], pen[1][0]
    if c_pen is not None and share_c:
        pm[n + nb], pp[n + nb] = c_pen
    Js = []
    for i in range(n):
        B, X = rows[i]
        J = np.zeros((len(X), npar))
        J[:, i], J[:, ib(i)], J[:, ic(i)] = B, 1.0, X
        Js.append(J)
    for _ in range(iters):
        g = -pp * (par - pm)
        H = np.diag(pp.copy())
        crs = []
        for i in range(n):
            B, X = rows[i]
            r = ys[i] - (par[i] * B + par[ib(i)] + par[ic(i)] * X)
            crs.append(np.cos(r))
            g += Js[i].T @ (ws[i] * np.sin(r))
            H += (Js[i] * (ws[i] * np.maximum(crs[i], 0.05))[:, None]).T @ Js[i]
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        size, tol = np.max(np.abs(step)), 1e-10
        if size < NEWTON_AT:
            # near the optimum: the Newton step of the true Hessian (see fitter.refine_batch)
            Hn = np.diag(pp.copy())
            for i in range(n):
                Hn += (Js[i] * (ws[i] * crs[i])[:, None]).T @ Js[i]
            try:
                ev = np.linalg.eigvalsh(Hn)
                if ev[0] > 1e-8 * ev[-1]:
                    sn = np.linalg.solve(Hn, g)
                    if np.max(np.abs(sn)) < NEWTON_MAX:
                        step, size, tol = sn, np.max(np.abs(sn)), NEWTON_TOL
            except np.linalg.LinAlgError:
                pass
        par += step
        if size < tol:
            break
    out = np.zeros((n, 3))
    for i in range(n):
        out[i] = par[i], par[ib(i)], par[ic(i)]
    return out


def shared_terms(probs, params, fitter, fitter_sh, sig2, priors, group_of, ref, active, delayshare,
                 offsetshare, delay_mu=None, delay_sig=None, use=None):
    """
    Shared delay and/or offset per antenna group: the coarse estimates (shared_delays,
    shared_offsets), then joint_refine of the shared terms with the TEC (and the unshared terms)
    of all the group's nodes in all directions; relative to the reference's group. Each node
    starts from its global fit (fitter_sh) at the coarse shared terms: its previous TEC and offset
    belong to its previous delay and can be far off along the TEC-offset-delay valley.

    Returns
    -------
    numpy.ndarray, numpy.ndarray
        Delay (s) and offset (rad) per antenna, relative to the reference (zeros where not shared).
    """
    nant = len(group_of)
    tau = shared_delays(probs, params, fitter, sig2, priors, group_of, ref, active, delay_mu,
                        delay_sig, use) if delayshare else np.zeros(nant)
    boff = shared_offsets(probs, params, fitter, group_of, ref, active,
                          tau if delayshare else None, use) if offsetshare else np.zeros(nant)
    cscale = 2 * np.pi * fitter.nu[0]
    if delayshare:
        fitter_sh.set_centre(tau)
    if offsetshare:
        fitter_sh.set_offset_centre(boff)
    groups = {}
    for d, prob in enumerate(probs):
        if prob is None or not active[d]:
            continue
        if use is not None:
            use(d)
        hflat = _block_gains(fitter, params[d], prob)
        ref_nodes = set(prob["node_of"][:, ref])
        for k, nd in enumerate(prob["nodes"]):
            if nd["sens"] <= 0 and k not in ref_nodes:
                continue
            z = _z(nd, hflat)
            if not np.any(np.abs(z) > 0):
                continue
            a = nd["ant"]
            pr = None if priors is None or k in ref_nodes else priors[d]
            st = fitter_sh.fit(z, a=a, prior=pr)
            if st is None or not np.all(np.isfinite(st)):
                st = params[d][k].copy()
                if delayshare:
                    st[2] = cscale * tau[a]
                if offsetshare:
                    st[1] = boff[a]
            pen = None if pr is None else pr.penalty(a)
            # the node's sums as rows (with the RR/LL axis: both polarisations, each demodulated
            # by its RM phase, with its own TEC basis), its (a, b, c) start
            zr, B, X = fitter.stacked(z, a)
            groups.setdefault(group_of[a], []).append((zr, st[:3], pen, a, (B, X)))
    for g, items in groups.items():
        a = items[0][3]
        c_pen = None
        if delayshare and delay_sig is not None and np.isfinite(delay_sig[a]) and g != group_of[ref]:
            c_pen = (cscale * delay_mu[a], sig2 / (cscale * delay_sig[a]) ** 2)
        res = joint_refine([it[0] for it in items], np.array([it[1] for it in items]), fitter.x,
                           offsetshare, delayshare, [it[2] for it in items], c_pen, fitter.p,
                           fitter.eps3, rows=[it[4] for it in items])
        sel = group_of == g
        if delayshare:
            t = res[0, 2] / cscale
            # stay within the fitter's delay bound around the coarse estimate's bin range
            tau[sel] = np.clip(t, fitter.taus.min(), fitter.taus.max())
        if offsetshare:
            boff[sel] = res[0, 1]
    tau = tau - tau[ref]
    boff = np.angle(np.exp(1j * (boff - boff[ref])))
    return tau, boff


def rereference(params, prob, ref):
    """
    Parameters relative to the reference antenna again: each node minus the mean of the
    reference's nodes over the time slots it covers (offsets as a circular mean). The model is
    linear in the parameters, so this is the same as dividing the gains by the reference's.
    """
    node_of = prob["node_of"]
    nant = node_of.shape[1]
    out = params.copy()
    for k, nd in enumerate(prob["nodes"]):
        ts = np.unique(nd["members"] // nant)
        pr = params[node_of[ts, ref]]
        mean = pr.mean(axis=0)
        mean[1] = np.angle(np.mean(np.exp(1j * pr[:, 1])))
        out[k] = params[k] - mean
    out[:, 1] = np.angle(np.exp(1j * out[:, 1]))
    for k in set(node_of[:, ref]):
        out[k] = 0.0
    return out


def _sweep(prob, params, ref, fitter, prior):
    """Hard sweeps with the reference free too, re-referencing, then sweeps with it fixed."""
    ref_set = set(prob["node_of"][:, ref])
    par, n1 = converge(prob, params, set(), fitter, prior)
    par = rereference(par, prob, ref)
    par, n2 = converge(prob, par, ref_set, fitter, prior)
    return par, n1 + n2


class DDSolve:
    """
    State of the several-direction solve of one interval: the parameters, node problems and channel
    gains per direction, the residual of all directions, and the shared delay and offset. The model
    visibilities of a direction (each the size of the data) are not kept: they are formed from its
    gains where they are needed. With the compiled kernels (solver.bulk_kernels) the residual is
    updated in place.
    solve_dd runs it; the C3 profiles (c3_profile_bright, c3_profile_all) continue from its
    solution. Parameters as solve_dd; power: model_power of the slots, if known.
    """

    def __init__(self, slots, ndir, nant, solint, nsubs, factors, group_of, blocks, nu, fitter,
                 fitter_sh, ref, make_prior, delayshare=True, offsetshare=False, nsweep=30, T0=3.0,
                 delay_mu=None, delay_sig=None, use=None, pass_start=None, power=None):
        self.slots, self.ndir, self.nant, self.solint, self.nsubs = slots, ndir, nant, solint, nsubs
        self.group_of, self.blocks, self.nu = group_of, blocks, nu
        self.fitter, self.fitter_sh, self.ref, self.make_prior = fitter, fitter_sh, ref, make_prior
        self.delayshare, self.offsetshare = delayshare, offsetshare
        self.nsweep, self.T0, self.delay_mu, self.delay_sig = nsweep, T0, delay_mu, delay_sig
        self.shared = bool((delayshare or offsetshare) and fitter_sh is not None and ndir > 1)
        self.power = model_power(slots, ndir) if power is None else power
        self.order = [int(d) for d in np.argsort(-self.power) if self.power[d] > 0]
        self.nfree = sum(fitter.free)
        self.nfree_sh = sum(fitter_sh.free) if fitter_sh is not None else self.nfree
        self.gch = [None] * ndir  # channel gains per node of each direction (None until solved)
        self.layouts = [None] * ndir  # solver.collapsed_layout of each direction, at its first build
        # the compiled kernels, for slots with the RR/LL axis
        pol = any(sl is not None and sl["d"].ndim == 3 for sl in slots)
        self.kern = bulk_kernels() if pol else None
        # D - sum of solved models (compiled kernels: C-contiguous complex128)
        self.resid = [None if sl is None else np.array(sl["d"], complex, order="C") if self.kern
                      else sl["d"].copy() for sl in slots]
        self.params = [None] * ndir
        self.probs = [None] * ndir
        self.fd = [np.minimum(factors, nsubs[d]) for d in range(ndir)]
        self.sig2 = noise_var_scaled(slots)
        self.sig2s, self.changes = [self.sig2], []
        self.tau, self.boff = np.zeros(nant), np.zeros(nant)
        self.use_hook, self.pass_start = use, pass_start

    def use(self, d):
        """Set the per-direction terms of direction d on the fitters (joint Faraday rotation fit:
        the tie and RM centre of the direction); nothing without a hook."""
        if self.use_hook is not None:
            self.use_hook(d, self)

    def build(self, d, nfree_d, rows=False, absw=False):
        """Node problem of direction d against the residual of the others. rows: with the terms
        per (slot, antenna) of every node (build_nodes; for the whole-array objective), else
        only their sums per partner node (build_nodes_collapsed; enough for the fits; absw: with
        the sums of |Y| for the slow-RM update)."""
        args = (self.nant, self.solint, self.nsubs[d], self.fd[d], self.group_of, self.blocks)
        lay = self.layouts[d]
        if lay is None and not rows:
            lay = self.layouts[d] = collapsed_layout(_dir_slots(self.slots, d, self.resid), *args)
        if self.kern and not rows and lay["unique"] and len(self.blocks) == len(self.nu):
            prob = build_nodes_compiled(self.kern, self.slots, d, self.resid, self.gch[d], lay, absw)
        else:
            r_d = [None if r is None else r + mv for r, mv in zip(self.resid, self._mvis(d))]
            sl_d = _dir_slots(self.slots, d, r_d)
            if rows:
                for sl in sl_d:
                    if sl is not None:
                        sl["m"] = wide(sl["m"], sl["d"].ndim == 3)
                prob = build_nodes(sl_d, *args)
            else:
                prob = build_nodes_collapsed(sl_d, *args, absw, lay)
        for nd in prob["nodes"]:
            if 0 < nd["nblk"] < nfree_d:
                nd["sens"] = 0.0  # data in fewer channel blocks than free parameters
        isolate(prob, set(prob["node_of"][:, self.ref]))
        return prob

    def update(self, d, prob, par):
        """New parameters of direction d: its channel gains and the residual."""
        self.use(d)
        g, node_of = _channel_gains(self.fitter, par, prob, self.nu), prob["node_of"]
        old = self.gch[d]
        if self.kern:
            for t, (sl, r) in enumerate(zip(self.slots, self.resid)):
                if r is not None:
                    self.kern.update_resid(r, np.ascontiguousarray(sl["m"][d]), g if old is None else old,
                                           old is not None, g, node_of[t, sl["a1"]],
                                           node_of[t, sl["a2"]])
        else:
            new = _model_vis(self.slots, d, g, node_of)
            self.resid = [None if r is None else r + mo - mn
                          for r, mo, mn in zip(self.resid, self._mvis(d), new)]
        self.gch[d] = g
        for nd in prob["nodes"]:  # the sums are not used after the fit: only the nodes are kept
            for k in ("Yc", "Ya", "Y", "M2", "pidx"):
                nd.pop(k, None)
        self.params[d], self.probs[d] = par, prob

    def _mvis(self, d):
        """Model visibilities of direction d per slot (zeros until it is solved)."""
        if self.gch[d] is None:
            return [None if sl is None else np.zeros_like(sl["d"]) for sl in self.slots]
        return _model_vis(self.slots, d, self.gch[d], self.probs[d]["node_of"])

    def ref_nodes_of(self, prob):
        return sorted(set(prob["node_of"][:, self.ref]))

    def set_c3(self, c3):
        """Third-order coefficient C3 (Hz^2) of both fitters."""
        self.fitter.set_c3(c3)
        if self.fitter_sh is not None:
            self.fitter_sh.set_c3(c3)

    def cold(self):
        """Pass 0: one direction after the other, the full model, unsolved ones not subtracted."""
        for d in self.order:
            prob = self.build(d, self.nfree)
            self.use(d)
            par, _ = treemf(prob, self.ref_nodes_of(prob), self.fitter, self.sig2,
                            self.make_prior(d, self.sig2, False), self.nsweep, self.T0)
            self.update(d, prob, par)

    def warm(self, restart=False, sig2=None):
        """
        One later pass: the joint update of the shared terms, then hard sweeps per direction
        (with restart, every direction but the brightest from a cold start at the shared terms).
        sig2: the noise variance to use (default: solver.noise_var_scaled against the model
        visibilities of all directions).
        Returns the largest mean change of the block gains of a direction (rad).
        """
        fitter, fitter_sh = self.fitter, self.fitter_sh
        if sig2 is None:
            sig2 = noise_var_scaled(self.slots, (None if r is None else sl["d"] - r
                                                 for sl, r in zip(self.slots, self.resid)))
        self.sig2 = sig2
        self.sig2s.append(sig2)
        if self.pass_start is not None:
            self.pass_start(self)
        old = {}
        for d in self.order:
            self.use(d)
            old[d] = _gains(fitter, self.params[d], self.probs[d]["nodes"])
        if self.shared:
            # the probs from the last pass hold each direction's residual then; rebuild them on
            # the current residuals for the joint estimate
            cur = [self.build(d, self.nfree) if d in self.order else None for d in range(self.ndir)]
            act = [d in self.order for d in range(self.ndir)]
            pri = [self.make_prior(d, sig2, False) if d in self.order else None
                   for d in range(self.ndir)]
            self.tau, self.boff = shared_terms(cur, self.params, fitter, fitter_sh, sig2, pri,
                                               self.group_of, self.ref, act, self.delayshare,
                                               self.offsetshare, self.delay_mu, self.delay_sig,
                                               self.use if self.use_hook is not None else None)
            if self.delayshare:
                fitter_sh.set_centre(self.tau)
            if self.offsetshare:
                fitter_sh.set_offset_centre(self.boff)
        for j, d in enumerate(self.order):
            self.use(d)
            if self.shared:
                prob = self.build(d, self.nfree_sh)
                prior = self.make_prior(d, sig2, True)
                start = self.params[d]
                if restart and j > 0:  # cold again at the fixed shared terms
                    start, _ = treemf(prob, self.ref_nodes_of(prob), fitter_sh, sig2, prior,
                                      self.nsweep, self.T0)
                par, _ = _sweep(prob, start, self.ref, fitter_sh, prior)
            else:
                prob = self.build(d, self.nfree)
                par, _ = _sweep(prob, self.params[d], self.ref, fitter,
                                self.make_prior(d, sig2, False))
            self.update(d, prob, par)
        chs = []
        for d in self.order:
            self.use(d)
            new = _gains(fitter, self.params[d], self.probs[d]["nodes"])
            chs.append(float(np.mean(np.abs(np.angle(new * np.conj(old[d]))))))
        ch = max(chs or [0.0])
        self.changes.append(ch)
        return ch

    def run(self, npass=4, tol=1e-3):
        """Pass 0, then later passes until the gains stop changing (at least 3 with shared terms)."""
        self.cold()
        npass = max(npass, 3 if self.shared else 1)
        for p in range(1, npass):
            ch = self.warm(restart=p == 1)
            if ch < tol and (not self.shared or p >= 2):
                break
        self.finish()

    def finish(self):
        """Clear the shared terms from the per-direction fitter."""
        if self.fitter_sh is not None:
            self.fitter_sh.set_centre(None)
            self.fitter_sh.set_offset_centre(None)

    def objective(self, sig2):
        """
        Log likelihood of the current solution of all directions (up to a constant):
        -|residual|^2 / 2 over the noise variance per real/imaginary component. The prior
        penalties are left out (as in the C3 profiles of one direction: the TEC prior would
        favour the C3 with the smallest TEC).
        """
        tot = 0.0
        for sl, r in zip(self.slots, self.resid):
            if sl is not None:
                tot -= 0.5 * float(np.sum(np.abs(r[..., sl["w"] > 0]) ** 2))
        return tot / sig2

    def snapshot(self):
        """The state of the solve, for restore (any number of times); the residual is copied, as
        update changes it in place."""
        return (list(self.params), list(self.probs), list(self.gch), _copies(self.resid),
                self.tau.copy(), self.boff.copy(), self.sig2, len(self.sig2s), len(self.changes))

    def restore(self, snap):
        (params, probs, gch, resid, tau, boff, sig2, ns, nc) = snap
        self.params, self.probs, self.gch = list(params), list(probs), list(gch)
        self.resid = _copies(resid)
        self.tau, self.boff, self.sig2 = tau.copy(), boff.copy(), sig2
        del self.sig2s[ns:]
        del self.changes[nc:]

    def result(self):
        return dict(params=self.params, probs=self.probs, order=self.order,
                    passes=1 + len(self.changes), changes=self.changes, sig2=self.sig2s,
                    delay=self.tau, offset=self.boff, shared=self.shared)


def c3_profile_bright(s, grid, j0):
    """
    Log likelihood over the C3 grid (Hz^2) from the brightest direction: its single-direction
    problem against the residual of the others (held at their solution), with the full model per
    node (TEC, offset and delay free, as the one-direction profile), hard sweeps (with the priors)
    at each grid value continued from the solution at its neighbour, up from j0 and then down.
    The objective leaves the prior penalties out, as the one-direction profile.

    Parameters
    ----------
    s : DDSolve
        Solved at grid[j0] (run).
    grid : numpy.ndarray
        C3 values (Hz^2).
    j0 : int
        Grid index of the C3 of the solution.

    Returns
    -------
    numpy.ndarray
        Log likelihood per grid value (up to a constant).
    """
    d0 = s.order[0]
    fitter, sig2 = s.fitter, s.sig2
    c30 = fitter.c3
    prob = s.build(d0, s.nfree, rows=True)
    prior = s.make_prior(d0, sig2, False)
    ref_nodes = s.ref_nodes_of(prob)
    s.use(d0)
    prof = np.zeros(len(grid))
    for seq in (range(j0, len(grid)), range(j0 - 1, -1, -1)):
        params = s.params[d0]
        for j in seq:
            fitter.set_c3(grid[j])
            params, _ = converge(prob, params, set(ref_nodes), fitter, prior)
            prof[j] = array_objective(prob, params, fitter, None, ref_nodes) / sig2
    fitter.set_c3(c30)
    return prof


def c3_profile_all(s, grid, j0):
    """
    Log likelihood over the C3 grid (Hz^2) of all directions together: at each grid value one
    later pass over all directions (shared-term update and hard sweeps, with the priors),
    continued from the solution at its neighbour, up from j0 and then down; the objective is
    DDSolve.objective at the noise variance of the start solution. Costs about one pass over all directions per grid
    value.

    Parameters and returns as c3_profile_bright.
    """
    sig2 = s.sig2
    c30 = s.fitter.c3
    snap = s.snapshot()
    prof = np.zeros(len(grid))
    for seq in (range(j0, len(grid)), range(j0 - 1, -1, -1)):
        s.restore(snap)
        for j in seq:
            s.set_c3(grid[j])
            s.warm(sig2=sig2)
            prof[j] = s.objective(sig2)
    s.restore(snap)
    s.set_c3(c30)
    s.finish()
    return prof


def solve_dd(slots, ndir, nant, solint, nsubs, factors, group_of, blocks, nu, fitter, fitter_sh,
             ref, make_prior, delayshare=True, offsetshare=False, npass=4, tol=1e-3, nsweep=30,
             T0=3.0, delay_mu=None, delay_sig=None, log=None, use=None, pass_start=None):
    """
    Solve one interval for several directions.

    Parameters
    ----------
    slots : list
        Per time slot (None for a missing slot) a dict with a1, a2, d (nbl, nchan), m
        (ndir, nbl, nchan) and w, as msio.read_slots with a list of model columns; with the
        RR/LL axis (fr) d (2, nbl, nchan) and m (ndir, 2, nbl, nchan).
    ndir, nant, solint : int
        Directions, antennas, time slots per interval.
    nsubs : list of int
        Sub-solutions per interval per direction (solutions_per_direction).
    factors : numpy.ndarray
        Per-antenna averaging factor in sub-solutions (clipped to each direction's nsub).
    group_of : numpy.ndarray
        Per-antenna group id (antennaconstraint, tied core).
    blocks : numpy.ndarray
        Start channel of each channel block.
    nu : numpy.ndarray
        Channel frequencies (Hz).
    fitter : fitter.FftFitter
        Fitter of the full model (tec+phase+delay or the chosen model), with its C3.
    fitter_sh : fitter.FftFitter or None
        Fitter of the per-direction fits with shared terms: the model without the shared ones
        (delay and/or offset, fixed per antenna by set_centre / set_offset_centre), with the same
        C3; None without shared terms.
    ref : int
        Reference antenna, the same for all directions.
    make_prior : callable
        make_prior(d, sig2, shared) -> prior.Prior or None for direction d; with shared True the
        prior of the fits with fitter_sh (no delay part when the delay is shared).
    delayshare : bool
        One delay per station for all directions.
    offsetshare : bool
        One phase offset per station for all directions.
    npass : int
        Maximum number of passes over the directions (at least 1; with shared terms at least 3).
    tol : float
        Stop when the mean change of the block gains in a pass is below tol (rad).
    nsweep, T0 : int, float
        Mean-field start-up settings.
    delay_mu, delay_sig : numpy.ndarray or None
        Per-antenna delay prior (s) for the shared delay (propagation, delaysigma).
    log : list or None
        Diagnostics are appended here.
    use : callable or None
        use(d, solve) sets the per-direction terms of direction d on both fitters before any
        fit or model of that direction (joint Faraday rotation fit: the tie of the direction and
        its RM centre, which may depend on the solution of another direction in solve).
    pass_start : callable or None
        pass_start(solve) at the start of every pass after pass 0 (joint Faraday rotation fit:
        the update of an RM shared by the directions from the residuals of all of them).

    Returns
    -------
    dict
        params: per direction (nnode, fitter.npar) array (None for a direction without model data);
        probs: per direction build_nodes result (with the residual of the last pass);
        order, passes, changes, sig2 (per pass), delay (per antenna, s, with delayshare),
        offset (per antenna, rad, with offsetshare); solve: the DDSolve.
    """
    s = DDSolve(slots, ndir, nant, solint, nsubs, factors, group_of, blocks, nu, fitter, fitter_sh,
                ref, make_prior, delayshare, offsetshare, nsweep, T0, delay_mu, delay_sig, use,
                pass_start)
    s.run(npass, tol)
    if log is not None:
        log.append(dict(order=s.order, changes=s.changes, sig2=s.sig2s, power=s.power))
    out = s.result()
    out["solve"] = s
    return out
