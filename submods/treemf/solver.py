"""
treeMF solver for one solution interval: a mean-field ("soft tree") start-up followed by coherent
per-node fits with sequential (Gauss-Seidel) sweeps.

The unknowns are nodes. A node is a set of (time slot, antenna) pairs that share one
(TEC, offset, delay): one per antenna and interval (solint), one per antenna and group of
`factor` sub-solutions (solutions_per_direction with antenna_averaging_factors), and antennas
in an antennaconstraint group share their nodes. A node's coherent sum over its slots and
baselines is
    z(ch) = sum_(slot, antenna in node) sum_partners Y(ch) h_partner(slot, ch),
    Y = d conj(m) (sqrt(w)-scaled data and model),
so the model is fitted to all of the node's data at once.

Ported from the DP3 delay-fitter investigation (harness.tree_meanfield and friends).
"""
import os

import numpy as np

from submods.treemf.fitter import meanfield_update, wrap

# the compiled kernels (bulk_nb, with numba), or False: numba not installed, switched off with
# TREEMF_NUMBA=0, or a kernel that does not compile (warned once); None: not tried yet
_BULK = None


def bulk_kernels():
    """The module bulk_nb with its kernels compiled (on the first call, or loaded from numba's
    cache), or None when the numpy code is to be used."""
    global _BULK
    if _BULK is None:
        _BULK = False
        if os.environ.get("TREEMF_NUMBA", "1") != "0":
            try:
                from submods.treemf import bulk_nb
                bulk_nb.warm_up()
                _BULK = bulk_nb
            except ImportError:
                pass
            except Exception as e:  # numba present but a kernel does not compile or run
                print(f"WARNING: treeMF compiled kernels not used ({type(e).__name__}: {e}); "
                      "using the numpy code", flush=True)
    return _BULK or None


def wide(m, pol=True):
    """m in complex128 (pol False: as it is). The RR/LL model visibilities are stored as complex64;
    the sums over them are formed in double precision."""
    return m.astype(complex) if pol and m.dtype != complex else m


def _layout(nant, solint, nsub, factors, group_of):
    """Node index of each (slot, antenna) and the antenna that carries each node's prior."""
    keys, node_of = {}, np.zeros((solint, nant), int)
    for a in range(nant):
        for t in range(solint):
            key = (group_of[a], (t * nsub // solint) // factors[a])
            if key not in keys:
                keys[key] = len(keys)
            node_of[t, a] = keys[key]
    nn = len(keys)
    ant_of = np.zeros(nn, int)
    for a in range(nant - 1, -1, -1):  # the first antenna of a group carries the prior
        ant_of[node_of[:, a]] = a
    return node_of, ant_of


def _slot_terms(sl, blocks):
    """Per-baseline terms of a slot on the channel blocks: y = d conj(m) summed per block, (nbl,
    nblk), or (nbl, 2, nblk) with the RR and LL axis. Blocks of one channel each need no sum."""
    d = sl["d"]
    y = d * np.conj(wide(sl["m"], d.ndim == 3))
    if len(blocks) < d.shape[-1]:
        y = np.add.reduceat(y, blocks, axis=-1)
    return np.moveaxis(y, 0, 1) if d.ndim == 3 else y


def _slot_power(sl, blocks):
    """|m|^2 of a slot summed per channel block (and over the hands), (nbl, nblk)."""
    m = sl["m"]
    m2 = np.sum(np.abs(wide(m)) ** 2, axis=0) if m.ndim == 3 else np.abs(m) ** 2
    return m2 if len(blocks) == m.shape[-1] else np.add.reduceat(m2, blocks, axis=1)


def _add_rows(acc, ids, vals):
    """acc[ids] += vals, the rows of an id added one at a time in their order (ids may repeat):
    in rounds, round j adding the j-th row of every id."""
    if len(np.unique(ids)) == len(ids):
        acc[ids] += vals
        return
    order = np.argsort(ids, kind="stable")
    so = ids[order]
    first = np.r_[True, so[1:] != so[:-1]]
    gstart = np.maximum.accumulate(np.where(first, np.arange(len(so)), 0))
    rank = np.empty(len(ids), int)
    rank[order] = np.arange(len(so)) - gstart
    for j in range(int(rank.max()) + 1):
        sel = rank == j
        acc[ids[sel]] += vals[sel]


def collapsed_layout(slots, nant, solint, nsub, factors, group_of, blocks):
    """
    What build_nodes_collapsed needs besides the sums themselves, from the model and the antennas
    only (it does not depend on the data d): the same for every build of one direction.

    Returns
    -------
    dict
        node_of; npair: number of (node, partner node) pairs with a baseline, the rows of the sums;
        start: first row of each node; nodes: per node ant, members, first (its first flat index),
        pc, sens, nblk, link (see build_nodes); per slot (None without data) n1, n2: the nodes of
        the two antennas of each baseline, and rows = (id1, id2): the rows its terms go to (-1
        within a node); unique: no row gets two baselines of one slot; pol: slots with the RR/LL axis.
    """
    node_of, ant_of = _layout(nant, solint, nsub, factors, group_of)
    nn = node_of.max() + 1
    flat = node_of.ravel()
    pid = -np.ones((nn, nn), int)  # (node, partner node) -> row of the sums
    pol, nblk = False, len(blocks)
    n12 = []
    for t, sl in enumerate(slots):
        if sl is None:
            n12.append(None)
            continue
        n1, n2 = node_of[t, sl["a1"]], node_of[t, sl["a2"]]
        n12.append((n1, n2))
        keep = n1 != n2
        pid[n1[keep], n2[keep]] = 0
        pid[n2[keep], n1[keep]] = 0
        pol = pol or sl["d"].ndim == 3
    pairs = np.argwhere(pid == 0)  # sorted by node, then partner node
    pid[pairs[:, 0], pairs[:, 1]] = np.arange(len(pairs))
    M2c = np.zeros((len(pairs), nblk))
    rows, unique = [], True
    for t, sl in enumerate(slots):
        if sl is None:
            rows.append(None)
            continue
        n1, n2 = n12[t]
        keep = n1 != n2
        id1, id2 = np.where(keep, pid[n1, n2], -1), np.where(keep, pid[n2, n1], -1)
        rows.append((id1, id2))
        ids = np.concatenate([id1[keep], id2[keep]])
        unique = unique and len(np.unique(ids)) == len(ids)
        mk = _slot_power(sl, blocks)[keep]
        _add_rows(M2c, id1[keep], mk)
        _add_rows(M2c, id2[keep], mk)
    # one flat index per node (its gains are the same for all its members)
    rep = np.zeros(nn, int)
    for k in range(nn):
        rep[k] = np.flatnonzero(flat == k)[0]
    start = np.searchsorted(pairs[:, 0], np.arange(nn + 1))
    nodes = []
    for k in range(nn):
        sl_ = slice(start[k], start[k + 1])
        part = pairs[sl_, 1]
        m2k = M2c[sl_]
        nodes.append(dict(ant=ant_of[k], members=np.flatnonzero(flat == k), first=rep[k:k + 1],
                          pc=rep[part], sens=float(m2k.sum()), nblk=int(np.sum(m2k.sum(axis=0) > 0)),
                          link=part[m2k.sum(axis=1) > 0]))
    return dict(node_of=node_of, npair=len(pairs), start=start, nodes=nodes, n12=n12, rows=rows,
                unique=unique, pol=pol)


def build_nodes_collapsed(slots, nant, solint, nsub, factors, group_of, blocks, absw=False,
                          layout=None):
    """
    As build_nodes, but each node holds only its terms summed per partner node (Yc, pc; see
    _collapse), without the terms per (slot, antenna) (Y, pidx): for the sweeps, which need only
    the coherent sums (_z). The sums are formed slot by slot in the order build_nodes collects the
    terms (equal to build_nodes' Yc up to rounding).
    absw: also Ya, the sums of |Y| (over the hands too) per partner node, (len(pc), nblk), for the
    curvature weights of the slow-RM update (fr_slow_sums).
    layout: collapsed_layout of the same model (default: made here).
    """
    lay = layout or collapsed_layout(slots, nant, solint, nsub, factors, group_of, blocks)
    nblk = len(blocks)
    Yc = np.zeros((lay["npair"], 2, nblk) if lay["pol"] else (lay["npair"], nblk), complex)
    Ya = np.zeros((lay["npair"], nblk)) if absw else None
    for sl, ids12 in zip(slots, lay["rows"]):
        if sl is None:
            continue
        keep = ids12[0] >= 0
        yk = _slot_terms(sl, blocks)[keep]
        ak = (np.abs(yk).sum(axis=1) if yk.ndim == 3 else np.abs(yk)) if absw else None
        for ids, vals in ((ids12[0][keep], yk), (ids12[1][keep], np.conj(yk))):
            _add_rows(Yc, ids, vals)
            if absw:
                _add_rows(Ya, ids, ak)
    return collapsed_problem(lay, Yc, Ya)


# compiled sums (build_nodes_compiled): baselines taken together through all slots, so that their
# rows of the sums (20 kB per baseline, row and 648 channels) stay in the cache of the core
BUILD_CHUNK = 8


def build_nodes_compiled(kern, slots, d, resid, gains, lay, absw=False):
    """
    build_nodes_collapsed for direction d of several-direction slots with the RR/LL axis and one
    channel per block, with the compiled kernels (kern, bulk_kernels), against the residual of the
    other directions: resid (2, nbl, nchan) per slot is the residual of all directions, to which the
    model visibilities of direction d are added back from its gains per node (gains; None: not
    solved yet). lay: collapsed_layout with unique rows. The same numbers as the numpy version.
    """
    nch = next(r.shape[-1] for r in resid if r is not None)
    Yc = np.zeros((lay["npair"], 2, nch), complex)
    Ya = np.zeros((lay["npair"] if absw else 0, nch))
    g = np.zeros((1, 2, nch), complex) if gains is None else gains
    todo = [(r, np.ascontiguousarray(sl["m"][d]), *n12, *ids) for r, sl, n12, ids in
            zip(resid, slots, lay["n12"], lay["rows"]) if r is not None]
    for b0 in range(0, max(len(it[2]) for it in todo), BUILD_CHUNK):
        for r, m, n1, n2, id1, id2 in todo:
            kern.add_sums(r, m, g, gains is not None, n1, n2, id1, id2, b0,
                          min(b0 + BUILD_CHUNK, len(n1)), Yc, Ya)
    return collapsed_problem(lay, Yc, Ya if absw else None)


def collapsed_problem(lay, Yc, Ya=None):
    """The node problem (as build_nodes returns it) from a collapsed_layout and its sums."""
    nodes = []
    for k, nd in enumerate(lay["nodes"]):
        sl_ = slice(lay["start"][k], lay["start"][k + 1])
        nodes.append(dict(nd, Yc=Yc[sl_]))
        if Ya is not None:
            nodes[-1]["Ya"] = Ya[sl_]
    return dict(nodes=nodes, node_of=lay["node_of"], nflat=lay["node_of"].size)


def build_nodes(slots, nant, solint, nsub, factors, group_of, blocks):
    """
    Nodes and their terms for one interval.

    Parameters
    ----------
    slots : list
        One entry per time slot of the interval (None for a missing slot), each a dict with
        a1, a2 (antenna indices), d, m (sqrt(w)-scaled data and model, (nbl, nchan), or
        (2, nbl, nchan) for the RR and LL of a joint Faraday rotation fit).
    nant : int
        Number of antennas.
    solint : int
        Time slots per interval.
    nsub : int
        Sub-solutions per interval (solutions_per_direction).
    factors : numpy.ndarray
        Per-antenna averaging factor in sub-solutions.
    group_of : numpy.ndarray
        Per-antenna group id (antennaconstraint); antennas with the same id share nodes.
    blocks : numpy.ndarray
        Start channel of each channel block.

    Returns
    -------
    dict
        nodes: list of dicts (ant: antenna for the prior, members: flat (slot, antenna) indices,
        pidx: flat partner indices, Y: per-row terms summed over channel blocks (of shape
        (nterm, nblk), or (nterm, 2, nblk) with the RR and LL axis), power: |m|^2 per row, sens,
        nblk: number of channel blocks with data, link: the nodes it has baselines with data to);
        node_of: (solint, nant) node index of each (slot, antenna); nflat = solint * nant.
    """
    keys, node_of = {}, np.zeros((solint, nant), int)
    for a in range(nant):
        for t in range(solint):
            key = (group_of[a], (t * nsub // solint) // factors[a])
            if key not in keys:
                keys[key] = len(keys)
            node_of[t, a] = keys[key]
    nn = len(keys)
    ant_of = np.zeros(nn, int)
    for a in range(nant - 1, -1, -1):  # the first antenna of a group carries the prior
        ant_of[node_of[:, a]] = a
    parts = [[] for _ in range(nn)]
    pol = False
    for t, sl in enumerate(slots):
        if sl is None:
            continue
        a1, a2, d, m = sl["a1"], sl["a2"], sl["d"], sl["m"]
        if d.ndim == 3:  # (2, nbl, nchan): the terms get a polarisation axis, (nbl, 2, nblk)
            pol = True
            y = np.moveaxis(np.add.reduceat(d * np.conj(m), blocks, axis=2), 0, 1)
            m2 = np.add.reduceat(np.sum(np.abs(m) ** 2, axis=0), blocks, axis=1)
        else:
            y = np.add.reduceat(d * np.conj(m), blocks, axis=1)
            m2 = np.add.reduceat(np.abs(m) ** 2, blocks, axis=1)
        n1, n2 = node_of[t, a1], node_of[t, a2]
        keep = n1 != n2  # baselines within a node carry no information on its phase
        for side, (own, oth, yy) in enumerate(((a1, a2, y), (a2, a1, np.conj(y)))):
            for k in np.unique(node_of[t, own[keep]]):
                sel = keep & (node_of[t, own] == k)
                parts[k].append((t * nant + oth[sel], yy[sel], m2[sel]))
    nodes = []
    nblk = len(blocks)
    for k in range(nn):
        if parts[k]:
            pidx = np.concatenate([p[0] for p in parts[k]])
            Y = np.concatenate([p[1] for p in parts[k]])
            M2 = np.concatenate([p[2] for p in parts[k]])
        else:
            pidx, M2 = np.zeros(0, int), np.zeros((0, nblk))
            Y = np.zeros((0, 2, nblk) if pol else (0, nblk), complex)
        members = np.flatnonzero(node_of.ravel() == k)
        link = np.unique(node_of.ravel()[pidx[M2.sum(axis=1) > 0]])
        Yc, pc = _collapse(Y, pidx, node_of)
        nodes.append(dict(ant=ant_of[k], members=members, pidx=pidx, Y=Y, sens=float(M2.sum()),
                          nblk=int(np.sum(M2.sum(axis=0) > 0)), link=link, Yc=Yc, pc=pc,
                          power=M2.sum(axis=1)))
    return dict(nodes=nodes, node_of=node_of, nflat=solint * nant)


def _collapse(Y, pidx, node_of):
    """
    The terms of a node summed per partner node: (Yc, pc), Yc the sum of the rows of Y whose
    partner (slot, antenna) lies in the same node, pc one flat index of that partner node. The
    gains of a node are the same for all its members wherever the coherent sums are formed (the
    gains per (slot, antenna), hflat, are set node by node), so sum Yc h[pc] = sum Y h[pidx] (_z),
    with fewer terms: one per partner node instead of one per partner (slot, antenna).
    """
    if len(pidx) == 0:
        return Y, pidx
    pn = node_of.ravel()[pidx]
    order = np.argsort(pn, kind="stable")
    ps = pn[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    if len(starts) == len(pidx):
        return Y, pidx
    return np.add.reduceat(Y[order], starts, axis=0), pidx[order][starts]


def isolate(prob, ref_nodes):
    """
    Nodes with data but no chain of solved nodes (baselines with data) to the reference, set to
    not solved (sens 0, weight 0 in the output). Baselines among such nodes fix their phases
    relative to each other only: a phase (TEC, offset, delay) common to all of them is free, so
    their solutions would be arbitrary. Example: a stretch in which all baselines to the Dutch
    stations are flagged and only those among the international stations are left.

    Returns
    -------
    list
        The nodes set to not solved.
    """
    nodes = prob["nodes"]
    reached = set(int(k) for k in ref_nodes)
    todo = list(reached)
    while todo:
        k = todo.pop()
        for j in nodes[k]["link"]:
            j = int(j)
            if j not in reached and nodes[j]["sens"] > 0:
                reached.add(j)
                todo.append(j)
    out = [k for k, nd in enumerate(nodes) if nd["sens"] > 0 and k not in reached]
    for k in out:
        nodes[k]["sens"] = 0.0
    return out


def phasediff_amplitude(slots):
    """
    Model-free amplitude of phase-difference data y = RR conj(LL) (d = sqrt(w) y): the mean
    coherence |<y_n conj(y_n+1)>| of adjacent channels per baseline, which is alpha^2 for
    y = alpha e^{i phi} + noise when phi changes little between adjacent channels (a phase
    gradient common to the channels of a baseline drops out of the modulus). The modulus of a
    noise-only sum, sqrt(pi)/2 times its rms, is subtracted.
    """
    num = den = 0.0
    for sl in slots:
        if sl is None:
            continue
        d, sw = sl["d"], np.sqrt(sl["w"])
        if d.shape[1] < 2:
            continue
        prod = d[:, :-1] * np.conj(d[:, 1:])
        num += np.sum(np.abs(np.sum(prod, axis=1)))
        num -= 0.5 * np.sqrt(np.pi) * np.sum(np.sqrt(np.sum(np.abs(prod) ** 2, axis=1)))
        den += np.sum(sw[:, :-1] * sw[:, 1:])
    return np.sqrt(num / den) if den > 0 and num > 0 else 1e-3


NOISE_BLOCK = 8         # noise_var_scaled: channels per block with a fitted complex scale and slope
NOISE_MIN_DOF = 100     # noise_var_scaled: fewest residual degrees of freedom for an estimate


def _model_sum(sl):
    """The model of a slot, shaped as its data: summed over the directions when it has that axis."""
    m, pol = sl["m"], sl["d"].ndim == 3
    if m.ndim == sl["d"].ndim:
        return m
    tot = np.array(wide(m[0], pol))
    for md in m[1:]:
        tot += md
    return tot


def noise_var_scaled(slots, mvis=None):
    """
    sigma^2 per real/imag component of the whitened data d from its residual against model
    visibilities mvis, after a least-squares fit of mvis (a + b k) per baseline (row, and hand
    with the RR and LL axis) and block of NOISE_BLOCK channels, k the channel within the block and
    a, b complex: with n samples in a block the residual power is 2 sigma^2 (n - 2) on average,
    whatever the model's amplitude and structure. So the estimate does not depend on the amplitude
    scale of the data relative to the model (data without a bandpass applied, or in correlator
    units), and a gain that changes nearly linearly over a block (phase offset, delay, TEC; the
    bandpass) does not enter it. Source structure is taken out by the model, as far as the model
    is right.
    mvis: per slot (any iterable) the model visibilities, shaped as d (default: the slot's m, summed over the
    directions when m has a direction axis). Falls back to noise_var with fewer than
    NOISE_MIN_DOF degrees of freedom.
    """
    if mvis is None:
        mvis = (None if sl is None else _model_sum(sl) for sl in slots)
    r2 = dof = 0.0
    for sl, mv in zip(slots, mvis):
        if sl is None or mv is None:
            continue
        nch = sl["d"].shape[-1]
        st = np.arange(0, nch, NOISE_BLOCK)
        k = np.arange(nch) - np.repeat(st, np.diff(np.r_[st, nch])) - (NOISE_BLOCK - 1) / 2
        ok = sl["w"] > 0
        d, m = np.where(ok, sl["d"], 0), np.where(ok, mv, 0)

        def bsum(x):
            return np.add.reduceat(x, st, axis=-1)

        dm, mm = d * np.conj(m), np.abs(m) ** 2
        # normal equations of (a, b): G = [[g0, g1], [g1, g2]] (real), s = (s0, s1)
        g0, g1, g2 = bsum(mm), bsum(k * mm), bsum(k ** 2 * mm)
        s0, s1 = bsum(dm), bsum(k * dm)
        sdd = bsum(np.abs(d) ** 2)
        n = np.broadcast_to(bsum(ok.astype(float)), sdd.shape)
        det = g0 * g2 - g1 ** 2
        fit = (n >= 3) & (det > 1e-9 * g0 * g2)
        with np.errstate(all="ignore"):
            proj = (g2 * np.abs(s0) ** 2 - 2 * g1 * np.real(s0 * np.conj(s1))
                    + g0 * np.abs(s1) ** 2) / det
        r2 += float(np.sum(np.maximum((sdd - proj)[fit], 0.0)))
        dof += float(np.sum(n[fit] - 2))
    if dof < NOISE_MIN_DOF:
        return noise_var(slots)
    s2 = r2 / (2 * dof)
    return s2 if s2 > 0 else noise_var(slots)


def noise_var(slots):
    """sigma^2 per real/imag component from the data alone: |d|^2 = |m|^2 + 2 sigma^2 on
    average for unit gains (with the RR and LL axis: the mean over both). Right only where the
    model amplitude matches the data (phase-difference fits, whose model amplitude is measured
    from the data); fits against a model column use noise_var_scaled."""
    pd = pm = n = 0.0
    for sl in slots:
        if sl is None:
            continue
        ok = sl["w"] > 0
        npol = sl["d"].shape[0] if sl["d"].ndim == 3 else 1
        pd += np.sum(np.abs(sl["d"][..., ok]) ** 2) / npol
        pm += np.sum(np.abs(wide(sl["m"][..., ok], sl["m"].ndim == 4)) ** 2) / npol
        n += ok.sum()
    if n == 0:
        return 1.0
    pd, pm = pd / n, pm / n
    return max((pd - pm) / 2, 1e-3 * pm)


# Mean-field sweeps at the final temperature stop when no soft gain changed by more than this
# (the hard sweeps that follow converge to a mean phase change of 1e-4 rad)
MF_TOL = 1e-5


def _z(node, hflat):
    """Coherent sum of a node: sum over its terms of Y times the partner gains (hflat, the same
    for all members of a node), over the terms summed per partner node (_collapse)."""
    if "Yc" in node:
        Yc = node["Yc"]
        if _BULK and Yc.flags.c_contiguous and hflat.flags.c_contiguous:
            if Yc.ndim == 3:
                return _BULK.node_sum(Yc, hflat, node["pc"])
            return _BULK.node_sum(Yc[:, None], hflat[:, None], node["pc"])[0]
        return np.sum(Yc * hflat[node["pc"]], axis=0)
    return np.sum(node["Y"] * hflat[node["pidx"]], axis=0)


def _set_gains(hflat, node, h):
    """The gains h of a node in hflat, for _z: at all its members, or only at the one flat index
    the collapsed sums refer to (first, build_nodes_collapsed)."""
    hflat[node["first"] if "first" in node else node["members"]] = h


def _gains(fitter, params, nodes):
    """Block gains of each node's parameters: (nnode,) + fitter.gshape."""
    return fitter.gains(params, [nd["ant"] for nd in nodes])


def _empty_gains(fitter, n):
    return np.zeros((n,) + fitter.gshape, complex)


def treemf(prob, ref_nodes, fitter, sig2, prior=None, nsweep=30, T0=3.0, maxsweeps=30, tol=1e-4):
    """
    Mean-field start-up, then hard coherent fits and Gauss-Seidel sweeps over the nodes.

    Parameters
    ----------
    prob : dict
        From build_nodes.
    ref_nodes : list
        Nodes fixed at unit gain (the reference antenna's).
    fitter : fitter.FftFitter
        Coherent fitter on the channel blocks.
    sig2 : float
        Noise variance per real/imaginary component.
    prior : prior.Prior or None
        Per-antenna prior.
    nsweep : int
        Number of mean-field sweeps; the temperature falls from T0 to 1 over the first 2/3.
    T0 : float
        Start temperature.
    maxsweeps, tol : int, float
        Hard sweeps until the mean phase change is below tol.

    Returns
    -------
    numpy.ndarray, int
        Parameters (a, b, c) per node relative to the reference (rows of fitter.npar values),
        and the number of sweeps.
    """
    nodes, nflat = prob["nodes"], prob["nflat"]
    nn = len(nodes)
    sens = np.array([nd["sens"] for nd in nodes])
    ref_set = set(ref_nodes)
    order = [k for k in np.argsort(-sens) if k not in ref_set and sens[k] > 0]
    nhot = max(1, (2 * nsweep) // 3)
    h = _empty_gains(fitter, nn)
    hflat = _empty_gains(fitter, nflat)
    for k in ref_nodes:
        h[k] = 1.0
        _set_gains(hflat, nodes[k], 1.0)
    states = [{} for _ in range(nn)]  # per node, between its updates (fitter.mf_rows)
    for it in range(nsweep):
        cool = min(1.0, it / max(nhot - 1, 1))
        T = T0 * (1.0 / T0) ** cool
        change = 0.0
        for k in order:
            z = _z(nodes[k], hflat)
            if not np.any(np.abs(z) > 0):
                continue
            hk = meanfield_update(z, fitter, sig2, T, nodes[k]["ant"], prior, states[k])
            change = max(change, float(np.max(np.abs(hk - h[k]))))
            h[k] = hk
            _set_gains(hflat, nodes[k], hk)
        if cool >= 1.0 and change < MF_TOL:
            break  # the soft gains have converged at the final temperature
    params = np.zeros((nn, fitter.npar))
    for k in order:
        f = fitter.fit(_z(nodes[k], hflat), a=nodes[k]["ant"], prior=prior)
        if f is not None and np.all(np.isfinite(f)):
            params[k] = f
    return converge(prob, params, ref_set, fitter, prior, maxsweeps, tol)


def converge(prob, params, ref_set, fitter, prior=None, maxsweeps=30, tol=1e-4, local=False,
             nsearch=0):
    """Gauss-Seidel sweeps of hard coherent fits (step 1) until the phases stop changing.
    local: each fit is the refinement from the node's current parameters only
    (fitter.refine_local), without the grid search; for profiles continued along a grid. The first
    nsearch sweeps have the grid search all the same: for a grid step that moves the optimum far
    (C3), as a refinement alone would keep the peak, and favour the value, it starts from."""
    nodes = prob["nodes"]
    params = params.copy()
    for k in ref_set:
        params[k] = 0.0
    g = _gains(fitter, params, nodes)
    hflat = _empty_gains(fitter, prob["nflat"])
    for k, nd in enumerate(nodes):
        _set_gains(hflat, nd, g[k])
    order = [k for k in np.argsort([-nd["sens"] for nd in nodes]) if k not in ref_set]
    g_old = g.copy()
    states = [{} for _ in nodes]  # per node, between its fits (fitter.fit_rows)
    for it in range(maxsweeps):
        for k in order:
            if local and it >= nsearch:
                f = fitter.refine_local(_z(nodes[k], hflat), a=nodes[k]["ant"], prior=prior,
                                        p0=params[k])
            else:
                f = fitter.fit(_z(nodes[k], hflat), a=nodes[k]["ant"], prior=prior, p0=params[k],
                               st=states[k])
            if f is None or not np.all(np.isfinite(f)):
                continue
            dlt = f - params[k]
            dlt[1] = wrap(dlt[1])
            params[k] = params[k] + dlt
            g[k] = fitter.gains(params[k], [nodes[k]["ant"]])[0]
            _set_gains(hflat, nodes[k], g[k])
        change = np.mean(np.abs(wrap(np.angle(g) - np.angle(g_old))))
        g_old = g.copy()
        if change < tol:
            break
    params[:, 1] = wrap(params[:, 1])
    return params, it + 1


def node_snr(prob, params, fitter, ref_nodes=()):
    """
    Detection significance of each node's fitted model: |sum z e^{-i model}| over its noise-only
    rms per real/imaginary component, sqrt(sum |Y|^2 / 2) over the terms used. That rms is exact
    when noise dominates (an overestimate otherwise) and needs no noise model: for unit-modulus
    phase differences the visibility weights do not describe the noise.
    Only the baselines to the reference nodes (fixed unit gains) are used when a node has them:
    with all partners at their fitted gains, nodes fitted jointly to noise reinforce each other
    and the sum looks significant.
    """
    nodes = prob["nodes"]
    g = _gains(fitter, params, nodes)
    hflat = _empty_gains(fitter, prob["nflat"])
    for k, nd in enumerate(nodes):
        hflat[nd["members"]] = g[k]
    refflat = np.concatenate([nodes[k]["members"] for k in ref_nodes]) if len(ref_nodes) else \
        np.zeros(0, int)
    snr = np.zeros(len(nodes))
    for k, nd in enumerate(nodes):
        if nd["sens"] <= 0:
            continue
        sel = np.isin(nd["pidx"], refflat)
        if not np.any(sel):
            sel = np.ones(len(nd["pidx"]), bool)
        Y = nd["Y"][sel]
        noise = np.sqrt(np.sum(np.abs(Y) ** 2) / 2)
        if noise > 0:
            z = np.sum(Y * hflat[nd["pidx"][sel]], axis=0)
            snr[k] = np.abs(np.sum(z * np.conj(g[k]))) / noise
    return snr


def array_objective(prob, params, fitter, prior=None, ref_nodes=()):
    """
    Whole-array fit quality of a solution: sum over the baselines between solved nodes (and the
    reference nodes) of Re(Y conj(g_1) g_2), which is -chi^2 / 2 up to a constant for
    unit-modulus gains, minus the prior penalty of the solved nodes (as in FftFitter.fit). Over
    the noise variance per real/imaginary component it is the log posterior up to a constant.
    """
    nodes = prob["nodes"]
    ref_set = set(ref_nodes)
    active = [k for k, nd in enumerate(nodes) if nd["sens"] > 0 or k in ref_set]
    g = _gains(fitter, params, nodes)
    hflat = _empty_gains(fitter, prob["nflat"])
    on = np.zeros(prob["nflat"], bool)
    for k in active:
        hflat[nodes[k]["members"]] = g[k]
        on[nodes[k]["members"]] = True
    tot = 0.0
    for k in active:
        nd = nodes[k]
        sel = on[nd["pidx"]]
        if not np.any(sel):
            continue
        z = np.sum(nd["Y"][sel] * hflat[nd["pidx"][sel]], axis=0)
        tot += 0.5 * float(np.real(np.sum(z * np.conj(g[k]))))  # each baseline is seen twice
        if prior is not None and k not in ref_set:
            mean, prec = prior.penalty(nd["ant"])
            tot -= 0.5 * float(np.sum(prec * (params[k] - mean) ** 2))
    return tot
