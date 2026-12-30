"""
Start-up search for intervals of low S/N without a dominant station (treemf.search).

The mean-field start-up (solver.treemf) grows all stations together from the reference. When no
baseline is strong enough to start from, it can lock into a wrong configuration although the right one
has a much higher posterior. The search looks for that configuration:

1. Populations of configurations of a few stations (nuclei) are grown station by station. Each new
   station is drawn from its exact posterior given the stations already placed and the configuration is
   weighted by its evidence; the placed stations are then drawn again given each other.
2. Nuclei drawn from the populations are completed by a mean field over all stations, with common moves of
   groups of neighbouring stations; the better half goes on after each round and the best are converged.
   The solution the solver already has competes as one more candidate.
3. The populations differ in their second station. The search ends when a population leads to the best
   configuration known before it: two independent starts then agree.
4. The configuration of highest posterior is kept, and only used when its posterior is higher than that
   of the solver's solution.

The TEC prior is joint: the Kolmogorov structure function that gives the width of a station's prior
relative to the reference also gives the covariance between the stations. A station's prior then has the
mean and width that follow from the TECs of the others, which makes the number of cells to search much
smaller. Its diagonal is the prior of the normal solve. With several solutions per station in an interval
(averaging factors) every solution is a node of its own, and the covariance also links the solutions of
different times. The groups then grow on the interval with one solution per station
(Search.merged), and the completed configurations start the solutions of different lengths.
"""
import copy

import numpy as np
from scipy.cluster.hierarchy import linkage

from submods.treemf.fitter import wrap

NUCLEUS = 4       # stations of a nucleus, with the reference
NSETS = 4         # populations, each with another second station
COMPLETE = 0.375  # part of a population completed to all stations
NKEEP = 3         # of those, converged
SAME = 1.0        # log posterior difference below which two configurations count as the same
TEC_PHASE = 0.95  # rad: TEC grid step, as the phase it changes across the band
DELAY_PHASE = 1.0  # rad: largest step of the delay grid, likewise
WIND = 0.3        # km/s: speed that turns a time lag into a distance in the TEC prior
SMIN_TIME = 0.003  # TECU: scatter of the TEC between the solutions of a station that the prior always allows
NSIGMA = 8.0      # TEC cells further than this from the prior mean given the others are left out
GROUP_PHASE = 0.6  # rad: largest delay phase over a group of channel blocks, at the delay bound

_KERN = None


def kernels():
    """The compiled kernels, or None without numba."""
    global _KERN
    if _KERN is None:
        try:
            from submods.treemf import search_nb
            _KERN = search_nb
        except ImportError:
            _KERN = False
    return _KERN or None


def tec_covariance(x, ref, s100, smin, ants=None, blocks=None, dt=0.0):
    """
    Prior covariance (TECU^2) of the TECs of the nodes relative to station ref.

    One node per station: C_ab = (D(a, ref) + D(b, ref) - D(a, b)) / 2 with the structure function
    D(r) = s100^2 (r / 100 km)^(5/3), and smin^2 on the diagonal. Nodes at different times: the
    ionosphere also changes over a lag tau as over a distance WIND tau, so
    D(r, tau) = D(sqrt(r^2 + (WIND tau)^2)) and
    C = (D(a, ref; tau) + D(b, ref; tau) - D(a, b; tau) - D(0; tau)) / 2, averaged over the times of
    the two nodes; smin^2 is then common to all nodes of a station.

    Parameters
    ----------
    x : numpy.ndarray
        Pierce points (nstation, 2; km).
    ref : int
        Reference station.
    s100, smin : float
        Structure function at 100 km (TECU), and the smallest width (TECU).
    ants, blocks : arrays or None
        Per node its station, and (nnode, ntime) True for the time blocks it covers. None: one node
        per station.
    dt : float
        Length of a time block (s).
    """
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    if ants is None:
        D = s100 ** 2 * (d / 100.0) ** (5 / 3)
        return 0.5 * (D[ref][:, None] + D[ref][None] - D) + smin ** 2 * np.eye(len(x))
    ants, P = np.asarray(ants), np.asarray(blocks, float)
    P = P / P.sum(axis=1, keepdims=True)
    C = np.zeros((len(ants), len(ants)))
    for lag in range(P.shape[1]):
        # weight of the pairs of time blocks this far apart, per pair of nodes
        W = P[:, lag:] @ P[:, :P.shape[1] - lag].T
        W = W + W.T if lag else W
        D = s100 ** 2 * (np.hypot(d, WIND * lag * dt) / 100.0) ** (5 / 3)
        C += W * (0.5 * (D[ref][:, None] + D[ref][None] - D - D[ref, ref]))[np.ix_(ants, ants)]
    return C + smin ** 2 * (ants[:, None] == ants[None]) + SMIN_TIME ** 2 * np.eye(len(ants))


def start_snr(prob, ref_nodes, sig2):
    """(S/N of the strongest baseline between nodes, median S/N of the nodes with all partners known), each
    integrated over the band, from the model."""
    nodes = prob["nodes"]
    use = [k for k, nd in enumerate(nodes) if nd["sens"] > 0 and k not in set(ref_nodes)]
    if not use:
        return 0.0, 0.0
    pn = prob["node_of"].ravel()
    best = 0.0
    for k in use:
        nd = nodes[k]
        best = max(best, float(np.bincount(pn[nd["pidx"]], weights=nd["power"]).max()))
    return np.sqrt(best / sig2), np.sqrt(np.median([nodes[k]["sens"] for k in use]) / sig2)


class Search:
    """
    The interval's problem on the nodes of `prob`, with the reference nodes `refs` at unit gain. A node
    is one solution of a station (or of a tied group); a station can have several in the interval. With
    RR and LL (faraday.FrFitter, mode 'tied') the channel axis holds both, RR first.
    """

    def __init__(self, prob, refs, fitter, sig2, prior, cov):
        nodes = prob["nodes"]
        self.kern, self.fitter, self.prior, self.nodes = kernels(), fitter, prior, nodes
        self.refs = np.atleast_1d(np.asarray(refs, int))
        self.isig = np.float32(1.0 / sig2)
        self.ants = ants = [nd["ant"] for nd in nodes]
        n, x = len(nodes), fitter.x
        isref = np.isin(np.arange(n), self.refs)
        self.act = [k for k in np.argsort([-nd["sens"] for nd in nodes]) if not isref[k] and nodes[k]["sens"] > 0]
        self.solved = isref.copy()
        self.solved[self.act] = True
        pn = prob["node_of"].ravel()
        self.S = np.zeros((n, n))
        # work in the frame of the fixed terms (delay centres, offsets, RM centres): gains g = rot g'
        fixed = np.zeros((n, fitter.npar))
        fixed[:, 1] = [fitter.offset_of(a) for a in ants]
        fixed[:, 2] = [fitter.shift(a) for a in ants]
        fixed[self.refs] = 0
        self.rot = fitter.gains(fixed, ants).reshape(n, -1)
        self.rot[self.refs] = 1
        self.Y0, self.Y, self.pk = [None] * n, [None] * n, [None] * n
        for k in np.flatnonzero(self.solved):
            nd = nodes[k]
            np.add.at(self.S[k], pn[nd["pidx"]], nd["power"])
            pk = pn[nd["pc"]]
            on = self.solved[pk]
            self.pk[k] = pk[on]
            self.Y0[k] = nd["Yc"][on].reshape(int(on.sum()), -1)
            Y = np.conj(self.rot[k]) * self.Y0[k] * self.rot[pk[on]]
            self.Y[k] = np.ascontiguousarray(Y.astype(np.complex64))
        self.S[:, ~self.solved] = 0
        self.C = cov
        self.Q = np.zeros((n, n))  # precision of the TECs of all solved nodes
        self.Q[np.ix_(self.act, self.act)] = np.linalg.inv(cov[np.ix_(self.act, self.act)])
        self.grids()
        self.cache = {}
        nch = self.rot.shape[1]
        self.z = np.zeros(nch, np.complex64)
        self.unit = np.zeros((n, nch), np.complex64)  # gains with only the reference placed
        self.unit[self.refs] = 1

    def merged(self):
        """The same problem with one solution per station for the whole interval, to grow the starts from
        when stations have several: more signal per solution, and fewer solutions to combine."""
        m = copy.copy(self)
        ids = np.unique(self.ants)
        of = np.searchsorted(ids, self.ants)
        n, M = len(ids), np.zeros((len(ids), len(of)))
        M[of, np.arange(len(of))] = [nd["sens"] for nd in self.nodes]
        M[of[self.refs], self.refs] = 1
        M /= np.maximum(M.sum(axis=1, keepdims=True), 1e-300)
        m.ants, m.of, m.refs = [int(a) for a in ids], of, np.unique(of[self.refs])
        m.solved = np.zeros(n, bool)
        m.solved[of[self.solved]] = True
        m.S = np.zeros((n, n))
        np.add.at(m.S, (of[:, None], of[None]), self.S)
        m.act = [k for k in np.argsort(-m.S.sum(axis=1)) if m.solved[k] and k not in m.refs]
        m.C, m.rot = M @ self.C @ M.T, self.rot[[int(np.argmax(of == k)) for k in range(n)]]
        m.Q = np.zeros((n, n))
        m.Q[np.ix_(m.act, m.act)] = np.linalg.inv(m.C[np.ix_(m.act, m.act)])
        m.Y, m.pk = [None] * n, [None] * n
        for k in np.flatnonzero(m.solved):
            Y = np.zeros((n, self.rot.shape[1]), np.complex64)
            for b in np.flatnonzero(self.solved & (of == k)):
                np.add.at(Y, of[self.pk[b]], self.Y[b])
            m.pk[k] = np.flatnonzero(np.any(Y, axis=1))
            m.Y[k] = np.ascontiguousarray(Y[m.pk[k]])
        m.cache = {}
        m.unit = np.zeros((n, self.rot.shape[1]), np.complex64)
        m.unit[m.refs] = 1
        m.grids()
        return m

    def grids(self):
        """The TEC and delay cells of the nodes. Grid steps from the band (the final fits use the
        fitter's own grid and refinement); a station with a narrow TEC prior gets TEC steps of at most
        half its width."""
        fitter, prior, C, ants = self.fitter, self.prior, self.C, self.ants
        x, nh = fitter.x, self.rot.shape[1] // len(fitter.x)
        fstep = fitter.tecs[1] - fitter.tecs[0]
        i0 = int(np.argmin(np.abs(fitter.tecs)))
        order = np.argsort(fitter.taus)
        dtau = np.diff(fitter.taus[order]).min() if len(order) > 1 else np.inf
        nth = max(1, int(DELAY_PHASE / (2 * np.pi * dtau * (fitter.nu[-1] - fitter.nu[0]))))
        order = order[int(np.argmin(np.abs(fitter.taus[order]))) % nth::nth]  # keeps the zero delay
        taus = fitter.taus[order]
        dph = 2 * np.pi * np.abs(taus).max() * fitter.dnu
        m = max(1, int(GROUP_PHASE / dph)) if dph > 0 else len(x)
        _, grp = np.unique(fitter.chan // min(m, 16), return_inverse=True)
        nug = np.array([fitter.nu[grp == i].mean() for i in range(grp.max() + 1)])
        self.grp = np.tile(grp, nh)
        self.W = np.ascontiguousarray(np.tile(fitter.Wk[:, order], (nh, 1)).astype(np.complex64))
        self.Wg = np.exp(-2j * np.pi * np.outer(nug - fitter.nu[0], taus)).astype(np.complex64)
        self.WgH = np.ascontiguousarray(np.conj(self.Wg).T)
        wref = np.sqrt(np.median(np.diag(C)[self.act])) if self.act else 1.0
        self.lpd, self.tecs, self.E = {}, {}, {}  # per station
        zero = np.zeros(fitter.gshape, complex)
        for a in set(ants[k] for k in np.flatnonzero(self.solved)):
            lp = np.zeros(len(taus))
            if np.isfinite(prior.sig_tau[a]):
                lp = -0.5 * ((taus + fitter.centre_of(a) - prior.mu_tau[a]) / prior.sig_tau[a]) ** 2
            self.lpd[a] = lp.astype(np.float32)
            own = [k for k in self.act if ants[k] == a]
            w = np.sqrt(max(C[k, k] for k in own)) if own else wref
            # the width given the other nodes, which is what the draws see
            wc = min(self.Q[k, k] ** -0.5 for k in own) if own else wref
            B = fitter.stacked(zero, a)[1]
            band = abs(fitter.scale) * (B.max() - B.min())  # rad per TECU across the band
            step = max(1, int(round(min(TEC_PHASE / band, 0.5 * wc) / fstep)))
            rows = np.arange(i0 % step, len(fitter.tecs), step)
            rows = rows[np.abs(fitter.tecs[rows]) <= max(5 * w, 2 * step * fstep)]
            self.tecs[a] = fitter.tecs[rows]
            self.E[a] = np.exp(-1j * np.outer(fitter.a[rows], B)).astype(np.complex64)

    def conditional(self, k, given):
        """Weights on the TECs of the nodes `given` (None: all solved nodes), and precision, of the TEC
        prior of node k."""
        o = None if given is None else tuple(sorted(int(b) for b in given if b != k))
        if (k, o) not in self.cache:
            if o is None:
                w, v = -self.Q[k] / self.Q[k, k], 1.0 / self.Q[k, k]
                w[k] = 0
            else:
                w, v = np.zeros(len(self.C)), self.C[k, k]
                if o:
                    i = list(o)
                    q = np.linalg.solve(self.C[np.ix_(i, i)], self.C[i, k])
                    w[i], v = q, v - q @ self.C[i, k]
            self.cache[k, o] = (w, 1.0 / v)
        return self.cache[k, o]

    def cells(self, a, mu, prec):
        """The TEC rows of station a that a prior N(mu, 1 / prec) leaves: (TECs, kernel)."""
        t, r = self.tecs[a], NSIGMA * prec ** -0.5
        i, j = np.searchsorted(t, (mu - r, mu + r))
        i, j = max(0, min(i, len(t) - 3)), min(len(t), max(j, 3))
        return t[i:j], self.E[a][i:j]

    def station(self, a, mu, prec, isig, mode, g):
        """The update of a node of station a for the coherent sum self.z (search_nb.station)."""
        tecs, E = self.cells(a, mu, prec)
        return self.kern.station(self.z, isig, tecs, mu, prec, self.lpd[a], E, self.W, self.Wg, self.WgH,
                                 self.grp, mode, g)

    def update(self, g, t, k, given, mode, T=1.0):
        """Node k of the configuration (gains g, TECs t) given the nodes `given` (None: all; the
        reference nodes always count)."""
        w, prec = self.conditional(k, given)
        self.z[:] = 0
        self.kern.coherent_sum(self.Y[k], self.pk[k], g, self.solved if given is None else self.on, self.z)
        t[k], val = self.station(self.ants[k], float(w @ t), prec, np.float32(self.isig / T), mode, g[k])
        return val

    def move_reference(self, g, t, placed):
        """
        Draw the common term of the reference nodes given all placed nodes and return to their unit
        gain: a joint move of all placed nodes, which draws of one node make very slowly.
        """
        i = [int(b) for b in placed]
        if ("ref", tuple(i)) not in self.cache:
            v = np.linalg.solve(self.C[np.ix_(i, i)], np.ones(len(i)))
            w = np.zeros(len(self.C))
            w[i] = v / v.sum()
            self.cache["ref", tuple(i)] = (w, v.sum())
        w, prec = self.cache["ref", tuple(i)]
        self.z[:] = 0
        only = self.on.copy()
        only[self.refs] = False
        for r in self.refs:
            self.kern.coherent_sum(self.Y[r], self.pk[r], g, only, self.z)
        h = np.empty_like(self.z)
        d, _ = self.station(self.ants[self.refs[0]], float(w @ t), prec, self.isig, self.kern.SAMPLE, h)
        g[i] *= np.conj(h)
        t[i] -= d

    def grow(self, npart, first, rng):
        """A population of nuclei whose second node is `first`: the nodes, and per configuration their
        gains and TECs, and the weights."""
        nch = self.rot.shape[1]
        gp, tp, lw = np.zeros((npart, 0, nch), np.complex64), np.zeros((npart, 0)), np.zeros(npart)
        g, t = self.unit.copy(), np.zeros(len(self.C))
        placed, left, k = [], list(self.act), first
        self.on = np.zeros(len(self.C), bool)
        self.on[self.refs] = True
        while True:
            left.remove(k)
            before, now = list(placed), placed + [k]
            new_g, new_t = np.empty((npart, len(now), nch), np.complex64), np.empty((npart, len(now)))
            for p in range(npart):
                g[before], t[before] = gp[p], tp[p]
                lw[p] += self.update(g, t, k, before, self.kern.SAMPLE)
                new_g[p], new_t[p] = g[now], t[now]
            placed = now
            self.on[k] = True
            w = np.exp(lw - lw.max())
            w /= w.sum()
            if 1 / np.sum(w ** 2) < 0.5 * npart:
                i = pick(w, npart, rng)
                new_g, new_t, lw = new_g[i], new_t[i], np.zeros(npart)
            gp, tp = new_g, new_t
            for p in range(npart):
                g[now], t[now] = gp[p], tp[p]
                for b in now:
                    self.update(g, t, b, now, self.kern.SAMPLE)
                self.move_reference(g, t, now)
                gp[p], tp[p] = g[now], t[now]
            if len(placed) + 1 >= NUCLEUS or not left:
                break
            near = self.S[:, placed].sum(axis=1) + self.S[:, self.refs].sum(axis=1)
            k = max(left, key=lambda b: near[b])
        w = np.exp(lw - lw.max())
        return placed, gp, tp, w / w.sum()

    def meanfield(self, g, t, nsweep):
        """Mean-field sweeps over all nodes from (g, t)."""
        for _ in range(nsweep):
            for k in self.act:
                self.update(g, t, k, None, self.kern.MEAN)
        return g, t

    def harden(self, g, t, nsweep=8):
        """Hard sweeps from (g, t): (log posterior, gains, TECs)."""
        g, t, old = g.copy(), t.copy(), -np.inf
        for _ in range(nsweep):
            lp = sum(self.update(g, t, k, None, self.kern.BEST) for k in self.act)
            new = self.loglike(g) + lp + self.log_tec(t)
            if new - old < 0.01:
                break
            old = new
        return new, g, t

    def groups(self):
        """The groups of nodes that move together: all branches of the cluster tree of the nodes with the
        rms TEC difference that the prior expects as distance (neighbouring stations, the solutions of one
        station at different times, up to all nodes)."""
        if "groups" not in self.cache:
            i, out = np.array(self.act), []
            if len(i) > 1:
                C = self.C[np.ix_(i, i)]
                d = np.sqrt(np.maximum(np.diag(C)[:, None] + np.diag(C)[None] - 2 * C, 0))
                sets = [[k] for k in range(len(i))]
                for a, b, _, _ in linkage(d[np.triu_indices(len(i), 1)], "average"):
                    sets.append(sets[int(a)] + sets[int(b)])
                out = [i[q] for q in sets[len(i):]]
            self.cache["groups"] = out
        return self.cache["groups"]

    def move_group(self, g, t, nodes):
        """The best common term (TEC, offset, delay) of a group of nodes given all others."""
        on = self.solved.copy()
        on[nodes] = False
        z, h = np.zeros_like(self.z), np.empty_like(self.z)
        for k in nodes:
            self.z[:] = 0
            self.kern.coherent_sum(self.Y[k], self.pk[k], g, on, self.z)
            z += np.conj(g[k]) * self.z
        self.z[:] = z
        q = self.Q[nodes].sum(axis=0)
        prec = q[nodes].sum()
        d, _ = self.station(self.ants[nodes[0]], float(-(q @ t) / prec), prec, self.isig, self.kern.BEST, h)
        g[nodes] *= h
        t[nodes] += d

    def settle(self, g, t):
        """harden, alternated with common moves of groups of nodes: neighbours with a wrong TEC hold each
        other there through the prior and the data between them, which moves of one node cannot undo."""
        best = self.harden(g, t)
        for _ in range(4):
            g, t = best[1].copy(), best[2].copy()
            for nodes in self.groups():
                self.move_group(g, t, nodes)
            new = self.harden(g, t)
            if new[0] - best[0] < 0.1:
                break
            best = new
        return best

    def loglike(self, g, Y=None):
        """log likelihood of gains up to a constant: the sum over the baselines between solved nodes of
        Re conj(g_a) Y_ab g_b / sigma^2 (Y0: in the solver's frame)."""
        Y = self.Y if Y is None else Y
        return 0.5 * float(self.isig) * sum(self.kern.loglike(Y[k], self.pk[k], g, int(k), self.solved)
                                            for k in np.flatnonzero(self.solved))

    def log_tec(self, t):
        return -0.5 * float(t @ self.Q @ t)

    def starts(self):
        """The second nodes of the populations: the strongest to the reference, of different stations."""
        near, out = self.S[:, self.refs].sum(axis=1), []
        for k in sorted(self.act, key=lambda b: -near[b]):
            if near[k] > 0 and self.ants[k] not in [self.ants[b] for b in out]:
                out.append(k)
        return out[:NSETS]

    def complete(self, placed, gp, tp, idx):
        """The configurations idx of a population completed to all nodes by mean-field sweeps; after each
        round the better half goes on: [(log posterior after two hard sweeps, gains, TECs)], best first."""
        def swept(g, t, sweeps):
            self.meanfield(g, t, sweeps)
            for nodes in self.groups():
                self.move_group(g, t, nodes)
            return self.loglike(g) + self.log_tec(t), g, t

        def start(p):
            g, t = self.unit.copy(), np.zeros(len(self.C))
            g[placed], t[placed] = gp[p], tp[p]
            return g, t

        short, n = [], len(idx)
        for sweeps in (1, 1, 1, 2, 3):
            n = max(2 * NKEEP, (n + 1) // 2)
            # one at a time in the first round, so that at most half of the configurations are held
            todo = [(g, t) for _, g, t in short] if short else (start(p) for p in idx)
            short = []
            for g, t in todo:
                short.append(swept(g, t, sweeps))
                if len(short) > n:
                    short.pop(min(range(len(short)), key=lambda i: short[i][0]))
        short = [(self.harden(g, t, 2)[0], g, t) for _, g, t in short]
        return sorted(short, key=lambda c: -c[0])

    def run(self, npart, rng, start=None):
        """The configuration of highest posterior found: (log posterior, gains, TECs). start: (gains, TECs)
        of a known solution."""
        best = None if start is None else self.settle(start[0].astype(np.complex64), start[1])
        s = self.merged() if len(set(self.ants)) < len(self.ants) else self
        for first in s.starts():
            placed, gp, tp, w = s.grow(npart, first, rng)
            short = [(g, t) for _, g, t in s.complete(placed, gp, tp, np.unique(
                pick(w, max(1, int(COMPLETE * npart)), rng)))[:NKEEP]]
            if s is not self:
                short = [(g[s.of] * self.solved[:, None], t[s.of] * self.solved)
                         for _, g, t in (s.settle(*s.meanfield(g, t, 15)) for g, t in short)]
            new = max((self.settle(*self.meanfield(g, t, 15)) for g, t in short), key=lambda c: c[0])
            agree = best is not None and abs(new[0] - best[0]) < SAME
            if best is None or new[0] > best[0]:
                best = new
            if agree:
                break
        return best

    def polish(self, g, maxsweeps=30, tol=1e-4):
        """Sweeps with the fitter (its grid, refined off the grid) and the joint TEC prior: (parameters,
        log posterior), from the gains g of the solver's frame."""
        f, pr, shape = self.fitter, self.prior, self.fitter.gshape
        params, g = np.zeros((len(self.nodes), f.npar)), g.astype(complex)
        tec = np.zeros(len(self.nodes))
        saved = pr.mu.copy(), pr.sig.copy()
        for k in self.act:
            p = f.fit(g[k].reshape(shape), a=self.ants[k])
            params[k] = p
            tec[k] = p[0] / f.scale
        try:
            for _ in range(maxsweeps):
                old = g.copy()
                for k in self.act:
                    a = self.ants[k]
                    w, prec = self.conditional(k, None)
                    pr.mu[a], pr.sig[a] = float(w @ tec), prec ** -0.5
                    pr._cache.clear()
                    p = f.fit(np.sum(self.Y0[k] * g[self.pk[k]], axis=0).reshape(shape), a=a, prior=pr)
                    if p is None or not np.all(np.isfinite(p)):
                        continue
                    params[k], tec[k] = p, p[0] / f.scale
                    g[k] = f.gains(params[k], [a])[0].ravel()
                if np.mean(np.abs(np.angle(g[self.act] * np.conj(old[self.act])))) < tol:
                    break
        finally:
            pr.mu[:], pr.sig[:] = saved
            pr._cache.clear()
        params[:, 1] = wrap(params[:, 1])
        return params, self.log_posterior(params)

    def log_posterior(self, params):
        """log posterior (up to a constant) of the solver's parameters under the joint TEC prior."""
        f = self.fitter
        g = f.gains(params, self.ants).reshape(len(self.nodes), -1)
        g[self.refs] = 1
        lp = 0.0
        for k in self.act:
            a = self.ants[k]
            if np.isfinite(self.prior.sig_tau[a]):
                tau = params[k, 2] / (2 * np.pi * f.nu[0])
                lp -= 0.5 * ((tau - self.prior.mu_tau[a]) / self.prior.sig_tau[a]) ** 2
        tec = params[:, 0] / f.scale
        return self.loglike(g, self.Y0) + lp + self.log_tec(tec)


def likelihood_excess(prob, params, fitter, sig2, ref_nodes):
    """
    (L - E) / sqrt(E) of a solution, with L = sum Re(conj(g_a) d conj(m) g_b) / sigma^2 and
    E = sum |m|^2 / sigma^2 over the baselines: 0 +- 1 at the true gains when model and noise are right,
    about +2 for the best fit of a whole array, and below that for a wrong solution. A data amplitude
    above that of the model raises it.
    """
    nodes = prob["nodes"]
    g = fitter.gains(params, [nd["ant"] for nd in nodes])
    for k in ref_nodes:
        g[k] = 1
    pn = prob["node_of"].ravel()
    use = set(ref_nodes) | {k for k, nd in enumerate(nodes) if nd["sens"] > 0}
    L = E = 0.0
    for k in use:
        nd = nodes[k]
        on = np.isin(pn[nd["pidx"]], list(use))
        L += 0.5 * float(np.sum(np.real(np.conj(g[k]) * np.sum(nd["Y"][on] * g[pn[nd["pidx"][on]]], axis=0))))
        E += 0.5 * float(np.sum(nd["power"][on]))
    return (L - E) / np.sqrt(E * sig2) if E > 0 else 0.0


def pick(w, n, rng):
    """n systematic draws from the weights w: indices, in increasing order"""
    return np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n), len(w) - 1)


def search(prob, ref_nodes, fitter, sig2, prior, cov, params, npart=512, seed=0):
    """
    Search for a configuration of higher posterior than the solution `params` of solver.treemf.

    Parameters
    ----------
    prob, ref_nodes, fitter, sig2, prior
        As for solver.treemf; a fitter with TEC and offset, on RR and LL in mode 'tied'.
    cov : numpy.ndarray
        Prior covariance of the TECs of the nodes (tec_covariance).
    params : numpy.ndarray
        The solution to improve on.
    npart : int
        Configurations per population.
    seed : int
        Of the random draws; the same seed gives the same result.

    Returns
    -------
    numpy.ndarray, float
        The parameters of the better solution, and the gain in log posterior (0: `params` kept).
    """
    s = Search(prob, ref_nodes, fitter, sig2, prior, cov)
    s.kern.seed(seed)
    g0 = fitter.gains(params, s.ants).reshape(len(s.ants), -1) * np.conj(s.rot)
    g0[~s.solved] = 0
    g0[s.refs] = 1
    best = s.run(npart, np.random.default_rng(seed), (g0, params[:, 0] / fitter.scale * s.solved))
    if best is None:  # the reference has no baselines with data
        return params, 0.0
    g = best[1]
    new, lnew = s.polish(g * s.rot)
    lold = s.log_posterior(params)
    return (new, lnew - lold) if lnew > lold else (params, 0.0)
