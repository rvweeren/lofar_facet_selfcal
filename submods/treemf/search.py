"""
Start-up search for intervals of low S/N without a dominant station (treemf.search).

The mean-field start-up (solver.treemf) grows all stations together from the reference. When no
baseline is strong enough to start from, it can lock into a wrong configuration although the right one
has a much higher posterior. The search looks for that configuration:

1. Populations of configurations of a few stations (nuclei) are grown station by station. Each new
   station is drawn from its exact posterior given the stations already placed and the configuration is
   weighted by its evidence; the placed stations are then drawn again given each other.
2. Nuclei drawn from the populations are completed by a mean field over all stations, of which the better
   half goes on after each round; the best are converged. The solution the solver already has competes as one more candidate.
3. The populations differ in their second station. The search ends when a population leads to the best
   configuration known before it: two independent starts then agree.
4. The configuration of highest posterior is kept, and only used when its posterior is higher than that
   of the solver's solution.

The TEC prior is joint: the Kolmogorov structure function that gives the width of a station's prior
relative to the reference also gives the covariance between the stations. A station's prior then has the
mean and width that follow from the TECs of the others, which makes the number of cells to search much
smaller. Its diagonal is the prior of the normal solve.
"""
import numpy as np

from submods.treemf.fitter import wrap

NUCLEUS = 4       # stations of a nucleus, with the reference
NSETS = 4         # populations, each with another second station
COMPLETE = 0.375  # part of a population completed to all stations
NKEEP = 3         # of those, converged
SAME = 1.0        # log posterior difference below which two configurations count as the same
TEC_PHASE = 0.95  # rad: TEC grid step, as the phase it changes across the band
DELAY_PHASE = 1.0  # rad: largest step of the delay grid, likewise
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


def tec_covariance(x, ref, s100, smin):
    """
    Prior covariance (TECU^2) of the stations' TEC relative to station ref for pierce points x (n, 2; km):
    C_ab = (D(a, ref) + D(b, ref) - D(a, b)) / 2 with the structure function D(r) = s100^2 (r / 100 km)^(5/3);
    smin^2 is added to the diagonal.
    """
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    D = s100 ** 2 * (d / 100.0) ** (5 / 3)
    return 0.5 * (D[ref][:, None] + D[ref][None] - D) + smin ** 2 * np.eye(len(x))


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
    """The interval's problem on the nodes of `prob` (one node per antenna), relative to node ref."""

    def __init__(self, prob, ref, fitter, sig2, prior, cov):
        nodes = prob["nodes"]
        self.kern, self.fitter, self.prior, self.nodes, self.ref = kernels(), fitter, prior, nodes, ref
        self.isig = np.float32(1.0 / sig2)
        n, x = len(nodes), fitter.x
        pn = prob["node_of"].ravel()
        self.Y0 = np.zeros((n, n, len(x)), complex)
        self.S = np.zeros((n, n))
        self.act = [k for k in np.argsort([-nd["sens"] for nd in nodes]) if k != ref and nodes[k]["sens"] > 0]
        self.all = np.array([ref] + self.act)
        for k in self.all:
            np.add.at(self.Y0[k], pn[nodes[k]["pidx"]], nodes[k]["Y"])
            np.add.at(self.S[k], pn[nodes[k]["pidx"]], nodes[k]["power"])
        # work in the frame of the fixed delay centres and offsets: gains g = rot g'
        ants = [nd["ant"] for nd in nodes]
        self.rot = np.exp(1j * np.array([fitter.shift(a) * x + fitter.offset_of(a) for a in ants]))
        self.Y = (np.conj(self.rot)[:, None] * self.Y0 * self.rot[None]).astype(np.complex64)
        self.C = cov[np.ix_(ants, ants)]
        # grid steps from the band (the final fits use the fitter's own grid and refinement); a station with
        # a narrow TEC prior gets steps of at most half its width
        fstep = fitter.tecs[1] - fitter.tecs[0]
        band = abs(fitter.scale) * (1 - 1 / x[-1])  # rad per TECU across the band
        i0 = int(np.argmin(np.abs(fitter.tecs)))
        order = np.argsort(fitter.taus)
        dtau = np.diff(fitter.taus[order]).min() if len(order) > 1 else np.inf
        nth = max(1, int(DELAY_PHASE / (2 * np.pi * dtau * (fitter.nu[-1] - fitter.nu[0]))))
        order = order[int(np.argmin(np.abs(fitter.taus[order]))) % nth::nth]  # keeps the zero delay
        taus = fitter.taus[order]
        dph = 2 * np.pi * np.abs(taus).max() * fitter.dnu
        m = max(1, int(GROUP_PHASE / dph)) if dph > 0 else len(x)
        _, self.grp = np.unique(fitter.chan // min(m, 16), return_inverse=True)
        nug = np.array([fitter.nu[self.grp == i].mean() for i in range(self.grp.max() + 1)])
        self.W = np.ascontiguousarray(fitter.Wk[:, order].astype(np.complex64))
        self.Wg = np.exp(-2j * np.pi * np.outer(nug - fitter.nu[0], taus)).astype(np.complex64)
        self.WgH = np.ascontiguousarray(np.conj(self.Wg).T)
        self.lpd, self.tecs, self.E = [], [], []
        for k in range(n):
            a = ants[k]
            lp = np.zeros(len(taus))
            if np.isfinite(prior.sig_tau[a]):
                lp = -0.5 * ((taus + fitter.centre_of(a) - prior.mu_tau[a]) / prior.sig_tau[a]) ** 2
            self.lpd.append(lp.astype(np.float32))
            w = np.sqrt(self.C[k, k] if k != ref else np.median(np.diag(self.C)[self.act]))
            # the width given the other stations, which is what the draws see
            o = [b for b in self.act if b != k]
            wc = np.sqrt(self.C[k, k] - self.C[k, o] @ np.linalg.solve(self.C[np.ix_(o, o)], self.C[o, k])) \
                if k in self.act else w
            step = max(1, int(round(min(TEC_PHASE / band, 0.5 * wc) / fstep)))
            rows = np.arange(i0 % step, len(fitter.tecs), step)
            rows = rows[np.abs(fitter.tecs[rows]) <= max(5 * w, 2 * step * fstep)]
            self.tecs.append(fitter.tecs[rows])
            self.E.append(np.exp(-1j * np.outer(fitter.a[rows], 1.0 / x)).astype(np.complex64))
        self.cache = {}
        self.z = np.zeros(len(x), np.complex64)

    def conditional(self, a, given):
        """Weights on the TECs of the stations `given`, and precision, of the TEC prior of station a."""
        o = tuple(sorted(int(b) for b in given if b not in (a, self.ref)))
        if (a, o) not in self.cache:
            w, v = np.zeros(len(self.C)), self.C[a, a]
            if o:
                i = list(o)
                q = np.linalg.solve(self.C[np.ix_(i, i)], self.C[i, a])
                w[i], v = q, v - q @ self.C[i, a]
            self.cache[a, o] = (w, 1.0 / v)
        return self.cache[a, o]

    def update(self, g, t, a, given, mode, T=1.0):
        """Station a of the configuration (gains g, TECs t) given the stations `given`."""
        w, prec = self.conditional(a, given)
        self.kern.coherent_sum(self.Y, g, a, given, self.z)
        t[a], val = self.kern.station(self.z, np.float32(self.isig / T), self.tecs[a], float(w @ t), prec,
                                      self.lpd[a], self.E[a], self.W, self.Wg, self.WgH, self.grp, mode, g[a])
        return val

    def move_reference(self, g, t, placed):
        """
        Draw the reference given all placed stations and return to its unit gain: a joint move of all
        placed stations, which single-station draws make very slowly.
        """
        o = tuple(sorted(int(b) for b in placed if b != self.ref))
        if ("ref", o) not in self.cache:
            v = np.linalg.solve(self.C[np.ix_(o, o)], np.ones(len(o)))
            w = np.zeros(len(self.C))
            w[list(o)] = v / v.sum()
            self.cache["ref", o] = (w, v.sum())
        (w, prec), r = self.cache["ref", o], self.ref
        self.kern.coherent_sum(self.Y, g, r, placed, self.z)
        d, _ = self.kern.station(self.z, self.isig, self.tecs[r], float(w @ t), prec, self.lpd[r], self.E[r],
                                 self.W, self.Wg, self.WgH, self.grp, self.kern.SAMPLE, g[r])
        i = list(o)
        g[i] *= np.conj(g[r])
        t[i] -= d
        g[r] = 1

    def grow(self, npart, first, rng):
        """A population of nuclei whose second station is `first`: gains, TECs, weights."""
        n, nch = len(self.C), self.Y.shape[2]
        g = np.zeros((npart, n, nch), np.complex64)
        g[:, self.ref] = 1
        t, lw = np.zeros((npart, n)), np.zeros(npart)
        placed, left, a = [self.ref], list(self.act), first
        while True:
            left.remove(a)
            before = np.array(placed)
            for p in range(npart):
                lw[p] += self.update(g[p], t[p], a, before, self.kern.SAMPLE)
            placed.append(a)
            w = np.exp(lw - lw.max())
            w /= w.sum()
            if 1 / np.sum(w ** 2) < 0.5 * npart:
                i = pick(w, npart, rng)
                g, t, lw = g[i], t[i], np.zeros(npart)
            now = np.array(placed)
            for p in range(npart):
                for b in placed[1:]:
                    self.update(g[p], t[p], b, now, self.kern.SAMPLE)
                self.move_reference(g[p], t[p], now)
            if len(placed) >= NUCLEUS or not left:
                break
            a = max(left, key=lambda b: self.S[b, placed].sum())
        w = np.exp(lw - lw.max())
        return g, t, w / w.sum()

    def meanfield(self, g, t, nsweep, T0=1.0):
        """Mean-field sweeps from (g, t); the temperature falls from T0 to 1 over the first 2/3."""
        nhot = max(1, 2 * nsweep // 3)
        for it in range(nsweep):
            T = T0 * (1.0 / T0) ** min(1.0, it / max(nhot - 1, 1))
            for a in self.act:
                self.update(g, t, a, self.all, self.kern.MEAN, T)
        return g, t

    def harden(self, g, t, nsweep=8):
        """Hard sweeps from (g, t): (log posterior, gains, TECs)."""
        g, t, old = g.copy(), t.copy(), -np.inf
        for _ in range(nsweep):
            lp = sum(self.update(g, t, a, self.all, self.kern.BEST) for a in self.act)
            new = self.kern.loglike(self.Y, g, self.all, self.isig) + lp + self.log_tec(t)
            if new - old < 0.01:
                break
            old = new
        return new, g, t

    def log_tec(self, t):
        i = self.act
        return -0.5 * float(t[i] @ np.linalg.solve(self.C[np.ix_(i, i)], t[i]))

    def run(self, npart, rng, start=None):
        """The configuration of highest posterior found: (log posterior, gains, TECs). start: (gains, TECs)
        of a known solution."""
        best = None if start is None else self.harden(start[0].astype(np.complex64), start[1])
        for first in sorted(self.act, key=lambda b: -self.S[b, self.ref])[:NSETS]:
            if not self.S[first, self.ref] > 0:
                continue
            g, t, w = self.grow(npart, first, rng)
            # mean-field sweeps over all stations; the better half goes on after each round
            short = [(0.0, g[p].copy(), t[p].copy()) for p in np.unique(pick(w, max(1, int(COMPLETE * npart)), rng))]
            for sweeps in (1, 1, 1, 2, 3):
                short = [self.meanfield(gp, tp, sweeps) for _, gp, tp in short]
                short = [(self.kern.loglike(self.Y, gp, self.all, self.isig) + self.log_tec(tp), gp, tp)
                         for gp, tp in short]
                short.sort(key=lambda c: -c[0])
                short = short[:max(2 * NKEEP, (len(short) + 1) // 2)]
            short = [(self.harden(gp, tp, 2)[0], gp, tp) for _, gp, tp in short]
            short.sort(key=lambda c: -c[0])
            new = max((self.harden(*self.meanfield(gp, tp, 15)) for _, gp, tp in short[:NKEEP]),
                      key=lambda c: c[0])
            agree = best is not None and abs(new[0] - best[0]) < SAME
            if best is None or new[0] > best[0]:
                best = new
            if agree:
                break
        return best

    def polish(self, g, maxsweeps=30, tol=1e-4):
        """Sweeps with the fitter (its grid, refined off the grid) and the joint TEC prior: (parameters,
        log posterior), from the gains g of the solver's frame."""
        f, pr = self.fitter, self.prior
        params, g = np.zeros((len(self.nodes), 3)), g.copy()
        tec = np.zeros(len(self.nodes))
        saved = pr.mu.copy(), pr.sig.copy()
        for k in self.act:
            p = f.fit(g[k], a=self.nodes[k]["ant"])
            params[k] = p
            tec[k] = p[0] / f.scale
        try:
            for _ in range(maxsweeps):
                old = g.copy()
                for k in self.act:
                    a = self.nodes[k]["ant"]
                    w, prec = self.conditional(k, self.all)
                    pr.mu[a], pr.sig[a] = float(w @ tec), prec ** -0.5
                    pr._cache.clear()
                    p = f.fit(np.sum(self.Y0[k] * g, axis=0), a=a, prior=pr)
                    if p is None or not np.all(np.isfinite(p)):
                        continue
                    params[k], tec[k] = p, p[0] / f.scale
                    g[k] = f.gains(params[k], [a])[0]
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
        g = f.gains(params, [nd["ant"] for nd in self.nodes])
        g[self.ref] = 1
        lp = 0.0
        for k in self.act:
            a = self.nodes[k]["ant"]
            if np.isfinite(self.prior.sig_tau[a]):
                tau = params[k, 2] / (2 * np.pi * f.nu[0])
                lp -= 0.5 * ((tau - self.prior.mu_tau[a]) / self.prior.sig_tau[a]) ** 2
        return (float(self.kern.loglike(self.Y0, g.astype(complex), self.all, float(self.isig)))
                + lp + self.log_tec(params[:, 0] / f.scale))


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
        As for solver.treemf; one node per antenna (or tied group) and a tec+phase+delay fitter.
    cov : numpy.ndarray
        Prior covariance of the antennas' TEC (tec_covariance).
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
    s = Search(prob, ref_nodes[0], fitter, sig2, prior, cov)
    s.kern.seed(seed)
    g0 = fitter.gains(params, [nd["ant"] for nd in prob["nodes"]]) * np.conj(s.rot)
    g0[s.ref] = 1
    best = s.run(npart, np.random.default_rng(seed), (g0, params[:, 0] / fitter.scale))
    if best is None:  # the reference has no baselines with data
        return params, 0.0
    g = best[1]
    new, lnew = s.polish(g * s.rot)
    lold = s.log_posterior(params)
    return (new, lnew - lold) if lnew > lold else (params, 0.0)
