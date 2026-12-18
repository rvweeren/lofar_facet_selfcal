"""
Delay-window centres for the treeMF solver from the data, and a check of the delay bound.

The delay of a station (mostly its clock, after calibrator transfer) changes slowly, while the
TEC changes from interval to interval. So the delay can be estimated from many intervals together,
even when one interval alone cannot set it (treemf.delaycentre=track):
1. Per interval and station, the map log I0(|F(TEC, tau)| / sigma^2) over the TEC bound and a wide
   delay range (delaytrack_search), from the station's baselines to the reference only (unit gain
   there, so no solve is needed), the offset marginalised; F the coherence map of the station's
   sum over its reference baselines, coherent over at least delaytrack_nodetime (sub-solutions
   shorter than that are joined for the track: at low S/N the coherent sum over a longer node sets
   the delay better than the maps of many short nodes, each with its own TEC). The map of each of the station's solutions in the interval
   (one per sub-solution with solutions_per_direction) is smoothed along TEC by a Gaussian of
   delaytrack_tecwander (in linear space) before the solutions are summed: each solution's TEC
   may wander by that much around the block's TEC. At low frequencies the TEC peak of one
   solution is only a few mTECU wide, while the TEC of a distant station can change by 0.1 TECU
   within a 30-s interval, so maps summed at a fixed TEC first would miss most of the signal.
2. The maps summed over the intervals of a block (delaytrack_block minutes), then the TEC prior
   added once and the TEC marginalised: S_b(tau) = log sum_TEC exp(sum_i map_i) p(TEC); minus its
   median over tau. The prior enters once per block: marginalising the TEC with the prior in every
   interval and summing those profiles counts the prior once per interval, which at low S/N pulls
   the TEC towards the prior mean and moves the delay along the TEC-delay degeneracy (about
   65 ns per TECU at 144 MHz): tens of ns of bias in the simulation. Without the wander (a fixed
   TEC per block) the real ionosphere, whose TEC changes within a block, smears the block sum and
   the prior pulls again (errors up to 28 ns in a test). Plan, "Data-driven delay windows".
3. A Viterbi track through the blocks: the path that maximises the summed block profiles and
   moves by at most delaytrack_maxstep per block; interpolated linearly to the intervals.
4. A permutation test: the same with each interval's map shifted circularly along tau by a random
   delay before the block sums, which keeps the noise of the maps but breaks their alignment over
   time. A station's track is used only if its score beats all delaytrack_nperm shuffled scores (a
   false-alarm probability below 1 / (nperm + 1)); otherwise its centre stays 0.
5. Short blocks for stations whose delay the data set on short time scales: the apparent delay
   of a distant station can drift by about 100 ns within 15 minutes (at low frequencies a TEC
   gradient across the band is close to a delay), more than the long blocks and the step limit
   can follow. A long block then averages over the drift, the track lags behind it, and the
   delay leaves the window. So the same profiles are also formed over short blocks
   (delaytrack_shortblock minutes). A short block is decisive when its peak beats the best delay
   more than 30 ns away from it by at least delaytrack_margin in log likelihood. A station whose
   short blocks are decisive in at least 60% of the blocks with data gets the track through its
   short blocks instead: free to move between two decisive blocks; elsewhere it may move at most
   the step limit scaled to the short block, i.e. the same drift rate as the long blocks.
   Weak stations do not reach the margin and keep the long-block track. Low S/N makes short
   blocks unreliable: their peaks are pulled along the TEC-delay degeneracy, so short blocks for
   all stations make weak stations worse.

The bound check (treemf.delayadapt): after a solve, the solutions of a station that pile up at
one edge of its delay window within a block mean the window is in the wrong place there; the
window of that station and block is then moved by half the bound towards the pile-up (half, so
that a delay inside the window but near its edge ends up inside, not beyond the other edge) and
the intervals of the block are solved again. The same check also runs, in up to
delaytrack_fallback rounds, for the stations whose track was rejected. Their window is centred at
0, and at low S/N their delay can lie beyond the bound: the track does not detect them, but the
solutions pile up at the window edge nearest the delay. For these stations a pile-up needs at
least 5 solutions at the edge, so that a few solutions of a short run do not move a window.
"""
import mmap
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import i0e, logsumexp

from submods.treemf.faraday import rrll_coherent


def interval_maps(prob, ref_nodes, wide, sig2, prior, nant, wander=0.0, fr=None):
    """
    Delay-TEC likelihood maps per antenna for one interval.

    Parameters
    ----------
    prob : dict
        From solver.build_nodes.
    ref_nodes : list
        The reference antenna's nodes (unit gain).
    wide : fitter.FftFitter
        Fitter with the TEC grid and the wide delay range of the track.
    sig2 : float
        Noise variance per real/imaginary component.
    prior : prior.Prior or None
        TEC prior (no delay prior).
    nant : int
        Number of antennas.
    wander : float
        Width (TECU) of the Gaussian each node's map is smoothed with along TEC (0: none).
    fr : tuple or None
        For data with the RR/LL axis: (lambda^2 per channel block, RM bound, RM grid step) of
        faraday.rrll_coherent.

    Returns
    -------
    numpy.ndarray, numpy.ndarray
        (nant, ntec, ntau) maps log I0(|F| / sigma^2), smoothed per node and summed over an
        antenna's nodes (RR and LL combined with faraday.rrll_coherent for data with the RR/LL axis),
        NaN for antennas without baselines to the reference; (nant, ntec) log prior on the TEC
        grid.
    """
    nodes = prob["nodes"]
    maps = np.full((nant, len(wide.tecs), len(wide.taus)), np.nan, np.float32)
    lp = np.zeros((nant, len(wide.tecs)), np.float32)
    if not len(ref_nodes):
        return maps, lp
    refflat = np.concatenate([nodes[k]["members"] for k in ref_nodes])
    ref_set = set(ref_nodes)
    cells = wander / abs(wide.tecs[1] - wide.tecs[0]) if wander > 0 else 0.0
    for k, nd in enumerate(nodes):
        if k in ref_set or nd["sens"] <= 0:
            continue
        sel = np.isin(nd["pidx"], refflat)
        if not np.any(sel):
            continue
        z = np.sum(nd["Y"][sel], axis=0)
        if not np.any(np.abs(z) > 0):
            continue
        a = nd["ant"]
        if z.ndim == 2:
            # RR/LL axis (joint Faraday rotation fit): the Faraday phase taken out with the RM of
            # the model-free RR conj(LL), then one coherent sum. Separate RR and LL maps do not
            # work at low frequencies: the lambda^2 phase of each polarisation is nearly a TEC +
            # delay + offset combination, so their peaks move far along the TEC-delay ridge
            if fr is None:
                raise ValueError("interval_maps: RR/LL data need fr = (lambda^2, rmmax, rmstep)")
            z, _ = rrll_coherent(z[0], z[1], *fr)  # log likelihood Re(F_R + F_L ...) / sigma^2
        kap = np.abs(wide.coherence(z)) / sig2
        node = np.log(i0e(kap)) + kap
        if cells > 0 and np.all(np.isfinite(node)):
            m = node.max()
            sm = gaussian_filter1d(np.exp(node - m), cells, axis=0, mode="constant")
            node = np.log(np.maximum(sm, 1e-300)) + m
        maps[a] = np.nan_to_num(maps[a]) + node
        if prior is not None:
            lp[a] = prior.lp(a, wide.tecs, wide.taus)[:, 0]
    return maps, lp


def shared_zeros(shape, dtype=np.float32):
    """
    Zeros in anonymous shared memory (mmap with MAP_SHARED; np.zeros where that fails). The block
    sums of the track are written by the main process while it forks worker processes. In private
    memory every first write to a page after a fork copies the page (copy on write), which made
    the additions about 2.5 times slower, and the workers keep the old copies. Shared pages are not
    copied, and a forked worker that does not touch them does not count them in its resident
    memory. The workers must not write to them: they would write to the main process's sums.
    """
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if n == 0:
        return np.zeros(shape, dtype)
    try:
        buf = mmap.mmap(-1, n)
    except (OSError, ValueError):
        return np.zeros(shape, dtype)
    return np.frombuffer(buf, dtype).reshape(shape)


class BlockStack:
    """
    The block sums of the interval maps per antenna, and the same with each interval's map shifted
    circularly along tau by a random delay (for the permutation test); optionally also the
    unshifted sums over short blocks (step 5 of the module description). The sums are in shared
    memory (shared_zeros); add() and track() treat the antennas in up to `threads` threads, each
    antenna as in one thread (the same result). With the permutation test the block sums are
    stored with the delay axis first: a circular shift along the delay is then two additions of
    contiguous parts, about twice as fast as np.roll and an addition when the worker processes keep
    the memory busy; block_sum() returns them in the order of the maps.
    """

    def __init__(self, nblock, nant, ntec, ntau, nperm=20, seed=0, nshort=0, threads=1):
        self.shape = (nperm + 1, nblock, ntec, ntau)
        self.nperm, self.nant, self.ntau = nperm, nant, ntau
        self.taufirst = nperm > 0
        # antenna -> (nperm + 1, nblock, ntau, ntec) with the permutation test, else
        # (1, nblock, ntec, ntau); index 0 unshifted; block_sum() in the order of the maps
        self.sums = {}
        self.lp = np.zeros((nblock, nant, ntec))
        self.count = np.zeros((nblock, nant), int)
        self.rng = np.random.default_rng(seed)
        self.nshort = nshort
        self.short = {}  # antenna -> (nshort, ntec, ntau)
        self.short_lp = np.zeros((nshort, nant, ntec))
        self.short_count = np.zeros((nshort, nant), int)
        self.threads = max(1, int(threads))

    def add(self, b, maps, lp, s=None):
        """Add one interval's maps and log priors (nant, ntec) to block b (and to short block s).
        maps: (nant, ntec, ntau), antennas with a non-finite map left out; or a dict antenna ->
        (ntec, ntau) map of only the antennas with a finite map."""
        short = s is not None and self.nshort > 0
        if isinstance(maps, dict):
            items = sorted(maps.items())
        else:
            items = [(a, maps[a]) for a in range(self.nant) if np.all(np.isfinite(maps[a]))]
        todo = []
        for a, m in items:
            if a not in self.sums:
                n0, nb, ntec, ntau = self.shape
                self.sums[a] = shared_zeros((n0, nb, ntau, ntec) if self.taufirst else self.shape)
            if short and a not in self.short:
                self.short[a] = shared_zeros((self.nshort,) + self.shape[2:])
            # the shifts drawn here, in antenna order: they do not depend on the threads
            todo.append((a, m, self.rng.integers(0, self.ntau, self.nperm)))
            self.lp[b, a] += lp[a]
            self.count[b, a] += 1
            if short:
                self.short_lp[s, a] += lp[a]
                self.short_count[s, a] += 1

        n = self.ntau

        def one(item):
            a, m, shifts = item
            acc = self.sums[a]
            if short:
                self.short[a][s] += m
            if self.taufirst:
                m = np.ascontiguousarray(m.T)
            acc[0, b] += m
            for p, k in enumerate(shifts):
                # acc[p + 1, b] += np.roll(m, k) along the delay (here the first axis)
                d = acc[p + 1, b]
                if k:
                    d[k:] += m[:n - k]
                    d[:k] += m[n - k:]
                else:
                    d += m

        nthread = min(self.threads, len(todo))
        if nthread > 1:
            # a pool per call: no threads are left when the caller forks worker processes
            with ThreadPoolExecutor(nthread) as pool:
                list(pool.map(one, todo))
        else:
            for item in todo:
                one(item)

    def block_sum(self, a, p=0):
        """Block sums (nblock, ntec, ntau) of antenna a, unshifted (p 0) or of shuffle p, in the
        order of the maps (C-contiguous: the same arithmetic in track() as with that layout)."""
        x = self.sums[a][p]
        return np.ascontiguousarray(x.transpose(0, 2, 1)) if self.taufirst else x

    def track(self, taus, maxstep, shortratio=0.0, margin=30.0):
        """
        Delay track per antenna (Viterbi through the block profiles, the TEC prior once per block)
        and the permutation test; for stations decisive in short blocks the track through those.

        Parameters
        ----------
        taus : numpy.ndarray
            The delays (s) of the map bins, on a regular grid.
        maxstep : float
            Largest change of the track between blocks (s).
        shortratio : float
            Short-block length over block length (scales the step limit between short blocks).
        margin : float
            Log-likelihood margin of a decisive short block.

        Returns
        -------
        numpy.ndarray, dict
            Track per block and antenna (nblock, nant; s, 0 where not used), and per antenna:
            used (bool), score, null (the largest shuffled score), nint (intervals with data),
            short (bool: the short-block track replaces the block track), decisive (fraction of
            short blocks with data that are decisive); and short_track (nshort, nant; s).
        """
        nblock = self.shape[1]
        # the delay bins in increasing order: the bins of the fitter are in FFT order (0, +, -),
        # in which a path could not pass from a negative delay to 0
        self._order = np.argsort(taus)
        taus = np.asarray(taus)[self._order]
        binw = abs(taus[1] - taus[0])
        step = max(1, int(np.ceil(maxstep / binw)))
        cen = np.zeros((nblock, self.nant))
        info = dict(used=np.zeros(self.nant, bool), score=np.zeros(self.nant),
                    null=np.zeros(self.nant), nint=self.count.sum(axis=0),
                    short=np.zeros(self.nant, bool), decisive=np.zeros(self.nant),
                    short_track=np.zeros((self.nshort, self.nant)))

        def one(a):
            # antenna a: the track, its score and the shuffled scores; writes only antenna a's
            # entries of cen and info, so the antennas can run in threads
            cnt = np.maximum(self.count[:, a], 1)
            lp_once = (self.lp[:, a] / cnt[:, None])[:, :, None]  # the prior once per block
            scores = []
            for p in range(self.nperm + 1):
                Sb = logsumexp(self.block_sum(a, p) + lp_once, axis=1)[:, self._order]
                Sb[self.count[:, a] == 0] = 0.0
                path, score = viterbi(Sb - np.median(Sb, axis=1, keepdims=True), step)
                if p == 0:
                    best = path
                scores.append(score)
            info["score"][a], info["null"][a] = scores[0], max(scores[1:]) if self.nperm else 0.0
            if scores[0] > info["null"][a]:
                info["used"][a] = True
                cen[:, a] = taus[best]
                if a in self.short:
                    self._short_track(a, taus, maxstep * shortratio, margin, info)

        ants = list(self.sums)
        nthread = min(self.threads, len(ants))
        if nthread > 1:
            with ThreadPoolExecutor(nthread) as pool:
                list(pool.map(one, ants))
        else:
            for a in ants:
                one(a)
        return cen, info

    def profiles(self, a, taus):
        """
        The delay profile per block of antenna a with the TEC marginalised (the TEC prior once
        per block), minus its median over the delays, on the delays in increasing order:
        (profiles (nblock, ntau), with zeros for blocks without data; the sorted delays).
        """
        order = np.argsort(taus)
        cnt = np.maximum(self.count[:, a], 1)
        Sb = logsumexp(self.block_sum(a) + (self.lp[:, a] / cnt[:, None])[:, :, None], axis=1)[:, order]
        Sb = Sb - np.median(Sb, axis=1, keepdims=True)
        Sb[self.count[:, a] == 0] = 0.0
        return Sb, np.asarray(taus)[order]

    def _short_track(self, a, taus, maxstep, margin, info):
        """Step 5 of the module description for antenna a: fills info short, decisive and
        short_track. taus: the delays in increasing order."""
        has = self.short_count[:, a] > 0
        if has.sum() < 2:
            return
        cnt = np.maximum(self.short_count[:, a], 1)
        Sb = logsumexp(self.short[a] + (self.short_lp[:, a] / cnt[:, None])[:, :, None], axis=1)[:, self._order]
        Sb[~has] = 0.0
        Sb -= np.median(Sb, axis=1, keepdims=True)
        dec = has & (peak_margin(Sb, taus) >= margin)
        info["decisive"][a] = dec[has].mean()
        if info["decisive"][a] < 0.6:
            return
        step = max(1, int(np.ceil(maxstep / abs(taus[1] - taus[0]) - 1e-9)))
        steps = np.where(dec[:-1] & dec[1:], len(taus), step)
        path, _ = viterbi(Sb, steps)
        info["short"][a] = True
        info["short_track"][:, a] = taus[path]


def peak_margin(S, taus, sep=30e-9):
    """Per row of S (nblock, ntau): the peak minus the largest value more than sep (s) away from
    the peak's delay (inf when there is none)."""
    j = np.argmax(S, axis=1)
    far = np.abs(taus[None, :] - taus[j][:, None]) > sep
    alt = np.where(far, S, -np.inf).max(axis=1)
    return S[np.arange(len(S)), j] - alt


def viterbi(S, maxstep):
    """
    Path through the rows of S (nblock, ntau) that maximises the sum of S along it, moving by at
    most maxstep bins between rows (one value, or one per step between rows; a step of ntau or
    more is free): (bin per row, the summed score).
    """
    nb, n = S.shape
    steps = np.broadcast_to(np.asarray(maxstep, int), (max(nb - 1, 0),))
    acc = S[0].copy()
    back = np.zeros((nb, n), int)
    idx = np.arange(n)
    for b in range(1, nb):
        if steps[b - 1] >= n:
            j = int(np.argmax(acc))
            acc = acc[j] + S[b]
            back[b] = j
            continue
        best = np.full(n, -np.inf)
        arg = idx.copy()
        for o in range(-steps[b - 1], steps[b - 1] + 1):
            src = idx - o
            ok = (src >= 0) & (src < n)
            v = np.full(n, -np.inf)
            v[ok] = acc[src[ok]]
            better = v > best
            best[better] = v[better]
            arg[better] = src[better]
        acc = best + S[b]
        back[b] = arg
    path = np.zeros(nb, int)
    path[-1] = int(np.argmax(acc))
    for b in range(nb - 1, 0, -1):
        path[b - 1] = back[b, path[b]]
    return path, float(acc.max())


def to_intervals(block_track, block_of, nint):
    """Block track (nblock, nant) linearly interpolated to the intervals (nint, nant), with the
    block centres at the mean interval index of each block."""
    nblock = block_track.shape[0]
    mid = np.array([np.mean(np.flatnonzero(block_of == b)) if np.any(block_of == b) else np.nan
                    for b in range(nblock)])
    good = np.isfinite(mid)
    i = np.arange(nint)
    return np.stack([np.interp(i, mid[good], block_track[good, a])
                     for a in range(block_track.shape[1])], axis=1)


def check_bound(delay, weight, centre, bound, block_of, frac=0.1, tol=1e-9, ants=None, minpile=0):
    """
    The at-bound check: per block and antenna, the fraction of solutions within tol of each edge of
    the window centre +- bound.

    Parameters
    ----------
    delay, weight, centre : numpy.ndarray
        Per interval and antenna (nint, nant): the solved delay (s) and weight, and the window
        centre used, all relative to the interval's reference.
    bound : float
        The delay bound (s).
    block_of : numpy.ndarray
        Block index of each interval.
    frac : float
        Pile-up threshold: at least this fraction at one edge (and at least 3x what a uniform spread
        gives, and 3x the other edge).
    ants : iterable of int or None
        Check only these antennas (None: all).
    minpile : int
        Least number of solutions at the edge for a pile-up.

    Returns
    -------
    numpy.ndarray, list
        Shift of the window per interval and antenna (s; +-bound / 2 where a pile-up was found,
        else 0), and (block, antenna, side, fraction) of each pile-up.
    """
    dev = delay - centre
    shift = np.zeros_like(delay)
    found = []
    expect = tol / (2 * bound)
    for b in np.unique(block_of):
        rows = block_of == b
        for a in range(delay.shape[1]) if ants is None else ants:
            ok = weight[rows, a] > 0
            if ok.sum() < 5:
                continue
            d = dev[rows, a][ok]
            hi, lo = np.mean(d > bound - tol), np.mean(d < -bound + tol)
            f, other, side = (hi, lo, 1) if hi >= lo else (lo, hi, -1)
            if f >= max(frac, 3 * expect) and f > 3 * other and f * ok.sum() >= minpile - 1e-9:
                shift[rows, a] = side * bound / 2
                found.append((int(b), a, side, float(f)))
    return shift, found
