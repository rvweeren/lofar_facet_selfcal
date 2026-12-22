"""
Measurement Set access for DP3_Python_treeMF, with DP3's DDECal data semantics:
- datause=single: d = (XX + YY) / 2, m likewise, w = w_XX + w_YY; d and m are scaled by sqrt(w)
- a sample is flagged if any correlation is flagged or not finite (data or model);
  autocorrelations are not used
- uvlambdamin/uvlambdamax per channel (strict inequalities), uvmmin/uvmmax per baseline
- missing time slots are treated as fully flagged
Phase-difference mode (pdiff 'unit' or 'product', for the rm models): y = RR conj(LL) per
visibility from the data column (circular, or linear converted as facetselfcal's polconv does),
normalised to unit modulus ('unit', as facetselfcal's DATA_CIRCULAR_PHASEDIFF column) or kept
('product': the amplitude weights the visibility); d = sqrt(w) y, m = sqrt(w) (no model column:
the source structure cancels in RR conj(LL)); w = w_RR + w_LL.
Polarisation-alignment mode (source 'xxyy', for the polalign models): y = XX conj(YY) from the data
column (linear, or circular converted back to linear), in which the source structure, TEC, clock
and (for an unpolarised source) Faraday rotation cancel; w = w_XX + w_YY.
Joint Faraday rotation mode (fr, for treemf.fr): d = (RR, LL) and m = (RR, LL) of the data and model
columns (circular, or linear converted as lin2circ), each scaled by the square root of its own
weight (circular: w_RR, w_LL; linear: 4 / sum of the inverse weights of the four correlations, the
inverse noise variance of RR and LL); w = w_R + w_L. Linear data need all four correlations.
"""
import os
import warnings

import numpy as np
from casacore.tables import table

from submods.treemf.solver import bulk_kernels

C_LIGHT = 299792458.0


class MsInfo:
    """Metadata of the input MS and the time-slot grid."""

    def __init__(self, ms, startchan=0, nchan=0, starttimeslot=0, ntimes=0):
        self.ms = ms
        ant = table(ms + "/ANTENNA", ack=False)
        self.names = list(ant.getcol("NAME"))
        self.pos = ant.getcol("POSITION")
        ant.close()
        spw = table(ms + "/SPECTRAL_WINDOW", ack=False)
        nu = spw.getcol("CHAN_FREQ")[0]
        spw.close()
        nchan = nchan if nchan > 0 else len(nu) - startchan
        self.chan = slice(startchan, startchan + nchan)
        self.nu = nu[self.chan]
        fld = table(ms + "/FIELD", ack=False)
        self.pdir = fld.getcol("PHASE_DIR")[0, 0]
        fld.close()
        pol = table(ms + "/POLARIZATION", ack=False)
        self.corr_type = list(pol.getcol("CORR_TYPE")[0])
        pol.close()
        t = table(ms, ack=False)
        tm = t.getcol("TIME")
        a1, a2 = t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
        self.dt = float(t.getcell("INTERVAL", 0))
        self.ncorr = t.getcell("DATA", 0).shape[1]
        self.colnames = t.colnames()
        # storage manager type per column (read_ahead: columns without random access)
        self.stman = {col: dm.get("TYPE", "") for dm in t.getdminfo().values()
                      for col in dm.get("COLUMNS", [])}
        t.close()
        cross = a1 != a2
        used = np.unique(np.concatenate([a1[cross], a2[cross]]))
        self.used = used  # antennas in the cross-correlations, MS order
        t0 = tm.min()
        slot = np.rint((tm - t0) / self.dt).astype(int)
        nslot = slot.max() + 1
        self.first_slot = starttimeslot
        self.nslot = nslot - starttimeslot if ntimes <= 0 else min(ntimes, nslot - starttimeslot)
        self.t0 = t0 + starttimeslot * self.dt  # centre of the first used slot
        self.slot = slot - starttimeslot
        self.sorted = bool(np.all(np.diff(tm) >= 0))

    def rows(self, s0, s1):
        """Row numbers of time slots [s0, s1) (relative to the first used slot)."""
        if self.sorted:  # rows in time order: one range of rows
            return np.arange(*np.searchsorted(self.slot, [s0, s1]))
        return np.flatnonzero((self.slot >= s0) & (self.slot < s1))


def phasediff(data, corr_type, amp="unit", source="rrll"):
    """
    Phase-difference visibilities (nrow, nchan) from 4-correlation data.

    source 'rrll': RR conj(LL), from circular data (CORR_TYPE 5-8) or linear data (9-12, converted
    as submods/polconv.py lin2circ). source 'xxyy': XX conj(YY), from linear data or circular data
    converted back to linear (the inverse of lin2circ). source 'column': the data column is
    already the phase difference (facetselfcal's DATA_CIRCULAR_PHASEDIFF, in correlation 0), and
    only its phase is used.
    amp 'unit' normalises to unit modulus; 'product' keeps the amplitude; 'snr' is 'unit' here (its
    weights come from SnrTable, see read_slots).
    """
    if source == "column":
        if amp == "snr":
            raise ValueError("pdiffamp snr needs the correlations (pdiffsource rrll), not a "
                             "phase-difference column")
        y = data[..., 0]
        a = np.abs(y)
        return np.where(a > 0, y / np.where(a > 0, a, 1.0), 0.0)
    p, q = _pq(data, corr_type, source)
    y = p * np.conj(q)
    if amp in ("unit", "snr"):
        a = np.abs(y)
        y = np.where(a > 0, y / np.where(a > 0, a, 1.0), 0.0)
    return y


def _pq(data, corr_type, source):
    """The two parallel hands whose phase difference is fitted: (RR, LL) for source 'rrll', (XX, YY)
    for 'xxyy', from 4-correlation circular or linear data (converted as in phasediff)."""
    if source not in ("rrll", "xxyy"):
        raise ValueError(f"unsupported phase-difference source {source}")
    if len(corr_type) != 4:
        raise ValueError(f"phase-difference mode needs 4 correlations, got CORR_TYPE {corr_type}")
    c0, c1, c2, c3 = (data[..., k] for k in range(4))
    if list(corr_type) == [5, 6, 7, 8]:
        if source == "rrll":
            return c0, c3
        # circular -> linear: XX = (RR + RL + LR + LL) / 2, YY = (RR - RL - LR + LL) / 2
        a, b = c0 + c3, c1 + c2
        return 0.5 * (a + b), 0.5 * (a - b)
    if list(corr_type) == [9, 10, 11, 12]:
        if source == "rrll":
            # RR = (XX - i XY + i YX + YY) / 2, LL = (XX + i XY - i YX + YY) / 2
            a, b = c0 + c3, 1j * (c2 - c1)
            return 0.5 * (a + b), 0.5 * (a - b)
        return c0, c3
    raise ValueError(f"unsupported CORR_TYPE {corr_type}")


def _pq_weights(w, corr_type, source):
    """Weights (inverse noise variance) of the two hands of _pq: the weight column's for a hand
    that is a correlation of the data, 4 / sum of the inverse weights of the four correlations
    for a converted hand (lin2circ or circ2lin)."""
    ct_ = list(corr_type)
    if (ct_ == [5, 6, 7, 8] and source == "rrll") or (ct_ == [9, 10, 11, 12] and source == "xxyy"):
        return w[..., 0], w[..., 3]
    with np.errstate(divide="ignore"):
        inv = np.sum(1.0 / np.where(w > 0, w, 0.0), axis=-1)
    wc = np.where(np.all(w > 0, axis=-1), 4.0 / np.where(np.isfinite(inv) & (inv > 0), inv, 1.0), 0.0)
    return wc, wc


def rician_coherence(g):
    """|E e^{i theta}| of z = A + n (complex Gaussian noise) for g = A^2 / E|n|^2: the coherence of a
    unit-modulus visibility, (sqrt(pi)/2) sqrt(g) e^{-g/2} [I0(g/2) + I1(g/2)] (-> 1 at high S/N)."""
    from scipy.special import ive
    g = np.maximum(np.asarray(g, float), 0.0)
    return np.minimum(0.5 * np.sqrt(np.pi * g) * (ive(0, g / 2) + ive(1, g / 2)), 1.0)


def vonmises_a1(kappa):
    """Mean resultant length I1(kappa) / I0(kappa) of a von Mises phase."""
    from scipy.special import ive
    kappa = np.maximum(np.nan_to_num(np.asarray(kappa, float)), 0.0)
    return ive(1, kappa) / ive(0, kappa)


def vonmises_kappa(r, rmax=0.98):
    """Concentration of a von Mises phase with mean resultant length r (Banerjee et al. 2005,
    r (2 - r^2) / (1 - r^2)): the least-squares weight of a unit phasor of coherence r."""
    r = np.clip(np.asarray(r, float), 0.0, rmax)
    return r * (2 - r ** 2) / (1 - r ** 2)


SNR_CHANBLOCK = 16      # pdiffamp snr: channels per block of the spectral S/N shape
SNR_TIMEBLOCK = 300.0   # pdiffamp snr: seconds per S/N cell
SNR_DETECT = 3.0        # pdiffamp snr: significance of a baseline's measured S/N to be used as is
SNR_SHAPE = 25.0        # pdiffamp snr: significance of the baselines that set the spectral shape
SNR_CHUNKSLOTS = 10     # pdiffamp snr: time slots per chunk read by one process


def _snr_chunk_sums(job):
    """
    SnrTable sums of one chunk of rows, per hand (axis 0) and (baseline id, channel block):
    sum of the adjacent-channel products p = v_n conj(v_n+1), sum of |p|^2, number of pairs, sum
    of |v|^2 and number of samples (axis 1), with v the visibility whitened by sqrt(weight). All
    are additive over rows, so chunks of a time block can be summed.
    """
    ms, rows, datacolumn, weightcolumn, chan, corr_type, source, nant, chblk, colnames = job
    t = table(ms, ack=False)
    sel = t.selectrows(rows)
    a1, a2 = sel.getcol("ANTENNA1"), sel.getcol("ANTENNA2")
    data, flag = sel.getcol(datacolumn)[:, chan], sel.getcol("FLAG")[:, chan]
    if weightcolumn in colnames:
        wspec = sel.getcol(weightcolumn)[:, chan]
    else:  # as read_slots: WEIGHT copied to all channels
        wt = sel.getcol("WEIGHT")
        wspec = np.repeat(np.where(wt == 0, 1.0, wt)[:, None, :], data.shape[1], axis=1)
    t.close()
    ok = ~flag.any(axis=2) & np.isfinite(data).all(axis=2) & (a1 != a2)[:, None]
    data[~ok] = 0
    nb = int(chblk[-1]) + 1
    vst = np.flatnonzero(np.r_[True, np.diff(chblk) != 0])
    pst = np.flatnonzero(np.r_[True, np.diff(chblk[:-1]) != 0])
    bid = a1 * nant + a2
    order = np.argsort(bid, kind="stable")
    ub, rst = np.unique(bid[order], return_index=True)
    out = np.zeros((2, 5, nant * nant, nb), complex)

    def red(x, st):  # channels of each block, then the rows of each baseline
        xb = np.add.reduceat(x, st, axis=1)
        return np.add.reduceat(xb[order].astype(np.complex128 if np.iscomplexobj(xb) else np.float64),
                               rst, axis=0)

    for k, (v, w) in enumerate(zip(_pq(data, corr_type, source), _pq_weights(wspec, corr_type, source))):
        okk = ok & (w > 0)
        v = v * np.sqrt(np.where(okk, w, 0)).astype(np.float32)  # 0 where not used
        p2 = (v.real ** 2 + v.imag ** 2)
        okp = okk[:, :-1] & okk[:, 1:]
        out[k, 0, ub] = red(v[:, :-1] * np.conj(v[:, 1:]), pst)
        out[k, 1, ub] = red(p2[:, :-1] * p2[:, 1:], pst)
        out[k, 2, ub] = red(okp.astype(np.float32), pst)
        out[k, 3, ub] = red(p2, vst)
        out[k, 4, ub] = red(okk.astype(np.float32), vst)
    return out


class SnrTable:
    """
    pdiffamp 'snr': the least-squares weight of each unit-modulus phase-difference visibility, from
    the measured S/N of the two hands (p, q: RR and LL, or XX and YY) per baseline, channel block
    (SNR_CHANBLOCK) and time block (SNR_TIMEBLOCK s).
    Signal power |S|^2 = |<v_n conj(v_n+1)>| over adjacent channels (noise drops out; |<p>|^2 from
    (|sum p|^2 - sum |p|^2) / (N (N - 1)), without the noise bias), noise power = <|v|^2> - |S|^2,
    g = |S|^2 / noise. Each visibility is first whitened with the square root of its weight, so
    that a gain varying within a cell does not bias the noise estimate (g itself does not depend
    on the scaling). A station gain (e.g. an uncalibrated bandpass) scales signal and noise alike
    and drops out, so the weights follow the S/N of the source, also where WEIGHT_SPECTRUM follows
    the bandpass.
    A cell estimate is noise at a per-visibility S/N of ~0.1 (long baselines at low frequencies),
    so g = G_pq h(block): G_pq measured over the whole band per baseline and time block, h the
    spectral shape relative to it, the median over the baselines measured at high significance
    (SNR_SHAPE). A baseline whose G_pq is not significant (below SNR_DETECT, in units of its
    noise-only spread) takes the station-factorised value exp(l_p + l_q) (log G of the significant
    baselines fitted per station), at most the S/N at the detection limit.
    The weight of a visibility follows from its own amplitudes: given the observed (whitened)
    amplitude a of a hand, its phase is von Mises with concentration 2 a |S| / sigma^2 (|S|, sigma^2
    of its cell), so the phase difference has coherence A1(kappa_p) A1(kappa_q) (A1 = I1 / I0) and
    the weight is the von Mises concentration of that coherence. At low S/N this is the amplitude
    product times the cell's sqrt(g_p g_q) / (sigma_p sigma_q) (pdiffamp 'product' with the source
    S/N per baseline); at high S/N 1 / (1 / kappa_p + 1 / kappa_q).
    """

    def __init__(self, info, datacolumn, weightcolumn="WEIGHT_SPECTRUM", source="rrll",
                 chanblock=SNR_CHANBLOCK, timeblock=SNR_TIMEBLOCK, log=print, nproc=1):
        nant, nch = len(info.names), len(info.nu)
        self.nant, self.cb = nant, max(2, int(chanblock))
        self.nb = max(1, nch // self.cb)
        self.chblk = np.minimum(np.arange(nch) // self.cb, self.nb - 1)
        self.tbs = max(1, int(round(timeblock / info.dt)))
        ntb = (info.nslot + self.tbs - 1) // self.tbs
        jobs, tbof = [], []
        for tb in range(ntb):
            for s0 in range(tb * self.tbs, min((tb + 1) * self.tbs, info.nslot), SNR_CHUNKSLOTS):
                rows = info.rows(s0, min(s0 + SNR_CHUNKSLOTS, (tb + 1) * self.tbs, info.nslot))
                if len(rows):
                    jobs.append((info.ms, rows, datacolumn, weightcolumn, info.chan, info.corr_type,
                                 source, nant, self.chblk, info.colnames))
                    tbof.append(tb)
        sums = np.zeros((ntb, 2, 5, nant * nant, self.nb), complex)
        nproc = max(1, min(int(nproc), len(jobs)))
        if nproc > 1:
            import multiprocessing
            with multiprocessing.get_context("fork").Pool(nproc) as pool:
                for tb, r in zip(tbof, pool.imap(_snr_chunk_sums, jobs)):
                    sums[tb] += r
        else:
            for tb, job in zip(tbof, jobs):
                sums[tb] += _snr_chunk_sums(job)
        g = np.zeros((2, ntb, nant * nant, self.nb))
        c = np.zeros_like(g)  # |S| / sigma^2 per cell (whitened units)
        self.nfill = np.zeros(2, int)
        for tb in range(ntb):
            for k in range(2):
                sp, sp2, npair, sv2, nv = sums[tb, k]
                g[k, tb], c[k, tb] = self._cell_snr(sp, sp2.real, npair.real, sv2.real, nv.real)
        self.g, self.c = g, c
        used = np.zeros(nant * nant, bool)
        used[[p * nant + q for p in range(nant) for q in range(nant) if p < q]] = True
        gm = np.sqrt(np.maximum(g[0], 0) * np.maximum(g[1], 0))[:, used]
        log(f"pdiffamp snr: S/N shape in blocks of {self.cb} channels, cells of {self.tbs} slots; "
            f"per-visibility S/N sqrt(g) median {np.median(np.sqrt(gm)):.3g}, 10-90% "
            f"{np.percentile(np.sqrt(gm), 10):.3g}-{np.percentile(np.sqrt(gm), 90):.3g}; "
            f"{self.nfill.sum()} baseline x hand x time-block values below the detection limit station-factorised")

    def _cell_snr(self, *sums):
        """g and |S| / sigma^2 per (baseline id, channel block) from the sums of one time block of
        one hand (_snr_chunk_sums; see the class)."""
        nant = self.nant

        def snr(sp, sp2, npair, sv2, nv, limit=None):
            # signal power from |sum p|^2 - sum |p|^2 (noise-only spread: sum |p|^2); with limit:
            # the signal power at that significance
            x = np.abs(sp) ** 2 - sp2 if limit is None else limit * sp2
            with np.errstate(all="ignore"):
                s2 = np.sqrt(np.maximum(x, 0.0) / (npair * (npair - 1)))
                noise = sv2 / nv - s2
                return np.where((npair >= 2) & (noise > 0), s2 / noise, np.nan)

        full = [x.sum(axis=1) for x in sums]
        cell = snr(*sums)
        G = snr(*full)
        with np.errstate(all="ignore"):
            z = (np.abs(full[0]) ** 2 - full[1]) / full[1]  # significance in noise-only spreads
        z = np.where(np.isfinite(z), z, -np.inf)
        # spectral shape: median ratio cell / full band over the high-significance baselines
        strong = (z > SNR_SHAPE) & (G > 0)
        h = np.ones(self.nb)
        if strong.any():
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                hm = np.nanmedian(cell[strong] / G[strong, None], axis=0)
            h = np.where(np.isfinite(hm) & (hm > 0), hm, 1.0)
        # baselines below the detection limit: station-factorised log G, at most the limit
        pq = np.array([(p, q) for p in range(nant) for q in range(p + 1, nant)])
        b = pq[:, 0] * nant + pq[:, 1]
        has = full[2][b] >= 2
        det = has & (z[b] >= SNR_DETECT) & (G[b] > 0)
        weak = has & ~det
        if weak.any():
            gup = snr(*[x[b[weak]] for x in full], limit=SNR_DETECT)
            if det.sum() >= 2:
                A = np.zeros((det.sum(), nant))
                A[np.arange(det.sum()), pq[det, 0]] = 1
                A[np.arange(det.sum()), pq[det, 1]] = 1
                lp = np.linalg.lstsq(A, np.log(G[b[det]]), rcond=None)[0]
                seen = np.zeros(nant, bool)
                seen[pq[det].ravel()] = True
                lp[~seen] = lp[seen].min()
                gfill = np.minimum(np.exp(lp[pq[weak, 0]] + lp[pq[weak, 1]]), gup)
            else:
                gfill = gup
            G[b[weak]] = np.where(np.isfinite(gfill), gfill, 0.0)
            self.nfill[0] += weak.sum()
        g = np.where(np.isfinite(G), G, 0.0)[:, None] * h[None, :]
        with np.errstate(all="ignore"):
            noise = sums[3] / sums[4] / (1 + g)  # <|v|^2> = noise (1 + g), per cell
            cc = np.sqrt(g / noise)
        return g, np.where(np.isfinite(cc), cc, 0.0)

    def weights(self, a1, a2, slot, amp_p, amp_q):
        """Weight (nrow, nchan) of rows with antennas a1, a2 at slots (relative to the first used),
        from the whitened amplitudes |v| sqrt(w) (nrow, nchan) of the two hands (see the class)."""
        tb = np.clip(slot // self.tbs, 0, self.c.shape[1] - 1)
        bid = a1 * self.nant + a2
        kp = 2 * amp_p * self.c[0][tb, bid][:, self.chblk]
        kq = 2 * amp_q * self.c[1][tb, bid][:, self.chblk]
        return vonmises_kappa(vonmises_a1(kp) * vonmises_a1(kq))


def circular(v, corr_type):
    """(RR, LL) of 4-correlation circular or linear data (lin2circ), or of RR, LL data."""
    ct_ = list(corr_type)
    if ct_ == [5, 6, 7, 8]:
        return v[..., 0], v[..., 3]
    if ct_ == [5, 8]:
        return v[..., 0], v[..., 1]
    if ct_ == [9, 10, 11, 12]:
        return (0.5 * (v[..., 0] - 1j * v[..., 1] + 1j * v[..., 2] + v[..., 3]),
                0.5 * (v[..., 0] + 1j * v[..., 1] - 1j * v[..., 2] + v[..., 3]))
    raise ValueError(f"the joint Faraday rotation fit needs circular data or linear data with all "
                     f"four correlations, got CORR_TYPE {ct_}")


def circular_weights(w, corr_type):
    """Weights (inverse noise variance) of RR and LL (see circular)."""
    ct_ = list(corr_type)
    if ct_ == [5, 6, 7, 8]:
        return w[..., 0], w[..., 3]
    if ct_ == [5, 8]:
        return w[..., 0], w[..., 1]
    with np.errstate(divide="ignore"):
        inv = np.sum(1.0 / np.where(w > 0, w, 0.0), axis=-1)
    wc = np.where(np.all(w > 0, axis=-1), 4.0 / np.where(np.isfinite(inv) & (inv > 0), inv, 1.0), 0.0)
    return wc, wc


# Storage managers that decode a column from its first row up to the rows asked for (no random
# access): a read at row r costs as much as reading rows 0..r, so the columns are read once, in row
# order (feed.SlotFeed), where the time order of the solve allows it.
SEQUENTIAL_STMANS = ("SiscoStMan",)

_TABLES = {}  # (pid, ms) -> the open main table of this process (see open_ms)


def open_ms(ms):
    """
    The main table of ms, opened once per process and left open: reads of consecutive row ranges
    by one process (a chunk of intervals) then continue where the last one ended, which a storage
    manager without random access needs. A table opened by a parent process is not used by its
    forked children (they would share its file positions).
    """
    key = (os.getpid(), ms)
    t = _TABLES.get(key)
    if t is None:
        t = _TABLES[key] = table(ms, ack=False)
    return t


def close_ms():
    """
    Close the tables open_ms opened in this process. A process does this before it forks processes
    that read the MS: casacore gives a forked process that opens the table again the open table it
    inherited, with file positions it shares with the other processes.
    """
    pid = os.getpid()
    for key in [k for k in _TABLES if k[0] == pid]:
        _TABLES.pop(key).close()


def corr_pair(info):
    """The parallel-hand correlations averaged for datause=single."""
    return [0, info.ncorr - 1] if info.ncorr > 1 else [0]


def main_fields(info, reduce):
    """(name, dtype, shape per row) of what read_main returns."""
    nch, nc = len(info.nu), info.ncorr
    f = [("a1", np.int32, ()), ("a2", np.int32, ()), ("uvw", np.float64, (3,))]
    if reduce:
        return f + [("d", np.complex64, (nch,)), ("bad", np.bool_, (nch,)), ("wsum", np.float32, (nch,))]
    return f + [("data", np.complex64, (nch, nc)), ("flag", np.bool_, (nch, nc)),
                ("wspec", np.float32, (nch, nc))]


def model_fields(info, reduce):
    """(name, dtype, shape per row) of what read_model returns."""
    nch, nc = len(info.nu), info.ncorr
    if reduce:
        return [("m", np.complex64, (nch,)), ("fin", np.bool_, (nch,))]
    return [("model", np.complex64, (nch, nc))]


def read_main(sel, r0, nr, info, datacolumn, weightcolumn, reduce):
    """
    Antennas, UVW, data, flags and weights of rows [r0, r0 + nr) of the table (selection) sel, as
    a dict. reduce (datause=single against model columns): d = the mean of the parallel hands,
    bad = flagged or not finite in any correlation, wsum = the sum of the weights of the parallel
    hands, each (nrow, nchan); else data, flag and wspec with all correlations.
    """
    def col(name):
        return sel.getcol(name, startrow=r0, nrow=nr)

    raw = dict(a1=col("ANTENNA1"), a2=col("ANTENNA2"), uvw=col("UVW"))
    ch = info.chan
    data, flag = col(datacolumn)[:, ch], col("FLAG")[:, ch]
    if weightcolumn in info.colnames:
        wspec = col(weightcolumn)[:, ch]
    else:  # as DP3: WEIGHT copied to all channels, WEIGHT == 0 set to 1
        wt = col("WEIGHT")
        wt = np.where(wt == 0, 1.0, wt)
        wspec = np.repeat(wt[:, None, :], data.shape[1], axis=1)
    if reduce:
        ip = corr_pair(info)
        raw.update(d=data[..., ip].mean(axis=2),
                   bad=flag.any(axis=2) | ~np.isfinite(data).all(axis=2),
                   wsum=wspec[..., ip].sum(axis=2))
    else:
        raw.update(data=data, flag=flag, wspec=wspec)
    return raw


def read_model(sel, r0, nr, info, column, reduce):
    """
    Model column `column` of rows [r0, r0 + nr), as a dict. reduce: m = the mean of the parallel
    hands and fin = finite in all correlations, each (nrow, nchan); else model with all
    correlations.
    """
    x = sel.getcol(column, startrow=r0, nrow=nr)[:, info.chan]
    if reduce:
        return dict(m=x[..., corr_pair(info)].mean(axis=2), fin=np.isfinite(x).all(axis=2))
    return dict(model=x)


def read_raw(info, rows, datacolumn, modelcolumns, weightcolumn, reduce):
    """read_main and read_model of every column in modelcolumns (a list, may be empty) for the
    row numbers `rows`: the dict of read_main with models = the list of the read_model dicts."""
    t = open_ms(info.ms)
    if info.sorted and rows[-1] - rows[0] + 1 == len(rows):
        sel, r0, nr = t, int(rows[0]), len(rows)
    else:
        sel, r0, nr = t.selectrows(rows), 0, len(rows)
    raw = read_main(sel, r0, nr, info, datacolumn, weightcolumn, reduce)
    raw["models"] = [read_model(sel, r0, nr, info, mc, reduce) for mc in modelcolumns]
    return raw


def read_slots(info, s0, s1, datacolumn, modelcolumn, weightcolumn, uvlmin=0.0, uvlmax=np.inf,
               uvmmin=0.0, uvmmax=np.inf, pdiff=None, pdiff_source="rrll", pdiff_model=False,
               fr=False, snrtab=None, pdiff_lag=False, raw=None):
    """
    Data of time slots [s0, s1), one dict per slot (None for a missing slot) with
    a1, a2, d, m (sqrt(w)-scaled, (nbl, nchan)) and w. With pdiff ('unit', 'product' or 'snr') d is
    the phase difference of pdiff_source (RR conj(LL) or XX conj(YY)) and m = 1 (see the module
    docstring); with 'snr' d is unit-modulus and w the S/N weight of snrtab (a SnrTable) instead
    of the weight column (flags and uv cuts still apply); the model column is not read, unless pdiff_model: m is then the unit-modulus
    phase difference of the model column (e.g. a beam-corrupted model, whose X/Y or R/L phase
    difference is then taken out of the fit). modelcolumn may be a list of columns (several directions): m is then
    (ndir, nbl, nchan), and a sample is flagged where any direction's model is not finite.
    With fr (joint Faraday rotation fit) d is (2, nbl, nchan) (RR, LL) and m (2, nbl, nchan), or
    (ndir, 2, nbl, nchan) for a list of model columns.
    With pdiff_lag the two hands come from adjacent time slots of the same baseline (slots s0 + 2k
    and s0 + 2k + 1 paired: p_a conj(q_b) and p_b conj(q_a); the last slot of an odd interval pairs
    with the one before it): their noise is independent, so a noise correlation between the hands
    (a station's X and Y noise can be correlated) gives no phase-0 bias.
    raw: the columns of these rows as read_raw returns them (from the read-ahead, feed.SlotFeed),
    instead of reading them here.
    """
    rows = info.rows(s0, s1)
    out = [None] * (s1 - s0)
    if len(rows) == 0:
        return out
    multi = isinstance(modelcolumn, (list, tuple))
    reduce = raw_reduced(pdiff, fr)
    if raw is None:
        cols = [] if (pdiff and not pdiff_model) else (list(modelcolumn) if multi else [modelcolumn])
        raw = read_raw(info, rows, datacolumn, cols, weightcolumn, reduce)
    a1, a2, uvw = raw["a1"], raw["a2"], raw["uvw"]
    if reduce:
        # datause=single against model columns: everything follows from the reduced columns
        bad = raw["bad"].copy()
        for mr in raw["models"]:
            bad |= ~mr["fin"]
        d = raw["d"]
        m = np.stack([mr["m"] for mr in raw["models"]]) if multi else raw["models"][0]["m"]
        w = np.where(bad, 0.0, raw["wsum"])
    else:
        data, flag, wspec = raw["data"], raw["flag"], raw["wspec"]
        if not raw["models"]:
            model = None
        elif multi and fr:
            # the joint Faraday rotation fit converts the columns one at a time (_slots_fr_multi)
            model = [mr["model"] for mr in raw["models"]]
            raw["models"] = None
        elif multi:
            model = np.stack([mr["model"] for mr in raw["models"]])
        else:
            model = raw["models"][0]["model"]
        ip = corr_pair(info)
        bad = flag.any(axis=2) | ~np.isfinite(data).all(axis=2)
        if fr and multi:
            del raw
            return _slots_fr_multi(info, rows, s0, a1, a2, uvw, data, model, wspec, bad, uvlmin,
                                   uvlmax, uvmmin, uvmmax, out)
        if fr:
            return _slots_fr(info, rows, s0, s1, a1, a2, uvw, data, model, wspec, bad, multi, uvlmin,
                             uvlmax, uvmmin, uvmmax, out)
        if pdiff_lag:
            part = _lag_partner(info.slot[rows] - s0, a1 * len(info.names) + a2, s1 - s0)
            bad |= part[:, None] < 0
            pr = np.where(part >= 0, part, np.arange(len(rows)))
            bad |= bad[pr]
            hp, hq = _pq(np.nan_to_num(data), info.corr_type, pdiff_source)
            wp, wq = _pq_weights(wspec, info.corr_type, pdiff_source)
            hq, wq = hq[pr], wq[pr]
            d = hp * np.conj(hq)
            if pdiff in ("unit", "snr"):
                a = np.abs(d)
                d = np.where(a > 0, d / np.where(a > 0, a, 1.0), 0.0)
            bad |= ~(np.abs(d) > 0)
            m = np.ones(d.shape)
            if pdiff_model:
                m = phasediff(model, info.corr_type, "unit", pdiff_source)
                bad |= ~(np.abs(m) > 0) | ~np.isfinite(model).all(axis=2)
        else:
            if pdiff_source != "column":
                hp, hq = _pq(np.nan_to_num(data), info.corr_type, pdiff_source)
                wp, wq = _pq_weights(wspec, info.corr_type, pdiff_source)
            d = phasediff(data, info.corr_type, pdiff, pdiff_source)
            bad |= ~(np.abs(d) > 0)
            if pdiff_model:
                m = phasediff(model, info.corr_type, "unit", pdiff_source)
                bad |= ~(np.abs(m) > 0) | ~np.isfinite(model).all(axis=2)
            else:
                m = np.ones(d.shape)
        w = np.where(bad, 0.0, wspec[..., ip].sum(axis=2))
    if pdiff == "snr":
        if snrtab is None:
            raise ValueError("pdiffamp snr needs the S/N table (SnrTable)")
        w = np.where(w > 0, snrtab.weights(a1, a2, info.slot[rows], np.abs(hp) * np.sqrt(wp),
                                           np.abs(hq) * np.sqrt(wq)), 0.0)
    bl = np.hypot(uvw[:, 0], uvw[:, 1])
    uvl = bl[:, None] * info.nu[None, :] / C_LIGHT
    w[(uvl < uvlmin) | (uvl > uvlmax)] = 0.0
    w[(bl < uvmmin) | (bl > uvmmax)] = 0.0
    w[a1 == a2] = 0.0
    sw = np.sqrt(w)
    ok = w > 0
    d = np.where(ok, d, 0.0) * sw
    m = np.where(ok, m, 0.0) * sw
    slot = info.slot[rows]
    for s in np.unique(slot):
        r = (slot == s) & (a1 != a2)
        out[s - s0] = dict(a1=a1[r], a2=a2[r], d=d[r], m=m[:, r] if m.ndim == 3 else m[r], w=w[r])
    return out


def raw_reduced(pdiff, fr):
    """Whether read_slots works on the reduced columns (read_main, read_model with reduce): the
    fits of the mean of the parallel hands against model columns."""
    return not pdiff and not fr


def _lag_partner(ls, bid, n):
    """Row index of the time-lag partner of each row (same baseline id, local slot ls ^ 1, or
    ls - 1 for the last slot of an odd interval), -1 where it is missing."""
    want = np.where(ls % 2 == 0, ls + 1, ls - 1)
    want = np.where(want >= n, ls - 1, want)
    ub, inv = np.unique(bid, return_inverse=True)
    idx = np.full((len(ub), n), -1)
    idx[inv, ls] = np.arange(len(ls))
    ok = (want >= 0) & (want < n)
    return np.where(ok, idx[inv, np.clip(want, 0, n - 1)], -1)


def _keep_mask(info, uvw, a1, a2, bad, uvlmin, uvlmax, uvmmin, uvmmax):
    """Samples used: not flagged, within the uv cuts, cross-correlations."""
    bl = np.hypot(uvw[:, 0], uvw[:, 1])
    uvl = bl[:, None] * info.nu[None, :] / C_LIGHT
    keep = ~bad & (uvl >= uvlmin) & (uvl <= uvlmax)
    keep &= ((bl >= uvmmin) & (bl <= uvmmax) & (a1 != a2))[:, None]
    return keep


def _slots_fr_multi(info, rows, s0, a1, a2, uvw, data, models, wspec, bad, uvlmin, uvlmax, uvmmin,
                    uvmmax, out):
    """
    _slots_fr for a list of model columns (several directions), the same numbers with less memory:
    each column is converted to RR and LL on its own and written into the slots' arrays, and
    dropped from `models` (a list, emptied here) when done, instead of all columns at once with
    their full-size intermediate arrays. m is stored in the precision of the columns (complex64).
    """
    ctp = info.corr_type
    kern = bulk_kernels() if all(mod.dtype == np.complex64 for mod in models) else None
    for mod in models:
        if kern:
            kern.flag_nonfinite(np.ascontiguousarray(mod), bad)
        else:
            bad |= ~np.isfinite(mod).all(axis=2)
    keep = _keep_mask(info, uvw, a1, a2, bad, uvlmin, uvlmax, uvmmin, uvmmax)
    wR, wL = circular_weights(wspec, ctp)
    swR, swL = np.sqrt(np.where(keep, wR, 0.0)), np.sqrt(np.where(keep, wL, 0.0))
    w = swR ** 2 + swL ** 2
    dR, dL = circular(np.where(keep[..., None], data, 0.0), ctp)
    d = np.stack([dR * swR, dL * swL])
    del dR, dL
    slot = info.slot[rows]
    sel = {int(s): np.flatnonzero((slot == s) & (a1 != a2)) for s in np.unique(slot)}
    ndir, nch = len(models), keep.shape[1]
    # complex64 for complex64 columns (float32 weights), the precision the products come in
    dt = np.result_type(swR.dtype, np.complex64, *(mod.dtype for mod in models))
    ms = {s: np.empty((ndir, 2, len(r), nch), dt) for s, r in sel.items()}
    compiled = kern and list(ctp) == [9, 10, 11, 12] and swR.dtype == np.float32
    for k in range(ndir):
        if compiled:
            mod = np.ascontiguousarray(models[k])
            for s, r in sel.items():
                kern.convert_linear(mod, keep, swR, swL, r, ms[s][k])
            models[k] = mod = None
            continue
        mR, mL = circular(np.where(keep[..., None], np.nan_to_num(models[k]), 0.0), ctp)
        models[k] = None
        for h, x in enumerate((mR * swR, mL * swL)):
            for s, r in sel.items():
                ms[s][k, h] = x[r]
        del mR, mL
    for s, r in sel.items():
        out[s - s0] = dict(a1=a1[r], a2=a2[r], d=d[:, r], m=ms[s], w=w[r])
    return out


def _slots_fr(info, rows, s0, s1, a1, a2, uvw, data, model, wspec, bad, multi, uvlmin, uvlmax,
              uvmmin, uvmmax, out):
    """read_slots for the joint Faraday rotation fit: RR and LL of the data and model columns."""
    ctp = info.corr_type
    if multi:
        bad |= ~np.isfinite(model).all(axis=(0, 3))
    else:
        bad |= ~np.isfinite(model).all(axis=2)
    keep = _keep_mask(info, uvw, a1, a2, bad, uvlmin, uvlmax, uvmmin, uvmmax)
    wR, wL = circular_weights(wspec, ctp)
    swR, swL = np.sqrt(np.where(keep, wR, 0.0)), np.sqrt(np.where(keep, wL, 0.0))
    w = swR ** 2 + swL ** 2
    dR, dL = circular(np.where(keep[..., None], data, 0.0), ctp)
    d = np.stack([dR * swR, dL * swL])
    mR, mL = circular(np.where(keep[..., None], np.nan_to_num(model), 0.0), ctp)
    m = np.stack([mR * swR, mL * swL], axis=-3)  # (2, nrow, nchan) or (ndir, 2, nrow, nchan)
    slot = info.slot[rows]
    for s in np.unique(slot):
        r = (slot == s) & (a1 != a2)
        out[s - s0] = dict(a1=a1[r], a2=a2[r], d=d[:, r], m=m[..., r, :], w=w[r])
    return out
