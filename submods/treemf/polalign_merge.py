#!/usr/bin/env python3
"""
Merge treeMF polalign solutions (models polalign / polalign+phase) into one table for all stations.

The core stations (CS*) are bright enough to be fitted on the raw data. The remote and
international stations are fitted after the core stations are phased up (DP3 stationadder into
ST001), against ST001. This script combines the two fits on one reference, the mean over the
detected core stations:

  core stations        from --core (the fit on the raw data), relative to the core mean
  other stations       from --phased (the fit on the phased-up data), relative to ST001, minus the
                       core mean of the core-station solutions applied before the phase-up
                       (--applied, default --core; 0 when they were written with
                       treemf.polalignref=coremean)
  fallback             a station not detected in --phased takes its --core solution (relative to
                       the core mean); a station detected in neither is written as no correction

Before the phase-up each core station is corrected with its solution, so ST001 carries the X - Y
phase that the applied solutions leave common to the core stations: their reference. Subtracting
the core mean of the applied solutions puts the phased-up fit on the core-mean reference too. A
phase common to all stations is not measured by XX conj(YY), so the core mean of the true X - Y
phases stays in the data.

Stations detected in both fits are compared: the rms over the band of the phase difference is
printed, with a warning above --maxdiff. Each input is read from its <h5parm>.polalign.npz
(delay and offset per solution). --core, --phased and --applied each take one or more h5parms
(e.g. one per time chunk); their solutions are pooled per station: the median delay of the
detected solutions, and the circular mean of their phase at the band centre, from which the
offset follows. Pooling the phase at the band centre rather than the offset (the phase at zero
frequency) keeps delay and offset consistent: across solutions the offset scatters by 2 pi nu_c
times the delay scatter. The output has the layout of the treeMF polalign
h5parm (phase000, time,freq,ant,dir,pol; XX = 0, YY = -(2 pi tau nu + offset)) with one solution
time. With --ms it has the antennas and channels of that MS (the MS the table is applied to);
without, the stations of both fits (--core may be a fit on a Dutch-only copy) and the channels of
--core. Stations without a solution are written as no correction. The delay, offset and source
per station go to <output>.polalign.npz.

usage: polalign_merge.py --core raw.h5 [...] --phased phup.h5 [...] [--applied cs.h5 [...]] [--ms ms] -o out.h5
"""
import argparse
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods.treemf.h5out import write_h5parm_phase  # noqa: E402

PHASED_STATION = "ST001"


def wrap(x):
    return np.angle(np.exp(1j * np.asarray(x)))


def load_fit(h5s):
    """
    Delay (s), offset (rad) and detection per station of one or more treeMF polalign fits, pooled
    over all their solutions: the median delay of the detected solutions, and the circular mean of
    their phase at the band centre nu_c (offset + 2 pi nu_c delay), from which the offset follows.
    Stations are the union over the fits, in order of appearance.
    """
    if isinstance(h5s, str):
        h5s = [h5s]
    names, rows = [], []
    for h5 in h5s:
        npz = h5 + ".polalign.npz"
        if not os.path.exists(npz):
            raise FileNotFoundError(f"{npz} not found: {h5} is not a treeMF polalign h5parm")
        r = np.load(npz)
        ant = [str(a) for a in r["ant"]]
        names += [n for n in ant if n not in names]
        rows.append((ant, r, np.mean(read_layout(h5)["freq"])))
    nu_c = np.mean([x[2] for x in rows])
    na = len(names)
    dly, off, ok, has, times = [], [], [], [], []
    for ant, r, _ in rows:
        idx = [names.index(n) for n in ant]
        nt = r["delay"].shape[0]
        d, o = np.zeros((nt, na)), np.zeros((nt, na))
        k, h = np.zeros((nt, na), bool), np.zeros((nt, na), bool)
        d[:, idx], o[:, idx] = r["delay"], r["offset"]
        k[:, idx] = (r["weight"] > 0) & r["detected"]
        h[:, idx] = r["weight"] > 0
        dly.append(d); off.append(o); ok.append(k); has.append(h); times.append(r["times"])
    dly, off, ok, has = (np.concatenate(x) for x in (dly, off, ok, has))
    dl, of = np.zeros(na), np.zeros(na)
    for k in range(na):
        sel = ok[:, k]
        if sel.any():
            dl[k] = np.median(dly[sel, k])
            ph_c = np.angle(np.mean(np.exp(1j * (off[sel, k] + 2 * np.pi * nu_c * dly[sel, k]))))
            of[k] = wrap(ph_c - 2 * np.pi * nu_c * dl[k])
    return dict(h5=", ".join(h5s), files=list(h5s), names=names, delay=dl, offset=of,
                detected=ok.any(axis=0), data=has.any(axis=0), times=np.concatenate(times),
                nsol=ok.sum(axis=0))


def core_mean(fit, what):
    """Mean delay and circular mean offset over the detected core stations of a fit."""
    sel = np.array([n.startswith("CS") for n in fit["names"]]) & fit["detected"]
    if not sel.any():
        raise ValueError(f"{fit['h5']}: no detected core station (CS*) for the {what}")
    return np.mean(fit["delay"][sel]), np.angle(np.mean(np.exp(1j * fit["offset"][sel]))), int(sel.sum())


def output_names(core, phased):
    """Stations of the merged table without --ms: those of --core, then those only in --phased."""
    return core["names"] + [n for n in phased["names"] if n != PHASED_STATION and n not in core["names"]]


def merge(core, phased, applied, names):
    """
    Merged delay, offset and source for the stations names (see the module docstring). Delays and
    offsets are X - Y gain phases (the .polalign.npz convention).
    """
    d_c, o_c, n_c = core_mean(core, "reference of --core")
    d_a, o_a, n_a = core_mean(applied, "core mean of --applied")
    if PHASED_STATION not in phased["names"]:
        raise ValueError(f"{phased['h5']}: no {PHASED_STATION} (the phased-up core station)")
    ist = phased["names"].index(PHASED_STATION)
    if not phased["detected"][ist]:
        raise ValueError(f"{phased['h5']}: {PHASED_STATION} has no solution")
    cidx = {n: k for k, n in enumerate(core["names"])}
    pidx = {n: k for k, n in enumerate(phased["names"])}
    dl, off = np.zeros(len(names)), np.zeros(len(names))
    src = []
    for k, n in enumerate(names):
        c, p = cidx.get(n), pidx.get(n)
        c_ok = c is not None and core["detected"][c]
        if n.startswith("CS"):
            if c_ok:
                dl[k], off[k] = core["delay"][c] - d_c, wrap(core["offset"][c] - o_c)
                src.append("core")
            else:
                src.append("none")
        elif p is not None and phased["detected"][p]:
            dl[k] = phased["delay"][p] - phased["delay"][ist] - d_a
            off[k] = wrap(phased["offset"][p] - phased["offset"][ist] - o_a)
            src.append("phased")
        elif c_ok:
            dl[k], off[k] = core["delay"][c] - d_c, wrap(core["offset"][c] - o_c)
            src.append("core (fallback)")
        else:
            src.append("none")
    solved = {n for f in (core, phased) for n, d in zip(f["names"], f["detected"]) if d} - {PHASED_STATION}
    missing = sorted(solved - set(names))
    return dl, off, src, dict(ncore=n_c, napplied=n_a, applied_shift=(d_a, o_a), missing=missing)


def compare(core, phased, applied, nu):
    """rms over nu of the phase difference between the fits, for the non-core stations detected in
    both (each on the core-mean reference)."""
    d_c, o_c, _ = core_mean(core, "reference of --core")
    d_a, o_a, _ = core_mean(applied, "core mean of --applied")
    ist = phased["names"].index(PHASED_STATION)
    out = {}
    for k, n in enumerate(core["names"]):
        if n.startswith("CS") or n not in phased["names"] or not core["detected"][k]:
            continue
        p = phased["names"].index(n)
        if not phased["detected"][p]:
            continue
        pc = 2 * np.pi * (core["delay"][k] - d_c) * nu + core["offset"][k] - o_c
        pp = (2 * np.pi * (phased["delay"][p] - phased["delay"][ist] - d_a) * nu
              + phased["offset"][p] - phased["offset"][ist] - o_a)
        out[n] = float(np.sqrt(np.mean(wrap(pp - pc) ** 2)))
    return out


def read_layout(h5):
    """Antenna names and positions, direction, channel frequencies, solution times and polarization
    names of a treeMF polalign h5parm."""
    with h5py.File(h5, "r") as f:
        ss = f["sol000"]
        ant = ss["antenna"][:]
        src = ss["source"][:]
        g = ss["phase000"]
        return dict(names=[a.decode() for a in ant["name"]], pos=np.asarray(ant["position"]),
                    used=[a.decode() for a in g["ant"][:]], dir_names=[s.decode() for s in src["name"]],
                    dir_radec=np.asarray(src["dir"]), freq=g["freq"][:], times=g["time"][:],
                    pols=[p.decode() for p in g["pol"][:]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", required=True, nargs="+", help="polalign h5parm(s) of the fit on the raw "
                    "data (several are pooled)")
    ap.add_argument("--phased", required=True, nargs="+", help="polalign h5parm(s) of the fit on the "
                    "phased-up data (with ST001; several are pooled)")
    ap.add_argument("--applied", default=None, nargs="+", help="polalign h5parm(s) whose core-station "
                    "solutions were applied before the phase-up (default: --core); needs the .polalign.npz")
    ap.add_argument("--ms", default=None, help="write for the antennas and on the channel grid of this MS "
                    "(the MS the table is applied to; default: the stations of both fits and the channels of "
                    "--core)")
    ap.add_argument("--maxdiff", type=float, default=0.1, help="warn when the fits differ by more than "
                    "this rms phase (rad) for a station detected in both (default 0.1)")
    ap.add_argument("-o", "--output", required=True, help="output h5parm")
    a = ap.parse_args(argv)

    core, phased = load_fit(a.core), load_fit(a.phased)
    applied = load_fit(a.applied) if a.applied else core
    lay = read_layout(a.core[0])
    for h5 in a.core:
        used = read_layout(h5)["used"]
        if used != [str(n) for n in np.load(h5 + ".polalign.npz")["ant"]]:
            raise ValueError(f"{h5}: antennas of the h5parm and its .polalign.npz differ")
    if a.ms:
        from casacore.tables import table
        nu = table(a.ms + "/SPECTRAL_WINDOW", ack=False).getcol("CHAN_FREQ")[0]
        ant = table(a.ms + "/ANTENNA", ack=False)
        names, pos = list(ant.getcol("NAME")), ant.getcol("POSITION")
    else:
        nu = lay["freq"]
        names = output_names(core, phased)
        known = {}
        for h5 in a.phased + a.core:
            ly = read_layout(h5)
            known.update(zip(ly["names"], ly["pos"]))
        pos = np.array([known.get(n, np.zeros(3)) for n in names])

    dl, off, src, info = merge(core, phased, applied, names)
    diff = compare(core, phased, applied, nu)

    ph = np.zeros((1, len(nu), len(dl), 1, 2))
    ph[0, :, :, 0, 1] = wrap(-(2 * np.pi * dl[None, :] * nu[:, None] + off[None, :]))
    wt = np.ones_like(ph, dtype=np.float32)
    t0 = float(np.median(core["times"]))
    parset_text = "polalign_merge.py " + " ".join(sys.argv[1:] if argv is None else argv) + "\n"
    write_h5parm_phase(a.output, names, pos, list(range(len(names))), lay["dir_names"], lay["dir_radec"],
                       [t0], nu, ph, wt, parset_text, pols=lay["pols"])  # the basis of the inputs
    np.savez(a.output + ".polalign.npz", times=np.array([t0]), ant=np.array(names), delay=dl[None, :],
             offset=off[None, :], weight=np.ones((1, len(names))),
             detected=np.array([s != "none" for s in src])[None, :], source=np.array(src))

    print(f"inputs: --core {len(a.core)} file(s), {len(core['times'])} solution(s); --phased {len(a.phased)} "
          f"file(s), {len(phased['times'])} solution(s)")
    print(f"reference: mean over {info['ncore']} detected core stations of --core; the phased-up fit is "
          f"shifted by the core mean of {'--applied' if a.applied else '--core'} ({info['napplied']} core stations: "
          f"{1e9 * info['applied_shift'][0]:.3f} ns, {info['applied_shift'][1]:.3f} rad)")
    print("station        delay [ns]  offset [rad]  source            rms(phased - core) [rad]")
    nwarn = 0
    for k, n in enumerate(names):
        d = diff.get(n)
        flag = ""
        if d is not None and d > a.maxdiff:
            flag, nwarn = "  WARNING", nwarn + 1
        dtxt = f"{d:8.3f}{flag}" if d is not None else ""
        print(f"  {n:12s} {1e9 * dl[k]:9.3f}  {off[k]:9.3f}     {src[k]:17s} {dtxt}")
    if diff:
        print(f"phased vs core, {len(diff)} stations detected in both: median rms {np.median(list(diff.values())):.3f} "
              f"rad, max {max(diff.values()):.3f} rad")
    if nwarn:
        print(f"WARNING: {nwarn} station(s) differ by more than {a.maxdiff} rad between the two fits")
    if info["missing"]:
        print(f"WARNING: solved stations not in {a.ms} (not written): {', '.join(info['missing'])}")
    nnone = [n for n, s in zip(names, src) if s == "none"]
    if nnone:
        print(f"{len(nnone)} station(s) without a solution, written as no correction: {', '.join(nnone)}")
    print(f"Wrote {a.output}: {len(dl)} antennas, {len(nu)} channels")


if __name__ == "__main__":
    main()
