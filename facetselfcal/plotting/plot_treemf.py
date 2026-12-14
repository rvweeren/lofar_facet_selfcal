#!/usr/bin/env python
"""Plots of treeMF solutions in their own parameters: TEC, phase offset, delay and Faraday rotation.

treeMF writes its solutions in a form DP3 can apply (per-channel phases, a rotationmeasure soltab,
or the tec/phase/delay layout), and its fitted parameters next to the h5parm: <h5parm>.fr.npz with
a rotation fit, <h5parm>.tec3.npz with the third-order term, otherwise the tec000/phase000/delay000
soltabs themselves. The merged solution plots show the solutions as full-Jones values in the
correlation basis of the data, where a rotation appears as amplitudes below one and as cross-hand
terms. These plots show the parameters per station instead, relative to the reference station.

Files, per solve and selfcal cycle (one set per direction for a direction-dependent solve):
solution_plots_<ms>/<solve>_{overview,tec,rm,offset,delay}_nolosoto.png and a summary
treemf/<solve>_<ms>.json, which the HTML report reads.

Usage on an existing run directory (all treeMF solves in h5_solutions/):
    python plot_treemf.py <run directory>
"""
import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STYLE = {
    "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "axes.edgecolor": "black",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
    "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False,
    "legend.framealpha": 1.0,
}
DUTCH_COLOUR = "#2c5d8f"
INTL_COLOUR = "#b2182b"
PLOT_NAME = re.compile(r"^(treemf\d+_(?:sky)?selfcalcycle\d+)(?:_dirDir\d+)?_(overview|tec|rm|offset|delay)"
                       r"_nolosoto\.png$")
H5_NAME = re.compile(r"^(treemf\d+_(?:sky)?selfcalcycle(\d+))_((?:(?!\.h5).)+)\.h5$")  # not <h5>.rotation.h5

# parameters: key, label, unit, scale from the stored unit, wrapped
PARAMETERS = (
    ("tec", "TEC", "TECU", 1.0, False),
    ("rm", "Rotation measure", "rad/m²", 1.0, False),
    ("offset", "Phase offset", "rad", 1.0, True),
    ("delay", "Delay", "ns", 1e9, False),
)


def _text(value):
    value = np.asarray(value)
    if value.dtype.kind == "S":
        return value.astype(str)
    return value


def _history_parset(h5file):
    """The parset of the solve (key: value) from the HISTORY000 attribute of the first soltab."""
    import h5py

    try:
        with h5py.File(h5file, "r") as f:
            for name in f["sol000"]:
                obj = f["sol000"][name]
                if isinstance(obj, h5py.Group) and "val" in obj and "HISTORY000" in obj["val"].attrs:
                    hist = obj["val"].attrs["HISTORY000"]
                    hist = hist.decode() if isinstance(hist, bytes) else str(hist)
                    out = {}
                    for line in hist.splitlines():
                        key, sep, value = line.partition("=")
                        if sep and re.match(r"^[A-Za-z][\w.]*$", key.strip()):
                            out[key.strip()] = value.strip()
                    return out
    except (OSError, KeyError):
        pass
    return {}


def _history_settings(h5file):
    """The ddecal.treemf.* settings of the solve, as a dict without that prefix."""
    prefix = "ddecal.treemf."
    return {key[len(prefix):]: value for key, value in _history_parset(h5file).items() if key.startswith(prefix)}


# parset keys kept in the summary next to the ddecal.treemf.* settings (the solver ignores the other DP3 keys)
SUMMARY_KEYS = ("solint", "solutions_per_direction", "nchan", "antenna_averaging_factors", "uvlambdamin",
                "uvlambdamax", "uvmmin", "uvmmax", "modeldatacolumns")


def solve_settings(h5file):
    """
    The settings of one treeMF solve for the summary: the solution intervals, averaging factors and
    uv-range (ddecal.<key> as <key>), the data column (msin.datacolumn) and the treeMF settings
    (ddecal.treemf.<key> as treemf.<key>; the direction coordinates are left out).
    """
    parset = _history_parset(h5file)
    out = {}
    for key in SUMMARY_KEYS:
        if "ddecal." + key in parset:
            out[key] = parset["ddecal." + key]
    if "msin.datacolumn" in parset:
        out["msin.datacolumn"] = parset["msin.datacolumn"]
    for key, value in sorted(parset.items()):
        if key.startswith("ddecal.treemf.") and key != "ddecal.treemf.dirs":
            out[key[len("ddecal."):]] = value
    return out


def _as_tad(value, ndir=None):
    """(time, ant) or (time, ant, dir) as float (time, ant, dir)."""
    value = np.asarray(value, dtype=float)
    if value.ndim == 2:
        value = value[..., None]
        if ndir:
            value = np.repeat(value, ndir, axis=2)
    return value


def read_treemf_parameters(h5file):
    """
    The fitted treeMF parameters of one solve.

    Parameters
    ----------
    h5file : str
        h5parm written by the treeMF solver.

    Returns
    -------
    dict
        times (s, MJD seconds), ant (names), dirs (names), tec (TECU), offset (rad), delay (s),
        rm (rad/m^2) and slow_rm (rad/m^2) as (time, ant, dir) arrays with NaN where not solved
        (rm and slow_rm None without a rotation fit), c3 (MHz^2, per time), kappa (median, rad/m^2
        per TECU, or None), kappa_factor (per time or None), fr (rotation mode), model and source
        (the file the values come from).
    """
    settings = _history_settings(h5file)
    out = dict(model=settings.get("model", ""), fr=settings.get("fr", "none"), rm=None,
               slow_rm=None, kappa=None, kappa_factor=None, c3=None)
    for suffix in (".fr.npz", ".tec3.npz"):
        path = h5file + suffix
        if os.path.isfile(path):
            d = np.load(path, allow_pickle=False)
            weight = np.asarray(d["weight"], dtype=float)
            ndir = weight.shape[2] if weight.ndim == 3 else 1
            weight = _as_tad(weight)
            out.update(source=os.path.basename(path), times=np.asarray(d["times"], dtype=float),
                       ant=[str(a) for a in _text(d["ant"])])
            out["dirs"] = ([str(c) for c in _text(d["columns"])] if "columns" in d.files
                           else ["MODEL_DATA"] * ndir)[:ndir]
            for key in ("tec", "offset", "delay"):
                out[key] = _as_tad(d[key])
            if suffix == ".fr.npz":
                out["fr"] = str(_text(d["mode"])) if "mode" in d.files else out["fr"]
                out["rm"] = _as_tad(d["rm"])
                nt, na = out["tec"].shape[:2]
                if "slow_rm" in d.files and d["slow_rm"].shape[:2] == (nt, na):
                    out["slow_rm"] = _as_tad(d["slow_rm"], ndir)
                if "kappa" in d.files and d["kappa"].size:
                    kappa = np.asarray(d["kappa"], dtype=float)
                    if np.isfinite(kappa).any():
                        out["kappa"] = float(np.nanmedian(kappa))
                if "kappa_factor" in d.files and d["kappa_factor"].shape[:1] == (nt,):
                    factor = np.asarray(d["kappa_factor"], dtype=float)
                    if np.nanmax(np.abs(factor - 1.0)) > 1e-6:
                        out["kappa_factor"] = factor
            if "c3" in d.files and d["c3"].shape[:1] == (len(out["times"]),):
                c3 = np.asarray(d["c3"], dtype=float)
                out["c3"] = c3 if np.nanmax(np.abs(c3)) > 0 else None
            break
    else:
        import h5py

        with h5py.File(h5file, "r") as f:
            ss = f["sol000"]
            if "tec000" not in ss:
                raise ValueError(f"{h5file}: no treeMF parameters (no .fr.npz, .tec3.npz or tec000 soltab)")
            out.update(source=os.path.basename(h5file), times=ss["tec000"]["time"][:].astype(float),
                       ant=[str(a) for a in _text(ss["tec000"]["ant"][:])],
                       dirs=[str(a) for a in _text(ss["tec000"]["dir"][:])])
            weight = np.asarray(ss["tec000"]["weight"][:], dtype=float)[..., 0] if "weight" in ss["tec000"] \
                else np.ones(ss["tec000"]["val"].shape[:3])
            for key, name in (("tec", "tec000"), ("offset", "phase000"), ("delay", "delay000")):
                out[key] = np.asarray(ss[name]["val"][:], dtype=float)[..., 0] if name in ss \
                    else np.zeros(weight.shape)
    unsolved = ~(weight > 0)
    for key in ("tec", "offset", "delay", "rm", "slow_rm"):
        if out[key] is not None:
            out[key] = np.where(unsolved, np.nan, out[key])
    out["offset"] = np.angle(np.exp(1j * out["offset"]))
    out["dirs"] = [d.strip("[]") for d in out["dirs"]]
    return out


def _is_dutch(name):
    return name[:2] in ("CS", "RS", "ST")


def _station_order(names):
    """Core and phased-up stations, remote stations, then the international stations, each sorted."""
    def key(name):
        return ({"ST": 0, "CS": 1, "RS": 2}.get(name[:2], 3), name)
    return sorted(range(len(names)), key=lambda i: key(names[i]))


def _hours(times):
    return (times - times[0]) / 3600.0


def _start_utc(times):
    try:
        from astropy.time import Time

        return Time(times[0] / 86400.0, format="mjd").iso[:16] + " UTC"
    except Exception:  # astropy missing or odd times: leave the start out
        return ""


def _limits(values, wrapped):
    if wrapped:
        return -np.pi, np.pi
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(finite, [0.5, 99.5])
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    pad = 0.08 * (hi - lo) if hi > lo else max(abs(hi), 1e-3)
    return lo - pad, hi + pad


def _present(par, key):
    value = par.get(key)
    if value is None:
        return False
    finite = value[np.isfinite(value)]
    return finite.size > 0 and np.nanmax(np.abs(finite)) > 0


def _station_grid(par, d, key, label, unit, scale, wrapped, title, outfile):
    """One panel per station; y-range shared by the Dutch stations and by the international stations."""
    names, hours = par["ant"], _hours(par["times"])
    order = _station_order(names)
    values = par[key][:, :, d] * scale
    slow = par["slow_rm"][:, :, d] if key == "rm" and par.get("slow_rm") is not None else None
    dutch = np.array([_is_dutch(n) for n in names])
    limits = {True: _limits(values[:, dutch], wrapped), False: _limits(values[:, ~dutch], wrapped)}
    ncol = 6
    nrow = int(np.ceil(len(order) / ncol))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 1.9 * nrow + 0.9), sharex=True,
                                 squeeze=False)
        for k, ax in enumerate(axes.flat):
            if k >= len(order):
                ax.set_visible(False)
                continue
            a = order[k]
            colour = DUTCH_COLOUR if dutch[a] else INTL_COLOUR
            if wrapped:
                ax.plot(hours, values[:, a], ".", ms=1.6, color=colour)
            else:
                ax.plot(hours, values[:, a], "-", lw=0.8, color=colour)
            if slow is not None:
                ax.plot(hours, slow[:, a], "-", lw=1.4, color="black", drawstyle="steps-mid")
            ax.axhline(0.0, color="0.6", lw=0.5, zorder=0)
            ax.set_ylim(*limits[bool(dutch[a])])
            ax.text(0.03, 0.95, names[a], transform=ax.transAxes, ha="left", va="top", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.8))
            if k % ncol == 0:
                ax.set_ylabel(unit)
        for ax in axes[-1]:
            ax.set_xlabel("time (h)")
        legend = "Dutch stations in blue, international stations in red, y-range shared per group"
        if slow is not None:
            legend += "; black: slow rotation measure (the rest is tied to the TEC)"
        fig.suptitle("{}: {} relative to the reference station\n{}".format(title, label, legend), fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(outfile, dpi=90)
        plt.close(fig)


def _overview(par, d, title, outfile):
    """All stations per parameter in one column of panels; Dutch stations grey, international stations coloured."""
    names, hours = par["ant"], _hours(par["times"])
    rows = [p for p in PARAMETERS if _present(par, p[0])]
    extra = []
    if par.get("c3") is not None:
        extra.append(("c3", "C3 (third-order term)", "MHz²"))
    if par.get("kappa_factor") is not None:
        extra.append(("kappa_factor", "κ factor", ""))
    intl = [a for a in _station_order(names) if not _is_dutch(names[a])]
    colours = plt.get_cmap("tab20")(np.linspace(0, 1, max(len(intl), 1)))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows) + len(extra), 1, figsize=(12, 2.5 * (len(rows) + len(extra)) + 0.6),
                                 sharex=True, squeeze=False)
        axes = axes[:, 0]
        for ax, (key, label, unit, scale, wrapped) in zip(axes, rows):
            values = par[key][:, :, d] * scale
            style = dict(ls="none", marker=".", ms=1.5) if wrapped else dict(lw=0.8)
            for a in range(len(names)):
                if _is_dutch(names[a]):
                    ax.plot(hours, values[:, a], color="0.65", zorder=1, **style)
            for c, a in zip(colours, intl):
                ax.plot(hours, values[:, a], color=c, zorder=2, label=names[a], **style)
            ax.axhline(0.0, color="0.3", lw=0.5, zorder=0)
            ax.set_ylim(*_limits(values, wrapped))
            ax.set_ylabel("{} ({})".format(label, unit))
        for ax, (key, label, unit) in zip(axes[len(rows):], extra):
            ax.plot(hours, par[key], "-", color="black", lw=1.0)
            ax.set_ylabel("{} ({})".format(label, unit) if unit else label)
        if intl:
            axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1, markerscale=6,
                           title="international")
        axes[-1].set_xlabel("time (h) from {}".format(_start_utc(par["times"])).rstrip())
        info = "model {}".format(par["model"] or "?")
        if par.get("rm") is not None:
            info += ", rotation {}".format(par["fr"])
            if par.get("kappa") is not None:
                info += ", median κ {:.3f} rad/m² per TECU".format(par["kappa"])
        fig.suptitle("{} ({}); Dutch stations grey".format(title, info), fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(outfile, dpi=90)
        plt.close(fig)


def _stats(values, mask):
    sel = values[:, mask]
    finite = sel[np.isfinite(sel)]
    if finite.size == 0:
        return None
    steps = np.diff(sel, axis=0)
    steps = steps[np.isfinite(steps)]
    return dict(median_abs=float(np.median(np.abs(finite))), p90_abs=float(np.percentile(np.abs(finite), 90)),
                step_rms=float(1.4826 * np.median(np.abs(steps)) / np.sqrt(2)) if steps.size else None)


def _station_group(name):
    """Station group of the summary: core (also the phased-up core), remote or international."""
    return {"CS": "core", "ST": "core", "RS": "remote"}.get(name[:2], "international")


def _group_masks(names):
    """The station groups of the group statistics: Dutch (without the phased-up core) and international."""
    dutch = np.array([_is_dutch(n) for n in names])
    return (("dutch", dutch & np.array([not n.startswith("ST") for n in names])), ("international", ~dutch))


def _reference_station(par):
    """The station all solutions are relative to (TEC and phase offset zero wherever solved), or None."""
    found = []
    for a, name in enumerate(par["ant"]):
        tec, offset = par["tec"][:, a, :], par["offset"][:, a, :]
        if np.isfinite(tec).any() and np.nanmax(np.abs(tec)) == 0 and np.nanmax(np.abs(offset)) == 0:
            found.append(name)
    return found[0] if len(found) == 1 else None


def _tracker_info(h5file):
    """Per station the values of the time-axis tracker (<h5parm>.timetrack.npz), or {} without it:
    window (time window, s), snr (measured signal-to-noise per time slot), amplitude (coherent
    amplitude, 1 for a perfect model and track), detection (cross-validated coherent sum over its
    noise) and tracked (False where the solutions of the solve were kept), as far as the file has them."""
    path = h5file + ".timetrack.npz"
    if not os.path.isfile(path):
        return {}
    try:
        d = np.load(path, allow_pickle=False)
        names = [str(a) for a in _text(d["ant"])]
        out = {name: {} for name in names}
        for key, source in (("window", "window_seconds"), ("snr", "snr_slot"), ("amplitude", "amplitude"),
                            ("detection", "detection")):
            if source in d.files and len(d[source]) == len(names):
                for name, value in zip(names, np.asarray(d[source], dtype=float)):
                    out[name][key] = float(value) if np.isfinite(value) else None
        if "used" in d.files and len(d["used"]) == len(names):
            for name, value in zip(names, d["used"]):
                out[name]["tracked"] = bool(value)
        return out
    except (OSError, ValueError, KeyError):
        return {}


def previous_solve(h5file):
    """
    The h5parm of the solve before this one: the same solve of the previous selfcal cycle, or for
    cycle 0 the solve against the starting sky model (skyselfcalcycle000). None when there is none.
    """
    directory, name = os.path.split(h5file)
    match = H5_NAME.match(name)
    if not match:
        return None
    cycle = int(match.group(2))
    sky = "_skyselfcalcycle" in name
    if cycle > 0:
        candidates = [name.replace("selfcalcycle{:03d}".format(cycle), "selfcalcycle{:03d}".format(cycle - 1), 1)]
    elif not sky:
        candidates = [name.replace("_selfcalcycle000", "_skyselfcalcycle000", 1)]
    else:
        candidates = []
    for candidate in candidates:
        if os.path.isfile(os.path.join(directory, candidate)):
            return os.path.join(directory, candidate)
    return None


def _change(par, previous, key, scale, d):
    """Robust rms (1.4826 x median absolute value) per station group of the change of a parameter
    from the previous solve, or None when the two solves do not have the same times and stations."""
    if previous is None or previous.get(key) is None or par.get(key) is None:
        return None
    now, before = par[key], previous[key]
    if now.shape != before.shape or list(par["ant"]) != list(previous["ant"]) \
            or not np.allclose(par["times"], previous["times"], rtol=0, atol=0.5):
        return None
    diff = (now[:, :, d] - before[:, :, d]) * scale
    out = {}
    for group, mask in _group_masks(par["ant"]):
        finite = diff[:, mask]
        finite = finite[np.isfinite(finite)]
        out[group] = float(1.4826 * np.median(np.abs(finite))) if finite.size else None
    return out


def summary(par, solve, ms, plots, settings=None, tracker=None, previous=None, previous_name=None):
    """
    JSON-ready summary of one solve: settings, solved fraction, statistics per station group and per
    station for every direction, the time-axis tracker values per station (tracker) and the change
    from the previous solve (the parameters of that solve in previous, its name in previous_name).
    """
    names = par["ant"]
    tracker = tracker or {}
    directions = []
    for d, dname in enumerate(par["dirs"]):
        solved = np.isfinite(par["tec"][:, :, d])
        entry = dict(name=dname, solved=float(solved.mean()))
        present = [(key, scale) for key, _, _, scale, wrapped in PARAMETERS if not wrapped and _present(par, key)]
        for key, scale in present:
            values = par[key][:, :, d] * scale
            entry[key] = {group: _stats(values, mask) for group, mask in _group_masks(names)}
            change = _change(par, previous, key, scale, d)
            if change is not None:
                entry[key + "_change"] = change
        if par.get("slow_rm") is not None:
            slow = par["slow_rm"][:, :, d]
            finite = slow[np.isfinite(slow)]
            entry["slow_rm_range"] = [float(finite.min()), float(finite.max())] if finite.size else None
        stations = []
        for a in _station_order(names):
            row = dict(name=names[a], group=_station_group(names[a]), solved=float(solved[:, a].mean()))
            for key, scale in present:
                stats = _stats(par[key][:, a:a + 1, d] * scale, np.array([True]))
                row[key] = None if stats is None else dict(median_abs=stats["median_abs"], step_rms=stats["step_rms"])
            if d == 0:
                row.update(tracker.get(names[a], {}))
            stations.append(row)
        entry["stations"] = stations
        directions.append(entry)
    cycle = re.search(r"selfcalcycle(\d+)", solve)
    times = np.asarray(par["times"], dtype=float)
    return dict(ms=ms, solve=solve, cycle=int(cycle.group(1)) if cycle else None, sky="skyselfcalcycle" in solve,
                model=par["model"], fr=par["fr"] if par.get("rm") is not None else "none", source=par["source"],
                stations=len(names), start=float(times[0]), end=float(times[-1]),
                ntimes=len(times), time_step=float(np.median(np.diff(times))) if len(times) > 1 else None,
                reference=_reference_station(par), tracker=bool(tracker), previous=previous_name,
                settings=settings or {}, kappa=par.get("kappa"),
                kappa_factor=float(np.nanmedian(par["kappa_factor"])) if par.get("kappa_factor") is not None else None,
                c3=float(np.nanmedian(par["c3"])) if par.get("c3") is not None else None,
                directions=directions, plots=plots)


def plot_treemf_solutions(h5file, ms, outplotname, run_directory="."):
    """
    Parameter plots and the summary of one treeMF solve.

    Parameters
    ----------
    h5file : str
        h5parm written by the treeMF solver.
    ms : str
        Measurement set of the solve (only its name is used).
    outplotname : str
        Name of the solve, e.g. treemf0_selfcalcycle003.
    run_directory : str, optional
        Run directory: the plots go to solution_plots_<ms>/, the summary to treemf/.

    Returns
    -------
    list of str
        The PNG files written.
    """
    par = read_treemf_parameters(h5file)
    ms = os.path.basename(os.path.normpath(ms))
    solve = os.path.basename(outplotname)
    plotdir = os.path.join(run_directory, "solution_plots_" + ms)
    os.makedirs(plotdir, exist_ok=True)
    written = []
    for d, dname in enumerate(par["dirs"]):
        stem = os.path.join(plotdir, solve + ("_dirDir{:02d}".format(d) if len(par["dirs"]) > 1 else ""))
        title = "{} {}{}".format(ms, solve, " " + dname if len(par["dirs"]) > 1 else "")
        _overview(par, d, title, stem + "_overview_nolosoto.png")
        written.append(stem + "_overview_nolosoto.png")
        for key, label, unit, scale, wrapped in PARAMETERS:
            if _present(par, key):
                outfile = "{}_{}_nolosoto.png".format(stem, key)
                _station_grid(par, d, key, label, unit, scale, wrapped, title, outfile)
                written.append(outfile)
    previous, previous_name = None, None
    previous_h5 = previous_solve(h5file)
    if previous_h5 is not None:
        try:
            previous = read_treemf_parameters(previous_h5)
            previous_name = H5_NAME.match(os.path.basename(previous_h5)).group(1)
        except (ValueError, OSError, KeyError):
            previous = None
    os.makedirs(os.path.join(run_directory, "treemf"), exist_ok=True)
    with open(os.path.join(run_directory, "treemf", "{}_{}.json".format(solve, ms)), "w") as f:
        json.dump(summary(par, solve, ms, [os.path.relpath(p, run_directory) for p in written],
                          settings=solve_settings(h5file), tracker=_tracker_info(h5file),
                          previous=previous, previous_name=previous_name), f, indent=1)
    return written


def plot_run_directory(run_directory):
    """Plots of every treeMF solve of a run directory (h5parms in h5_solutions/ or the run directory)."""
    done = []
    for h5file in sorted(glob.glob(os.path.join(run_directory, "h5_solutions", "treemf*.h5"))
                         + glob.glob(os.path.join(run_directory, "treemf*.h5"))):
        match = H5_NAME.match(os.path.basename(h5file))
        if not match:
            continue
        try:
            done += plot_treemf_solutions(h5file, match.group(3), match.group(1), run_directory)
        except (ValueError, OSError, KeyError) as e:
            print("skipped {}: {}".format(h5file, e))
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_directory", help="facetselfcal run directory")
    args = parser.parse_args(argv)
    written = plot_run_directory(args.run_directory)
    print("wrote {} plots".format(len(written)))


if __name__ == "__main__":
    main()
