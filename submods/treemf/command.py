"""
facetselfcal hooks for the treemf and treemfphasediff soltypes: turn the DP3 solve command built
by runDPPPbase (tec+phase+delay, or the scalarphasediff phaseonly solve) into a DP3_Python_treeMF
command with the same arguments plus the treeMF settings.
"""
import os

TREEMF_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DP3_Python_treeMF.py")


def facet_dirs(ncol, dir_id_kept=None, fn="facet_regions/facetdirections.p"):
    """
    Coordinates (ra, dec in rad) of the directions solved in a direction-dependent solve, from
    facetselfcal's facet-direction pickle (the order of the model data columns), with only the
    kept directions when some are excluded (soltypelist_includedir). None when the file is
    missing or does not match the number of model data columns.
    """
    import pickle

    import numpy as np
    if not os.path.isfile(fn):
        return None
    with open(fn, "rb") as f:
        d = np.asarray(pickle.load(f), float)
    if dir_id_kept is not None and len(dir_id_kept) > 0:
        d = d[list(dir_id_kept)]
    if d.ndim != 2 or len(d) != ncol:
        return None
    return d[:, :2]


def treemf_command(cmd, args, dirs=None):
    """
    Parameters
    ----------
    cmd : str
        The DP3 solve command (starting with 'DP3 ', with ddecal.mode=tec+phase+delay).
    args : dict
        facetselfcal options (treemf_*).
    dirs : array-like or None
        Direction coordinates (ra, dec) in rad, one per model data column of a
        direction-dependent solve; None for a direction-independent solve.

    Returns
    -------
    str
        The same command run by DP3_Python_treeMF, with the ddecal.treemf.* keys appended.
    """
    stripped = cmd.lstrip()
    if not stripped.startswith("DP3 "):
        raise ValueError("expected a DP3 command, got: " + cmd[:80])
    new = "python " + TREEMF_SCRIPT + " " + stripped[4:].rstrip() + " "
    new += "ddecal.treemf.model=" + str(args["treemf_model"]) + " "
    new += "ddecal.treemf.delaymax=" + str(args["treemf_delaymax"]) + " "
    new += "ddecal.treemf.tecmax=" + str(args["treemf_tecmax"]) + " "
    new += "ddecal.treemf.tecprior=" + str(args["treemf_tecprior"]) + " "
    new += "ddecal.treemf.tecsig100=" + str(args["treemf_tecsig100"]) + " "
    if args.get("treemf_delaysigma") is not None:
        new += "ddecal.treemf.delaysigma=" + str(args["treemf_delaysigma"]) + " "
    new += "ddecal.treemf.propagate=" + str(bool(args["treemf_propagate"])) + " "
    new += "ddecal.treemf.propagate_tecsigma=" + str(args["treemf_propagate_tecsigma"]) + " "
    new += "ddecal.treemf.propagate_delaysigma=" + str(args["treemf_propagate_delaysigma"]) + " "
    new += "ddecal.treemf.tiecore=" + str(bool(args["treemf_tiecore"])) + " "
    if dirs is not None:
        new += ("ddecal.treemf.dirs=[" + ",".join("[%.12f,%.12f]" % (float(r), float(d)) for r, d in dirs)
                + "] ")
        new += "ddecal.treemf.delayshare=" + str(bool(args.get("treemf_delayshare", True))) + " "
        new += "ddecal.treemf.offsetshare=" + str(bool(args.get("treemf_offsetshare", False))) + " "
    if args.get("treemf_delaycentre", "zero") != "zero":
        new += "ddecal.treemf.delaycentre=" + str(args["treemf_delaycentre"]) + " "
        new += "ddecal.treemf.delaytrack_search=" + str(args["treemf_delaytrack_search"]) + " "
        new += "ddecal.treemf.delaytrack_maxstep=" + str(args["treemf_delaytrack_maxstep"]) + " "
        new += "ddecal.treemf.delaytrack_tecwander=" + str(args["treemf_delaytrack_tecwander"]) + " "
    if args.get("treemf_delaycentre", "zero") != "zero" or args.get("treemf_delayadapt", 0) > 0:
        new += "ddecal.treemf.delaytrack_block=" + str(args["treemf_delaytrack_block"]) + " "
    if args.get("treemf_delayadapt", 0) > 0:
        new += "ddecal.treemf.delayadapt=" + str(args["treemf_delayadapt"]) + " "
    tec3 = str(args.get("treemf_tec3", "0")).strip().lower()
    if tec3 not in ("0", "0.0", ""):
        new += "ddecal.treemf.tec3=" + tec3 + " "
        if tec3 == "auto":
            new += "ddecal.treemf.tec3_block=" + str(args["treemf_tec3_block"]) + " "
            new += "ddecal.treemf.tec3_max=" + str(args["treemf_tec3_max"]) + " "
            new += "ddecal.treemf.tec3_maxstep=" + str(args["treemf_tec3_maxstep"]) + " "
            if args.get("treemf_tec3_fof2file"):
                new += ("ddecal.treemf.tec3_fof2file="
                        + os.path.abspath(str(args["treemf_tec3_fof2file"])) + " ")
            if dirs is not None:
                new += "ddecal.treemf.tec3_ddprofile=" + str(args.get("treemf_tec3_ddprofile", "bright")) + " "
    fr = str(args.get("treemf_fr", "none")).strip().lower()
    if fr != "none":
        new += "ddecal.treemf.fr=" + fr + " "
        new += "ddecal.treemf.fr_rmmax=" + str(args.get("treemf_fr_rmmax", 0.5)) + " "
        if fr == "tied":
            new += "ddecal.treemf.fr_kappa=" + str(args.get("treemf_fr_kappa", "spinifex")).strip() + " "
            new += "ddecal.treemf.fr_kappasigma=" + str(args.get("treemf_fr_kappasigma", 0.1)) + " "
            new += "ddecal.treemf.fr_slowblock=" + str(args.get("treemf_fr_slowblock", 30.0)) + " "
            new += "ddecal.treemf.fr_term2=" + str(args.get("treemf_fr_term2", "spinifex")) + " "
            new += "ddecal.treemf.fr_npass=" + str(args.get("treemf_fr_npass", 3)) + " "
            new += ("ddecal.treemf.fr_ionexdir="
                    + os.path.abspath(str(args.get("treemf_fr_ionexdir", "IONEXdata"))) + "/ ")
            applied = fr_applied_value(args.get("treemf_fr_applied"))
            if isinstance(applied, list):
                new += "ddecal.treemf.fr_applied=[" + ",".join(applied) + "] "
            elif applied is not None:
                new += "ddecal.treemf.fr_applied=" + applied + " "
    return new


def fr_applied_value(value):
    """
    --treemf-fr-applied as the solver takes it: None (not given), 'none', 'spinifex', or a list
    of h5parms (absolute paths) from one name, a comma-separated list or a [a,b] list.
    """
    if value is None:
        return None
    v = str(value).strip()
    if v.lower() in ("none", "spinifex"):
        return v.lower()
    names = [x.strip().strip("'\"") for x in v.strip("[]").split(",")]
    return [os.path.abspath(x) for x in names if x]


def treemfphasediff_command(cmd, args, source_column=None):
    """
    facetselfcal hook for the treemfphasediff soltype: turn the DP3 scalarphasediff solve command
    (mode phaseonly on DATA_CIRCULAR_PHASEDIFF) into a DP3_Python_treeMF command that fits a
    rotation measure (rm or rm+phase) to RR conj(LL).

    Parameters
    ----------
    cmd : str
        The DP3 solve command built by runDPPPbase for the phase-difference solve.
    args : dict
        facetselfcal options (treemfphasediff_*).
    source_column : str or None
        The (circular) data column the phase-difference column was made from; RR conj(LL) is
        then formed from it. None: read the phase-difference column itself (unit amplitude only).

    Returns
    -------
    str
        The command run by DP3_Python_treeMF, with the ddecal.treemf.* keys appended.
    """
    stripped = cmd.lstrip()
    if not stripped.startswith("DP3 "):
        raise ValueError("expected a DP3 command, got: " + cmd[:80])
    body = stripped[4:].rstrip()
    amp = str(args["treemfphasediff_amp"])
    if source_column is not None:
        body = body.replace("msin.datacolumn=DATA_CIRCULAR_PHASEDIFF",
                            "msin.datacolumn=" + source_column)
        source = "rrll"
    else:
        source, amp = "column", "unit"
    new = "python " + TREEMF_SCRIPT + " " + body + " "
    new += "ddecal.treemf.model=" + str(args["treemfphasediff_model"]) + " "
    new += "ddecal.treemf.rmmax=" + str(args["treemfphasediff_rmmax"]) + " "
    new += "ddecal.treemf.rmprior=" + str(args["treemfphasediff_rmprior"]) + " "
    new += "ddecal.treemf.rmsig100=" + str(args["treemfphasediff_rmsig100"]) + " "
    new += "ddecal.treemf.rmsigma=" + str(args["treemfphasediff_rmsigma"]) + " "
    if args.get("treemfphasediff_offsetsigma") is not None:
        new += "ddecal.treemf.offsetsigma=" + str(args["treemfphasediff_offsetsigma"]) + " "
    new += "ddecal.treemf.pdiffamp=" + amp + " "
    new += "ddecal.treemf.pdiffsource=" + source + " "
    new += "ddecal.treemf.propagate=" + str(bool(args["treemfphasediff_propagate"])) + " "
    new += "ddecal.treemf.propagate_rmsigma=" + str(args["treemfphasediff_propagate_rmsigma"]) + " "
    new += "ddecal.treemf.tiecore=" + str(bool(args["treemfphasediff_tiecore"])) + " "
    return new
