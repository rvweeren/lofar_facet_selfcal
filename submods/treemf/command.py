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


TREEMF_MODELS = ('tec+phase+delay', 'tec+phase', 'tec+delay', 'tec', 'delay+phase', 'delay')

# facetselfcal options of a treemf solve that can be set per --soltype-list entry, with their
# defaults (an entry None gives the default). --treemf-fr has its own rule (treemf_fr_list).
TREEMF_PER_SOLVE = {
    'treemf_model': 'tec+phase+delay', 'treemf_delaymax': 70.0, 'treemf_delaysigma': None,
    'treemf_tecmax': 4.0, 'treemf_tecprior': 'geometric', 'treemf_tecsig100': 0.25,
    'treemf_propagate': False, 'treemf_propagate_tecsigma': 0.1, 'treemf_propagate_delaysigma': 5.0,
    'treemf_tiecore': True,
    'treemf_delayshare': True, 'treemf_offsetshare': False, 'treemf_delaycentre': 'zero',
    'treemf_delaytrack_search': 500.0, 'treemf_delaytrack_tecwander': 0.1,
    'treemf_delaytrack_block': 30.0, 'treemf_delaytrack_maxstep': 15.0,
    'treemf_delaytrack_shortblock': 15.0, 'treemf_delaytrack_margin': 30.0,
    'treemf_delaytrack_nodetime': 16.0, 'treemf_delaytrack_fallback': 2, 'treemf_delayadapt': 0,
    'treemf_clocksplit': False, 'treemf_clock_sigma': 5.0, 'treemf_clock_ratemax': 60.0, 'treemf_clock_minseg': 30.0,
    'treemf_tec3': '0', 'treemf_tec3_block': 15.0, 'treemf_tec3_max': 40.0,
    'treemf_tec3_maxstep': 10.0, 'treemf_tec3_fof2file': None, 'treemf_tec3_ddprofile': 'bright',
    'treemf_bandpass': 'none', 'treemf_bandpass_intl': 1.0, 'treemf_search': 'none',
    'treemf_timetrack': False, 'treemf_timetrack_iter': 3, 'treemf_timetrack_slow': 300.0,
    'treemf_timetrack_maxwindow': 1800.0, 'treemf_timetrack_delaywin': 10.0,
    'treemf_timetrack_delaymodel': 'auto', 'treemf_timetrack_flagtime': 0.0,
}


def per_solve_list(value, nsolve, name):
    """
    A facetselfcal option per solve: one value for every solve, or a list with one entry per
    --soltype-list entry (a list, or a Python list in text, e.g. "['tec+phase+delay',None,'tec']").

    Parameters
    ----------
    value : object
        The option value.
    nsolve : int
        Number of entries in --soltype-list.
    name : str
        Option name for the error message (e.g. '--treemf-tecmax').

    Returns
    -------
    list
        One entry per solve (None where the list gives None).
    """
    import ast
    if isinstance(value, str) and value.strip().startswith('['):
        try:
            value = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            raise ValueError(name + ': cannot read the list ' + value)
    if not isinstance(value, (list, tuple)):
        return [value] * nsolve
    if len(value) != nsolve:
        raise ValueError(name + ' has ' + str(len(value)) + ' entries, --soltype-list has ' + str(nsolve))
    return list(value)


def treemf_model_list(value, nsolve):
    """--treemf-model per solve (see per_solve_list), as text (None where the list gives None)."""
    return [None if m is None else str(m).strip() for m in per_solve_list(value, nsolve, '--treemf-model')]


def model_fits_delay(model):
    """True when a --treemf-model fits a delay."""
    return 'delay' in str(model).split('+')


def treemf_solve_settings(args, soltypenumber):
    """
    The treemf options of solve soltypenumber: each TREEMF_PER_SOLVE option taken from its list
    entry (None: the default), and --treemf-fr from treemf_fr_of. A model without a delay does
    not use the delay centre, the delay adaptation or the delay prior (delaycentre 'zero',
    delayadapt 0, delaysigma None).

    Parameters
    ----------
    args : dict
        facetselfcal options.
    soltypenumber : int
        Index of the solve in --soltype-list.

    Returns
    -------
    dict
        {option dest: value} of this solve.
    """
    nsolve = len(args.get('soltype_list') or []) or soltypenumber + 1
    out = {}
    for key, default in TREEMF_PER_SOLVE.items():
        name = '--' + key.replace('_', '-')
        v = per_solve_list(args.get(key, default), nsolve, name)[soltypenumber]
        out[key] = default if v is None else v
    out['treemf_model'] = str(out['treemf_model']).strip()
    out['treemf_tec3'] = str(out['treemf_tec3']).strip().lower()
    out['treemf_tecprior'] = str(out['treemf_tecprior']).strip()
    out['treemf_bandpass'] = str(out['treemf_bandpass']).strip()
    if out['treemf_bandpass'].lower() in ('none', 'measure'):
        out['treemf_bandpass'] = out['treemf_bandpass'].lower()
    out['treemf_search'] = str(out['treemf_search']).strip().lower()
    out['treemf_tec3_ddprofile'] = str(out['treemf_tec3_ddprofile']).strip().lower()
    if not model_fits_delay(out['treemf_model']):
        out['treemf_delaycentre'], out['treemf_delayadapt'], out['treemf_delaysigma'] = 'zero', 0, None
    out['treemf_fr'] = treemf_fr_of(args, soltypenumber)
    return out


TREEMF_FR_MODES = ('none', 'free', 'tied')


def treemf_fr_list(value, soltype_list):
    """
    --treemf-fr per solve. A single value applies to the first treemf solve in --soltype-list
    only (a later treemf solve sees the rotation of the first one preapplied); a list (written as
    a Python list, e.g. "['tied',None,'free']") gives one entry per --soltype-list entry, with None
    or 'none' for the solves without a Faraday-rotation fit.

    Parameters
    ----------
    value : str or list
        The --treemf-fr value.
    soltype_list : list of str
        --soltype-list.

    Returns
    -------
    list of str
        One entry per solve: 'none', 'free' or 'tied' (not validated).
    """
    import ast
    nsolve = len(soltype_list)
    if isinstance(value, (list, tuple)):
        modes = list(value)
    else:
        v = str(value).strip()
        if v.startswith('['):
            try:
                modes = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                raise ValueError('--treemf-fr: cannot read the list ' + v)
        else:
            modes = ['none'] * nsolve
            if 'treemf' in soltype_list:
                modes[list(soltype_list).index('treemf')] = v.lower()
            return modes
    if len(modes) != nsolve:
        raise ValueError('--treemf-fr has ' + str(len(modes)) + ' entries, --soltype-list has ' + str(nsolve))
    return ['none' if m is None else str(m).strip().lower() for m in modes]


def treemf_fr_of(args, soltypenumber):
    """--treemf-fr of solve soltypenumber ('none' for solves that are not treemf)."""
    soltype_list = list(args.get('soltype_list') or [])
    if soltypenumber >= len(soltype_list) or soltype_list[soltypenumber] != 'treemf':
        if not soltype_list:  # called without a soltype list: the value itself (one solve)
            v = args.get('treemf_fr', 'none')
            return treemf_fr_list(v, ['treemf'])[0]
        return 'none'
    return treemf_fr_list(args.get('treemf_fr', 'none'), soltype_list)[soltypenumber]


def treemf_fr_any(args):
    """True when any treemf solve in --soltype-list fits Faraday rotation."""
    soltype_list = list(args.get('soltype_list') or [])
    return any(treemf_fr_of(args, i) != 'none' for i in range(len(soltype_list)))


def maxmem_key(args):
    """The solver's memory cap (treemf.maxmem, GB) from --max-memory-GB, or '' without it. The solver
    also takes the node's available memory and the job's cgroup or SLURM limit into account."""
    if args.get("max_memory_GB") is None:
        return ""
    return "ddecal.treemf.maxmem=" + str(float(args["max_memory_GB"])) + " "


def treemf_command(cmd, args, dirs=None, soltypenumber=0):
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
    soltypenumber : int
        Index of the solve in --soltype-list (selects the list entries of the per-solve options).

    Returns
    -------
    str
        The same command run by DP3_Python_treeMF, with the ddecal.treemf.* keys appended.
    """
    stripped = cmd.lstrip()
    if not stripped.startswith("DP3 "):
        raise ValueError("expected a DP3 command, got: " + cmd[:80])
    new = "python " + TREEMF_SCRIPT + " " + stripped[4:].rstrip() + " "
    a = treemf_solve_settings(args, soltypenumber)
    model = a["treemf_model"]
    if model not in TREEMF_MODELS:
        raise ValueError("--treemf-model for solve " + str(soltypenumber) + " should be one of "
                         + ", ".join(TREEMF_MODELS) + ", got " + str(model))
    new += "ddecal.treemf.model=" + model + " "
    new += "ddecal.treemf.delaymax=" + str(a["treemf_delaymax"]) + " "
    new += "ddecal.treemf.tecmax=" + str(a["treemf_tecmax"]) + " "
    new += "ddecal.treemf.tecprior=" + str(a["treemf_tecprior"]) + " "
    new += "ddecal.treemf.tecsig100=" + str(a["treemf_tecsig100"]) + " "
    if a["treemf_bandpass"] == "measure":
        new += "ddecal.treemf.bandpass=measure "
    elif a["treemf_bandpass"] != "none":  # a template file
        new += "ddecal.treemf.bandpass=" + os.path.abspath(a["treemf_bandpass"]) + " "
        if float(a["treemf_bandpass_intl"]) != 1.0:
            new += "ddecal.treemf.bandpass_intl=" + str(a["treemf_bandpass_intl"]) + " "
    if a["treemf_search"] != "none":
        if dirs is not None:
            raise ValueError("--treemf-search is for a direction-independent solve")
        new += "ddecal.treemf.search=" + a["treemf_search"] + " "
    if a["treemf_delaysigma"] is not None:
        new += "ddecal.treemf.delaysigma=" + str(a["treemf_delaysigma"]) + " "
    new += "ddecal.treemf.propagate=" + str(bool(a["treemf_propagate"])) + " "
    new += "ddecal.treemf.propagate_tecsigma=" + str(a["treemf_propagate_tecsigma"]) + " "
    new += "ddecal.treemf.propagate_delaysigma=" + str(a["treemf_propagate_delaysigma"]) + " "
    new += "ddecal.treemf.tiecore=" + str(bool(a["treemf_tiecore"])) + " "
    new += maxmem_key(args)
    if dirs is not None:
        new += ("ddecal.treemf.dirs=[" + ",".join("[%.12f,%.12f]" % (float(r), float(d)) for r, d in dirs)
                + "] ")
        new += "ddecal.treemf.delayshare=" + str(bool(a["treemf_delayshare"])) + " "
        new += "ddecal.treemf.offsetshare=" + str(bool(a["treemf_offsetshare"])) + " "
    if a["treemf_delaycentre"] != "zero":
        new += "ddecal.treemf.delaycentre=" + str(a["treemf_delaycentre"]) + " "
        new += "ddecal.treemf.delaytrack_search=" + str(a["treemf_delaytrack_search"]) + " "
        new += "ddecal.treemf.delaytrack_maxstep=" + str(a["treemf_delaytrack_maxstep"]) + " "
        new += "ddecal.treemf.delaytrack_shortblock=" + str(a["treemf_delaytrack_shortblock"]) + " "
        new += "ddecal.treemf.delaytrack_margin=" + str(a["treemf_delaytrack_margin"]) + " "
        new += "ddecal.treemf.delaytrack_nodetime=" + str(a["treemf_delaytrack_nodetime"]) + " "
        new += "ddecal.treemf.delaytrack_fallback=" + str(int(a["treemf_delaytrack_fallback"])) + " "
        new += "ddecal.treemf.delaytrack_tecwander=" + str(a["treemf_delaytrack_tecwander"]) + " "
    if a["treemf_clocksplit"]:
        if dirs is not None:
            raise ValueError("--treemf-clocksplit is for a direction-independent solve")
        new += "ddecal.treemf.clocksplit=True "
    delaymodel = str(a["treemf_timetrack_delaymodel"])
    clock = a["treemf_delaycentre"] == "clock" or (
        a["treemf_timetrack"] and model_fits_delay(model)
        and (delaymodel == "clock" or (delaymodel == "auto" and a["treemf_delaycentre"] == "clock")))
    if clock:
        new += "ddecal.treemf.clock_ratemax=" + str(a["treemf_clock_ratemax"]) + " "
        new += "ddecal.treemf.clock_minseg=" + str(a["treemf_clock_minseg"]) + " "
    if a["treemf_delaycentre"] == "clock":
        new += "ddecal.treemf.clock_sigma=" + str(a["treemf_clock_sigma"]) + " "
    if a["treemf_delaycentre"] != "zero" or int(a["treemf_delayadapt"]) > 0:
        new += "ddecal.treemf.delaytrack_block=" + str(a["treemf_delaytrack_block"]) + " "
    if int(a["treemf_delayadapt"]) > 0:
        new += "ddecal.treemf.delayadapt=" + str(int(a["treemf_delayadapt"])) + " "
    tec3 = a["treemf_tec3"]
    if tec3 not in ("0", "0.0", ""):
        new += "ddecal.treemf.tec3=" + tec3 + " "
        if tec3 == "auto":
            new += "ddecal.treemf.tec3_block=" + str(a["treemf_tec3_block"]) + " "
            new += "ddecal.treemf.tec3_max=" + str(a["treemf_tec3_max"]) + " "
            new += "ddecal.treemf.tec3_maxstep=" + str(a["treemf_tec3_maxstep"]) + " "
            if a["treemf_tec3_fof2file"]:
                new += ("ddecal.treemf.tec3_fof2file="
                        + os.path.abspath(str(a["treemf_tec3_fof2file"])) + " ")
            if dirs is not None:
                new += "ddecal.treemf.tec3_ddprofile=" + a["treemf_tec3_ddprofile"] + " "
    if a["treemf_timetrack"]:
        if dirs is not None:
            raise ValueError("--treemf-timetrack is for a direction-independent solve")
        new += "ddecal.treemf.timetrack=True "
        new += "ddecal.treemf.timetrack_iter=" + str(int(a["treemf_timetrack_iter"])) + " "
        new += "ddecal.treemf.timetrack_slow=" + str(a["treemf_timetrack_slow"]) + " "
        new += "ddecal.treemf.timetrack_maxwindow=" + str(a["treemf_timetrack_maxwindow"]) + " "
        if float(a["treemf_timetrack_flagtime"]) > 0:
            new += "ddecal.treemf.timetrack_flagtime=" + str(a["treemf_timetrack_flagtime"]) + " "
        if model_fits_delay(model):
            new += "ddecal.treemf.timetrack_delaywin=" + str(a["treemf_timetrack_delaywin"]) + " "
            new += "ddecal.treemf.timetrack_delaymodel=" + delaymodel + " "
    fr = a["treemf_fr"]
    if fr != "none":
        new += "ddecal.treemf.fr=" + fr + " "
        new += "ddecal.treemf.fr_rmmax=" + str(args.get("treemf_fr_rmmax", 0.5)) + " "
        if fr == "tied":
            new += "ddecal.treemf.fr_kappa=" + str(args.get("treemf_fr_kappa", "spinifex")).strip() + " "
            new += "ddecal.treemf.fr_kappasigma=" + str(args.get("treemf_fr_kappasigma", 0.1)) + " "
            new += "ddecal.treemf.fr_slowblock=" + str(args.get("treemf_fr_slowblock", 30.0)) + " "
            new += "ddecal.treemf.fr_term2=" + str(args.get("treemf_fr_term2", "spinifex")) + " "
            new += "ddecal.treemf.fr_slowsigma=" + str(args.get("treemf_fr_slowsigma", "auto")).strip() + " "
            appsolve = args.get("treemf_fr_applied_solve")
            if appsolve is not None and str(appsolve).strip().lower() not in ("", "none"):
                new += "ddecal.treemf.fr_appliedsolve=" + os.path.abspath(str(appsolve).strip()) + " "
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
    new += maxmem_key(args)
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
