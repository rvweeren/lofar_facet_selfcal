"""Telescope identification for runs that can combine Measurement Sets from different telescopes.

facetselfcal used to take the telescope of the first MS for the whole run. These helpers give the
telescope of each MS (read from its OBSERVATION table), so that per-MS steps follow the telescope of
that MS and joint steps (imaging with WSClean) can decide on the set of telescopes in the run.
"""

import os
import re
import subprocess
import tempfile
from collections import Counter

import numpy as np
from casacore.tables import table  # type: ignore

from submods.runtime_utils import get_logger, terminal_print

# telescopes with a primary beam model in every EveryBeam version that facetselfcal supports, which
# WSClean can apply (-apply-primary-beam, -apply-facet-beam)
EVERYBEAM_TELESCOPES = frozenset({'LOFAR', 'MeerKAT', 'GMRT', 'EVLA', 'MWA'})

# telescopes with a beam model only in recent EveryBeam versions; whether the installed EveryBeam has
# it is tested on an MS of the telescope (everybeam_telescopes). Historical VLA data (TELESCOPE_NAME
# 'VLA', CASA importvla) have a beam model (the AIPS PBCOR polynomials) in recent EveryBeam versions;
# with an older EveryBeam ("telescope type VLA is not implemented") the images are corrected with
# VLA_pbcor.
EVERYBEAM_OPTIONAL_TELESCOPES = frozenset({'VLA'})

# result of the EveryBeam test per telescope, for this process
_everybeam_support = {}

# telescopes for which facetselfcal can do a primary beam correction of the image itself
# (manual pbcor), mapped to the name of the correction function in submods/primary_beam.py.
# VLA and EVLA share one correction (VLA_pbcor picks the coefficients per MS).
PBCOR_FUNCTION_NAME = {'MeerKAT': 'MeerKAT_pbcor', 'GMRT': 'uGMRT_pbcor', 'VLA': 'VLA_pbcor',
                       'EVLA': 'VLA_pbcor'}


def _as_list(mslist):
    """Return ``mslist`` as a list (a single MS path becomes a one-element list)."""
    if isinstance(mslist, (str, bytes)):
        return [mslist]
    return list(mslist)


def telescope_of(ms):
    """
    Telescope name of a Measurement Set.

    Parameters
    ----------
    ms : str
        Path to the Measurement Set.

    Returns
    -------
    str
        TELESCOPE_NAME from the OBSERVATION table (for example 'LOFAR', 'MeerKAT', 'GMRT', 'EVLA').
    """
    with table(str(ms) + '::OBSERVATION', ack=False) as t:
        return str(t.getcol('TELESCOPE_NAME')[0])


def telescopes_of(mslist):
    """
    Telescope name of every Measurement Set in a list.

    Parameters
    ----------
    mslist : str or list of str
        Measurement Set path(s).

    Returns
    -------
    list of str
        One telescope name per MS, in the order of ``mslist``.
    """
    return [telescope_of(ms) for ms in _as_list(mslist)]


def _everybeam_loads(ms, extra_args=()):
    """
    Whether WSClean (EveryBeam) can apply the primary beam of a Measurement Set.

    WSClean makes a small Stokes I image with -apply-primary-beam from the first time steps of ``ms``
    (without reordering, in a temporary directory that is removed afterwards). The EveryBeam Python
    bindings cannot be used for this test: they only load aperture arrays (LOFAR, MWA, ...).

    Parameters
    ----------
    ms : str
        Path to the Measurement Set (only read).
    extra_args : sequence of str, optional
        More WSClean options, for example ('-beam-model', 'MEERKAT_HOLOGRAPHY').

    Returns
    -------
    tuple of (bool, str)
        Whether WSClean applied the beam, and the error message if it did not.
    """
    with tempfile.TemporaryDirectory(prefix='everybeam_check_', dir=os.getcwd()) as tmpdir:
        cmd = ['wsclean', '-no-reorder', '-no-update-model-required', '-interval', '0', '2',
               '-channel-range', '0', '1', '-size', '32', '32', '-scale', '20asec', '-pol', 'i',
               '-niter', '0', '-apply-primary-beam', *extra_args, '-j', '4', '-temp-dir', tmpdir,
               '-name', os.path.join(tmpdir, 'check'), os.path.abspath(str(ms))]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, str(exc)
    if proc.returncode == 0:
        return True, ''
    lines = [line.strip(' +>') for line in ((proc.stdout or '') + (proc.stderr or '')).splitlines()
             if line.strip(' +')]
    errors = [line for line in lines if 'exception' not in line.lower()]
    return False, errors[-1] if errors else 'exit code ' + str(proc.returncode)


def everybeam_telescopes(mslist):
    """
    Telescopes of a list of Measurement Sets that have a primary beam model in the installed EveryBeam.

    The telescopes in EVERYBEAM_TELESCOPES are always included. A telescope in
    EVERYBEAM_OPTIONAL_TELESCOPES (historical VLA) is included if WSClean applies the beam of the first
    MS of that telescope in ``mslist`` (_everybeam_loads); the result is kept for the rest of the run.

    Parameters
    ----------
    mslist : str or list of str
        Measurement Set path(s).

    Returns
    -------
    frozenset of str
        Telescope names with an EveryBeam beam model, for comparison with unique_telescopes(mslist).
    """
    supported = set(EVERYBEAM_TELESCOPES)
    for telescope, msgroup in group_by_telescope(mslist).items():
        if telescope not in EVERYBEAM_OPTIONAL_TELESCOPES:
            continue
        if telescope not in _everybeam_support:
            ok, error = _everybeam_loads(msgroup[0])
            _everybeam_support[telescope] = ok
            if ok:
                terminal_print('EveryBeam has a primary beam model for ' + telescope
                               + ': WSClean applies the beam')
                get_logger().info('EveryBeam primary beam model available for ' + telescope)
            else:
                terminal_print('EveryBeam has no primary beam model for ' + telescope
                               + ' (' + error + '): manual primary beam correction of the images')
                get_logger().info('No EveryBeam primary beam model for ' + telescope + ': ' + error)
        if _everybeam_support[telescope]:
            supported.add(telescope)
    return frozenset(supported)


# WSClean -beam-model name of the MeerKAT holography beam (EveryBeam), and the result of its test
MEERKAT_HOLOGRAPHY_BEAM = 'MEERKAT_HOLOGRAPHY'
_holography_support = {}


def meerkat_holography_available(ms):
    """
    Whether WSClean can apply the MeerKAT holography beam (-beam-model MEERKAT_HOLOGRAPHY).

    It needs a WSClean that accepts the model name (newer than 3.8) and an EveryBeam with the model and
    its beam file. Tested once per process with a small image of ``ms`` (_everybeam_loads).

    Parameters
    ----------
    ms : str
        Path to a MeerKAT Measurement Set (only read).

    Returns
    -------
    tuple of (bool, str)
        Whether the beam can be applied, and the error message if not.
    """
    if 'result' not in _holography_support:
        _holography_support['result'] = _everybeam_loads(ms, ('-beam-model', MEERKAT_HOLOGRAPHY_BEAM))
    return _holography_support['result']


def unique_telescopes(mslist):
    """
    Set of telescopes of a list of Measurement Sets.

    Parameters
    ----------
    mslist : str or list of str
        Measurement Set path(s).

    Returns
    -------
    frozenset of str
        The telescope names present in ``mslist``.
    """
    return frozenset(telescopes_of(mslist))


def is_mixed(mslist):
    """
    Whether a list of Measurement Sets comes from more than one telescope.

    Parameters
    ----------
    mslist : str or list of str
        Measurement Set path(s).

    Returns
    -------
    bool
        True if the MSs have more than one TELESCOPE_NAME.
    """
    return len(unique_telescopes(mslist)) > 1


def meerkatcal_applied(ms):
    """
    Whether a Measurement Set is a --meerkatcal target output.

    The target stage of --meerkatcal writes the MEERKATCAL_APPLIED keyword in the main table after the
    calibration and its AOFlagger pass; DP3 copies the keyword to averaged and copied MSs.

    Parameters
    ----------
    ms : str
        Path to the Measurement Set.

    Returns
    -------
    bool
        True if the main table has the MEERKATCAL_APPLIED keyword, False otherwise (or if it cannot be read).
    """
    try:
        with table(str(ms), ack=False) as t:
            return 'MEERKATCAL_APPLIED' in t.keywordnames()
    except RuntimeError:
        return False


# solution table of the --meerkatcal polarisation-angle stage (cross-hand phase), as listed in
# MEERKATCAL_APPLIED (XFSOLVE_H5 in submods/meerkat_cal/pipeline.py)
MEERKATCAL_ANGLE_TABLE = 'meerkatcal_polcal_xfsolve.h5'


def meerkatcal_angle_calibrated(ms):
    """
    Whether a --meerkatcal target output has a calibrated polarisation angle.

    MEERKATCAL_APPLIED lists the solution tables applied to the target. The cross-hand phase table of
    the angle stage (celestial calibrator, noise diode or null-V) is only in it when that stage
    produced a usable solution: not for the standard and leakage levels, nor when the stage was
    skipped (no noise-diode firing found, fully flagged solutions).

    Parameters
    ----------
    ms : str
        Path to the Measurement Set.

    Returns
    -------
    bool
        True if MEERKATCAL_APPLIED lists the angle table, False otherwise (or if it cannot be read).
    """
    try:
        with table(str(ms), ack=False) as t:
            if 'MEERKATCAL_APPLIED' not in t.keywordnames():
                return False
            applied = str(t.getkeyword('MEERKATCAL_APPLIED'))
    except RuntimeError:
        return False
    return MEERKATCAL_ANGLE_TABLE in [entry.strip() for entry in applied.split(',')]


def meerkatcal_parang_applied(ms):
    """
    Whether a --meerkatcal target output is corrected for the parallactic angle (sky frame).

    The target stage lists 'parang' in MEERKATCAL_APPLIED and writes MEERKATCAL_FRAME 'sky'.

    Parameters
    ----------
    ms : str
        Path to the Measurement Set.

    Returns
    -------
    bool
        True if MEERKATCAL_APPLIED lists parang and MEERKATCAL_FRAME (if present) is 'sky'.
    """
    try:
        with table(str(ms), ack=False) as t:
            names = t.keywordnames()
            if 'MEERKATCAL_APPLIED' not in names:
                return False
            applied = str(t.getkeyword('MEERKATCAL_APPLIED'))
            frame = str(t.getkeyword('MEERKATCAL_FRAME')) if 'MEERKATCAL_FRAME' in names else 'sky'
    except RuntimeError:
        return False
    return frame == 'sky' and 'parang' in [entry.strip() for entry in applied.split(',')]


def single_telescope(mslist):
    """
    The telescope of a list of Measurement Sets, if they all come from one telescope.

    For the functions with telescope-specific presets that take one telescope name.

    Parameters
    ----------
    mslist : str or list of str
        Measurement Set path(s).

    Returns
    -------
    str or None
        The telescope name, or None if the MSs come from more than one telescope (or the list is empty).
    """
    telescopes = unique_telescopes(mslist)
    return next(iter(telescopes)) if len(telescopes) == 1 else None


def mslist_of_telescope(mslist, telescope):
    """
    Measurement Sets of one telescope.

    Parameters
    ----------
    mslist : list of str
        Measurement Set paths.
    telescope : str or collection of str
        Telescope name, or several names (for example ``('VLA', 'EVLA')``).

    Returns
    -------
    list of str
        The MSs in ``mslist`` whose telescope is ``telescope``, in the input order.
    """
    names = {telescope} if isinstance(telescope, str) else set(telescope)
    return [ms for ms in _as_list(mslist) if telescope_of(ms) in names]


def group_by_telescope(mslist):
    """
    Group Measurement Sets by telescope.

    Parameters
    ----------
    mslist : list of str
        Measurement Set paths.

    Returns
    -------
    dict
        Telescope name -> list of MS paths (input order kept within each group). Groups are ordered
        by the first occurrence of the telescope in ``mslist``.
    """
    groups = {}
    for ms in _as_list(mslist):
        groups.setdefault(telescope_of(ms), []).append(ms)
    return groups


def pbcor_function_name(telescopes):
    """
    Name of the manual primary beam correction for a set of telescopes.

    Parameters
    ----------
    telescopes : collection of str
        Telescope names of the MSs in a joint image.

    Returns
    -------
    str or None
        The name of the function in submods/primary_beam.py when all telescopes share one manual
        correction (for example VLA + EVLA), otherwise None (no manual correction possible).
    """
    names = {PBCOR_FUNCTION_NAME.get(tel) for tel in telescopes}
    if len(names) == 1 and None not in names:
        return names.pop()
    return None


def describe_telescopes(telescopes):
    """
    Human-readable list of telescope names, e.g. 'LOFAR + MeerKAT'.

    Parameters
    ----------
    telescopes : str or collection of str
        Telescope name(s).

    Returns
    -------
    str
        The sorted unique names joined with ' + '.
    """
    if isinstance(telescopes, str):
        return telescopes
    return ' + '.join(sorted(set(telescopes)))


# antenna-name patterns used to recognise the telescope of an H5 file (which stores no telescope name)
_ANTENNA_PATTERNS = (
    ('LOFAR', re.compile(r'^(CS|RS|ST)\d{3}|^[A-Z]{2}\d{3}(HBA|LBA)|^(DE|FR|SE|UK|PL|IE|LV|IT|BG)6\d\d')),
    ('MeerKAT', re.compile(r'^m\d{3}$')),
    ('GMRT', re.compile(r'^[CESW]\d{2}$')),
    ('ASKAP', re.compile(r'^ak\d{2}$')),
    ('EVLA', re.compile(r'^ea\d{2}$')),
    ('VLA', re.compile(r'^(VA|EA)\d{2}$')),
    ('MWA', re.compile(r'^(Tile|Hex)')),
    ('ATCA', re.compile(r'^(CA0[1-6]|[1-6])$')),
)


def telescope_from_antennas(antennas):
    """
    Guess the telescope from antenna names (for H5 files, which do not store a telescope name).

    Parameters
    ----------
    antennas : list of str or bytes
        Antenna names.

    Returns
    -------
    str or None
        The telescope whose naming pattern matches most antennas, or None if no pattern matches.
    """
    votes = Counter()
    for ant in antennas:
        name = ant.decode() if isinstance(ant, (bytes, np.bytes_)) else str(ant)
        for telescope, pattern in _ANTENNA_PATTERNS:
            if pattern.search(name):
                votes[telescope] += 1
                break
    if not votes:
        return None
    return votes.most_common(1)[0][0]
