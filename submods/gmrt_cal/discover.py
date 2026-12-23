"""Discovery for the uGMRT calibrator-based calibration (--gmrtcal): band, correlations, and the field
roles from the field positions (GMRT data have no usable calibrator codes or scan intents)."""
import json
import os

import astropy.units as units
import numpy as np
from astropy.coordinates import SkyCoord
from casacore.tables import table  # type: ignore

from submods.calibrator_models import SETJY_CALIBRATORS
from submods.runtime_utils import get_logger, terminal_print
from submods.vla_cal.discover import discover_spws, pair_targets, scan_geometry

# uGMRT bands (MHz): the central frequency of the data has to be in one of these ranges
GMRT_BANDS = {'2': (120., 250.), '3': (250., 500.), '4': (550., 950.), '5': (1000., 1460.)}
# the data of the narrow-band backends (GSB and older) have at most 33 MHz bandwidth
MIN_BANDWIDTH_MHZ = 50.
# lowest frequency (MHz) of the flux density models (Perley & Butler 2017), if it is above 50 MHz
MODEL_MIN_FREQ_MHZ = {'3C138': 200.}
# flux density calibrators that have no model in setjy_dp3: too bright, and usually too far from the
# target, to be its phase calibrator, and not a target either
UNMODELLED_FLUX_CALIBRATORS = {'3C196': (123.400216, 48.217295),
                               '3C295': (212.836032, 52.202539),
                               '3C380': (277.382430, 48.746156)}
VLA_CALIBRATORS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               'facetselfcal', 'data', 'vla_calibrators.csv')
MATCH_RADIUS_DEG = 0.02
# warn for a target with less than this fraction of the time on the target observed longest
SHORT_TARGET_FRACTION = 0.2
# a source of the VLA calibrator list is a phase calibrator only if most visits to it are shorter than
# this (minutes), otherwise it is a target
MAX_PHASECAL_VISIT_MIN = 17.
# a gap (s) in the data of a field that starts a new visit
VISIT_GAP = 600.
CORR_NAMES = {5: 'RR', 6: 'RL', 7: 'LR', 8: 'LL', 9: 'XX', 10: 'XY', 11: 'YX', 12: 'YY'}
ROLES = ('fluxcal', 'phasecal', 'targets')


def warn(message):
    """Print a warning and write it to the log."""
    terminal_print('WARNING: ' + message)
    logger = get_logger()
    if logger is not None:
        logger.warning(message)


def gmrt_band(freqs):
    """uGMRT band ('2', '3', '4' or '5') of a set of channel frequencies (Hz)."""
    mid = (np.min(freqs) + np.max(freqs)) / 2e6
    for name, (lo, hi) in GMRT_BANDS.items():
        if lo <= mid <= hi:
            return name
    raise ValueError(f'--gmrtcal: the central frequency {mid:.1f} MHz is not in a uGMRT band '
                     + ', '.join(f'({n}: {lo:.0f}-{hi:.0f} MHz)' for n, (lo, hi) in GMRT_BANDS.items()))


def read_vla_calibrators(filename=VLA_CALIBRATORS):
    """Names and positions (deg, J2000) of the sources in the VLA calibrator list."""
    names, ra, dec = [], [], []
    with open(filename) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            name, r, d, _ = line.rstrip('\n').split(',')
            names.append(name)
            ra.append(float(r))
            dec.append(float(d))
    return names, np.array(ra), np.array(dec)


def match_position(direction, names, ra, dec, radius=MATCH_RADIUS_DEG):
    """Name of the nearest catalogue source within radius (deg) of direction (RA, Dec in rad), or None."""
    coord = SkyCoord(direction[0] * units.radian, direction[1] * units.radian, frame='icrs')
    separation = coord.separation(SkyCoord(ra * units.deg, dec * units.deg, frame='icrs')).deg
    nearest = int(np.argmin(separation))
    return names[nearest] if separation[nearest] < radius else None


def _match_catalogue(direction, catalogue):
    names = list(catalogue)
    return match_position(direction, names, *(np.array([catalogue[n][k] for n in names]) for k in (0, 1)))


def visit_lengths(time, field_id, interval):
    """
    Lengths (minutes) of the uninterrupted visits per field id.

    A visit ends when another field is observed or after a gap, so it does not depend on the scan
    numbers: consecutive scans on the same field are one visit.
    """
    slots, index = np.unique(time, return_index=True)
    ids, step = field_id[index], interval[index]
    starts = np.flatnonzero(np.r_[True, (np.diff(ids) != 0) | (np.diff(slots) > VISIT_GAP)])
    ends = np.r_[starts[1:], len(slots)] - 1
    visits = {}
    for start, end in zip(starts, ends):
        visits.setdefault(int(ids[start]), []).append(float((slots[end] - slots[start] + step[end]) / 60.))
    return visits


def discover_fields(ms):
    """
    Observed fields of a multi-field GMRT Measurement Set and their calibrator matches.

    Returns
    -------
    dict
        Per field name: field_id, direction (rad), scans, hours on source, visit_minutes
        (median length of the visits), flux_calibrator (source with
        a flux density model), unmodelled_flux_calibrator and vla_calibrator (names or None).
    """
    with table(ms + '::FIELD', ack=False) as t:
        names = [str(n) for n in t.getcol('NAME')]
        dirs = t.getcol('PHASE_DIR')[:, 0, :]
    with table(ms, ack=False) as t:
        field_id, scan = t.getcol('FIELD_ID'), t.getcol('SCAN_NUMBER')
        time, interval = t.getcol('TIME'), t.getcol('INTERVAL')
    catalogue = read_vla_calibrators()
    visits = visit_lengths(time, field_id, interval)
    fields = {}
    for fid, name in enumerate(names):
        sel = field_id == fid
        if not np.any(sel):
            continue
        if name in fields:
            raise ValueError(f'--gmrtcal: two observed fields are both named {name}, give them different names')
        _, index = np.unique(time[sel], return_index=True)
        fields[name] = dict(field_id=fid, direction=[float(d) for d in dirs[fid]],
                            scans=[int(s) for s in np.unique(scan[sel])],
                            hours=float(np.sum(interval[sel][index]) / 3600.),
                            visit_minutes=float(np.median(visits[fid])),
                            flux_calibrator=_match_catalogue(dirs[fid], SETJY_CALIBRATORS),
                            unmodelled_flux_calibrator=_match_catalogue(dirs[fid], UNMODELLED_FLUX_CALIBRATORS),
                            vla_calibrator=match_position(dirs[fid], *catalogue))
    return fields


def assign_roles(fields, minfreq, args):
    """
    Flux calibrators, phase calibrators and targets, from the options or from the field positions.

    A field at the position of a source with a flux density model is a flux calibrator, any other
    source of the VLA calibrator list with mostly short visits is a phase calibrator, and all other
    fields are targets.
    An option replaces the automatic choice of its role.

    Parameters
    ----------
    fields : dict
        From discover_fields.
    minfreq : float
        Lowest frequency of the data (MHz).
    args : dict
        facetselfcal options (gmrtcal_fluxcal, gmrtcal_phasecal, gmrtcal_targets).

    Returns
    -------
    (dict, dict)
        Lists of field names per role, and the fields that are not used with the reason.
    """
    given = {role: args['gmrtcal_' + role] for role in ROLES}
    named = {}
    for role, names in given.items():
        for name in names or []:
            if name not in fields:
                raise ValueError(f'--gmrtcal-{role}: field {name} has no data in the MS, fields: {list(fields)}')
            if named.get(name, role) != role:
                raise ValueError(f'field {name} is given in both --gmrtcal-{named[name]} and --gmrtcal-{role}')
            named[name] = role

    def usable(name):
        source = fields[name]['flux_calibrator']
        return source is not None and minfreq >= MODEL_MIN_FREQ_MHZ.get(source, 50.)

    roles, unused = {role: [] for role in ROLES}, {}
    for name, field in fields.items():
        if name in named:
            roles[named[name]].append(name)
            continue
        if field['flux_calibrator'] is not None:
            role = 'fluxcal' if usable(name) else None
            reason = f"the flux density model of {field['flux_calibrator']} is not valid at {minfreq:.0f} MHz"
        elif field['unmodelled_flux_calibrator'] is not None:
            role, reason = None, f"no flux density model for {field['unmodelled_flux_calibrator']}"
        else:
            short = field['visit_minutes'] <= MAX_PHASECAL_VISIT_MIN
            role = 'phasecal' if field['vla_calibrator'] is not None and short else 'targets'
        if role is None:
            unused[name] = reason
        elif given[role] is not None:
            unused[name] = f'not in --gmrtcal-{role}'
        else:
            roles[role].append(name)

    for name in roles['fluxcal']:
        if not usable(name):
            source = fields[name]['flux_calibrator'] or fields[name]['unmodelled_flux_calibrator']
            raise ValueError(f'--gmrtcal-fluxcal: no flux density model for {name}'
                             + (f' ({source}) at {minfreq:.0f} MHz' if source else '')
                             + f', sources with a model: {list(SETJY_CALIBRATORS)}')
    if not roles['fluxcal']:
        raise ValueError(f'--gmrtcal: no usable flux density calibrator ({", ".join(SETJY_CALIBRATORS)}) in the MS, '
                         f'fields: {list(fields)}' + ''.join(f'; {n}: {r}' for n, r in unused.items()))
    if not roles['targets']:
        raise ValueError(f'--gmrtcal: no target fields, set --gmrtcal-targets (fields: {list(fields)})')
    return roles, unused


def check_data(ms):
    """
    Check that the MS is uGMRT wide-band data that --gmrtcal supports.

    Returns
    -------
    (dict, str, list, bool)
        Spectral window (see vla_cal.discover.discover_spws, plus minfreq and maxfreq in MHz), band,
        correlation names, and whether the MS has measured cross-hands.
    """
    with table(ms + '::OBSERVATION', ack=False) as t:
        telescope = t.getcol('TELESCOPE_NAME')[0]
    if telescope.upper() != 'GMRT':
        raise ValueError(f'--gmrtcal is for uGMRT data, the MS is from {telescope}')
    spws = discover_spws(ms)
    if len(spws) != 1:
        raise ValueError(f'--gmrtcal expects one spectral window, the MS has {len(spws)}')
    spw = spws[0]
    with table(ms + '::SPECTRAL_WINDOW', ack=False) as t:
        freqs = t.getcell('CHAN_FREQ', spw['spw'])
    spw['minfreq'], spw['maxfreq'] = float(np.min(freqs) / 1e6), float(np.max(freqs) / 1e6)
    bandwidth = spw['maxfreq'] - spw['minfreq'] + spw['chanwidth'] / 1e6
    if bandwidth < MIN_BANDWIDTH_MHZ:
        raise ValueError(f'--gmrtcal is for uGMRT wide-band data: the bandwidth is {bandwidth:.1f} MHz (at least '
                         f'{MIN_BANDWIDTH_MHZ:.0f} MHz is needed). Data of the old GMRT and of the GSB are not supported')
    corr = [CORR_NAMES.get(c, str(c)) for c in spw['corr']]
    with table(ms, ack=False) as t:
        filled = bool(t.getcolkeywords('DATA').get('FAKE_RLLR', False))
    return spw, gmrt_band(freqs), corr, len(corr) == 4 and not filled


def discover(ms, args, outfile='misc/gmrtcal_discovery.json'):
    """
    Run the discovery, print the fields with their roles, and write the result to a json file.
    The MS is only read.

    Returns
    -------
    dict
        ms, telescope, band, spw, corr, crosshands, antennas, fields, roles, unused, pairing (nearest
        phase calibrator per target), separation (deg) and geometry (scan times and elevations).
    """
    spw, band, corr, crosshands = check_data(ms)
    fields = discover_fields(ms)
    roles, unused = assign_roles(fields, spw['minfreq'], args)
    pairing = pair_targets(fields, roles)
    geometry = {name: scan_geometry(ms, fields, name) for name in fields if name not in unused}
    with table(ms + '::ANTENNA', ack=False) as t:
        antennas = [str(n) for n in t.getcol('NAME')]
    info = dict(ms=ms, telescope='GMRT', band=band, spw=spw, corr=corr, crosshands=crosshands, antennas=antennas,
                fields=fields, roles=roles, unused=unused, pairing=pairing, geometry=geometry)

    terminal_print(f"uGMRT band {band}: {spw['minfreq']:.1f}-{spw['maxfreq']:.1f} MHz, {spw['nchan']} channels, "
                   f"correlations {','.join(corr)}")
    if crosshands:
        terminal_print('The cross-hands get the parallel-hand gains only: there is no polarisation calibration')
    for name, field in fields.items():
        role = next((r for r in ROLES if name in roles[r]), 'not used')
        source = field['flux_calibrator'] or field['unmodelled_flux_calibrator'] or field['vla_calibrator']
        line = f"  {name:14s} {role:9s} {field['hours']:6.2f} h, {len(field['scans'])} scan(s), visits of {field['visit_minutes']:.0f} min"
        if name in geometry:
            elevation = [g['elevation'] for g in geometry[name]]
            line += f', elevation {min(elevation):.0f}-{max(elevation):.0f} deg'
        if source is not None and source != name:
            line += f', calibrator {source}'
        if pairing.get(name) is not None:
            line += f', phase calibrator {pairing[name]}'
        if name in unused:
            line += f' ({unused[name]})'
        terminal_print(line)
    longest = max(fields[name]['hours'] for name in roles['targets'])
    for name in roles['targets']:
        if fields[name]['vla_calibrator'] is not None and args['gmrtcal_targets'] is None:
            warn(f"{name} is in the VLA calibrator list, but it is treated as a target because its visits are long "
                 f"({fields[name]['visit_minutes']:.0f} min). If it is the phase calibrator, set --gmrtcal-phasecal")
        if fields[name]['hours'] < SHORT_TARGET_FRACTION * longest:
            warn(f"{name} is treated as a target, but it was observed for only {fields[name]['hours']:.2f} h "
                 f'(the longest target {longest:.2f} h). If it is a calibrator, or not needed, set --gmrtcal-targets')
    with open(outfile, 'w') as fp:
        json.dump(info, fp, indent=1)
    return info
