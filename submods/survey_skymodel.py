"""Starting sky model from the component catalogues of LoTSS DR3 (144 MHz) and RACS-low DR1 (888 MHz)."""
import csv
import io
import time
import urllib.parse
import urllib.request

import numpy as np
from astropy.coordinates import SkyCoord

from submods.runtime_utils import get_logger, terminal_print

LOTSS_FREQ, RACS_FREQ = 144e6, 887.5e6
LOTSS_TAP = 'https://vo.astron.nl/tap/sync'
RACS_TAP = 'https://casda.csiro.au/casda_vo_tools/tap/sync'
LOTSS_TABLES = ['lotss_dr3.main_gausses']
RACS_TABLES = ['AS110.racs_dr1_gaussians_galacticcut_v2021_08_v02',
               'AS110.racs_dr1_gaussians_galacticregion_v2021_08_v02']
RACS_DEC = (-81., 31.)  # no need to ask for RACS outside this range (deg)
LOTSS_DEC = -5.
SPECTRAL_INDEX = -0.75  # of a component that is in one survey only
SPECTRAL_INDEX_RANGE = (-2., 1.)
MATCH = 20. / 3600.  # deg, about the resolution of RACS
MIN_RACS_ONLY = 5e-3  # Jy, limit for RACS sources without counterpart where LoTSS has coverage
MIN_FLUX = 1e-3  # Jy, faintest component of the model (apparent flux density)
MAX_COMPONENTS = 1500
MIN_BEAM = 0.05  # no components where the primary beam is below this
MAX_MISSING = 0.03  # largest part of the field, weighted with the primary beam, without components
NEARBY, GRID = 0.15, 0.1  # deg, for the check of the coverage


def query(url, tables, ra, dec, radius, tries=3, timeout=90):
    """
    Rows of catalogue tables in a circle, from a TAP server.

    Parameters
    ----------
    url : str
        TAP sync address.
    tables : list of str
        Tables, queried one after the other.
    ra, dec, radius : float
        Circle (deg).

    Returns
    -------
    list of dict
        Rows (strings per column).
    """
    rows = []
    for name in tables:
        data = urllib.parse.urlencode(dict(
            REQUEST='doQuery', LANG='ADQL', FORMAT='csv', MAXREC=500000,
            QUERY=f"SELECT TOP 500000 * FROM {name} WHERE 1=CONTAINS(POINT('ICRS',ra,dec),"
                  f"CIRCLE('ICRS',{ra:.6f},{dec:.6f},{radius:.4f}))")).encode()
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(url, data=data, timeout=timeout) as reply:
                    text = reply.read().decode('utf-8', 'replace')
                if text.lstrip().startswith('<'):  # an error message instead of a table
                    raise OSError(f'{url}: no table in the answer')
                break
            except (OSError, ValueError):
                if attempt == tries - 1:
                    raise
                time.sleep(5)
        rows += csv.DictReader(io.StringIO(text))
    return rows


def _columns(rows, **names):
    def number(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return 0.
    return {new: np.array([number(row[old]) for row in rows], dtype=float) for new, old in names.items()}


def read_lotss(rows):
    """Components of LoTSS: ra, dec (deg), flux (Jy), major, minor (arcsec, deconvolved) and pa (deg)."""
    cat = _columns(rows, ra='ra', dec='dec', flux='total_flux', major='dc_maj', minor='dc_min', pa='dc_pa')
    cat['flux'] *= 1e-3
    return cat


def read_racs(rows):
    """Components of RACS as read_lotss, with the number of the source they belong to."""
    cat = _columns(rows, ra='ra', dec='dec', flux='total_flux_gaussian', major='dc_maj', minor='dc_min', pa='dc_pa')
    cat['flux'] *= 1e-3
    cat['source'] = np.unique([row['source_id'] for row in rows], return_inverse=True)[1]
    return cat


def _coord(cat):
    return SkyCoord(cat['ra'], cat['dec'], unit='deg')


def combine(lotss, racs):
    """
    One list of components, with the positions, shapes and flux densities of LoTSS where it has sources.

    The spectral index of a LoTSS component comes from the RACS source within MATCH: all LoTSS components of that
    source together against its flux density in RACS. RACS sources without LoTSS component are added, shifted by
    the median position difference between the surveys.

    Returns
    -------
    dict
        ra, dec (deg), flux (Jy) at the frequency freq (Hz), index, major, minor (arcsec), pa (deg), and the counts
        matched and racs_only.
    """
    nlotss, nracs = len(lotss['ra']), len(racs['ra'])
    index = np.full(nlotss, SPECTRAL_INDEX)
    matched = np.zeros(nlotss, dtype=bool)
    add = np.ones(nracs, dtype=bool)
    shift = np.zeros(2)
    if nlotss and nracs:
        near, distance, _ = _coord(lotss).match_to_catalog_sky(_coord(racs))
        matched = distance.deg < MATCH
        number = racs['source'].max() + 1
        source = racs['source'][near]
        low = np.bincount(source[matched], weights=lotss['flux'][matched], minlength=number)
        high = np.bincount(racs['source'], weights=racs['flux'], minlength=number)
        use = (low > 0) & (high > 0)
        alpha = np.full(number, SPECTRAL_INDEX)
        alpha[use] = np.clip(np.log(high[use] / low[use]) / np.log(RACS_FREQ / LOTSS_FREQ), *SPECTRAL_INDEX_RANGE)
        index[matched] = alpha[source[matched]]
        # not in the wide surroundings of a LoTSS component either: a lobe with another position in RACS
        nearest = _coord(racs).match_to_catalog_sky(_coord(lotss))[1].deg
        with_lotss = np.bincount(racs['source'], weights=nearest < 3 * MATCH, minlength=number) > 0
        add = ~with_lotss[racs['source']] & ((high[racs['source']] > MIN_RACS_ONLY) | ~_is_covered(_coord(racs), lotss))
        if matched.sum() >= 20:
            dra = (lotss['ra'] - racs['ra'][near] + 180.) % 360. - 180.
            shift = np.array([np.median(dra[matched]), np.median((lotss['dec'] - racs['dec'][near])[matched])])
    out = {k: np.concatenate([lotss[k], racs[k][add]]) for k in ('flux', 'major', 'minor', 'pa')}
    out['ra'] = np.concatenate([lotss['ra'], racs['ra'][add] + shift[0]]) % 360.
    out['dec'] = np.concatenate([lotss['dec'], racs['dec'][add] + shift[1]])
    out['index'] = np.concatenate([index, np.full(add.sum(), SPECTRAL_INDEX)])
    out['freq'] = np.concatenate([np.full(nlotss, LOTSS_FREQ), np.full(add.sum(), RACS_FREQ)])
    return dict(out, matched=int(matched.sum()), racs_only=int(add.sum()))


def _is_covered(points, cat):
    """Whether there is a component of cat within NEARBY of each point: both surveys have several there."""
    if not len(cat['ra']):
        return np.zeros(len(points), dtype=bool)
    return points.match_to_catalog_sky(_coord(cat))[1].deg < NEARBY


def missing_coverage(cat, ra, dec, radius, weight=None):
    """
    Fraction of the field without components, from a grid of points over the whole model.

    A part of the field outside the surveys gives a model that is incomplete on one side.

    Parameters
    ----------
    cat : dict
        Components (ra and dec in deg).
    ra, dec, radius : float
        Field (deg).
    weight : callable or None, optional
        Weight of a point from its distance to the centre (deg), such as the primary beam. Default None (equal).

    Returns
    -------
    float
        Weighted fraction of the points without components nearby.
    """
    steps = np.linspace(-radius, radius, 2 * max(4, int(np.ceil(radius / GRID))) + 1)
    x, y = (v.ravel() for v in np.meshgrid(steps, steps))
    inside = np.hypot(x, y) <= radius
    x, y = x[inside], y[inside]
    grid = SkyCoord(ra, dec, unit='deg').spherical_offsets_by(x * _deg(), y * _deg())
    weights = np.ones(len(x)) if weight is None else np.asarray(weight(np.hypot(x, y)), dtype=float)
    return float(np.sum(weights[~_is_covered(grid, cat)]) / np.sum(weights))


def _deg():
    from astropy import units
    return units.deg


def apparent(cat, ra, dec, freq, bandwidth, beam=None):
    """
    Components as the telescope sees them: flux density at freq times the primary beam, brightest first.

    Parameters
    ----------
    cat : dict
        Result of combine.
    ra, dec : float
        Pointing centre (deg).
    freq, bandwidth : float
        Central frequency and bandwidth (Hz).
    beam : callable or None
        Primary beam (power, 1 in the centre) from the distance to the centre (deg) and the frequency (Hz). None:
        the flux densities are not changed.

    Returns
    -------
    dict
        As cat, with flux and index at freq.
    """
    out = {k: v.copy() for k, v in cat.items() if isinstance(v, np.ndarray)}
    out['flux'] *= (freq / out['freq'])**out['index']
    out['freq'][:] = freq
    keep = out['flux'] > 0
    if beam is not None:
        distance = _coord(out).separation(SkyCoord(ra, dec, unit='deg')).deg
        middle = beam(distance, freq)
        keep &= middle >= MIN_BEAM
        f1, f2 = freq - bandwidth / 4, freq + bandwidth / 4
        if f2 > f1:  # the beam is smaller at high frequencies
            low, high = (np.maximum(beam(distance, f), MIN_BEAM / 5) for f in (f1, f2))
            out['index'] += np.log(high / low) / np.log(f2 / f1)
        out['flux'] *= middle
    keep &= out['flux'] >= MIN_FLUX
    order = np.argsort(-out['flux'], kind='stable')
    order = order[keep[order]][:MAX_COMPONENTS]
    return {k: v[order] for k, v in out.items()}


def write_model(cat, path):
    """Write the components as one patch in the BBS format of DP3."""
    position = _coord(cat)
    ras = position.ra.to_string(unit='hourangle', sep=':', precision=4)
    decs = position.dec.to_string(unit='deg', sep='.', precision=3, alwayssign=True)
    ras, decs = np.atleast_1d(ras), np.atleast_1d(decs)
    with open(path, 'w') as f:
        # DP3 only accepts a spectral index if the header has a default for the reference frequency
        f.write(f"FORMAT = Name, Type, Patch, Ra, Dec, I, Q, U, V, ReferenceFrequency='{cat['freq'][0]:.1f}', "
                "SpectralIndex='[0.0]', MajorAxis, MinorAxis, Orientation\n\n")
        f.write(f' , , pointing, {ras[0]}, {decs[0]}\n')
        for i in range(len(ras)):
            gaussian = cat['major'][i] > 0
            shape = [cat['major'][i], cat['minor'][i], cat['pa'][i]] if gaussian else [0., 0., 0.]
            f.write(f"s{i}, {'GAUSSIAN' if gaussian else 'POINT'}, pointing, {ras[i]}, {decs[i]}, {cat['flux'][i]:.6f}, "
                    f"0.0, 0.0, 0.0, {cat['freq'][i]:.1f}, [{cat['index'][i]:.3f}], "
                    + ', '.join(f'{v:.2f}' for v in shape) + '\n')


def model_radius(radius, freq, beam):
    """Radius (deg) of the model: not beyond where the primary beam falls below MIN_BEAM."""
    if beam is None:
        return radius
    r = np.arange(0., radius, 0.02)
    low = beam(r, freq) < MIN_BEAM
    return float(r[low][0]) if low.any() else radius


def survey_skymodel(ra, dec, freq, bandwidth, radius, path, beam=None):
    """
    Download the catalogues around a pointing centre and write a starting model.

    Parameters
    ----------
    ra, dec : float
        Pointing centre (deg).
    freq, bandwidth : float
        Central frequency and bandwidth (Hz).
    radius : float
        Radius of the model (deg).
    path : str
        Output sky model.
    beam : callable or None, optional
        See apparent.

    Returns
    -------
    bool
        False if the surveys do not cover the field, or cannot be reached: nothing is written then.
    """
    radius = model_radius(radius, freq, beam)
    rows = {}
    for name, url, tables, wanted in (('LoTSS DR3', LOTSS_TAP, LOTSS_TABLES, dec + radius > LOTSS_DEC),
                                      ('RACS-low DR1', RACS_TAP, RACS_TABLES,
                                       RACS_DEC[0] - radius < dec < RACS_DEC[1] + radius)):
        rows[name] = []
        if not wanted:
            continue
        try:
            rows[name] = query(url, tables, ra, dec, radius)
        except (OSError, ValueError) as error:
            message = f'WARNING: --startfromsurveys: {name} cannot be downloaded ({error})'
            terminal_print(message)
            get_logger().warning(message)
    lotss, racs = read_lotss(rows['LoTSS DR3']), read_racs(rows['RACS-low DR1'])
    cat = combine(lotss, racs)
    missing = missing_coverage(cat, ra, dec, radius, None if beam is None else lambda r: beam(r, freq))
    if missing > MAX_MISSING:
        message = (f'--startfromsurveys: LoTSS DR3 and RACS-low DR1 have no sources in {100 * missing:.0f}% of the field'
                   f'{" (weighted with the primary beam)" if beam is not None else ""}: they are not used')
        terminal_print(message)
        get_logger().warning(message)
        return False
    model = apparent(cat, ra, dec, freq, bandwidth, beam)
    if not len(model['ra']):
        terminal_print('--startfromsurveys: there are no sources bright enough for a starting model')
        return False
    write_model(model, path)
    message = (f'--startfromsurveys: {path} has {len(model["ra"])} components, {model["flux"].sum():.2f} Jy '
               f'{"apparent " if beam is not None else ""}at {freq / 1e6:.0f} MHz within {radius:.1f} deg (LoTSS DR3: '
               f'{len(lotss["ra"])} components, {cat["matched"]} of them with a spectral index from RACS-low DR1; only '
               f'in RACS: {cat["racs_only"]})')
    terminal_print(message)
    get_logger().info(message)
    return True
