"""Applied-beam keywords of a Measurement Set data column (LOFAR_APPLIED_BEAM_MODE, LOFAR_APPLIED_BEAM_DIR).

The keywords say which beam has already been applied to the visibilities of a data column, and towards
which direction. DP3 writes them (applybeam, setbeam) for data of any telescope (the LOFAR prefix is
historical) on the column it writes, and copies them from msin.datacolumn to msout.datacolumn. EveryBeam
reads them from the column that WSClean images (DATA in a predict) and then applies the beam relative to
the beam in that direction.

For MeerKAT data the keywords matter with the holography beam (WSClean -beam-model MEERKAT_HOLOGRAPHY):
that beam is a full-Jones beam in the antenna frame and contains the parallactic rotation. Data that are
already corrected for the parallactic angle (the --meerkatcal targets) carry mode Full at the direction
of that correction, so that the rotation is not applied a second time. The polynomial MeerKAT beam
ignores the keywords.
"""

import numpy as np
from casacore.tables import table  # type: ignore

MODE_KEYWORD = 'LOFAR_APPLIED_BEAM_MODE'
DIR_KEYWORD = 'LOFAR_APPLIED_BEAM_DIR'


def direction_record(ra, dec):
    """casacore direction measure record (J2000, radians), the layout DP3 writes for LOFAR_APPLIED_BEAM_DIR."""
    return {'type': 'direction', 'refer': 'J2000',
            'm0': {'unit': 'rad', 'value': float(ra)},
            'm1': {'unit': 'rad', 'value': float(dec)}}


def read_applied_beam(ms, column='DATA'):
    """
    Applied-beam keywords of a data column.

    Parameters
    ----------
    ms : str
        Measurement Set.
    column : str
        Data column.

    Returns
    -------
    dict or None
        ``{'mode': str, 'direction': (ra, dec) in rad or None}``, or None if the column does not exist or
        has no LOFAR_APPLIED_BEAM_MODE keyword.
    """
    with table(str(ms), ack=False) as t:
        if column not in t.colnames():
            return None
        keywords = t.getcolkeywords(column)
    if MODE_KEYWORD not in keywords:
        return None
    direction = None
    record = keywords.get(DIR_KEYWORD)
    if isinstance(record, dict) and 'm0' in record and 'm1' in record:
        direction = (_radians(record['m0']), _radians(record['m1']))
    return {'mode': str(keywords[MODE_KEYWORD]), 'direction': direction}


def _radians(quantity):
    """Value in radians of a casacore quantity record ({'value': ..., 'unit': 'rad' or 'deg'})."""
    value = float(quantity['value'])
    return np.deg2rad(value) if str(quantity.get('unit', 'rad')) == 'deg' else value


def write_applied_beam(ms, column, mode, direction=None):
    """
    Write the applied-beam keywords on a data column.

    Parameters
    ----------
    ms : str
        Measurement Set (opened for writing).
    column : str
        Data column.
    mode : str
        Beam mode as DP3 writes it ('Full', 'None', 'ArrayFactor' or 'Element').
    direction : tuple of float or None
        (ra, dec) in radians (J2000). Needed unless mode is 'None'.
    """
    if direction is None and mode.lower() != 'none':
        raise ValueError('An applied beam of mode ' + mode + ' needs a direction')
    with table(str(ms), ack=False, readonly=False) as t:
        t.putcolkeyword(column, MODE_KEYWORD, mode)
        if direction is not None:
            t.putcolkeyword(column, DIR_KEYWORD, direction_record(*direction))


def field_direction(ms, column='DELAY_DIR'):
    """(ra, dec) in radians of the first FIELD row of ``column`` (PHASE_DIR, DELAY_DIR or REFERENCE_DIR)."""
    with table(str(ms) + '::FIELD', ack=False) as t:
        ra, dec = np.asarray(t.getcol(column)[0]).reshape(-1, 2)[0]
    return float(ra), float(dec)


def separation_arcsec(dir1, dir2):
    """Angular separation in arcsec of two (ra, dec) directions in radians."""
    ra1, dec1 = dir1
    ra2, dec2 = dir2
    dra = ra2 - ra1
    # Vincenty formula: accurate for small and large separations (arccos is not for small ones)
    num = np.hypot(np.cos(dec2) * np.sin(dra),
                   np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(dra))
    den = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(dra)
    return float(np.rad2deg(np.arctan2(num, den)) * 3600.)


def same_applied_beam(kw1, kw2, tolerance_arcsec=1.):
    """Whether two read_applied_beam results describe the same applied beam (mode and direction)."""
    if kw1 is None or kw2 is None:
        return kw1 is None and kw2 is None
    if kw1['mode'].lower() != kw2['mode'].lower():
        return False
    if kw1['mode'].lower() == 'none':
        return True
    if kw1['direction'] is None or kw2['direction'] is None:
        return kw1['direction'] is None and kw2['direction'] is None
    return separation_arcsec(kw1['direction'], kw2['direction']) <= tolerance_arcsec


def sync_applied_beam(ms, column, reference_column='DATA'):
    """
    Give ``column`` the applied-beam keywords of ``reference_column``.

    For data to which facetselfcal applies no beam in DP3 (all telescopes but LOFAR), every data column
    has the beam state of DATA. A column made without DP3, or rewritten by DP3 from a column without the
    keywords (DP3 then sets the mode to None), is corrected here.

    Parameters
    ----------
    ms : str
        Measurement Set.
    column : str
        Column that WSClean images.
    reference_column : str
        Column with the reference keywords.

    Returns
    -------
    bool
        True if the keywords of ``column`` were written.
    """
    if column == reference_column:
        return False
    reference = read_applied_beam(ms, reference_column)
    if reference is None:
        return False
    with table(str(ms), ack=False) as t:
        if column not in t.colnames():
            return False
    if same_applied_beam(read_applied_beam(ms, column), reference):
        return False
    write_applied_beam(ms, column, reference['mode'], reference['direction'])
    return True


def describe_applied_beam(kw):
    """Short text of a read_applied_beam result, for the log."""
    if kw is None:
        return 'no applied-beam keywords'
    if kw['direction'] is None:
        return 'applied beam ' + kw['mode']
    ra, dec = kw['direction']
    return 'applied beam %s at RA %.5f deg, Dec %.5f deg' % (kw['mode'], np.rad2deg(ra) % 360., np.rad2deg(dec))
