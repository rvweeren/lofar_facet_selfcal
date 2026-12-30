"""File names of the calibrated target Measurement Sets of --meerkatcal, --vlacal and --gmrtcal."""
import glob
import os
from datetime import datetime, timedelta

from casacore.tables import table  # type: ignore


def observation_date(ms):
    """Date (UTC) of the first time slot of a Measurement Set, as YYYYMMDD."""
    with table(ms, ack=False) as t:
        start = t.getcell('TIME', 0)
    return f'{datetime(1858, 11, 17) + timedelta(seconds=float(start)):%Y%m%d}'


def target_basename(name, ms, band):
    """
    Name of a target with the date and the band of the observation, for the file names in targets/.

    The MSs of one target from several observations then have different names, so that they can be used together
    in one self-calibration. A run directory with finished MSs of this target without the date keeps that name, so
    that a restart does not make them again. The date is not placed at the end, where the HTML report looks for the
    number of a cycle.

    Parameters
    ----------
    name : str
        Field name, already without characters that are not allowed in file names.
    ms : str
        Input MS with the target. The date is that of its first time slot, the same for all targets in it.
    band : str
        Band, for example UHF, L or band3.

    Returns
    -------
    str
        For example TARGET_20250131_UHF.
    """
    finished = os.path.join('targets', glob.escape(name))
    if any(glob.glob(finished + end) for end in ('.scan*.cal.ms.done', '.cal.ms.done', '_spw[0-9]*.ms.done')):
        return name
    return f'{name}_{observation_date(ms)}_{band}'
