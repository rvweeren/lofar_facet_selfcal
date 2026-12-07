"""Dysco compression settings shared by all steps that write Dysco-compressed columns.

The data bitrate is set once per run (facetselfcal --dysco-databitrate) with set_dysco_databitrate.
It is also put in the environment, so that helper scripts started from facetselfcal use it too.
Every DP3 command that writes Dysco gets its options from dp3_dysco_args, and every column that is
created directly with python-casacore as a copy of a Dysco column gets its storage-manager
specification from dysco_dminfo.
"""
import os

# bit counts DP3 / Dysco support for the visibilities
DYSCO_DATABITRATES = (2, 3, 4, 6, 8, 10, 12, 16)
DEFAULT_DYSCO_DATABITRATE = 10  # the DP3 default
ENV_DYSCO_DATABITRATE = 'FACETSELFCAL_DYSCO_DATABITRATE'


def check_dysco_databitrate(bits):
    """Return ``bits`` as int, or raise ValueError if Dysco does not support it."""
    try:
        value = int(str(bits).strip())
    except (TypeError, ValueError):
        value = None
    if value not in DYSCO_DATABITRATES:
        raise ValueError('Dysco data bitrate must be one of %s (got %r)' % (DYSCO_DATABITRATES, bits))
    return value


def set_dysco_databitrate(bits):
    """Set the Dysco data bitrate for this process and the processes it starts."""
    os.environ[ENV_DYSCO_DATABITRATE] = str(check_dysco_databitrate(bits))


def get_dysco_databitrate():
    """The Dysco data bitrate of this run (default 10, as in DP3)."""
    value = os.environ.get(ENV_DYSCO_DATABITRATE)
    if value is None or value == '':
        return DEFAULT_DYSCO_DATABITRATE
    return check_dysco_databitrate(value)


def dp3_dysco_args(weightbitrate=16, prefix='msout'):
    """
    DP3 options for a Dysco-compressed output column, with a trailing space.

    Parameters
    ----------
    weightbitrate : int or None
        Dysco bitrate of the weights; None leaves the DP3 default (12). 0 stores the weights
        uncompressed.
    prefix : str
        Name of the output step (``msout``, or e.g. ``split`` for a DP3 split step).
    """
    args = '%s.storagemanager=dysco %s.storagemanager.databitrate=%d ' % (prefix, prefix, get_dysco_databitrate())
    if weightbitrate is not None:
        args += '%s.storagemanager.weightbitrate=%d ' % (prefix, int(weightbitrate))
    return args


def dysco_dminfo(dminfo):
    """
    Storage-manager info for a new column made as a copy of an existing column (python-casacore).

    If the copied column is stored with Dysco, the data bitrate of this run is used for the new
    column instead of that of the existing column. Other storage managers are returned unchanged.
    """
    if dminfo.get('TYPE') == 'DyscoStMan':
        spec = dict(dminfo.get('SPEC', {}))
        spec['dataBitCount'] = get_dysco_databitrate()
        dminfo = dict(dminfo, SPEC=spec)
    return dminfo
