"""Remove casacore table columns without leaving the files of their data managers on disk."""
import os
import re

# a file of data manager N: table.fN, table.fNi (indirect arrays), table.fN_TSM0, ...
_DATAMANAGER_FILE = re.compile(r'table\.f(\d+)(?:\D.*)?')


def removecols(t, columns):
    """
    Remove columns from an open, writable casacore table, and delete the files of the data managers
    that are removed with them.

    casacore removes a data manager together with its last column, but keeps the indirect-array file
    (table.f<N>i) of a StandardStMan or IncrementalStMan that stores arrays without a fixed shape.
    No column refers to that file any more, so without this its disk space stays in use (a column of
    visibilities can take hundreds of GB). Only the files of the data managers removed by this call are
    deleted.

    Parameters
    ----------
    t : casacore.tables.table
        Table opened with readonly=False.
    columns : str or list of str
        Column name(s) to remove.
    """
    columns = [columns] if isinstance(columns, str) else list(columns)
    if not columns:
        return
    before = {dm['SEQNR'] for dm in t.getdminfo().values()}
    t.removecols(columns)
    removed = before - {dm['SEQNR'] for dm in t.getdminfo().values()}
    if not removed:
        return
    t.flush()
    path = t.name()
    if not os.path.isfile(os.path.join(path, 'table.dat')):
        return
    for name in os.listdir(path):
        match = _DATAMANAGER_FILE.fullmatch(name)
        if match and int(match.group(1)) in removed:
            os.remove(os.path.join(path, name))
