"""
The losoto command, with fast reads and selections of solution tables when the installed LoSoTo lacks them.

LoSoTo before PR #203 (revoltek/losoto) fills the soltab cache (``Soltab.setCache``, used by every
losoto operation) with ``np.copy`` of the HDF5 arrays, which reads them one row (first axis) at a
time. On a chunked, compressed h5parm (``--compress-h5``) every chunk is then decompressed once per
row it spans: on large multi-direction h5parms the read takes hours instead of minutes. The fixed
version reads each array in one call.

LoSoTo selects from the cache with ``Soltab._applyAdvSelection``. With an index list on two or more
axes (one direction, one polarization and one antenna, as for each panel of a plot) it first copies
the table with only the first of these lists applied, so every panel copies all directions and
polarizations. The time of the plots of a merged full-Jones h5parm then grows with the square of the
number of directions. :func:`_fast_selection` copies only the selected values.

:func:`losoto_command` checks once per process, on small test data, whether the installed LoSoTo
fills the cache row by row or copies more than it selects. If so, the command runs this file as a
script: it replaces the slow methods and then runs the losoto script with the same arguments.
Otherwise, or when the checks cannot be made, the command is plain ``losoto``.
"""

import os
import shlex
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROBE_ROWS = 64
_command = None


def _fast_setcache(self, val, weight):
    """Soltab.setCache of LoSoTo PR #203: read an HDF5 array in one call, not one row at a time."""
    import numpy as np
    import tables
    self.cacheVal = val.read() if isinstance(val, tables.Array) else np.copy(val)
    self.cacheWeight = weight.read() if isinstance(weight, tables.Array) else np.copy(weight)


def _is_index(value):
    """Whether value is an integer index (not a boolean mask value)."""
    import numbers
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _fast_selection(original):
    """
    Soltab._applyAdvSelection that copies only the selected values of a cached (numpy) table.

    Parameters
    ----------
    original : callable
        The method of the installed LoSoTo, used for every other case: HDF5 arrays, at most one index
        list, and selections that are not slices and lists of indices.

    Returns
    -------
    callable
        The replacement method. Like the original it returns a new array, not a view of the cache:
        LoSoTo operations change the returned values in place.
    """
    def _applyAdvSelection(self, data, selection, ignoreSelection=False):
        import numpy as np
        lists = [axis for axis, sel in enumerate(selection) if type(sel) is list]
        if type(data) is not np.ndarray or len(lists) < 2 or len(selection) != data.ndim \
                or not all(type(sel) in (list, slice) for sel in selection) \
                or not all(_is_index(i) and 0 <= i < data.shape[axis]
                           for axis in lists for i in selection[axis]):
            return original(self, data, selection, ignoreSelection)
        # single indices as slices of length one: a view, nothing is copied
        view = data[tuple(slice(sel[0], sel[0] + 1) if type(sel) is list and len(sel) == 1
                          else slice(None) if type(sel) is list else sel for sel in selection)]
        # the longer lists one axis at a time, the one that keeps the smallest fraction first
        longer = sorted((axis for axis in lists if len(selection[axis]) != 1),
                        key=lambda axis: len(selection[axis]) / data.shape[axis])
        for axis in longer:
            view = np.take(view, np.asarray(selection[axis], dtype=int), axis=axis)
        return view if longer else np.array(view)
    return _applyAdvSelection


def selection_copies_other_axes():
    """
    Whether the installed LoSoTo copies more of a cached table than it selects.

    Returns
    -------
    bool or None
        True when Soltab._applyAdvSelection with one index on two axes also copies the other indices
        of the second axis, False when it copies only the selected values, None when the check failed.
    """
    import tracemalloc
    from types import SimpleNamespace
    try:
        import numpy as np
        from losoto.h5parm import Soltab
        data = np.zeros((8, 2, 8192))
        soltab = SimpleNamespace(getAxesNames=lambda: ['time', 'ant', 'dir'],
                                 getAxisLen=lambda axis, ignoreSelection=False: 8)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            Soltab._applyAdvSelection(soltab, data, [slice(None), [1], [3]])
            copied = tracemalloc.get_traced_memory()[1] - before
        finally:
            if not was_tracing:
                tracemalloc.stop()
    except Exception:  # noqa: BLE001 - the check must never stop a run
        return None
    return copied > data.nbytes // 4  # the slow version copies half of the data, the selection is 64 bytes


def setcache_reads_rowwise():
    """
    Whether the installed LoSoTo fills the soltab cache one row at a time.

    Returns
    -------
    bool or None
        True when Soltab.setCache reads the arrays row by row (LoSoTo without PR #203), False when it
        reads them in one call, None when the check failed.
    """
    import tempfile
    try:
        import numpy as np
        import tables
        from losoto.h5parm import h5parm
    except Exception:  # noqa: BLE001 - no LoSoTo: nothing to check
        return None
    # np.copy of a tables.Array iterates over its rows (__next__); count the per-row reads
    calls = [0]
    originals = {name: getattr(tables.Array, name) for name in ('__next__', '__getitem__')}

    def counting(name):
        def method(self, *args):
            calls[0] += 1
            return originals[name](self, *args)
        return method

    try:
        with tempfile.TemporaryDirectory(prefix='losoto_probe_') as tmp:
            h5 = h5parm(os.path.join(tmp, 'probe.h5'), readonly=False)
            try:
                solset = h5.makeSolset('sol000')
                solset.makeSoltab('phase', 'phase000', axesNames=['time', 'ant'],
                                  axesVals=[np.arange(float(_PROBE_ROWS)), np.array(['a', 'b'])],
                                  vals=np.zeros((_PROBE_ROWS, 2)), weights=np.ones((_PROBE_ROWS, 2)))
                soltab = solset.getSoltab('phase000')
                for name in originals:
                    setattr(tables.Array, name, counting(name))
                try:
                    soltab.setCache(soltab.obj.val, soltab.obj.weight)
                finally:
                    for name, method in originals.items():
                        setattr(tables.Array, name, method)
            finally:
                h5.close()
    except Exception:  # noqa: BLE001 - the check must never stop a run
        return None
    return calls[0] >= _PROBE_ROWS


def losoto_command():
    """
    The command that runs losoto (to be followed by the h5parm and the parset).

    Returns
    -------
    str
        ``losoto``, or the Python interpreter with this file when the installed LoSoTo reads or selects
        from the soltab cache slowly (see the module docstring). Decided once per process.
    """
    global _command
    if _command is None:
        _command = 'losoto'
        slow = []
        if shutil.which('losoto'):
            if setcache_reads_rowwise():
                slow.append('reads solution tables one row at a time (fixed in LoSoTo PR #203)')
            if selection_copies_other_axes():
                slow.append('copies all directions and polarizations for each plot panel')
        if slow:
            _command = shlex.quote(sys.executable) + ' ' + shlex.quote(os.path.abspath(__file__))
            message = ('LoSoTo: the installed version ' + ' and '.join(slow) + ', which is slow for large '
                       'h5parm files; facetselfcal runs losoto with faster versions of these functions '
                       '(submods/losoto_runner.py)')
            try:
                from submods.runtime_utils import get_logger, terminal_print
                terminal_print(message)
                get_logger().info(message)
            except ImportError:
                print(message, flush=True)
    return _command


def main(argv):
    """Run the losoto script with argv, with the fast Soltab.setCache and Soltab._applyAdvSelection."""
    import runpy
    from losoto.h5parm import Soltab
    script = shutil.which('losoto')
    if script is None:
        sys.exit('losoto_runner: the losoto command was not found')
    Soltab.setCache = _fast_setcache
    if selection_copies_other_axes():
        Soltab._applyAdvSelection = _fast_selection(Soltab._applyAdvSelection)
    sys.argv = [script] + list(argv)
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    # run as a script: the directory of this file must not shadow the modules losoto imports
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
    main(sys.argv[1:])
