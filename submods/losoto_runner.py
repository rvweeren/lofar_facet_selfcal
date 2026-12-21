"""
The losoto command, with the fast soltab cache read when the installed LoSoTo lacks it.

LoSoTo before PR #203 (revoltek/losoto) fills the soltab cache (``Soltab.setCache``, used by every
losoto operation) with ``np.copy`` of the HDF5 arrays, which reads them one row (first axis) at a
time. On a chunked, compressed h5parm (``--compress-h5``) every chunk is then decompressed once per
row it spans: on large multi-direction h5parms the read takes hours instead of minutes. The fixed
version reads each array in one call.

:func:`losoto_command` checks once per process, on a small h5parm in a temporary directory, how the
installed LoSoTo fills the cache. If it reads row by row, the command runs this file as a script: it
replaces ``Soltab.setCache`` with the fixed version and then runs the losoto script with the same
arguments. Otherwise, or when the check cannot be made, the command is plain ``losoto``.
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
        ``losoto``, or the Python interpreter with this file when the installed LoSoTo reads the soltab
        cache row by row (see the module docstring). Decided once per process.
    """
    global _command
    if _command is None:
        _command = 'losoto'
        if shutil.which('losoto') and setcache_reads_rowwise():
            _command = shlex.quote(sys.executable) + ' ' + shlex.quote(os.path.abspath(__file__))
            message = ('LoSoTo: the installed version reads solution tables one row at a time (slow on '
                       'compressed h5parm files, fixed in LoSoTo PR #203); facetselfcal runs losoto with '
                       'the fast read (submods/losoto_runner.py)')
            try:
                from submods.runtime_utils import get_logger, terminal_print
                terminal_print(message)
                get_logger().info(message)
            except ImportError:
                print(message, flush=True)
    return _command


def main(argv):
    """Run the losoto script with argv, with the fast Soltab.setCache."""
    import runpy
    from losoto.h5parm import Soltab
    script = shutil.which('losoto')
    if script is None:
        sys.exit('losoto_runner: the losoto command was not found')
    Soltab.setCache = _fast_setcache
    sys.argv = [script] + list(argv)
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    # run as a script: the directory of this file must not shadow the modules losoto imports
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
    main(sys.argv[1:])
