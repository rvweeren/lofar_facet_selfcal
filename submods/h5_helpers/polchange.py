# Standard library imports
import sys
import math
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import psutil

# Third-party imports
import numpy as np
from numpy import (ones, complex128, array, exp, finfo, abs, memmap, ndarray)
from losoto.h5parm import h5parm
from losoto.lib_operations import reorderAxes
import tables

try:
    from .resources import available_cpus
except ImportError:
    from resources import available_cpus

lin2circ_math = r"""
Convert linear polarization to circular polarization
-----------------------------
RR = XX - iXY + iYX + YY
RL = XX + iXY + iYX - YY
LR = XX - iXY - iYX - YY
LL = XX + iXY - iYX + YY
-----------------------------
"""

circ2lin_math = r"""
Convert circular polarization to linear polarization
-----------------------------
XX = RR + RL + LR + LL
XY = iRR - iRL + iLR - iLL
YX = -iRR - iRL + iLR + iLL
YY = RR - RL - LR + LL
-----------------------------
"""

# converted gains with an absolute value below this are set to 0 (rounding errors)
ZERO_THRESHOLD = 10 * finfo(float).eps

# Arrays are processed as (rows, polarisations): in tiles of TILE_ROWS rows (small enough to stay in the
# CPU cache, so temporaries are cheap), spread over threads (numpy releases the GIL); arrays with fewer
# elements than PARALLEL_MIN_SIZE are done in one thread. Output is written in blocks of about
# WRITE_BLOCK_BYTES per array, by one writer thread while the next block is computed.
TILE_ROWS = 4096
PARALLEL_MIN_SIZE = 1_000_000
WRITE_BLOCK_BYTES = 32 * 1024 ** 2


_pool = {'executor': None, 'size': 0}


def _nthreads():
    return available_cpus()


def _executor(nthreads):
    """The shared thread pool (created once, recreated when the number of threads changes)."""
    if _pool['executor'] is None or _pool['size'] != nthreads:
        if _pool['executor'] is not None:
            _pool['executor'].shutdown(wait=True)
        _pool['executor'], _pool['size'] = ThreadPoolExecutor(nthreads), nthreads
    return _pool['executor']


def _run_rows(nrows, func, size=None):
    """
    Call func(slice) for tiles of rows [0, nrows), in parallel when the work (size elements) is large
    enough. Every thread gets a few contiguous ranges of tiles.
    """
    tiles = [slice(start, min(start + TILE_ROWS, nrows)) for start in range(0, nrows, TILE_ROWS)]
    nthreads = min(_nthreads(), len(tiles))
    if nthreads <= 1 or (size if size is not None else nrows) < PARALLEL_MIN_SIZE:
        for tile in tiles:
            func(tile)
        return

    def run(group):
        for tile in group:
            func(tile)

    ngroups = min(len(tiles), 4 * nthreads)
    edges = np.linspace(0, len(tiles), ngroups + 1).astype(int)
    groups = [tiles[a:b] for a, b in zip(edges[:-1], edges[1:]) if b > a]
    list(_executor(_nthreads()).map(run, groups))


class _Inline:
    """Stands in for a one-thread executor: runs the function at once (for small files threads cost more)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @staticmethod
    def submit(func, *args):
        future = Future()
        try:
            future.set_result(func(*args))
        except BaseException as error:
            future.set_exception(error)
        return future


def _background(size):
    """A one-thread executor for I/O next to the computation, or _Inline for small arrays."""
    return ThreadPoolExecutor(1) if size >= PARALLEL_MIN_SIZE and _nthreads() > 1 else _Inline()


def _as_rows(values, npol):
    """values as a C-contiguous (rows, npol) array (a view if it already is contiguous)."""
    return np.ascontiguousarray(values).reshape(-1, npol)


def _lin2circ_tile(G, G_new):
    """G_new = lin2circ(G) for a tile (before the scaling by 1/2 and the zeroing of rounding errors)."""
    G_new[..., 0] = (G[..., 0] + G[..., -1])
    G_new[..., 1] = (G[..., 0] - G[..., -1])
    G_new[..., 2] = (G[..., 0] - G[..., -1])
    G_new[..., 3] = (G[..., 0] + G[..., -1])

    if G.shape[-1] == 4:
        G_new[..., 0] += 1j * (G[..., 2] - G[..., 1])
        G_new[..., 1] += 1j * (G[..., 2] + G[..., 1])
        G_new[..., 2] -= 1j * (G[..., 2] + G[..., 1])
        G_new[..., 3] += 1j * (G[..., 1] - G[..., 2])


def _circ2lin_tile(G, G_new):
    """G_new = circ2lin(G) for a tile (before the scaling by 1/2 and the zeroing of rounding errors)."""
    G_new[..., 0] = (G[..., 0] + G[..., -1])
    G_new[..., 1] = 1j * (G[..., 0] - G[..., -1])
    G_new[..., 2] = 1j * (G[..., -1] - G[..., 0])
    G_new[..., 3] = (G[..., 0] + G[..., -1])

    if G.shape[-1] == 4:
        G_new[..., 0] += (G[..., 2] + G[..., 1])
        G_new[..., 1] += 1j * (G[..., 2] - G[..., 1])
        G_new[..., 2] += 1j * (G[..., 2] - G[..., 1])
        G_new[..., 3] -= (G[..., 1] + G[..., 2])


def _convert(G, tile_function):
    """Convert the gains G (..., 2 or 4 polarisations) to 4 polarisations, in parallel tiles."""
    MEM_AVAIL = psutil.virtual_memory().available * 0.95
    G_SHAPE = G.shape[0:-1] + (4,)
    # Total memory required in bytes.
    MEM_NEEDED = math.prod(G_SHAPE) * 16

    # Performance hit for small H5parms, so prefer to stay in RAM.
    if MEM_NEEDED < MEM_AVAIL:
        G_new = np.empty(G_SHAPE, dtype=complex128)
    else:
        print("H5parm too large for in-memory conversion. Using memory-mapped approach.")
        G_new = memmap("tempG_new.dat", dtype=complex128, mode="w+", shape=G_SHAPE)

    G_rows, new_rows = _as_rows(G, G.shape[-1]), G_new.reshape(-1, 4)

    def convert_tile(tile):
        new = new_rows[tile]
        tile_function(G_rows[tile], new)
        new /= 2
        new[abs(new) < ZERO_THRESHOLD] = 0

    _run_rows(new_rows.shape[0], convert_tile, G_new.size)
    return G_new


def overwrite_table(T, solset, table, values, title=None):
    """
    Create table for given solset, opened with the package tables.
    Best to use for antenna or source table.

    :param T: Table opeend with tables
    :param solset: solution set of the table (f.ex. sol000)
    :param table: table name (f.ex. antenna or source)
    :param values: new values
    :param title: title of new table
    """

    # Check if the file is opened with 'tables'
    try:
        T.root
    except AttributeError:
        sys.exit('ERROR: Given table is not opened with the "tables" package (https://pypi.org/project/tables/).')

    # Warning if solset does not follow the usual naming convention
    if not solset.startswith('sol'):
        print('WARNING: Solution set name should start with "sol".')

    # Get the solution set and remove the existing table
    ss = T.root._f_get_child(solset)
    if hasattr(ss, table):
        ss._f_get_child(table)._f_remove()

    # Handle specific cases for source and antenna tables
    if table == 'source':
        values = array(values, dtype=[('name', 'S128'), ('dir', '<f4', (2,))])
        title = title or 'Source names and directions'
    elif table == 'antenna':
        values = array(values, dtype=[('name', 'S16'), ('position', '<f4', (3,))])
        title = title or 'Antenna names and positions'
    else:
        # Ensure 'values' is a valid numpy array
        if not isinstance(values, ndarray):
            values = array(values)

    # Create the new table
    T.create_table(ss, table, values, title=title)

    return


class PolChange:
    """
    This Python class helps to convert polarization from linear to circular or vice versa.
    """

    def __init__(self, h5_in, h5_out):
        """
        :param h5_in: h5 input name
        :param h5_out: h5 output name
        """

        self.h5in_name = h5_in
        self.h5out_name = h5_out
        self.h5_in = h5parm(h5_in, readonly=True)
        self.h5_out = h5parm(h5_out, readonly=False)
        self.axes_names = ['time', 'freq', 'ant', 'dir', 'pol']
        self.G = array([])
        self._G_is_template = False

    @staticmethod
    def lin2circ(G):
        """
        Convert linear polarization to circular polarization

        RR = XX - iXY + iYX + YY
        RL = XX + iXY + iYX - YY
        LR = XX - iXY - iYX - YY
        LL = XX + iXY - iYX + YY

        :param G: Linear polarized Gain

        :return: Circular polarized Gain
        """

        return _convert(G, _lin2circ_tile)

    @staticmethod
    def circ2lin(G):
        """
        Convert circular polarization to linear polarization

        XX = RR + RL + LR + LL
        XY = iRR - iRL + iLR - iLL
        YX = -iRR - iRL + iLR + iLL
        YY = RR - RL - LR + LL

        :param G: Circular polarized Gain

        :return: linear polarized Gain
        """

        return _convert(G, _circ2lin_tile)

    @staticmethod
    def add_polarization(values, dim_pol):
        """
        Add extra polarization if there is no polarization

        :param values: values which need to get a polarization
        :param dim_pol: number of dimensions

        :return: input values with extra polarization axis
        """

        values_new = np.empty(values.shape + (dim_pol,))
        values_new[...] = values[..., None]

        return values_new

    def _values(self, solutiontable, weight=False):
        """Values (or weights) of a solution table with the axes ordered as self.axes_names."""
        axes = solutiontable.getAxesNames()
        values = solutiontable.getValues(weight=weight, retAxesVals=False)
        return reorderAxes(values, axes, self.axes_names if 'pol' in axes else self.axes_names[0:-1])

    def create_template(self, soltab):
        """
        Make template of the gains with only ones

        :param soltab: solution table (phase, amplitude)
        """

        self.G, self.axes_vals = array([]), OrderedDict()
        self._G_is_template = False
        for ss in self.h5_in.getSolsetNames():
            for st in self.h5_in.getSolset(ss).getSoltabNames():
                solutiontable = self.h5_in.getSolset(ss).getSoltab(st)
                if soltab in st:
                    try:
                        # the shape of the values ordered as self.axes_names (without reading them)
                        axes = solutiontable.getAxesNames()
                        names = self.axes_names if 'pol' in axes else self.axes_names[0:-1]
                        if len(names) != len(axes):
                            raise ValueError(axes)
                        shape = tuple(solutiontable.getAxisLen(name) for name in names)
                        if 'pol' not in axes:
                            shape += (2,)
                        # all ones (read-only: create_new_gain_table makes the gains from it)
                        self.G = np.broadcast_to(complex128(1), shape)
                        self._G_is_template = True
                    except:
                        sys.exit(f'ERROR: Received {solutiontable.getAxesNames()}, '
                                 f'but expect at least [time, freq, ant, dir] or [time, freq, ant, dir, pol]')

                    self.axes_vals = {'time': solutiontable.getAxisValues('time'),
                                      'freq': solutiontable.getAxisValues('freq'),
                                      'ant': solutiontable.getAxisValues('ant'),
                                      'dir': solutiontable.getAxisValues('dir'),
                                      'pol': ['XX', 'XY', 'YX', 'YY']}
                    break

        print(f'Value shape {soltab} before --> {self.G.shape}')

        return self

    def add_tec(self, solutiontable):
        """
        Add TEC

        :param solutiontable: the solution table for the TEC
        """

        tec_axes_names = [ax for ax in self.axes_names if solutiontable.getAxesNames()]
        tec = reorderAxes(solutiontable.getValues()[0], solutiontable.getAxesNames(), tec_axes_names)
        if 'freq' in solutiontable.getAxesNames():
            axes_vals_tec = {'time': solutiontable.getAxisValues('time'),
                             'freq': solutiontable.getAxisValues('freq'),
                             'ant': solutiontable.getAxisValues('ant'),
                             'dir': solutiontable.getAxisValues('dir')}
        else:
            axes_vals_tec = {'dir': solutiontable.getAxisValues('dir'),
                             'ant': solutiontable.getAxisValues('ant'),
                             'time': solutiontable.getAxisValues('time')}
        if 'pol' in solutiontable.getAxesNames():
            if tec.shape[-1] == 2:
                axes_vals_tec.update({'pol': ['XX', 'YY']})
            elif tec.shape[-1] == 4:
                axes_vals_tec.update({'pol': ['XX', 'XY', 'YX', 'YY']})
        axes_vals_tec = [v[1] for v in
                         sorted(axes_vals_tec.items(), key=lambda pair: self.axes_names.index(pair[0]))]
        self.solsetout.makeSoltab('tec', axesNames=tec_axes_names, axesVals=axes_vals_tec, vals=tec,
                                  weights=ones(tec.shape))

        return self

    def _multiply_gains(self, values, to_gain):
        """self.G *= to_gain(values), with values per polarisation, or the same for all (no polarisation axis)."""
        G = self.G
        if self._G_is_template:  # first table: start from ones, written in parallel
            G = np.empty(self.G.shape, dtype=complex128)
        npol = G.shape[-1]
        same_shape = values.shape == G.shape or values.shape + (npol,) == G.shape
        if not same_shape or not G.flags.c_contiguous:  # other broadcasting: let numpy do it
            if self._G_is_template:
                G[...] = 1
            G *= to_gain(values if values.shape == G.shape else self.add_polarization(values, npol))
        else:
            G_rows = G.reshape(-1, npol)
            per_pol = values.shape == G.shape
            # (without polarisation axis: as float64, as add_polarization gives)
            value_rows = _as_rows(values, npol) if per_pol else \
                np.ascontiguousarray(values, dtype=np.float64).reshape(-1, 1)
            start_from_ones = self._G_is_template

            def multiply(tile):
                gains = G_rows[tile]
                if start_from_ones:
                    gains[...] = 1
                gains *= to_gain(value_rows[tile])

            _run_rows(G_rows.shape[0], multiply, G.size)
        self.G, self._G_is_template = G, False

    def _make_soltab(self, soltype, axes_vals, shape):
        """
        Create an (empty) solution table in self.solsetout as losoto's makeSoltab does; returns the val and
        weight arrays, to be filled.
        """
        H = self.solsetout.obj._v_file
        soltab_name = self.solsetout._fisrtAvailSoltabName(soltype)
        path = f'/{self.solsetout.name}/{soltab_name}'
        soltab = H.create_group(f'/{self.solsetout.name}', soltab_name, title=soltype)
        soltab._v_attrs['parmdb_type'] = ''
        for axis_name, axis_vals in zip(self.axes_names, axes_vals):
            H.create_array(path, axis_name, obj=np.array(axis_vals))
        val = H.create_array(path, 'val', atom=tables.Float64Atom(), shape=shape)
        weight = H.create_array(path, 'weight', atom=tables.FloatAtom(), shape=shape)
        axes = ','.join(self.axes_names).encode()
        val.attrs['AXES'] = axes
        weight.attrs['AXES'] = axes
        return val, weight

    def _write_converted(self, tile_function, weights):
        """
        Convert self.G and write the phase and amplitude solution tables with the given weights, block by
        block (a writer thread writes one block while the next one is computed).
        """
        G = self.G if self.G.flags.c_contiguous else np.ascontiguousarray(self.G)
        out_shape = G.shape[0:-1] + (4,)
        npol = G.shape[-1]
        G_rows = _as_rows(G, npol)

        # weights per output value (upsampled as before: the same for all polarisations), or None if the
        # weights already have the output shape
        if weights.shape == out_shape:
            weight_rows = None
        elif weights.ndim in (4, 5):
            weight_rows = np.ascontiguousarray(weights[..., 0] if weights.ndim == 5 else weights).reshape(-1, 1)
        else:
            weight_rows = np.ones((math.prod(out_shape[0:-1]), 1))

        phase_val, phase_weight = self._make_soltab('phase', self.axes_vals, out_shape)
        amplitude_val, amplitude_weight = self._make_soltab('amplitude', self.axes_vals, out_shape)

        # blocks along the first axis (whole rows of the output in C order)
        rows_per_step = math.prod(out_shape[1:-1])
        steps_per_block = min(max(1, out_shape[0]), max(1, WRITE_BLOCK_BYTES // max(1, rows_per_step * 4 * 8)))
        nrows_block = steps_per_block * rows_per_step
        buffers = [tuple(np.empty((nrows_block, 4)) for _ in range(3)) for _ in range(2)]

        def compute(step_slice, buffer):
            rows = slice(step_slice.start * rows_per_step, step_slice.stop * rows_per_step)
            nrows = rows.stop - rows.start
            phase, amplitude, weight = (b[:nrows] for b in buffer)
            G_block = G_rows[rows]
            weight_block = None if weight_rows is None else weight_rows[rows]

            def convert_tile(tile):
                new = np.empty((tile.stop - tile.start, 4), dtype=complex128)
                tile_function(G_block[tile], new)
                new /= 2
                amp = amplitude[tile]
                np.abs(new, out=amp)
                small = amp < ZERO_THRESHOLD
                new[small] = 0
                amp[small] = 0
                np.arctan2(new.imag, new.real, out=phase[tile])
                if weight_block is not None:
                    weight[tile] = weight_block[tile]

            _run_rows(nrows, convert_tile, nrows * 4)
            return phase, amplitude, weights.reshape(-1, 4)[rows] if weight_rows is None else weight

        def write(step_slice, block):
            shape = (step_slice.stop - step_slice.start,) + out_shape[1:]
            phase, amplitude, weight = (b.reshape(shape) for b in block)
            phase_val[step_slice] = phase
            phase_weight[step_slice] = weight
            amplitude_val[step_slice] = amplitude
            amplitude_weight[step_slice] = weight

        steps = [slice(start, min(start + steps_per_block, out_shape[0]))
                 for start in range(0, out_shape[0], steps_per_block)]
        with _background(math.prod(out_shape)) as writer:
            pending = []
            for n, step_slice in enumerate(steps):
                if len(pending) == 2:  # the buffer of this block is written to the file
                    pending.pop(0).result()
                block = compute(step_slice, buffers[n % 2])
                pending.append(writer.submit(write, step_slice, block))
            for future in pending:
                future.result()

    def create_new_gain_table(self, lin2circ, circ2lin):
        """
        Create new gain tables with polarization conversion.

        :param lin2circ: boolean for linear to circular conversion
        :param circ2lin: boolean for circular to linear conversion
        """

        for ss in self.h5_in.getSolsetNames():

            self.solsetout = self.h5_out.makeSolset(ss)

            # read the next solution table in the background while this one is processed (HDF5 is used
            # by one thread at a time: TEC tables, which are read and written here, are not read ahead)
            solset = self.h5_in.getSolset(ss)
            soltabs = [(st, solset.getSoltab(st)) for st in solset.getSoltabNames()]

            def read(item):
                st, solutiontable = item
                values = self._values(solutiontable) if 'phase' in st or 'amplitude' in st else None
                return values, self._values(solutiontable, weight=True)

            def read_ahead(n):
                if n >= len(soltabs):
                    return None
                st = soltabs[n][0]
                if 'phase' not in st and 'amplitude' not in st and 'tec' in st:  # handled by add_tec
                    return None
                return reader.submit(read, soltabs[n])

            with _background(sum(math.prod(table.obj.val.shape) for _, table in soltabs)) as reader:
                pending = read_ahead(0)
                for n, (st, solutiontable) in enumerate(soltabs):
                    if pending is not None:
                        table_values, weight = pending.result()

                    print(f'{ss}/{st} from {self.h5in_name}')
                    if 'phase' in st:
                        values = table_values
                        pending = read_ahead(n + 1)
                        self._multiply_gains(values, lambda phase: exp(phase * 1j))

                    elif 'amplitude' in st:
                        values = table_values
                        pending = read_ahead(n + 1)
                        self._multiply_gains(values, lambda amplitude: amplitude)

                    elif 'tec' in st:
                        self.add_tec(solutiontable)
                        weight = self._values(solutiontable, weight=True)
                        pending = read_ahead(n + 1)
                    else:
                        pending = read_ahead(n + 1)
                        print(f"WARNING: didn't include {st} in this h5_merger.py version yet"
                              f"\nPlease create a ticket on github if this needs to be changed")

                    if n == 0:
                        if weight.shape != values.shape:
                            weight = ones(values.shape) * weight
                        weights = np.array(weight, dtype=np.float64, order='C')  # == ones * weight
                    else:
                        weights *= weight

            if lin2circ:
                print(lin2circ_math)
                tile_function = _lin2circ_tile
            elif circ2lin:
                print(circ2lin_math)
                tile_function = _circ2lin_tile
            else:
                sys.exit('ERROR: No conversion given.')
            if self._G_is_template:  # no phase or amplitude table
                self.G = ones(self.G.shape, dtype=complex128)
                self._G_is_template = False
            print(f'Value shape after --> {self.G.shape[0:-1] + (4,)}')

            self.axes_vals = [v[1] for v in
                              sorted(self.axes_vals.items(), key=lambda pair: self.axes_names.index(pair[0]))]

            self._write_converted(tile_function, weights)
            print('Created new phase solutions')
            print('Created new amplitude solutions')

            # convert the polarization names, such that it is clear if the h5 is in circular or linear polarization
            for solset in self.h5_out.getSolsetNames():
                ss = self.h5_out.getSolset(solset)
                for soltab in ss.getSoltabNames():
                    st = ss.getSoltab(soltab)
                    if 'pol' in st.getAxesNames():
                        pols = st.getAxisValues('pol')
                        if len(pols) == 2:
                            if lin2circ:
                                st.setAxisValues('pol', ['RR', 'LL'])
                            elif circ2lin:
                                st.setAxisValues('pol', ['XX', 'YY'])
                        if len(pols) == 4:
                            if lin2circ:
                                st.setAxisValues('pol', ['RR', 'RL', 'LR', 'LL'])
                            elif circ2lin:
                                st.setAxisValues('pol', ['XX', 'XY', 'YX', 'YY'])

        self.h5_in.close()
        self.h5_out.close()

        return self

    def add_antenna_source_tables(self):
        """
        Add antenna and source table to output file
        """

        with tables.open_file(self.h5in_name) as T:
            with tables.open_file(self.h5out_name, 'r+') as H:
                for solset in T.root._v_groups.keys():
                    ss = T.root._f_get_child(solset)
                    overwrite_table(H, solset, 'antenna', ss.antenna[:])
                    overwrite_table(H, solset, 'source', ss.source[:])

        return
