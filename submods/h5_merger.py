import ast
import os
import shutil
import sys
import threading
from argparse import ArgumentParser
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np
import tables
from losoto.h5parm import h5parm
from losoto.lib_operations import reorderAxes

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
try:
    from .h5_helpers.polchange import PolChange, overwrite_table
    from .h5_helpers.pol_basis import merge_pol_basis, set_h5_pol_basis
    from .h5_helpers.slicing import get_slices, get_double_slice
    from .h5_helpers.general_utils import remove_numbers, make_utf8, find_closest_indices, repack, running_mean, _degree_to_radian
    from .h5_helpers.make_template_h5 import Template
    from .h5_helpers.resources import available_cpus, available_memory, release_freed_memory_to_os
    from .fair_log.config import add_config_to_h5, add_version_to_h5, get_config_from_h5, get_facetselfcal_version_from_h5
except ImportError:
    from h5_helpers.polchange import PolChange, overwrite_table
    from h5_helpers.pol_basis import merge_pol_basis, set_h5_pol_basis
    from h5_helpers.slicing import get_slices, get_double_slice
    from h5_helpers.general_utils import remove_numbers, make_utf8, find_closest_indices, repack, running_mean, _degree_to_radian
    from h5_helpers.make_template_h5 import Template
    from h5_helpers.resources import available_cpus, available_memory, release_freed_memory_to_os
    from fair_log.config import add_config_to_h5, add_version_to_h5, get_config_from_h5, get_facetselfcal_version_from_h5

__all__ = ['merge_h5', 'output_check', 'move_source_in_sourcetable', 'h5_check']

__author__ = "Jurjen de Jong (jurjendejong@strw.leidenuniv.nl)"

SPEED_OF_LIGHT = 299792458.0  # m/s
TEC_TO_PHASE = -8.44797245e9  # phase = TEC_TO_PHASE * TEC / freq (Eq. 1 of Sweijen et al. 2022)
FULLJONES_POLS = [b'XX', b'XY', b'YX', b'YY']

debug_message = 'Please contact jurjendejong@strw.leidenuniv.nl.'

diagdiag_math = r"""
Diagonal times Diagonal
-------------------------------------------------

 /Axx  0 \     /Bxx  0 \     /Axx*Bxx   0   \ 
|         | X |         | = |                |
 \ 0  Ayy/     \ 0  Byy/     \   0   Ayy*Byy/

-------------------------------------------------
 """

diagfull_math = r"""
Diagonal times Fulljones
-------------------------------------------------

 /Axx  0 \     /Bxx Bxy\     /Axx*Bxx  Axx*Bxy\ 
|         | X |         | = |                  |
 \ 0  Ayy/     \Byx Byy/     \Ayy*Byx  Ayy*Byy/

-------------------------------------------------
 """

fulldiag_math = r"""
 Fulljones times Diagonal
-------------------------------------------------

 /Axx Axy \     /Bxx  0 \     /Axx*Bxx  Axy*Byy\ 
|          | X |         | = |                  |
 \Ayx  Ayy/     \ 0  Byy/     \Ayx*Bxx  Ayy*Byy/

-------------------------------------------------
"""

doublefulljones_math = r"""
 Fulljones times Fulljones
-------------------------------------------------

 /Axx Axy \     /Bxx  Bxy \     /Axx*Bxx + Axy*Byx  Axy*Byy + Axx*Bxy\ 
|          | X |           | = |                                      |
 \Ayx  Ayy/     \ Byx  Byy/     \Ayx*Bxx + Ayy*Byx  Ayy*Byy + Ayx*Bxy/

-------------------------------------------------
"""


# --------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------

def _axes(node):
    """Axis names of a val/weight array (from its AXES attribute)."""
    return make_utf8(node.attrs['AXES']).split(',')


def _float_atom(dtype):
    """PyTables atom with the same float precision as dtype."""
    dtype = str(dtype)
    if '16' in dtype:
        return tables.Float16Atom()
    if '32' in dtype:
        return tables.Float32Atom()
    return tables.Float64Atom()


def _replace_array(H, st, name, values, axes_attr):
    """Replace array st/name by values, keeping its dtype, and set its AXES attribute."""
    dtype = str(st._f_get_child(name).dtype)
    st._f_get_child(name)._f_remove()
    H.create_array(st, name, values.astype(dtype), atom=_float_atom(dtype))
    st._f_get_child(name).attrs['AXES'] = axes_attr


def _soltabs(H):
    """Yield (solset name, solset, soltab name, soltab) for all soltabs of an open h5 file."""
    for solset_name, ss in H.root._v_groups.items():
        for soltab_name, st in ss._v_groups.items():
            yield solset_name, ss, soltab_name, st


def _combined_time_freq(h5_tables):
    """Sorted unique time and frequency values of all soltabs in h5_tables."""
    ax_time, ax_freq = np.array([]), np.array([])
    for h5_name in h5_tables:
        with tables.open_file(h5_name) as H:
            for solset, _, soltab, st in _soltabs(H):
                axes = _axes(st.val)
                if 'time' in axes:
                    ax_time = np.sort(np.unique(np.append(ax_time, st.time[:])))
                else:
                    print(f'No time axes in {h5_name}/{solset}/{soltab}')
                if 'freq' in axes:
                    ax_freq = np.sort(np.unique(np.append(ax_freq, st.freq[:])))
                else:
                    print(f'No freq axes in {h5_name}/{solset}/{soltab}')
    return ax_time, ax_freq


def _casacore_tables():
    """casacore.tables, imported only when a measurement set is used."""
    from casacore import tables as ct
    return ct


def _ms_freqs(ms_files):
    """Channel frequencies of all measurement sets (unsorted, concatenated)."""
    ct = _casacore_tables()
    freqs = np.array([])
    for ms in ms_files:
        with ct.taql(f'SELECT CHAN_FREQ FROM {os.path.abspath(ms)}::SPECTRAL_WINDOW') as t:
            freqs = np.append(freqs, t.getcol('CHAN_FREQ')[0])
    return freqs


def _pol_template(dim_pol, shape, sol_type):
    """Unity gains with a leading polarisation axis of length dim_pol (off-diagonals 0 for full-Jones)."""
    if sol_type == 'amplitude':
        values = _full((dim_pol,) + tuple(shape))
        if dim_pol == 4:
            values[1, ...] = 0
            values[2, ...] = 0
        return values
    if sol_type in ['phase', 'error', 'tec', 'delay']:
        return np.zeros((dim_pol,) + tuple(shape))
    sys.exit(f'ERROR: Only type in [amplitude, phase] allowed [{sol_type} requested].')


def has_rotation(h5_table):
    """Verify if h5parm has a rotation (or rotation measure) table."""
    with tables.open_file(h5_table, mode='r') as H:
        return any('rotation' in soltab for _, _, soltab, _ in _soltabs(H))


def coordinate_distance(c1, c2):
    """
    Angular distance in degrees between two coordinates (radians, or degrees if out of radian range).

    :param c1: first coordinate
    :param c2: second coordinate
    """
    return coordinate_distances(c1, [c2])[0]


def _wrap_longitude(lon, a360):
    """Wrap longitudes to [0, 360 deg), exactly as astropy's Longitude does."""
    lon = np.array(lon, dtype=float, copy=True)
    out_of_range = (lon < 0) | (lon >= a360)
    if out_of_range.any():
        lon -= ((lon - 0.) // a360) * a360
        lon[lon >= a360] -= a360
        lon[lon < 0] += a360
    return lon


def coordinate_distances(c1, others):
    """
    Angular distances in degrees from coordinate c1 to each coordinate in others (vectorised
    coordinate_distance: per pair radians, or degrees if a coordinate is out of radian range).

    Bit-identical to astropy's SkyCoord(...).separation(...) (Vincenty formula on wrapped longitudes),
    without importing astropy.
    """
    deg2rad, rad2deg = np.pi / 180, 180 / np.pi
    others = np.asarray(others, dtype=float).reshape(-1, 2)
    distances = np.empty(len(others))
    c1_in_radians = np.abs(c1[0]) < 2 * np.pi and np.abs(c1[1]) < np.pi / 2
    in_radians = c1_in_radians & (np.abs(others[:, 0]) < 2 * np.pi) & (np.abs(others[:, 1]) < np.pi / 2)
    for scale, a360, mask in ((None, 360.0 * deg2rad, in_radians), (deg2rad, 360.0, ~in_radians)):
        if not mask.any():
            continue
        dlon = _wrap_longitude(others[mask, 0], a360) - _wrap_longitude(c1[0], a360)
        lat1, lat2 = float(c1[1]), others[mask, 1]
        if scale is not None:  # degrees: astropy converts to radians inside sin/cos
            dlon, lat1, lat2 = dlon * scale, lat1 * scale, lat2 * scale
        sdlon, cdlon = np.sin(dlon), np.cos(dlon)
        slat1, slat2, clat1, clat2 = np.sin(lat1), np.sin(lat2), np.cos(lat1), np.cos(lat2)
        num1 = clat2 * sdlon
        num2 = clat1 * slat2 - slat1 * clat2 * cdlon
        denominator = slat1 * slat2 + clat1 * clat2 * cdlon
        distances[mask] = np.arctan2(np.hypot(num1, num2), denominator) * rad2deg
    return distances


# --------------------------------------------------------------------------------------------------
# parallel array helpers (numpy releases the GIL in copy/take/where, so threads scale)
# --------------------------------------------------------------------------------------------------

# number of threads; set by merge_h5 from the CPUs available to the job (see h5_helpers/resources.py)
_settings = {'nthreads': 1, 'memory': 4 * 1024 ** 3}


def _nthreads():
    return max(1, int(_settings['nthreads']))


def _slices(n, nblocks):
    """Split range(n) into at most nblocks contiguous slices."""
    edges = np.linspace(0, n, max(1, min(n, nblocks)) + 1).astype(int)
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


_pool = {'executor': None, 'size': 0}
_in_worker = threading.local()


def _executor():
    """The shared thread pool (created once, resized when the number of threads changes)."""
    if _pool['executor'] is None or _pool['size'] != _nthreads():
        if _pool['executor'] is not None:
            _pool['executor'].shutdown(wait=True)
        _pool['executor'] = ThreadPoolExecutor(_nthreads(), initializer=lambda: setattr(_in_worker, 'active', True))
        _pool['size'] = _nthreads()
    return _pool['executor']


def _run_parallel(func, blocks):
    """Call func on every block, with threads if more than one thread is available."""
    if min(_nthreads(), len(blocks)) <= 1 or getattr(_in_worker, 'active', False):  # nested calls run inline
        for block in blocks:
            func(block)
    else:
        list(_executor().map(func, blocks))


def _block_axis(shape, skip=None):
    """Largest axis (other than skip) to split work over."""
    candidates = [i for i in range(len(shape)) if i != skip]
    return max(candidates, key=lambda i: shape[i]) if candidates else None


# arrays with fewer elements than this are processed in one go (threads would cost more than they gain)
_PARALLEL_MIN_SIZE = 1_000_000


def _along(ndim, axis, s):
    """Index tuple selecting s along axis (and everything along the other axes)."""
    index = [slice(None)] * ndim
    index[axis] = s
    return tuple(index)


def _broadcast_index(index, shape, out_shape):
    """The part of an array of shape (broadcast to out_shape) that goes with out[index]."""
    return tuple(i if shape[k] == out_shape[k] else slice(None) for k, i in enumerate(index))


def _for_blocks(shape, func, skip=None, nblocks=None):
    """
    Call func(index) for blocks of an array of this shape, split along its largest axis (other than skip),
    in parallel. Returns False without calling func if the array is too small or there is only one thread:
    the caller then does the work in one go.
    """
    split = _block_axis(shape, skip)
    if split is None or int(np.prod(shape)) < _PARALLEL_MIN_SIZE or _nthreads() == 1:
        return False
    _run_parallel(lambda s: func(_along(len(shape), split, s)), _slices(shape[split], nblocks or 2 * _nthreads()))
    return True


def _tiles(shape, itemsize, first_chunk=64, target_bytes=2 * 1024 ** 2):
    """
    Index tuples that tile an array of this shape: chunks along axis 0, and if a chunk is still larger
    than target_bytes, also chunks along the largest other axis (cache-friendly for transposed copies).
    """
    if len(shape) == 0 or 0 in shape:
        return [()]
    rows = _slices(shape[0], -(-shape[0] // first_chunk))
    other = _block_axis(shape, skip=0) if len(shape) > 1 else None
    row_bytes = itemsize * int(np.prod(shape[1:]))
    if other is None or min(first_chunk, shape[0]) * row_bytes <= target_bytes:
        return [(s,) for s in rows]
    per_other = row_bytes // shape[other] * min(first_chunk, shape[0])
    nother = max(1, min(shape[other], -(-per_other * shape[other] // target_bytes)))
    tiles = []
    for r in rows:
        for o in _slices(shape[other], nother):
            index = list(_along(len(shape), other, o))
            index[0] = r
            tiles.append(tuple(index))
    return tiles


def _contiguous(values, dtype=None):
    """
    C-contiguous copy of values (e.g. a transposed view), made in cache-friendly tiles and in parallel.
    Returns values itself if it is already contiguous with this dtype.
    """
    dtype = np.dtype(dtype or values.dtype)
    if values.flags.c_contiguous and values.dtype == dtype:
        return values
    out = np.empty(values.shape, dtype=dtype)
    if values.ndim == 0 or values.size == 0:
        out[...] = values
        return out
    _run_parallel(lambda index: np.copyto(out[index], values[index]), _tiles(values.shape, out.itemsize))
    return out


def _copy_into(out, values):
    """out[...] = values (values broadcastable to out), in parallel cache-friendly tiles."""
    values = np.asarray(values)
    if out.size < _PARALLEL_MIN_SIZE or _nthreads() == 1 or values.ndim > out.ndim:
        out[...] = values
        return
    values = values.reshape((1,) * (out.ndim - values.ndim) + values.shape)

    def copy_tile(index):
        out[index] = values[_broadcast_index(index, values.shape, out.shape)]

    _run_parallel(copy_tile, _tiles(out.shape, out.itemsize))


def _full(shape, fill_value=1.):
    """np.full(shape, fill_value) as float64, filled in parallel blocks (first touch of the memory in parallel)."""
    out = np.empty(shape)

    def fill_block(index):
        out[index] = fill_value

    if not _for_blocks(out.shape, fill_block):
        out.fill(fill_value)
    return out


def _prefetch(load, items, max_ahead=None):
    """
    Yield load(item) for each item in order, loading the next items in a background thread meanwhile
    (overlaps HDF5 reads with computation). The caller must not use HDF5 itself while iterating, as
    HDF5 is not thread-safe. The look-ahead is bounded by the memory budget: max_ahead(result) gives
    how many results may be loaded ahead (0 = load sequentially).
    """
    items = list(items)
    if _nthreads() == 1 or len(items) < 2:
        for item in items:
            yield load(item)
        return
    with ThreadPoolExecutor(1) as executor:
        pending = [executor.submit(load, items[0])]
        position = 1
        while pending:
            result = pending.pop(0).result()
            ahead = 1 if max_ahead is None else max_ahead(result)
            while position < len(items) and len(pending) < ahead:
                pending.append(executor.submit(load, items[position]))
                position += 1
            yield result
            if not pending and position < len(items):  # no room to load ahead: load after use
                pending.append(executor.submit(load, items[position]))
                position += 1


def _ahead_for(nbytes):
    """Number of loads to keep in flight for results of nbytes: within a quarter of the memory budget, at most 2."""
    return int(min(2, (_settings['memory'] // 4) // max(nbytes, 1)))


class _SoltabSnapshot:
    """The parts of a losoto soltab that the merge uses, read in once (so it can be read in a background thread)."""

    def __init__(self, st):
        self._type = st.getType()
        self._axes = st.getAxesNames()
        self._axis_values = {axis: st.getAxisValues(axis) for axis in self._axes}
        self._axis_len = {axis: st.getAxisLen(axis) for axis in self._axes}
        self._values = st.getValues()
        self.nbytes = self._values[0].nbytes

    def getType(self):
        return self._type

    def getAxesNames(self):
        return list(self._axes)

    def getAxisValues(self, axis):
        return self._axis_values[axis]

    def getAxisLen(self, axis):
        return self._axis_len[axis]

    def getValues(self):
        return self._values


def _take(values, indices, axis):
    """np.take(values, indices, axis) computed in parallel blocks along another axis."""
    shape = list(values.shape)
    shape[axis] = len(indices)
    out = np.empty(shape, dtype=values.dtype)

    def take_block(index):
        np.take(values[index], indices, axis=axis, out=out[index], mode='clip')

    if not _for_blocks(values.shape, take_block, skip=axis):
        return np.take(values, indices, axis=axis)
    return out


def _set_where(values, condition, fill):
    """values[condition(values)] = fill, in place and in parallel blocks."""
    def set_block(index):
        block = values[index]
        np.copyto(block, fill, where=condition(block))

    if not _for_blocks(values.shape, set_block):
        np.copyto(values, fill, where=condition(values))


def _inplace(ufunc, out, values):
    """ufunc(out, values, out=out) in parallel blocks (values may broadcast to out; elementwise, so identical)."""
    values = np.asarray(values)
    try:
        broadcastable = values.ndim <= out.ndim and np.broadcast_shapes(out.shape, values.shape) == out.shape
    except ValueError:
        broadcastable = False
    if broadcastable:
        values = values.reshape((1,) * (out.ndim - values.ndim) + values.shape)

    def block(index):
        ufunc(out[index], values[_broadcast_index(index, values.shape, out.shape)], out=out[index])

    if not (broadcastable and _for_blocks(out.shape, block)):
        ufunc(out, values, out=out)


def _prod(values, axis):
    """np.prod(values, axis, keepdims=True), in parallel blocks along another axis."""
    shape = list(values.shape)
    shape[axis] = 1
    out = np.empty(shape, dtype=values.dtype)

    def block(index):
        np.prod(values[index], axis=axis, keepdims=True, out=out[index])

    if not _for_blocks(values.shape, block, skip=axis):
        return np.prod(values, axis=axis, keepdims=True)
    return out


def _nearest_indices(x, x_new):
    """
    Indices into x of the nearest neighbours of x_new, exactly as scipy's
    interp1d(kind='nearest', fill_value='extrapolate') chooses them.
    """
    x = np.asarray(x)
    order = np.argsort(x, kind='mergesort')
    x_sorted = x[order]
    bounds = x_sorted / 2.0
    bounds = bounds[1:] + bounds[:-1]
    idx = np.searchsorted(bounds, np.asarray(x_new, dtype=float), side='left').clip(0, len(x_sorted) - 1).astype(np.intp)
    return order[idx]


def compact_axis(ms_axis, solution_axes):
    """
    The values of an MS time or frequency axis that an output table needs, so that nearest-neighbour
    lookup on them (as DP3 applycal does) gives every MS slot or channel the same solutions as the full
    MS axis: the first and last value of every run of consecutive values that have the same nearest
    solution in every solution axis. A value inside a run is closer to the ends of its own run than to
    any value of another run.

    :param ms_axis: sorted time or frequency values of the measurement sets
    :param solution_axes: time or frequency axes of the input soltabs (an axis equal to ms_axis keeps
                          every value)

    :return: the kept values of ms_axis
    """
    ms_axis = np.asarray(ms_axis, dtype=float)
    if len(ms_axis) < 3:
        return ms_axis
    change = np.zeros(len(ms_axis) - 1, dtype=bool)
    for axis in solution_axes:
        if len(axis) > 1:
            idx = _nearest_indices(np.asarray(axis, dtype=float), ms_axis)
            change |= idx[1:] != idx[:-1]
    first = np.r_[0, np.flatnonzero(change) + 1]
    last = np.r_[first[1:] - 1, len(ms_axis) - 1]
    return ms_axis[np.unique(np.r_[first, last])]


def _compact_time_freq(h5_tables, ms_time, ms_freq, convert_tec=True):
    """
    Output time and frequency axes for compact_axis: from the MS axes and the axes of all input soltabs.
    TEC and delay are turned into a phase per channel, so they keep every channel.
    """
    time_axes, freq_axes = [], []
    for h5_name in h5_tables:
        with tables.open_file(h5_name) as H:
            for _, _, soltab, st in _soltabs(H):
                axes = _axes(st.val)
                if 'time' in axes:
                    time_axes.append(st.time[:])
                if convert_tec and remove_numbers(make_utf8(st._v_title) or soltab) in ('tec', 'delay'):
                    freq_axes.append(ms_freq)
                elif 'freq' in axes:
                    freq_axes.append(st.freq[:])
    return compact_axis(ms_time, time_axes), compact_axis(ms_freq, freq_axes)


def _write_soltab(solset, soltype, axes_names, axes_vals, vals, weights):
    """
    Write a new soltab, as losoto's Solset.makeSoltab does (same nodes, attributes and dtypes),
    without its two extra copies of vals (astype and PyTables' non-contiguous conversion).
    """
    assert [len(v) for v in axes_vals] == list(vals.shape) == list(weights.shape)
    soltab = solset._fisrtAvailSoltabName(soltype)
    h5 = solset.obj._v_file
    where = f'/{solset.name}/{soltab}'
    group = h5.create_group(f'/{solset.name}', soltab, title=soltype)
    group._v_attrs['parmdb_type'] = ''
    for axis_name, axis_vals in zip(axes_names, axes_vals):
        h5.create_array(where, axis_name, obj=np.array(axis_vals))
    val = h5.create_array(where, 'val', obj=_contiguous(vals, np.float64), atom=tables.Float64Atom())
    weight = h5.create_array(where, 'weight', obj=_contiguous(weights, np.float64), atom=tables.FloatAtom())
    axes_attr = ','.join(axes_names).encode()
    val.attrs['AXES'] = axes_attr
    weight.attrs['AXES'] = axes_attr


# --------------------------------------------------------------------------------------------------
# merging class
# --------------------------------------------------------------------------------------------------

class MergeH5:
    """Merge multiple h5 tables"""

    # possible solution axes in the order used internally for merging
    solaxnames = ['pol', 'dir', 'ant', 'freq', 'time']

    def __init__(self, h5_out, h5_tables=None, ms_files=None, h5_time_freq=None, freq_res=None, time_res=None,
                 convert_tec=True, convert_delay=True, merge_all_in_one=False, solset='sol000', filtered_dir=None,
                 no_antenna_crash=None, freq_concat=None, time_concat=None, compact_axes=False):
        """
        :param h5_out: name of merged output h5 table
        :param h5_tables: h5 tables to merge, can be both list and string
        :param ms_files: read time and frequency from measurement set
        :param h5_time_freq: read time and frequency from h5
        :param freq_res: frequency resolution in kHz
        :param time_res: time resolution in seconds
        :param convert_tec: convert TEC to phase or not
        :param convert_delay: convert delay to phase or not
        :param merge_all_in_one: merge all in one direction
        :param solset: solset name
        :param filtered_dir: directions to keep (list with indices)
        :param no_antenna_crash: do not crash if antenna tables are not the same between h5s
        :param freq_concat: merging tables with different frequencies
        :param time_concat: merging tables with different time chunks
        :param compact_axes: keep only the MS times and frequencies needed to apply the solutions with
                             nearest-neighbour lookup (see compact_axis); needs ms_files
        """
        self.h5name_out = h5_out
        self.solset = solset
        self.convert_tec = convert_tec
        self.convert_delay = convert_delay
        self.has_converted_tec = False
        self.has_converted_delay = False
        self.merge_all_in_one = merge_all_in_one
        self.freq_concat = freq_concat
        self.time_concat = time_concat
        self.filtered_dir = filtered_dir if filtered_dir else None

        if isinstance(ms_files, list):
            self.ms = ms_files
        elif isinstance(ms_files, str):
            self.ms = glob(ms_files)
        else:
            self.ms = []

        if isinstance(h5_tables, list):
            self.h5_tables = h5_tables
        elif isinstance(h5_tables, str):
            self.h5_tables = glob(h5_tables)
        else:
            print('No H5 table given. Using all H5 files in the current folder.')
            self.h5_tables = glob('*.h5')

        self._set_time_freq_axes(h5_time_freq, time_res, freq_res)
        if compact_axes:
            if len(self.ms) == 0 or h5_time_freq or time_res is not None or freq_res is not None \
                    or time_concat or freq_concat:
                sys.exit('ERROR: compact axes need the measurement sets for the time and frequency axes '
                         '(no h5_time_freq, time_res, freq_res, time_concat or freq_concat)')
            nt, nf = len(self.ax_time), len(self.ax_freq)
            self.ax_time, self.ax_freq = _compact_time_freq(self.h5_tables, self.ax_time, self.ax_freq,
                                                            convert_tec=convert_tec or convert_delay)
            print(f'Compact axes: {len(self.ax_time)} of {nt} MS times, {len(self.ax_freq)} of {nf} MS channels')
        self._set_polarizations()

        if time_concat:
            self.tecnum = 1
            self.errornum = 1

        if len(self.polarizations) > 4 or len(self.polarizations) == 3:
            sys.exit(f'Output solutions cannot have {len(self.polarizations)} solutions')
        self.fulljones = len(self.polarizations) == 4

        print(f'Output polarization:\n{self.polarizations}')
        self.poldim = len(self.polarizations)

        # validation checks
        if len(self.ax_freq) == 0:
            sys.exit('ERROR: Cannot read frequency axis from input MS set or input H5.\n'
                     'Tables without a frequency axis (tec, delay, clock) are written on a frequency axis: '
                     'give the measurement sets with --ms, or an h5 with a frequency axis with --h5_time_freq.')
        if len(self.ax_time) == 0:
            sys.exit('ERROR: Cannot read time axis from input MS or input H5.')
        if not self.have_same_antennas and not no_antenna_crash:
            sys.exit('ERROR: Antenna tables are not the same')

        # output directions (name --> coordinates)
        self.directions = OrderedDict()
        self._dir_used = {}  # used length of over-allocated direction axes (see _grow_direction_axis)
        if self.doublefulljones:
            # the matrix product of two fulljones tables (matrix_multiplication) has no direction axis
            for h5_name in self.h5_tables:
                with tables.open_file(h5_name) as h5:
                    for st in ('phase000', 'amplitude000'):
                        if st in h5.root.sol000._v_children.keys() \
                                and len(h5.root.sol000._f_get_child(st).dir[:]) > 1:
                            sys.exit(f'ERROR: merging two fulljones tables is only supported for one direction; '
                                     f'{h5_name} has several')

    def _set_time_freq_axes(self, h5_time_freq, time_res, freq_res):
        """Output time and frequency axes: from all h5 tables, one h5 table, or the measurement sets."""

        if isinstance(h5_time_freq, bool) and h5_time_freq:
            if len(self.ms) > 0:
                print('Ignore MS for time and freq axis, as --h5_time_freq is given.')
            self.ax_time, self.ax_freq = _combined_time_freq(self.h5_tables)
        elif isinstance(h5_time_freq, str):
            if len(self.ms) > 0:
                print('Ignore MS for time and freq axis, as --h5_time_freq is given.')
            print(f'Take the time and freq from the following h5 solution file:\n{h5_time_freq}')
            with tables.open_file(h5_time_freq) as T:
                self.ax_time = T.root.sol000.phase000.time[:]
                self.ax_freq = T.root.sol000.phase000.freq[:]
        elif len(self.ms) > 0:
            ms_list = '\n'.join(self.ms)
            print(f'Take the time and freq from the following measurement sets:\n{ms_list}')
            self.ax_time = np.array([])
            ct = _casacore_tables()
            for ms in self.ms:
                with ct.table(ms, ack=False) as t:
                    self.ax_time = np.append(self.ax_time, t.getcol('TIME'))
            self.ax_time = np.array(sorted(np.unique(self.ax_time)))
            self.ax_freq = np.array(sorted(np.unique(_ms_freqs(self.ms))))
        else:
            print('No MS or h5 file given for time/freq axis.\n'
                  'Use frequency and time axis by combining all input h5 tables.')
            self.ax_time, self.ax_freq = _combined_time_freq(self.h5_tables)

        if time_res is not None:
            if self.ax_time.min() == self.ax_time.max():
                print("WARNING: Only one time value in input --> Cannot use `time_res`.")
            else:
                self.ax_time = np.arange(self.ax_time.min(), self.ax_time.max(), time_res)

        if freq_res is not None:
            if self.ax_freq.min() == self.ax_freq.max():
                print("WARNING: Only one frequency value in input --> Cannot use `freq_res`.")
            else:
                self.ax_freq = np.arange(self.ax_freq.min(), self.ax_freq.max(), freq_res * 1000)

    def _set_polarizations(self):
        """Output polarizations (largest set of the inputs) and the number of tec/error tables to average."""

        self.polarizations, polarizations = [], []
        self.doublefulljones = False
        self.tecnum, self.errornum = 0, 0
        self.fulljones_h5num = None  # index in h5_tables of the (first) fulljones table
        for n, h5_name in enumerate(self.h5_tables):
            with tables.open_file(h5_name) as h5:
                ss = h5.root.sol000
                soltabs = ss._v_children.keys()
                if 'phase000' in soltabs and 'pol' in _axes(ss.phase000.val):
                    polarizations = ss.phase000.pol[:]
                    # two fulljones solution files --> merge with a matrix multiplication
                    if len(polarizations) == len(self.polarizations) == 4:
                        self.doublefulljones = True
                        self.fulljones_phases = OrderedDict()
                        self.fulljones_amplitudes = OrderedDict()
                elif 'amplitude000' in soltabs and 'pol' in _axes(ss.amplitude000.val):
                    # amplitude-only table with a polarization axis
                    polarizations = ss.amplitude000.pol[:]

                if len(polarizations) == 4 and self.fulljones_h5num is None:
                    self.fulljones_h5num = n

                if len(polarizations) > len(self.polarizations):
                    self.polarizations = polarizations.copy()

                if 'tec000' in soltabs:
                    self.tecnum += 1
                if 'error000' in soltabs:
                    self.errornum += 1

    @property
    def have_same_antennas(self):
        """
        Compare antenna tables across all H5 files (and with the soltabs in each file).

        :return: True if all antenna tables are the same.
        """

        for i, h5_name1 in enumerate(self.h5_tables):
            with tables.open_file(h5_name1, mode='r') as H_ref:
                for ss1 in H_ref.root._v_groups.values():
                    antennas_ref = ss1.antenna[:]['name']

                    for st1 in ss1._v_groups.values():
                        antennas1 = st1.ant[:]
                        if len(antennas_ref) != len(antennas1) or not np.array_equal(antennas_ref, antennas1):
                            print('\n'.join([f'\nMismatch in antenna tables in {h5_name1}',
                                             f'Antennas from {ss1._v_name}/antenna: {antennas_ref}',
                                             f'Antennas from {ss1._v_name}/{st1._v_name}/ant: {antennas1}']))
                            return False

                    for h5_name2 in self.h5_tables[i + 1:]:
                        with tables.open_file(h5_name2, mode='r') as H:
                            for ss2 in H.root._v_groups.values():
                                antennas2 = ss2.antenna[:]['name']
                                if len(antennas_ref) != len(antennas2) or not np.array_equal(antennas_ref, antennas2):
                                    print('\n'.join([f'\nMismatch between antenna tables from {h5_name1} and {h5_name2}',
                                                     f'Antennas from {h5_name1}: {antennas_ref}',
                                                     f'Antennas from {h5_name2}: {antennas2}']))
                                    return False
        return True

    # ---------------------------------------------------------------- reading input tables

    def concat(self, values, soltab, axes, ax_name):
        """
        Put values on the output time or freq axis without interpolation (for --time_concat/--freq_concat).

        :param values: values (phase or amplitude)
        :param soltab: amplitude or phase soltab
        :param axes: input time or freq values
        :param ax_name: 'time' or 'freq'

        :return: values on the output axis
        """

        if ax_name == 'freq':
            axes_new = self.ax_freq
        elif ax_name == 'time':
            axes_new = self.ax_time
        else:
            sys.exit("ERROR: Should not arrive here")

        shape = list(values.shape)
        shape[self.axes_current.index(ax_name)] = len(axes_new)
        values_tmp = np.zeros(shape)
        if 'pol' in self.axes_current and 'amplitude' in soltab:
            values_tmp[get_slices(values_tmp, -1, self.axes_current.index('pol'))] = 1
            values_tmp[get_slices(values_tmp, 0, self.axes_current.index('pol'))] = 1

        idx = find_closest_indices(axes, axes_new)
        values_tmp[get_slices(values_tmp, idx, self.axes_current.index(ax_name))] = values[:]

        return values_tmp

    def _unpack_h5(self, st, solset, soltab):
        """
        Read the values of a soltab, check them, and put them on the internal axes order
        (self.axes_current) and on the output time/freq grid and polarizations.

        :param st: solution table (losoto)
        :param solset: solset name
        :param soltab: soltab name

        :return: values
        """

        st_axes = st.getAxesNames()
        sol_type = remove_numbers(st.getType())

        if 'pol' in st_axes:
            print(f"polarization is in {solset}/{soltab}")
        else:
            print(f"polarization is not in {solset}/{soltab}")

        time_axes = st.getAxisValues('time')
        freq_axes = st.getAxisValues('freq') if 'freq' in st_axes else self.ax_freq

        # checks
        if (self.ax_time[0] > time_axes[-1] or time_axes[0] > self.ax_time[-1]) and (
                len(time_axes) > 1 and len(self.ax_time) > 1):
            sys.exit("ERROR: Time axes of h5 and MS are not overlapping.\n"
                     "SUGGESTION: add --h5_time_freq=true if you want to use the input h5 files to construct the time and freq axis.")
        if (self.ax_freq[0] > freq_axes[-1] or freq_axes[0] > self.ax_freq[-1]) and (
                len(freq_axes) > 1 and len(self.ax_freq) > 1) and not self.freq_concat:
            sys.exit("ERROR: Frequency axes of h5 and MS are not overlapping.\n"
                     "SUGGESTION: add --h5_time_freq=true if you want to use the input h5 files to construct the time and freq axis.")
        if float(soltab[-3:]) > 0:
            sys.exit(f"ERROR: {soltab} does not end on 000")
        for av in self.axes_final:
            if av in st_axes and st.getAxisLen(av) == 0:
                print(f"No {av} in {solset}/{soltab}")

        st_values = st.getValues()[0]
        if len(st_axes) != len(st_values.shape):
            sys.exit(f'ERROR: Axes ({len(st_axes)}) and Value dimensions ({len(st_values.shape)}) are not equal')

        print(f'Value shape before --> {st_values.shape}')

        # reorder to internal axes order, adding a dir axis if missing
        self.axes_current = [an for an in self.solaxnames if an in st_axes]
        if 'dir' in st_axes:
            values = reorderAxes(st_values, st_axes, self.axes_current)
        else:
            print('Add dir axis.')
            self.axes_current.insert(1 if 'pol' in self.axes_current else 0, 'dir')
            values = reorderAxes(st_values.reshape(st_values.shape + (1,)), st_axes + ['dir'], self.axes_current)

        values = self.remove_invalid_values(st.getType(), values, self.axes_current)

        # tec and delay --> phase
        if sol_type in {'tec', 'delay'}:
            if 'freq' not in st_axes:
                freq_axis = self.axes_final.index('freq') - len(self.axes_final)
                values = np.expand_dims(values, axis=freq_axis)
                self.axes_current.insert(-1, 'freq')
                values = np.repeat(values, len(self.ax_freq), axis=-2)

            freq_shape = [1] * values.ndim
            freq_shape[self.axes_current.index('freq')] = -1
            freq_values = self.ax_freq.reshape(freq_shape)

            if sol_type == 'tec' and self.convert_tec:
                values = self._tec_to_phase(values, freq_values)
                soltab = 'phase'
            elif sol_type == 'delay' and self.convert_delay:
                values = self._delay_to_phase(values, freq_values)
                soltab = 'phase'

        values = self._match_polarizations(values, st, remove_numbers(soltab))

        interp_freq = not self.freq_concat and sol_type not in ('tec', 'error', 'delay')
        if not self.time_concat and interp_freq and \
                len(self.ax_freq) * len(time_axes) < len(self.ax_time) * len(freq_axes):
            # both are nearest-neighbour selections, so their order does not matter: do the one that
            # gives the smaller intermediate array (here frequency) first
            values = self._interp_along_axis(values, freq_axes, self.ax_freq, self.axes_current.index('freq'))
            values = self._interp_along_axis(values, time_axes, self.ax_time, self.axes_current.index('time'))
            return values

        # time interpolation
        if self.time_concat:
            values = self.concat(values, st.getType(), time_axes, 'time')
        else:
            values = self._interp_along_axis(values, time_axes, self.ax_time, self.axes_current.index('time'))

        # freq interpolation
        if self.freq_concat:
            values = self.concat(values, st.getType(), freq_axes, 'freq')
        elif sol_type not in ('tec', 'error', 'delay'):
            values = self._interp_along_axis(values, freq_axes, self.ax_freq, self.axes_current.index('freq'))

        return values

    def _match_polarizations(self, values, st, sol_type):
        """Expand the polarization axis of values (and of the output template) to the output polarizations."""

        npol = len(self.polarizations)
        has_pol = 'pol' in self.axes_current

        if self.fulljones:
            if not has_pol:
                values = self._expand_poldim(values, 4, sol_type, False)
                self.axes_current.insert(0, 'pol')
            elif st.getAxisLen('pol') != 4:
                values = self._expand_poldim(values, 4, sol_type, True)
        elif has_pol and 'pol' in self.axes_final:
            if st.getAxisLen('pol') > self.phases.shape[0]:
                self.phases = self._expand_poldim(self.phases, st.getAxisLen('pol'), sol_type, True)
            elif npol > st.getAxisLen('pol'):
                values = self._expand_poldim(values, npol, sol_type, True)
        elif not has_pol and 'pol' in self.axes_final:
            values = self._expand_poldim(values, npol, sol_type, False)
            self.axes_current.insert(0, 'pol')
        elif has_pol and 'pol' not in self.axes_final:
            self.phases = self._expand_poldim(self.phases, st.getAxisLen('pol'), sol_type, False)
            self.axes_final.insert(0, 'pol')
        elif not has_pol and 'pol' not in self.axes_final and npol > 0:
            if len(self.phases.shape) != 5:
                self.phases = self._expand_poldim(self.phases, npol, sol_type, False)
                if 'pol' not in self.axes_final:
                    self.axes_final.insert(0, 'pol')
            values = self._expand_poldim(values, npol, sol_type, False)
            self.axes_final.insert(0, 'pol')

        return values

    def _sort_soltabs(self, soltabs):
        """
        Group and sort the solution table names in the order in which they are merged.
        Tables converted to phase (tec/delay) are grouped with the phases, with phase000 first.

        :param soltabs: solution table names

        :return: list of groups of soltab names
        """

        soltabs = sorted(set(soltabs))

        def pick(*types):
            return [s for s in soltabs if any(t in s for t in types)]

        def by_number(names):
            return sorted(names, key=lambda x: float(x[-3:]))

        def phase_first(names):
            return sorted(names, key=lambda x: (x != 'phase000', float(x[-3:])))

        amplitude, rotation, error = by_number(pick('amplitude')), by_number(pick('rotation')), by_number(pick('error'))
        if self.convert_tec and self.convert_delay:
            return [amplitude, rotation, phase_first(pick('tec', 'phase', 'delay')), error]
        if self.convert_tec:
            return [amplitude, rotation, phase_first(pick('tec', 'phase')), by_number(pick('delay')), error]
        if self.convert_delay:
            return [amplitude, rotation, phase_first(pick('delay', 'phase')), by_number(pick('tec')), error]
        return [by_number(pick('phase')), by_number(pick('tec')), by_number(pick('delay')), amplitude, rotation, error]

    def get_allkeys(self):
        """
        Collect all solsets, soltabs (grouped in merge order), axes and the antennas of the inputs.
        """

        self.all_soltabs, self.all_solsets, self.all_axes, self.ant = [], [], [], []
        self._source_coords = set()  # distinct input direction coordinates (to reserve output directions)

        for h5_name in self.h5_tables:
            h5 = h5parm(h5_name)
            for solset in h5.getSolsetNames():
                self.all_solsets += [solset]
                ss = h5.getSolset(solset)
                self._source_coords.update(tuple(map(float, c)) for c in ss.getSou().values())
                for n, soltab in enumerate(ss.getSoltabNames()):
                    self.all_soltabs += [soltab]
                    st = ss.getSoltab(soltab)
                    self.all_axes += ['/'.join([solset, soltab, an]) for an in st.getAxesNames()]
                    if n == 0:
                        self.ant = st.getAxisValues('ant')
                    elif list(self.ant) != list(st.getAxisValues('ant')):
                        sys.exit('ERROR: antennas not the same.')
            h5.close()
        self.all_soltabs = self._sort_soltabs(self.all_soltabs)
        self.all_solsets = set(self.all_solsets)
        self.all_axes = set(self.all_axes)
        return self

    def release_merged_arrays(self):
        """Free the merged output arrays (they are no longer needed once written to the output h5)."""
        for name in ('phases', 'amplitudes', 'tec', 'delay', 'error'):
            if isinstance(getattr(self, name, None), np.ndarray):
                setattr(self, name, None)
        return self

    def _make_template_values(self, soltab):
        """
        Make the (unity) output arrays that the input solutions are merged into.

        :param soltab: solution table name
        """

        self.release_merged_arrays()  # free the previous soltab's arrays before allocating new ones

        num_dir = max(len(self.directions), 1)
        npol = len(self.polarizations)
        shape = (num_dir, len(self.ant), len(self.ax_freq), len(self.ax_time))
        pol_shape = (npol,) + shape if npol > 0 else shape

        if 'amplitude' in soltab and npol > 0:
            self.amplitudes = _pol_template(npol, shape, 'amplitude')
        else:
            self.amplitudes = _full(shape)

        self.phases = np.zeros(pol_shape if 'phase' in soltab else shape)

        if 'tec' in soltab and not self.convert_tec:
            self.tec = np.zeros(pol_shape)
        if 'delay' in soltab and not self.convert_delay:
            self.delay = np.zeros(pol_shape)
        if 'error' in soltab:
            self.error = np.zeros(pol_shape)

        self.n = len(self.directions)  # direction number reset
        self._dir_used = {}
        self._reserve_directions()

        return self

    def _tec_to_phase(self, tec, freqs):
        """Convert TEC to phase (Eq. 1 of Sweijen et al. 2022)."""
        self.has_converted_tec = True
        return TEC_TO_PHASE * tec / freqs

    def _delay_to_phase(self, delay, freqs):
        """Convert delay to phase."""
        self.has_converted_delay = True
        return 2 * np.pi * delay * freqs

    @staticmethod
    def _interp_along_axis(x, interp_from, interp_to, axis, fill_value='extrapolate'):
        """
        Nearest-neighbour interpolation of x along axis from interp_from to interp_to.
        An axis of length 1 is repeated.

        :param x: values. Must have length interp_from along axis.
        :param interp_from: input axis values
        :param interp_to: output axis values
        :param axis: interpolation axis

        :return: the interpolated result
        """

        if len(interp_from) == 1:
            return np.repeat(x, max(len(interp_to), 1), axis=axis)

        if x.shape[axis] != interp_from.shape[0]:
            sys.exit(f"ERROR: {x.shape[axis]}!={interp_from.shape[0]} during interpolation.\n"
                     f"Issue related to axes shape mismatch between different h5 input.\n"
                     f"This can be fixed, with submods/h5_helpers/reset_h5parm_structure.py/fix_h5")
        if not (isinstance(fill_value, str) and fill_value == 'extrapolate'):
            from scipy.interpolate import interp1d
            return interp1d(interp_from, x, axis=axis, kind='nearest', fill_value=fill_value, bounds_error=False)(interp_to)

        if not np.issubdtype(x.dtype, np.inexact):
            x = x.astype(np.float64)
        indices = _nearest_indices(interp_from, interp_to)
        if len(indices) == x.shape[axis] and np.array_equal(indices, np.arange(len(indices))):
            return x  # already on the output grid
        return _take(x, indices, axis)

    def get_model_h5(self, solset, soltab):
        """
        Make the output template and output axes for a soltab, from the first input table that has it.

        :param solset: solution set name (sol000)
        :param soltab: solution table name
        """

        if '000' not in soltab:
            return self

        for h5_name in self.h5_tables:
            h5 = h5parm(h5_name)
            if solset not in h5.getSolsetNames():
                h5.close()
                sys.exit(f'ERROR {solset} does not exist in {h5_name}')
            ss = h5.getSolset(solset)
            if soltab not in ss.getSoltabNames():
                h5.close()
                continue  # use other h5 table with soltab
            st_axes = ss.getSoltab(soltab).getAxesNames()
            h5.close()

            # tec/delay converted to phase only get their own template if there is no phase000 to merge into
            merged_into_phase = ('tec' in soltab and self.convert_tec) or ('delay' in soltab and self.convert_delay)
            if not merged_into_phase or any(soltab in group and 'phase000' not in group and soltab == group[0]
                                            for group in self.all_soltabs):
                self._make_template_values(soltab)
                self.axes_final = [an for an in self.solaxnames if an in st_axes]
                # tec/delay tables without frequency axis are spread over the output frequencies (_unpack_h5)
                if remove_numbers(soltab) in ('tec', 'delay') and 'freq' not in self.axes_final:
                    self.axes_final.insert(self.axes_final.index('time'), 'freq')
                if len(self.polarizations) > 1 and 'pol' not in st_axes:
                    self.axes_final.insert(0, 'pol')

            if 'dir' not in self.axes_final:
                self.axes_final.insert(1 if 'pol' in self.axes_final else 0, 'dir')
            break

        return self

    @staticmethod
    def get_number_of_directions(st):
        """Number of directions in a (losoto) solution table."""
        if 'dir' in st.getAxesNames():
            return st.getAxisLen('dir')
        return 1

    def add_direction(self, source):
        """
        Add direction to the (sorted) output directions

        :param source: {name: coordinates}
        """
        self.directions.update(source)
        self.directions = OrderedDict(sorted(self.directions.items()))
        return self

    @staticmethod
    def remove_invalid_values(soltab, values, axlist):
        """
        Replace invalid values (inf, nan): phases by 0 and (diagonal) amplitudes by 1.
        Zero diagonal amplitudes are also set to 1.

        :param soltab: solution table type/name
        :param values: numpy array values
        :param axlist: list with axes

        :return: new values
        """

        def not_finite(v):
            return ~np.isfinite(v)

        def not_finite_or_zero(v):
            return ~np.isfinite(v) | (v == 0.)

        pol_axis = axlist.index('pol') if 'pol' in axlist else None
        if any(t in soltab for t in ('phase', 'tec', 'delay', 'error')):
            def fix(block):
                np.copyto(block, 0., where=not_finite(block))
        elif 'amplitude' in soltab:
            if pol_axis is None:
                def fix(block):
                    np.copyto(block, 1., where=not_finite_or_zero(block))
            elif pol_axis in (0, len(axlist) - 1):
                def fix(block):  # off-diagonals: invalid -> 0; diagonals (first and last pol): invalid or 0 -> 1
                    np.copyto(block, 0., where=not_finite(block))
                    for pol in (0, -1):
                        diagonal = block[pol, ...] if pol_axis == 0 else block[..., pol]
                        np.copyto(diagonal, 1., where=not_finite_or_zero(diagonal))
            else:
                sys.exit(f'ERROR: polarization found at unexpected axis {axlist}')
        else:
            return values

        # one pass over cache-sized blocks (elementwise, so the same result as whole-array passes)
        nblocks = max(2 * _nthreads(), -(-values.nbytes // (1024 ** 2)))
        if not _for_blocks(values.shape, lambda index: fix(values[index]), skip=pol_axis, nblocks=nblocks):
            fix(values)

        return values

    @staticmethod
    def _expand_poldim(values, dim_pol, type, haspol):
        """
        Give values a (leading) polarization axis of length dim_pol.
        Values without polarization are copied to all (diagonal) polarizations; values with 1 or 2
        polarizations are put on the diagonal (XX, YY).

        :param values: values which need to get a polarization
        :param dim_pol: number of polarizations
        :param type: phase or amplitude
        :param haspol: values already have a (leading) polarization axis

        :return: values with polarization axis
        """

        if dim_pol == 3 or dim_pol > 4:
            sys.exit('ERROR: Invalid number of polarizations.'
                     '\nOnly 1, 2, or 4 are allowed. '
                     'This corresponds to XX, (XY, YX,) YY or RR, (RL, LR,) LL.')

        if dim_pol == 4:
            print("Convert matrix to fulljones for merge")

        if values.ndim < 5 and not haspol:
            values_new = _pol_template(dim_pol, values.shape, type)
            for i in ([0, 3] if dim_pol == 4 else range(dim_pol)):
                _copy_into(values_new[i, ...], values)
        elif values.shape[0] in [1, 2] and dim_pol in [2, 4] and haspol:
            values_new = _pol_template(dim_pol, values.shape[1:], type)
            _copy_into(values_new[0, ...], values[0, ...])
            _copy_into(values_new[-1, ...], values[-1, ...])
        else:
            print('WARNING: No pol ax dimension changed.')
            return values

        return values_new

    # ---------------------------------------------------------------- merging

    def _resize_direction_axis(self, name, length, fill_value):
        """Give output array self.<name> room for length directions (the new ones filled with fill_value)."""
        values = getattr(self, name)
        dir_index = values.ndim - 4
        old_len = values.shape[dir_index]
        shape = list(values.shape)
        shape[dir_index] = length
        grown = np.empty(shape, dtype=np.result_type(values.dtype, np.float64))
        _copy_into(grown[_along(grown.ndim, dir_index, slice(0, old_len))], values)
        _copy_into(grown[_along(grown.ndim, dir_index, slice(old_len, None))], fill_value)
        setattr(self, name, grown)

    def _grow_direction_axis(self, name, fill_value):
        """
        Make room for direction self.n in output array self.<name> (new directions are unity gains).
        The capacity is reserved up front (_reserve_directions) or grows geometrically;
        _trim_direction_axes cuts it back to the directions used.
        """
        values = getattr(self, name)
        dir_index = values.ndim - 4
        if dir_index < 0:
            sys.exit('ERROR: Missing dir axes.')
        used = self._dir_used.get(name, values.shape[dir_index])
        if self.n > used:
            if self.n > values.shape[dir_index]:
                self._resize_direction_axis(name, max(self.n, 2 * values.shape[dir_index]), fill_value)
            # (re)set the directions taken into use, as if they were just appended
            values = getattr(self, name)
            values[_along(values.ndim, dir_index, slice(used, self.n))] = fill_value
            self._dir_used[name] = self.n

    def _reserve_directions(self):
        """
        Reserve room in the output arrays for all directions the inputs can add (the number of distinct
        source coordinates), so that the direction axis does not have to grow while merging.
        Skipped if that does not fit comfortably in the memory budget.
        """
        if self.merge_all_in_one or self.filtered_dir or not getattr(self, '_source_coords', None):
            return
        capacity = len(self._source_coords | {tuple(map(float, c)) for c in self.directions.values()})
        arrays = [(name, fill) for name, fill in (('phases', 0.), ('amplitudes', 1.), ('tec', 0.),
                                                  ('delay', 0.), ('error', 0.))
                  if isinstance(getattr(self, name, None), np.ndarray) and getattr(self, name).ndim >= 4]
        used = {name: getattr(self, name).shape[getattr(self, name).ndim - 4] for name, _ in arrays}
        bytes_per_direction = sum(getattr(self, name).nbytes // used[name] for name, _ in arrays)
        if bytes_per_direction * capacity > _settings['memory'] // 2:
            return
        for name, fill in arrays:
            if capacity > used[name]:
                self._resize_direction_axis(name, capacity, fill)
                self._dir_used[name] = used[name]

    def _trim_direction_axes(self):
        """Cut the output arrays back to the directions that are used."""
        for name, used in self._dir_used.items():
            values = getattr(self, name)
            dir_index = values.ndim - 4
            if values.shape[dir_index] > used:
                setattr(self, name, values[_along(values.ndim, dir_index, slice(0, used))])
        self._dir_used = {}

    def _is_phase_like(self, sol_type):
        """Soltab types that are merged into the output phases."""
        return sol_type in ('phase', 'rotation') or (sol_type == 'tec' and self.convert_tec) \
            or (sol_type == 'delay' and self.convert_delay)

    def _direction_index(self, source_coords, sol_type, min_distance):
        """
        Output direction index for a direction of an input table. A direction with the same (or, with
        min_distance, a close) coordinates as an existing output direction is merged into it; otherwise
        a new output direction is added.
        """

        if self.merge_all_in_one and self.n == 1:
            print(f'Merging direction {source_coords[0]:f},{source_coords[1]:f} with previous direction')
            if np.abs(self.directions['Dir00'][0]) > 0 and np.abs(self.directions['Dir00'][1]) > 0:
                self.add_direction({'Dir00': source_coords})  # 0.0 coordinate bug
                print(f'Adding new direction {source_coords[0]:f},{source_coords[1]:f}')
            return 0

        existing = list(self.directions.values())

        if any(np.array_equal(source_coords, list(sv)) for sv in existing):
            print(f'Direction {source_coords[0]:f},{source_coords[1]:f} already exists. Adding to this direction.')
            # matching on 5 decimals
            rounded = [[np.round(c[0], 5), np.round(c[1], 5)] for c in existing]
            return rounded.index([np.round(source_coords[0], 5), np.round(source_coords[1], 5)])

        distances = coordinate_distances(source_coords, existing) if existing else np.array([])
        if np.any(distances <= min_distance):
            idx = int(np.argmin(distances))
            closest = str(existing[idx]).replace('[', '').replace(']', '').replace('  ', ',')
            print(f'Direction {source_coords[0]:f},{source_coords[1]:f} is closer than minimal distance of '
                  f'{min_distance} to {closest}')
            return idx

        # new direction
        if np.abs(source_coords[0]) > 0 and np.abs(source_coords[1]) > 0:
            print(f'Adding new direction {source_coords[0]:f},{source_coords[1]:f}')
        idx = self.n
        self.add_direction({f'Dir{self.n:02d}': source_coords})
        if not self.merge_all_in_one:
            self.n += 1
        if self.n > 1:
            if self._is_phase_like(sol_type):
                self._grow_direction_axis('phases', 0.)
            elif sol_type == 'amplitude':
                self._grow_direction_axis('amplitudes', 1.)
            elif sol_type in ('tec', 'delay', 'error'):
                self._grow_direction_axis(sol_type, 0.)
            else:
                sys.exit(f'ERROR: Unknown solution type combinations --- {sol_type} --- '
                         f'convert_tec: {self.convert_tec} --- convert_delay: {self.convert_delay}')
        return idx

    def _combine(self, name, combine, values, idx, st, h5_name, h5num):
        """
        Combine values of one input direction into output array self.<name> (phases: add, amplitudes: multiply).
        For a diagonal x full-Jones merge, the off-diagonal terms follow from the position of the input table
        (h5num) relative to the full-Jones table in h5_tables.
        """

        out = getattr(self, name)

        if self.doublefulljones:  # store for the matrix multiplication later
            stored = self.fulljones_phases if name == 'phases' else self.fulljones_amplitudes
            stored.update({h5_name: values})

        elif self.fulljones:
            fulljones_table = 'pol' in st.getAxesNames() and st.getAxisLen('pol') == 4
            if name == 'phases':
                # Phases add, so each table's contribution to the off-diagonal terms follows from its place in
                # h5_tables relative to the fulljones table B, also for tec/delay tables, which are merged in a
                # later merge_tables call than phase000.
                if fulljones_table:
                    out[1, idx, ...] += values[1, ...]  # Bxy
                    out[2, idx, ...] += values[2, ...]  # Byx
                elif self.fulljones_h5num is None or h5num <= self.fulljones_h5num:
                    out[1, idx, ...] += values[0, ...]  # Axx * Bxy
                    out[2, idx, ...] += values[-1, ...]  # Ayy * Byx
                    print(diagfull_math)
                else:
                    out[1, idx, ...] += values[-1, ...]  # Bxy * Cyy
                    out[2, idx, ...] += values[0, ...]  # Byx * Cxx
                    print(fulldiag_math)
            else:
                # the position relative to the fulljones table decides the off-diagonal terms
                # (per table, not per direction: every direction of a table passes here)
                if fulljones_table:
                    out[1, idx, ...] = combine(out[0, idx, ...], values[1, ...])  # Axx * Bxy
                    out[2, idx, ...] = combine(out[-1, idx, ...], values[2, ...])  # Ayy * Byx
                    print(diagfull_math)
                elif self.fulljones_h5num is not None and h5num > self.fulljones_h5num:
                    out[1, idx, ...] = combine(out[1, idx, ...], values[-1, ...])  # Axy * Byy
                    out[2, idx, ...] = combine(out[2, idx, ...], values[0, ...])  # Ayx * Bxx
                    print(fulldiag_math)

            out[0, idx, ...] = combine(out[0, idx, ...], values[0, ...])  # Axx * Bxx
            out[-1, idx, ...] = combine(out[-1, idx, ...], values[-1, ...])  # Ayy * Byy

        else:
            _inplace(combine, out[:, idx, ...] if 'pol' in self.axes_current else out[idx, ...], values)
            print(diagdiag_math)

    def merge_tables(self, solset=None, soltab=None, min_distance=0.):
        """
        Merge one soltab of all input files into the output arrays.

        :param solset: solution set name
        :param soltab: solution table name
        :param min_distance: directions closer than this (degrees) are merged
        """

        def load(h5_name):
            """All HDF5 reads for one input table (done in a background thread while the previous one merges)."""
            h5 = h5parm(h5_name)
            try:
                if solset not in h5.getSolsetNames() or soltab not in h5.getSolset(solset).getSoltabNames():
                    return h5_name, None, None
                ss = h5.getSolset(solset)
                return h5_name, _SoltabSnapshot(ss.getSoltab(soltab)), ss.getSou()
            finally:
                h5.close()

        loaded = _prefetch(load, self.h5_tables, lambda r: _ahead_for(r[1].nbytes) if r[1] is not None else 1)
        for h5num, (h5_name, st, dirs) in enumerate(loaded):
            if st is None:
                continue

            sol_type = st.getType()

            print(f"Solution table from {h5_name.split('/')[-1]}")
            num_dirs = self.get_number_of_directions(st)
            print(f'This table has {num_dirs} direction(s)')

            table_values = self._unpack_h5(st, solset, soltab)

            if 'dir' in list(dirs.keys())[0].lower() and list(dirs.keys())[0][-1].isnumeric():
                dirs = OrderedDict(sorted(dirs.items()))

            for dir_idx in range(num_dirs):

                if self.filtered_dir is not None and len(self.filtered_dir) > 0 and dir_idx not in self.filtered_dir:
                    continue

                values = table_values[:, dir_idx, ...] if 'pol' in self.axes_final else table_values[dir_idx, ...]
                source_coords = dirs[list(dirs.keys())[dir_idx]]
                idx = self._direction_index(source_coords, sol_type, min_distance)

                if self._is_phase_like(sol_type):
                    self._combine('phases', np.add, values, idx, st, h5_name, h5num)
                elif sol_type == 'amplitude':
                    self._combine('amplitudes', np.multiply, values, idx, st, h5_name, h5num)
                elif sol_type in ('tec', 'delay', 'error'):
                    # tec and error are averaged over the input tables, delay is summed
                    norm = {'tec': max(self.tecnum, 1), 'error': max(self.errornum, 1), 'delay': 1}[sol_type]
                    out = getattr(self, sol_type)
                    if len(self.polarizations) > 0:
                        out[:, idx, ...] += values[:, ...] / norm
                    else:
                        out[idx, ...] += values[...] / norm

        self._trim_direction_axes()
        return self

    def matrix_multiplication(self):
        """
        Matrix multiplication for double fulljones merges
        """

        def reshape_dir(arr):
            """Add a dir axis after the pol axis."""
            shape = list(arr.shape)
            shape.insert(1, 1)
            return arr.reshape(shape)

        print(doublefulljones_math)

        pol_ax = self.axes_final.index('pol')
        if pol_ax != 0:
            sys.exit('ERROR: double fulljones merge error --> polarization axis is not 0')
        print("Calculating...")

        inputs = [(phase, self.fulljones_amplitudes.get(h5)) for h5, phase in self.fulljones_phases.items()]
        out_shape = np.broadcast_shapes(self.phases.shape, self.amplitudes.shape)
        phases_out, amplitudes_out = np.empty(out_shape), np.empty(out_shape)

        def multiply(s):
            """Jones products for the time slice s (every operation is elementwise, so slicing is exact)."""
            jones_tables = []
            for phase, amplitude in inputs:
                if amplitude is not None:
                    jones_tables.append(amplitude[..., s].astype(np.complex128) * np.exp(phase[..., s] * 1j))
                else:
                    out = np.exp(phase[..., s] * 1j)
                    out[1] = 0.
                    out[2] = 0.
                    jones_tables.append(out)
            output_table = self.amplitudes[..., s].astype(np.complex128) * np.exp(self.phases[..., s] * 1j)

            Axx = np.take(output_table, indices=[0], axis=pol_ax)
            Axy = np.zeros(Axx.shape).astype(np.complex128)
            Ayx = np.zeros(Axx.shape).astype(np.complex128)
            Ayy = np.take(output_table, indices=[3], axis=pol_ax)

            for input_table in jones_tables:
                Bxx, Bxy, Byx, Byy = (reshape_dir(np.take(input_table, indices=[i], axis=pol_ax)) for i in range(4))
                Axx, Axy, Ayx, Ayy = (Axx * Bxx + Axy * Byx,
                                      Axy * Byy + Axx * Bxy,
                                      Ayx * Bxx + Ayy * Byx,
                                      Ayy * Byy + Ayx * Bxy)

            output_table[0, ...] = Axx
            output_table[1, ...] = Axy
            output_table[2, ...] = Ayx
            output_table[3, ...] = Ayy

            phases_out[..., s] = np.angle(output_table)
            amplitudes_out[..., s] = np.abs(output_table)

        ntime = self.phases.shape[-1]
        if all(arr.shape[-1] == ntime for phase, amplitude in inputs for arr in (phase, amplitude) if arr is not None) \
                and self.amplitudes.shape[-1] == ntime:
            _run_parallel(multiply, _slices(ntime, 4 * _nthreads()))
        else:
            multiply(slice(None))

        print('Done\n')

        self.phases = phases_out
        self.amplitudes = amplitudes_out

        return self

    # ---------------------------------------------------------------- writing the output

    def _DP3_order(self, soltab):
        """
        Reorder the output arrays to the DP3 axes order (needed by other LOFAR software)

        :param soltab: Solution table

        :return: New DP3 axes
        """

        if 'pol' in self.axes_final and len(self.axes_final) == 5:
            DP3_axes = ['time', 'freq', 'ant', 'dir', 'pol']
        elif 'pol' not in self.axes_final and len(self.axes_final) == 4:
            DP3_axes = ['time', 'ant', 'dir', 'freq']
            if self.phases is not None and self.phases.ndim == 5:
                self.phases = self.phases[0]
        else:
            DP3_axes = []

        if 'phase' in soltab or ('tec' in soltab and self.convert_tec) or ('delay' in soltab and self.convert_delay):
            name = 'phases'
        elif 'amplitude' in soltab:
            name = 'amplitudes'
        elif 'tec' in soltab or 'delay' in soltab or 'error' in soltab:
            name = next(t for t in ('tec', 'delay', 'error') if t in soltab)
        else:
            return DP3_axes
        setattr(self, name, reorderAxes(getattr(self, name), self.axes_final, DP3_axes))

        return DP3_axes

    def reduce_memory_source(self):
        """
        Store the source table in 136 bytes per direction
        (Python 3 otherwise stores it with more bytes).
        """

        with tables.open_file(self.h5name_out, 'r+') as T:
            for solset in T.root._v_groups.keys():
                ss = T.root._f_get_child(solset)
                if ss.source[:][0].nbytes > 140:
                    overwrite_table(T, solset, 'source', ss.source[:])
        return self

    @staticmethod
    def keep_new_sources(current_sources, new_sources):
        """
        Remove sources from new_sources that are already in current_sources (by name or by coordinates)

        :param current_sources: current sources that need to be compared with new_sources
        :param new_sources: new sources to be add

        :return: New unique sources
        """

        current_sources_dir = [source[0].decode('UTF-8') for source in current_sources]
        current_sources_coor = [source[1] for source in current_sources]
        new_sources = [source for source in new_sources if source[0] not in current_sources_dir]
        del_index = []
        for coor in current_sources_coor:
            for n, source in enumerate(new_sources):
                if np.round(coor[0], 5) == np.round(source[1][0], 5) and np.round(coor[1], 5) == np.round(source[1][1], 5):
                    del_index.append(n)

        return [source for i, source in enumerate(new_sources) if i not in del_index]

    def create_new_dataset(self, solset, soltab):
        """
        Write the merged values of a soltab to the output h5

        :param solset: solution set name
        :param soltab: solution table name
        """

        if len(self.directions.keys()) == 0:
            return self

        h5_out = h5parm(self.h5name_out, readonly=False)
        if solset in h5_out.getSolsetNames():
            solsetout = h5_out.getSolset(solset)
        else:
            solsetout = h5_out.makeSolset(solset)

        new_sources = self.keep_new_sources(solsetout.obj.source[:], list(self.directions.items()))
        if len(new_sources) > 0:
            solsetout.obj.source.append(new_sources)

        axes_vals = {'dir': list(self.directions.keys()),
                     'ant': self.ant,
                     'freq': self.ax_freq,
                     'time': self.ax_time}

        DP3_axes = self._DP3_order(soltab)

        if 'pol' in self.axes_final:
            axes_vals.update({'pol': self.polarizations})
            self.axes_final = DP3_axes
        elif len(self.axes_final) == 4 and len(DP3_axes) > 0:
            self.axes_final = DP3_axes

        axes_vals = [v[1] for v in sorted(axes_vals.items(), key=lambda pair: self.axes_final.index(pair[0]))]
        shape_axes_vals = tuple(len(s) for s in axes_vals)

        if 'phase' in soltab:
            sol_type, name = 'phase', 'phases'
        elif 'amplitude' in soltab:
            sol_type, name = 'amplitude', 'amplitudes'
        elif 'tec' in soltab and not self.convert_tec:
            sol_type, name = 'tec', 'tec'
        elif 'delay' in soltab and not self.convert_delay:
            sol_type, name = 'delay', 'delay'
        elif 'error' in soltab:
            sol_type, name = 'error', 'error'
        else:
            sol_type = name = None

        if name is not None:
            if shape_axes_vals != getattr(self, name).shape:
                setattr(self, name, reorderAxes(getattr(self, name), self.axes_current, self.axes_final))
            values = _contiguous(getattr(self, name), np.float64)
            setattr(self, name, values)
            weights = _full(values.shape)
            print(f'Value shape after --> {weights.shape}')
            _write_soltab(solsetout, sol_type, self.axes_final, axes_vals, values, weights)

        print(f'DONE: {solset}/{soltab}')

        h5_out.close()

        return self

    def change_pol(self, single=False, nopol=False):
        """
        Change polarization dimension of the output

        :param single: if True --> leave a single polarization 'I' such that values have shape=(..., 1)
        :param nopol: if True --> remove the polarization axis
        """

        # DP3 axes order
        if self.poldim == 5 or single:
            output_axes = ['time', 'freq', 'ant', 'dir', 'pol']
        else:
            output_axes = ['time', 'ant', 'dir', 'freq']

        with tables.open_file(self.h5name_out, 'r+') as T:
            for _, _, soltab, st in list(_soltabs(T)):

                if self.poldim == 0:
                    print(f'No polarization in {st._v_parent._v_name}/{soltab}')
                    if nopol:
                        continue
                    elif single:
                        T.create_array(st, 'pol', np.array([b'I'], dtype='|S2'))
                elif self.poldim == 1:
                    st.pol._f_remove()
                    T.create_array(st, 'pol', np.array([b'I'], dtype='|S2'))
                elif single or nopol:
                    for axes in ['val', 'weight']:
                        if not np.all(st._f_get_child(axes)[..., 0] == st._f_get_child(axes)[..., -1]):
                            sys.exit(f'WARNING: {soltab}/{axes}'
                                     ' does not have the same values for XX and YY polarization.'
                                     '\nERROR: No polarization reduction will be done.'
                                     '\nERROR: Do not use --no_pol or --single_pol.')

                for axes in ['val', 'weight']:
                    if self.poldim > 0 and single:
                        newval = st._f_get_child(axes)[:, :, :, :, 0:1]
                        st.pol._f_remove()
                        T.create_array(st, 'pol', np.array([b'I'], dtype='|S2'))
                    elif nopol and self.poldim > 0:
                        newval = st._f_get_child(axes)[:, :, :, :, 0]
                        if 'pol' in st._v_children:
                            st.pol._f_remove()
                    elif self.poldim == 0 and single:
                        newval = np.expand_dims(st._f_get_child(axes)[:], len(st._f_get_child(axes).shape))
                        if 'pol' in st._v_children:
                            st.pol._f_remove()
                        T.create_array(st, 'pol', np.array([b'I'], dtype='|S2'))
                    else:
                        continue

                    old_axes = [ax for ax in _axes(st._f_get_child(axes)) + ['pol'] if ax in output_axes]
                    newval = np.transpose(newval, [old_axes.index(ax) for ax in output_axes])
                    _replace_array(T, st, axes, newval, bytes(','.join(output_axes), 'utf-8'))

                print(f"Value shape after changing poldim --> {st._f_get_child('val')[:].shape}")
                if 'pol' in st._v_children:
                    print(f'Polarization --> {st.pol[:]}')
                else:
                    print('Polarization --> no polarization axis')

        return self

    def add_h5_antennas(self):
        """
        Copy the antenna table of the first input to the output.
        """

        print(f'Add antenna table from {self.h5_tables[0]}')
        with tables.open_file(self.h5_tables[0]) as T:
            antennas = T.root.sol000.antenna[:]
        with tables.open_file(self.h5name_out, 'r+') as H:
            for solset in H.root._v_groups.keys():
                overwrite_table(H, solset, 'antenna', antennas)

        return self

    def add_ms_antennas(self, keep_h5_interstations=None):
        """
        Put the solutions on the stations of the MS: core stations get the solutions of the
        superstation ST001, stations missing in the input get unity gains.

        :param keep_h5_interstations: keep international stations from the h5 that are not in the MS
        """

        if len(self.ms) == 0:
            sys.exit("ERROR: Measurement set needed to add antennas. Use --ms.")
        print(f'Add antenna table from {self.ms[0]}')

        with _casacore_tables().table(f"{self.ms[0]}::ANTENNA", ack=False) as t:
            ms_antlist = [make_utf8(n) for n in t.getcol('NAME')]
            ms_antpos = t.getcol('POSITION')
            ms_antennas = np.array([list(zip(*(ms_antlist, ms_antpos)))], dtype=[('name', 'S16'), ('position', '<f4', (3,))])

        with tables.open_file(self.h5name_out, 'r+') as H:
            for solset in H.root._v_groups.keys():
                ss = H.root._f_get_child(solset)

                with tables.open_file(self.h5_tables[0]) as F:
                    h5_antennas = F.root._f_get_child(solset).antenna[:]

                for soltab in ss._v_groups.keys():
                    st = ss._f_get_child(soltab)
                    AXES = st.val.attrs['AXES']
                    attrsaxes = _axes(st.val)
                    antenna_index = attrsaxes.index('ant')
                    pol_index = attrsaxes.index('pol') if 'pol' in attrsaxes else None

                    h5_antlist = [make_utf8(v) for v in st.ant[:]]

                    if keep_h5_interstations:  # keep international stations if these are not in MS
                        new_antlist = [station for station in ms_antlist if 'CS' in station] + \
                                      [station for station in h5_antlist if 'ST' not in station]
                        all_antennas = [a for a in np.unique(np.append(ms_antennas, h5_antennas), axis=0)]
                        all_names = [a[0].decode('utf8') for a in all_antennas]
                        antennas_new = [all_antennas[all_names.index(na)] for na in new_antlist]
                    else:
                        new_antlist = ms_antlist
                        antennas_new = ms_antennas

                    st.ant._f_remove()
                    overwrite_table(H, solset, 'antenna', antennas_new)
                    H.create_array(st, 'ant', np.array(list(new_antlist), dtype='|S16'))

                    superstation = 'ST001' in h5_antlist
                    if superstation:
                        superstation_index = h5_antlist.index('ST001')
                    else:
                        print('No super station (ST001) in antennas.')

                    for axes in ['val', 'weight']:
                        assert axes in st._v_children, f'{axes} not in .root.{solset}.{soltab} (not in axes)'
                        h5_values = st._f_get_child(axes)[:]
                        shape = list(h5_values.shape)
                        shape[antenna_index] = len(new_antlist)
                        ms_values = np.zeros(shape)

                        for idx, antenna in enumerate(new_antlist):
                            if antenna in h5_antlist:
                                idx_h5 = h5_antlist.index(antenna)
                                ms_values[get_slices(ms_values, idx, antenna_index)] += \
                                    h5_values[get_slices(h5_values, idx_h5, antenna_index)]
                            elif 'CS' in antenna and superstation:  # core stations
                                ms_values[get_slices(ms_values, idx, antenna_index)] += \
                                    h5_values[get_slices(h5_values, superstation_index, antenna_index)]
                            elif 'amplitude' in soltab or axes == 'weight':
                                if axes == 'val':
                                    print(f'Add {antenna} to output H5 from MS')
                                ms_values[get_slices(ms_values, idx, antenna_index)] = 1
                                if pol_index is not None and axes != 'weight' and shape[pol_index] == 4:
                                    ms_values[get_double_slice(ms_values, [idx, 1], [antenna_index, pol_index])] = 0
                                    ms_values[get_double_slice(ms_values, [idx, 2], [antenna_index, pol_index])] = 0

                        _replace_array(H, st, axes, ms_values, AXES)
                    print(f'Value shape after --> {st.val.shape}')

        return self

    def add_template(self):
        """
        Add a unity phase000 or amplitude000 table if one of the two is missing.
        """

        with tables.open_file(self.h5name_out, 'r+') as H:
            soltabs = list(H.root.sol000._v_groups.keys())
            if 'amplitude000' not in soltabs and 'phase000' in soltabs:
                self.amplitudes = np.ones(H.root.sol000.phase000.val.shape)
                if len(self.polarizations) == 4:
                    self.amplitudes[..., 1] = 0.
                    self.amplitudes[..., 2] = 0.
                self.create_new_dataset('sol000', 'amplitude')
            if 'phase000' not in soltabs and 'amplitude000' in soltabs:
                self.phases = np.zeros(H.root.sol000.amplitude000.val.shape)
                self.create_new_dataset('sol000', 'phase')

        return self

    def add_weights(self, same_weights_for_all_dirs=False):
        """
        Interpolate the input weights to the output (propagate flags)

        :param same_weights_for_all_dirs: if the output has multiple directions, give all directions the
                                          product of their weights (as h5_helpers/multidir_h5.same_weights_multidir)
        """

        print("\nPropagating weights in:")
        with tables.open_file(self.h5name_out, 'r+') as H:
            for solset in H.root._v_groups.keys():
                ss = H.root._f_get_child(solset)
                soltabs = list(ss._v_groups.keys())
                final_weights = OrderedDict()  # output soltab --> weights, written once they are complete
                multidir = same_weights_for_all_dirs and any(len(st.dir[:]) > 1 for st in ss._v_groups.values())
                messages = []

                # weights of tec/delay tables that were converted to phase go to the phase table
                if self.has_converted_tec and not any('tec' in i for i in soltabs):
                    soltabs += ['tec000']
                if self.has_converted_delay and not any('delay' in i for i in soltabs):
                    soltabs += ['delay000']

                def output_soltab(soltab):
                    """Output soltab that receives the weights of soltab (tec/delay converted to phase: the phase table)."""
                    conv = next((c for c in ('tec', 'delay') if c in soltab), None)
                    phase_soltab = soltab.replace(conv, 'phase') if conv else soltab
                    return conv, phase_soltab, phase_soltab if soltab not in ss._v_groups.keys() else soltab

                last_pass = {output_soltab(soltab)[2]: n for n, soltab in enumerate(soltabs)}

                for n_pass, soltab in enumerate(soltabs):
                    print(f'{soltab}, from:')

                    conv, phase_soltab, target = output_soltab(soltab)
                    st = ss._f_get_child(target)

                    shape = st.val.shape
                    if (conv == 'tec' and self.has_converted_tec) or (conv == 'delay' and self.has_converted_delay):
                        weight_out = final_weights[phase_soltab] if phase_soltab in final_weights \
                            else ss._f_get_child(phase_soltab).weight[:]
                    else:
                        weight_out = None

                    axes_new = _axes(st.val)
                    if weight_out is None:
                        # unity weights stored with the direction axis outermost in memory (same logical shape),
                        # so that multiplying in the weights of one direction is a contiguous operation
                        dir_axis = axes_new.index('dir') if 'dir' in axes_new else 0
                        weight_out = np.moveaxis(_full((shape[dir_axis],) + shape[:dir_axis] + shape[dir_axis + 1:]),
                                                 0, dir_axis)
                    time_out, freq_out = st.time[:], st.freq[:]

                    def load(input_h5, solset=solset, soltab=soltab):
                        """All HDF5 reads for one input (done in a background thread while the previous one merges)."""
                        with tables.open_file(input_h5) as T:
                            if soltab not in T.root._f_get_child(solset)._v_groups.keys():
                                return None
                            st2 = T.root._f_get_child(solset)._f_get_child(soltab)
                            return (_axes(st2.val), st2.weight[:], st2.time[:],
                                    st2.freq[:] if 'freq' in st2._v_children else None)

                    loaded = _prefetch(load, self.h5_tables,
                                       lambda r: _ahead_for(r[1].nbytes * 4) if r is not None else 1)
                    for m, (input_h5, data) in enumerate(zip(self.h5_tables, loaded)):
                        print(input_h5)
                        if data is None:
                            print(f'{soltab} not in {input_h5}')
                            continue
                        axes, weight, time_in, freq_in = data
                        if weight.dtype.itemsize <= 4:  # float16/32: the cast is exact, and float32 compares faster
                            weight = weight.astype(np.float32, copy=False)
                        _set_where(weight, lambda w: (w > 0) & (w < 1), 1)
                        weight = weight.astype(np.float32, copy=False)  # (taking values commutes with the cast)
                        weight_axes = [a for a in axes_new if a in axes]
                        weight = reorderAxes(weight, axes, weight_axes)

                        # tables without frequency axis (e.g. tec): constant over frequency
                        if 'freq' not in axes:
                            weight_axes = [a for a in axes_new if a in axes or a == 'freq']
                            weight = np.expand_dims(weight, weight_axes.index('freq'))
                            axes = axes + ['freq']
                            freq_in = np.zeros(1)

                        # tables without direction axis (as in _unpack_h5): one direction
                        if 'dir' not in axes:
                            weight_axes = [a for a in axes_new if a in axes or a == 'dir']
                            weight = np.expand_dims(weight, weight_axes.index('dir'))
                            axes = axes + ['dir']

                        # keep only the weights of the directions that survived --filter_directions
                        if self.filtered_dir and 'dir' in weight_axes:
                            dir_axis = weight_axes.index('dir')
                            keep_dirs = [d for d in self.filtered_dir if d < weight.shape[dir_axis]]
                            if 0 < len(keep_dirs) < weight.shape[dir_axis]:
                                weight = weight.take(keep_dirs, axis=dir_axis)

                        # in case the input tables are not all different directions
                        m = min(weight_out.shape[axes_new.index('dir')] - 1, m)
                        if self.merge_all_in_one:
                            m = 0

                        newvals = self._interp_along_axis(weight, time_in, time_out, axes_new.index('time'))
                        newvals = self._interp_along_axis(newvals, freq_in, freq_out, axes_new.index('freq'))

                        weight_out = self._combine_weights(weight_out, newvals, weight, axes, axes_new, m, shape, input_h5)

                    final_weights[st._v_name] = weight_out
                    if last_pass[st._v_name] == n_pass:  # no later pass adds to these weights: write them now
                        messages += self._write_weights(st, final_weights.pop(st._v_name), multidir)

                for message in messages:
                    print(message)

        print('\n')
        return self

    def _write_weights(self, st, weight_out, multidir):
        """
        Write the weights of output soltab st, in blocks (no full contiguous copy). With multidir, all
        directions get the product of their weights. Returns the messages to print.
        """
        messages = []
        if multidir:
            axes = _axes(st.weight)
            if 'dir' in axes:
                _set_where(weight_out, lambda w: (w > 0) & (w < 1), 1)
                weight_out = np.broadcast_to(_prod(weight_out, axes.index('dir')), weight_out.shape)
            else:
                messages.append(f"WARNING: no directions in solution table: {self.h5name_out}/{st._v_name}")
        block_bytes = 64 * 1024 ** 2
        for s in _slices(weight_out.shape[0], -(-weight_out.size * st.weight.dtype.itemsize // block_bytes)):
            st.weight[s] = _contiguous(weight_out[s], st.weight.dtype)
        return messages

    def _combine_weights(self, weight_out, newvals, weight, axes, axes_new, m, shape, input_h5):
        """Multiply the interpolated input weights newvals into output weights weight_out (direction m)."""

        def unexpected_axes():
            sys.exit(f'ERROR: Upsampling of weights bug due to unexpected missing axes.\n axes from '
                     f'{input_h5}: {axes}\n axes from {self.h5name_out}: {axes_new}.\n{debug_message}')

        if weight.shape[-2] != 1 and len(weight.shape) == 5:
            print("Merge multi-dir weights")
            if weight.shape[-2] != weight_out.shape[-2]:
                sys.exit("ERROR: multi-dirs do not have equal shape.")
            if 'pol' not in axes and 'pol' in axes_new:
                newvals = np.expand_dims(newvals, axis=axes_new.index('pol'))
            for n in range(weight_out.shape[-1]):
                _inplace(np.multiply, weight_out[..., n], newvals[..., -1])

        elif weight.ndim != weight_out.ndim:  # not the same value shape
            if 'pol' not in axes and 'pol' in axes_new:
                newvals = np.expand_dims(newvals, axis=axes_new.index('pol'))
                if newvals.shape[-1] != weight_out.shape[-1]:
                    temp = _full(shape)
                    for n in range(temp.shape[-1]):
                        _inplace(np.multiply, temp[..., m, n], newvals[..., 0, 0])
                    newvals = temp
                _inplace(np.multiply, weight_out, newvals)
            else:
                unexpected_axes()

        elif set(axes) == set(axes_new) and 'pol' in axes:  # same axes
            pol_index = axes_new.index('pol')
            if weight_out.shape[pol_index] == newvals.shape[pol_index]:  # same pol numbers
                _inplace(np.multiply, weight_out[:, :, :, m, ...], newvals[:, :, :, 0, ...])
            else:  # not the same polarization axis
                if newvals.shape[pol_index] != newvals.shape[-1]:
                    sys.exit(f'ERROR: Upsampling of weights bug due to polarization axis mismatch.\n{debug_message}')
                if newvals.shape[pol_index] == 1:  # new values have only 1 pol axis
                    for i in range(weight_out.shape[pol_index]):
                        _inplace(np.multiply, weight_out[:, :, :, m, i], newvals[:, :, :, 0, 0])
                elif newvals.shape[pol_index] == 2 and weight_out.shape[pol_index] == 1:
                    for i in range(newvals.shape[pol_index]):
                        _inplace(np.multiply, weight_out[:, :, :, m, 0], newvals[:, :, :, 0, i])
                elif newvals.shape[pol_index] == 2 and weight_out.shape[pol_index] == 4:
                    _inplace(np.multiply, weight_out[:, :, :, m, 0], newvals[:, :, :, 0, 0])
                    _inplace(np.multiply, weight_out[:, :, :, m, 1], newvals[:, :, :, 0, 0] * newvals[:, :, :, 0, -1])
                    _inplace(np.multiply, weight_out[:, :, :, m, 2], newvals[:, :, :, 0, 0] * newvals[:, :, :, 0, -1])
                    _inplace(np.multiply, weight_out[:, :, :, m, -1], newvals[:, :, :, 0, -1])
                else:
                    sys.exit('ERROR: Upsampling of weights bug due to unexpected polarization mismatch.\n'
                             + debug_message)

        elif set(axes) == set(axes_new) and 'pol' not in axes:  # same axes but no pol
            dirind = axes_new.index('dir')
            if weight_out.shape[dirind] != newvals.shape[dirind] and newvals.shape[dirind] == 1:
                if len(weight_out.shape) == 4:
                    _inplace(np.multiply, weight_out[:, :, m, :], newvals[:, :, 0, :])
                elif len(weight_out.shape) == 5:
                    _inplace(np.multiply, weight_out[:, :, :, m, :], newvals[:, :, :, 0, :])
            elif weight_out.shape[dirind] != newvals.shape[dirind]:
                sys.exit('ERROR: Upsampling of weights because same direction exists multiple times in input h5 '
                         '(verify and/or update directions or add --no_weight_prop)')
            else:
                _inplace(np.multiply, weight_out, newvals)

        else:
            unexpected_axes()

        return weight_out

    def format_tables(self):
        """
        Make sure that every soltab has all directions of the source table (missing ones get unity gains).
        """

        with tables.open_file(self.h5name_out, 'r+') as H:
            for solset in H.root._v_groups.keys():
                ss = H.root._f_get_child(solset)
                sources = ss.source[:]['name']
                for soltab in ss._v_groups.keys():
                    st = ss._f_get_child(soltab)
                    dirs = st._f_get_child('dir')[:]
                    if len(sources[:]) > len(dirs):
                        difference = list(set(sources) - set(dirs))

                        newdir = list(st._f_get_child('dir')[:]) + difference
                        st._f_get_child('dir')._f_remove()
                        H.create_array(st, 'dir', np.array(newdir).astype('|S5'))

                        dir_ind = _axes(st.val).index('dir')

                        for axes in ['val', 'weight']:
                            axs = st._f_get_child(axes).attrs['AXES']
                            newval = st._f_get_child(axes)[:]
                            shape = list(newval.shape)
                            shape[dir_ind] = 1
                            fill = np.ones if ('amplitude' in soltab or axes == 'weight') else np.zeros
                            for _ in difference:
                                newval = np.append(newval, fill(shape), axis=dir_ind)
                            _replace_array(H, st, axes, newval, axs)
                    elif len(sources[:]) < len(dirs):
                        output_check(self.h5name_out)

        return self


# --------------------------------------------------------------------------------------------------
# module functions
# --------------------------------------------------------------------------------------------------

def _change_solset(h5, solset_in, solset_out, delete=True, overwrite=True):
    """
    Copy solset_in to solset_out (overwriting if overwrite) and delete solset_in if delete.

    :param h5: h5 input file
    :param solset_in: solution set name input
    :param solset_out: solution set name output
    :param delete: delete solution set input
    :param overwrite: overwrite if solution set out already exists
    """

    with tables.open_file(h5, 'r+') as H:
        H.root._f_get_child(solset_in)._f_copy(H.root, newname=solset_out, overwrite=overwrite, recursive=True)
        print(f'Succesfully copied {solset_in} to {solset_out}')
        if delete:
            H.root._f_get_child(solset_in)._f_remove(recursive=True)
            print(f'Removed {solset_in} in output')


def _clock_as_delay(h5_tables, out_dir):
    """
    Clock soltabs are delays in seconds (DP3 reads 'clock' as the old name of 'delay': phase = 2 pi freq delay).
    Inputs with clock soltabs in sol000 are replaced by temporary copies (in out_dir) where they are delay soltabs.

    :param h5_tables: input h5 tables
    :param out_dir: directory for the temporary copies

    :return: h5 tables to merge
    """

    out = []
    for n, h5 in enumerate(h5_tables):
        with tables.open_file(h5) as H:
            ss = H.root.sol000
            clocks = [name for name, st in ss._v_groups.items()
                      if remove_numbers(make_utf8(st._v_title) or name) == 'clock']
            if any(remove_numbers(name) == 'delay' for name in ss._v_groups) and clocks:
                sys.exit(f'ERROR: {h5} has both clock and delay tables: merge them in separate runs.')
        if not clocks:
            out.append(h5)
            continue
        if h5.endswith('_temph5merger.h5'):
            temph5 = h5
        else:
            temph5 = os.path.join(out_dir, f'{os.path.splitext(os.path.basename(h5))[0]}_{n}_temph5merger.h5')
            shutil.copy(h5, temph5)
        print(f'Merging the clock tables of {h5} as delay tables')
        with tables.open_file(temph5, 'r+') as H:
            for name in clocks:
                H.rename_node(H.root.sol000._f_get_child(name), name.replace('clock', 'delay'))
                H.root.sol000._f_get_child(name.replace('clock', 'delay'))._v_title = 'delay'
        out.append(temph5)
    return out


def output_check(h5):
    """
    Validate output by checking and comparing tables.

    :param h5: h5 file

    :return: True if output passed
    """

    print('\nChecking output...')

    with tables.open_file(h5) as H:

        assert len(list(H.root._v_groups.keys())) == 1, \
            f'More than 1 solset in {list(H.root._v_groups.keys())}. Only 1 is allowed for h5_merger.py.'

        for solset in H.root._v_groups.keys():

            assert 'sol' in solset, f'{solset} is a wrong solset name, should be sol***'
            ss = H.root._f_get_child(solset)

            antennas = ss.antenna
            assert antennas.attrs.FIELD_0_NAME == 'name', f'No name in {solset}/antenna'
            assert antennas.attrs.FIELD_1_NAME == 'position', f'No coordinate in {solset}/antenna'

            sources = ss.source
            assert sources.attrs.FIELD_0_NAME == 'name', f'No name in {solset}/source'
            assert sources.attrs.FIELD_1_NAME == 'dir', f'No coordinate in {solset}/source'

            for soltab in ss._v_groups.keys():
                st = ss._f_get_child(soltab)
                assert st.val.shape == st.weight.shape, \
                    f'weight {st.weight.shape} and values {st.val.shape} do not have same shape'

                for pd in ['pol', 'dir']:
                    assert not (st.val.ndim == 5 and pd not in st._v_children), \
                        f'{solset}/{soltab}/{pd} is missing'

                for fta in ['freq', 'time', 'ant']:
                    assert fta in st._v_children, f'{solset}/{soltab}/{fta} is missing'

                for vw in ['val', 'weight']:
                    assert 'AXES' in st._f_get_child(vw).attrs._f_list("user"), \
                        f'AXES missing in {solset}/{soltab}/{vw}'

                for ax_index, ax in enumerate(_axes(st.val)):
                    assert st.val.shape[ax_index] == len(st._f_get_child(ax)[:]), \
                        f'{ax} length is not matching with dimension from val in {solset}/{soltab}/{ax}'
                    if ax == 'ant':
                        assert len(antennas[:]) == len(st._f_get_child(ax)[:]), \
                            f'{solset}/antenna and {solset}/{soltab}/{ax} do not have same length'
                    if ax == 'dir':
                        assert len(sources[:]) == len(st._f_get_child(ax)[:]), \
                            f'{solset}/source and {solset}/{soltab}/{ax} do not have same length'

                # phase and amplitude must have the same shapes
                for soltab1 in ss._v_groups.keys():
                    if ('phase' in soltab or 'amplitude' in soltab) and ('phase' in soltab1 or 'amplitude' in soltab1):
                        st1 = ss._f_get_child(soltab1)
                        assert st.val.shape == st1.val.shape, \
                            f'{solset}/{soltab}/val shape: {st.weight.shape}{solset}/{soltab1}/val shape: {st1.weight.shape}'

    print('Awesome! Output has all necessary information and correct dimensions.')

    return True


def _get_rm_freqs(ms_files, h5_time_freq, h5_tables):
    """
    Frequency axis on which a rotationmeasure table is evaluated (same priority as MergeH5 uses for its output axis)
    """

    if isinstance(h5_time_freq, str):
        with tables.open_file(h5_time_freq) as T:
            return T.root.sol000.phase000.freq[:]

    ms = glob(ms_files) if isinstance(ms_files, str) else (ms_files or [])
    if len(ms) > 0 and not h5_time_freq:
        freqs = _ms_freqs(ms)
    else:
        freqs = np.array([])
        for h5_name in h5_tables:
            with tables.open_file(h5_name) as H:
                for _, _, _, st in _soltabs(H):
                    if 'freq' in _axes(st.val):
                        freqs = np.append(freqs, st.freq[:])
    return np.sort(np.unique(freqs))


def split_rotation(h5_in, freqs=None):
    """
    Split a rotation (rotation000 or rotationmeasure000) table from an h5 into a separate h5 with the
    rotation as full-Jones phase/amplitude matrix (Eq. B1 in https://www.aanda.org/articles/aa/pdf/2019/02/aa33867-18.pdf),
    and an h5 with the other (phase/amplitude) tables, if any.

    :param h5_in: input h5
    :param freqs: frequencies [Hz] to evaluate a rotationmeasure table on (rotation angle = RM * lambda^2)

    :return: rotation h5, phase/amplitude h5 (None if the input has only a rotation table)
    """

    rot_h5 = f'{h5_in}.rotation.h5'
    shutil.copy(h5_in, rot_h5)

    with tables.open_file(rot_h5, 'r') as H:
        rotnames = [st for st in H.root.sol000._v_groups.keys() if 'rotation' in st]
        if len(rotnames) != 1:
            sys.exit(f'ERROR: expected exactly one rotation table in {h5_in}, found {rotnames}')
        rotname = rotnames[0]
        # the other soltabs (phase, amplitude, tec, delay, ...) go into the copy without the
        # rotation; the rotation copy keeps only the phase/amplitude built from the rotation
        others = [st for st in H.root.sol000._v_groups.keys() if st != rotname]

    phaseamp_h5 = None
    if others:
        phaseamp_h5 = f'{h5_in}.phase_amp.h5'
        shutil.copy(h5_in, phaseamp_h5)
        with tables.open_file(phaseamp_h5, 'r+') as H:
            H.remove_node("/sol000", rotname, recursive=True)

    with tables.open_file(rot_h5, 'r+') as H:
        rt = H.root.sol000._f_get_child(rotname)
        axlist = _axes(rt.val)
        rot = rt.val[:]
        rot_freq = rt.freq[:]
        rot_w = rt.weight[:] if 'weight' in rt._v_children.keys() else np.ones(rot.shape)

        # rotation measure --> rotation angle per frequency
        if 'rotationmeasure' in rotname:
            if 'freq' in axlist:
                freq_shape = [1] * rot.ndim
                freq_shape[axlist.index('freq')] = -1
                rot = rot * ((SPEED_OF_LIGHT / rot_freq) ** 2).reshape(freq_shape)
            else:
                if freqs is None or len(freqs) == 0:
                    print(f'WARNING: no frequency axis available to evaluate {rotname} on, '
                          f'using its reference frequency only. Better provide --ms.')
                    freqs = rot_freq
                rot = rot[..., None] * (SPEED_OF_LIGHT / np.array(freqs)) ** 2
                rot_w = np.broadcast_to(rot_w[..., None], rot.shape)
                axlist.append('freq')
                rot_freq = np.array(freqs)

        axes = bytes(f"{','.join(axlist)},pol", 'utf-8')
        jones = np.stack([np.cos(rot), -np.sin(rot), np.sin(rot), np.cos(rot)], axis=-1)  # XX, XY, YX, YY
        new_values = {'phase000': np.angle(jones), 'amplitude000': np.abs(jones)}

        # (re)build phase000/amplitude000 on the axes of the rotation table, so that axes and values always match
        for st_name, st_type in [('phase000', 'phase'), ('amplitude000', 'amplitude')]:
            if st_name in H.root.sol000._v_groups.keys():
                H.remove_node("/sol000", st_name, recursive=True)
            H.create_group('/sol000', st_name, st_type)
            H.create_array(f'/sol000/{st_name}', 'time', rt.time[:])
            H.create_array(f'/sol000/{st_name}', 'ant', rt.ant[:])
            H.create_array(f'/sol000/{st_name}', 'freq', rot_freq)
            H.create_array(f'/sol000/{st_name}', 'dir', rt.dir[:])

        H.remove_node("/sol000", rotname, recursive=True)
        for st_name in list(H.root.sol000._v_groups.keys()):
            if st_name not in ('phase000', 'amplitude000'):
                H.remove_node("/sol000", st_name, recursive=True)

        # the rotation's weights (flags) on all four correlations
        new_weights = np.repeat(np.asarray(rot_w, dtype=float)[..., None], 4, axis=-1)
        for st_name in ('phase000', 'amplitude000'):
            H.create_array(f'/sol000/{st_name}', 'weight', new_weights.copy())
        for st_name in ('phase000', 'amplitude000'):
            H.create_array(f'/sol000/{st_name}', 'val', new_values[st_name])
        for st_name in ('phase000', 'amplitude000'):
            H.create_array(f'/sol000/{st_name}', 'pol', np.array(FULLJONES_POLS))
            st = H.root.sol000._f_get_child(st_name)
            st.val.attrs['AXES'] = axes
            st.weight.attrs['AXES'] = axes

    return rot_h5, phaseamp_h5


def h5_check(h5):
    """
    Print a summary of an h5 solution file

    :param h5: h5 solution file
    """

    print(f'%%%%%%%%%%%%%%%%%%%%%%%%%\nSOLUTION FILE CHECK START\n%%%%%%%%%%%%%%%%%%%%%%%%%\n\nSolution file name:\n{h5}')
    with tables.open_file(h5) as H:
        solsets = list(H.root._v_groups.keys())
        solset_list = '\n'.join(solsets)
        print(f'\nFollowing solution sets in {h5}:\n{solset_list}')
        for solset in solsets:
            ss = H.root._f_get_child(solset)
            soltabs = list(ss._v_groups.keys())
            soltab_list = '\n'.join(soltabs)
            print(f'\nFollowing solution tables in {solset}:\n{soltab_list}')
            stations = ', '.join(make_utf8(a) for a in list(ss.antenna[:]['name']))
            print(f'\nFollowing stations in {solset}:\n{stations}')
            sources = '\n'.join(f"{make_utf8(a['name'])}-->{[a['dir'][0], a['dir'][1]]}" for a in list(ss.source[:]))
            print(f'\nFollowing sources in {solset}:\n{sources}')
            for soltab in soltabs:
                st = ss._f_get_child(soltab)
                for table in ['val', 'weight']:
                    path = '/'.join([solset, soltab, table])
                    axes = make_utf8(st._f_get_child(table).attrs["AXES"])
                    print(f'\n{path} axes:\n{axes}')
                    print(f'{path} shape:\n{st._f_get_child(table).shape}')
                    if table == 'weight':
                        weights = st._f_get_child(table)[:]
                        flagged = np.round(np.sum(weights == 0.) / weights.size * 100, 2)
                        print(f'{path} flagged:\n{flagged}%')
                    if 'pol' in axes:
                        pols = ','.join(make_utf8(p) for p in list(st._f_get_child('pol')[:]))
                        print(f'{solset}/{soltab}/pol:\n{pols}')
                    if 'time' in axes and len(st.time[:]) > 1:
                        print(f'{solset}/{soltab}/time time resolution:\n{np.diff(st.time[:])[0]}')
                    if 'freq' in axes and len(st.freq[:]) > 1:
                        print(f'{solset}/{soltab}/freq resolution:\n{np.diff(st.freq[:])[0]}')
    print('\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%\nSOLUTION FILE CHECK FINISHED\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n')


def move_source_in_sourcetable(h5, overwrite=False, dir_idx=None, dra_degrees=0, ddec_degrees=0):
    """
    Shift the coordinates of one direction in the source table

    :param h5: h5 file
    :param overwrite: overwrite input file. If False -> write to <name>_upd.h5
    :param dir_idx: direction index
    :param dra_degrees: change of right ascension in degrees
    :param ddec_degrees: change of declination in degrees
    """

    if not overwrite:
        shutil.copy(h5, h5.replace('.h5', '_upd.h5'))
        h5 = h5.replace('.h5', '_upd.h5')
    with tables.open_file(h5, 'r+') as H:
        sources = H.root.sol000.source[:]
        sources[dir_idx][1][0] += _degree_to_radian(dra_degrees)
        sources[dir_idx][1][1] += _degree_to_radian(ddec_degrees)
        overwrite_table(H, 'sol000', 'source', sources)


def check_overlap(h5_tables, check_type='freq'):
    """
    Warn if the frequency bands or time slots of the h5 tables do not overlap.

    :param h5_tables: List of h5parm input tables.
    :param check_type: 'freq' or 'time'
    """

    def _get_data(H):
        """Time or freq values of phase000 (or amplitude000), None if neither exists."""
        for soltab in ('phase000', 'amplitude000'):
            try:
                return H.get_node(f'/sol000/{soltab}/{check_type}')[:]
            except tables.NoSuchNodeError:
                continue
        return None

    data = {}
    for h5 in h5_tables:
        with tables.open_file(h5, mode='r') as H:
            data[h5] = _get_data(H)

    for h51 in h5_tables:
        for h52 in h5_tables:
            if h51 == h52 or data[h51] is None or data[h52] is None:
                continue
            # a table with one time slot is applied as a constant, nothing is interpolated
            # (its time is the centre of the solution interval, which can lie past the data)
            if check_type == 'time' and (len(data[h51]) == 1 or len(data[h52]) == 1):
                continue
            if data[h52].max() < data[h51].min():
                if check_type == 'freq':
                    print(f"WARNING: Frequency bands between {h51} and {h52} do not overlap. "
                          "You might want to use --freq_concat to merge over different frequency bands.")
                else:
                    print(f"WARNING: Time slots between {h51} and {h52} do not overlap. "
                          "This might result in interpolation issues.")


def _has_free_space(h5, tolerance=0.05):
    """True if the file is noticeably larger than its data (removed nodes leave unused space; then repack)."""
    with tables.open_file(h5) as H:
        data = sum(leaf.size_on_disk for leaf in H.walk_nodes('/', classname='Leaf'))
    return os.path.getsize(h5) > (1 + tolerance) * data + 1024 ** 2


def _copy_config_to_output(h5_out, h5_tables):
    """Transfer the facetselfcal parameters and version of the inputs to a multi-dir merged h5parm."""
    try:
        configs = ''
        for h5 in h5_tables:
            config = get_config_from_h5(h5, printlog=False)
            configs += f'Solution file ==> {h5}\n{config}\n'
        add_config_to_h5(h5_out, configs)
        add_version_to_h5(h5_out, get_facetselfcal_version_from_h5(h5_tables[0], False))
    except Exception:
        # no version logged in h5 (old h5_merger of facetselfcal)
        pass


def merge_h5(h5_out=None, h5_tables=None, ms_files=None, h5_time_freq=None, time_res=None, freq_res=None, convert_tec=True, merge_all_in_one=False,
             lin2circ=False, circ2lin=False, add_directions=None, single_pol=None, no_pol=None, use_solset='sol000',
             filtered_dir=None, add_cs=None, add_ms_stations=None, check_output=None, freq_av=None, time_av=None,
             propagate_weights=True, freq_concat=None, time_concat=None, no_antenna_crash=None,
             output_summary=None, min_distance=0., ncpu=None, max_memory=None, pol_basis=None,
             compact_axes=False):
    """
    Merge h5 tables.

    :param h5_out (string): h5 table name out (None: only print a summary of the inputs)
    :param h5_tables (string or list): h5 tables to merge
    :param ms_files (string or list): ms files
    :param h5_time_freq (str or boolean): h5 file to take freq and time axis from (True: from all inputs)
    :param time_res: time resolution of the output in seconds
    :param freq_res: frequency resolution of the output in kHz
    :param freq_av (int): averaging factor frequency axis
    :param time_av (int): averaging factor time axis
    :param convert_tec (boolean): convert TEC (and delay) to phase or not
    :param merge_all_in_one: merge all in one direction
    :param lin2circ: boolean for linear to circular conversion
    :param circ2lin: boolean for circular to linear conversion
    :param add_directions: add default directions by giving a list of directions (coordinates)
    :param single_pol: only one polarization
    :param no_pol: no polarization output
    :param use_solset: use specific solset number
    :param filtered_dir: keep only these direction indices of the input tables. Only lists allowed.
    :param add_cs: use MS to replace super station with core station
    :param add_ms_stations: return only stations from Measurement set
    :param check_output: check if output has all correct output information
    :param propagate_weights: interpolate weights and return in output file
    :param freq_concat: concat freq blocks
    :param time_concat: concat time blocks
    :param no_antenna_crash: do not crash if antenna tables are not the same between h5s
    :param output_summary: print solution file output
    :param min_distance: Minimal coordinate distance between sources for merging directions (in degrees). If smaller, directions will be merged together.
    :param ncpu: number of threads (default: all CPUs available to the job, see h5_helpers/resources.py)
    :param max_memory: memory budget in GB (default: memory available to the job)
    :param pol_basis: polarization basis of the inputs, 'linear' or 'circular' (default: from the polarization
                      names). Needed to merge inputs named XX, YY with inputs named RR, LL: XX, YY solutions of
                      circular data (from solvers that always write XX, YY) are merged as circular with 'circular'.
                      The output polarizations are named in this basis.
    :param compact_axes: keep only the times and channels of ms_files that DP3 applycal (nearest-neighbour
                         lookup) needs to give every MS slot and channel the solutions of the full MS grid:
                         the first and last time and channel of every run with the same solutions in all
                         inputs. Needs ms_files; not with h5_time_freq, time_res, freq_res, time_av, freq_av,
                         time_concat or freq_concat.
    """

    tables.file._open_files.close_all()

    _settings['nthreads'] = int(ncpu) if ncpu else available_cpus()
    _settings['memory'] = int(max_memory * 1024 ** 3) if max_memory else available_memory()
    if _settings['nthreads'] > 1:
        release_freed_memory_to_os()  # otherwise the worker threads' temporary arrays stay allocated
    print(f"Using {_settings['nthreads']} threads and a memory budget of {_settings['memory'] / 1024 ** 3:.1f} GB")

    h5_tables = glob(h5_tables) if isinstance(h5_tables, str) else list(h5_tables)

    if h5_out is None:
        for h5check in h5_tables:
            h5_check(h5check)
        return

    # the output may not be one of the inputs (also not as a different path to the same file)
    if h5_out in h5_tables or os.path.realpath(h5_out) in [os.path.realpath(h5) for h5 in h5_tables]:
        sys.exit('ERROR: output h5 file cannot be in your input h5 files.\n'
                 'Change your --h5_out and --h5_tables input.')
    elif os.path.exists(h5_out):
        os.remove(h5_out)

    # the merging runs on sol000: copy other solsets to temporary files with sol000
    if use_solset != 'sol000':
        for h5_ind, h5 in enumerate(h5_tables):
            temph5 = h5.replace('.h5', '_temph5merger.h5')
            print(f'Using different solset. Make temporary h5 file: {temph5}')
            shutil.copy(h5, temph5)
            _change_solset(temph5, use_solset, 'sol000')
            h5_tables[h5_ind] = temph5

    clock_inputs = list(h5_tables)
    h5_tables = _clock_as_delay(h5_tables, os.path.dirname(os.path.abspath(h5_out)))
    # temporary copies with delay tables --> their input
    temp_tables = {h5: h5_in for h5, h5_in in zip(h5_tables, clock_inputs) if h5 != h5_in}

    # polarization basis of the inputs (stops on inconsistent names or conversions)
    out_basis = merge_pol_basis(h5_tables, pol_basis=pol_basis, lin2circ=lin2circ, circ2lin=circ2lin)
    if out_basis is not None:
        print(f'Polarization basis of the solutions: {out_basis}')

    # rotation tables are split off and converted to full-Jones tables
    if any(has_rotation(h) for h in h5_tables):
        rm_freqs = _get_rm_freqs(ms_files, h5_time_freq, h5_tables)
        expanded = []
        for h5_in in h5_tables:
            if has_rotation(h5_in):
                print(f"Rotation table in {h5_in} splitting table into fulljones for correct merging")
                rot_h5, phaseamp_h5 = split_rotation(h5_in, freqs=rm_freqs)
                expanded += [rot_h5] if phaseamp_h5 is None else [phaseamp_h5, rot_h5]
            else:
                expanded.append(h5_in)
        h5_tables = expanded

    # extra directions are added as unity-gain template tables
    if add_directions:
        outcoor = add_directions if isinstance(add_directions, list) else ast.literal_eval(add_directions)
        if np.array(outcoor).ndim == 1:
            Template(h5_tables[0], 'add_dir.h5').make_template(outcoor)
            h5_tables += ['add_dir.h5']
            print(f"Added mock direction add_dir.h5 with coordinates {outcoor}")
        elif np.array(outcoor).ndim > 1:
            for n, coor in enumerate(outcoor):
                Template(h5_tables[0], f'add_dir_{n}.h5').make_template(coor)
                h5_tables += [f'add_dir_{n}.h5']
                print(f"Added mock direction add_dir_{n}.h5 with coordinates {outcoor}")

    table_list = '\n'.join(h5_tables)
    print('\n##################################\nSTART MERGE HDF5 TABLES FOR LOFAR\n##################################'
          f'\n\nMerging the following tables:\n{table_list}\n')

    if not freq_concat:
        check_overlap(h5_tables, 'freq')
    if not time_concat:
        check_overlap(h5_tables, 'time')
    if freq_concat and time_concat:
        sys.exit("ERROR: Cannot do both time and frequency concat (ask Jurjen for assistance to implement this feature)")

    # convert_tec also converts delay to phases, as we don't use them separately (yet)
    merge = MergeH5(h5_out=h5_out, h5_tables=h5_tables, ms_files=ms_files, convert_tec=convert_tec, convert_delay=convert_tec,
                    merge_all_in_one=merge_all_in_one, h5_time_freq=h5_time_freq, time_res=time_res, freq_res=freq_res,
                    filtered_dir=filtered_dir, no_antenna_crash=no_antenna_crash, freq_concat=freq_concat,
                    time_concat=time_concat, compact_axes=compact_axes)

    if compact_axes and (time_av or freq_av):
        sys.exit('ERROR: compact axes cannot be combined with time_av or freq_av')

    if time_av:
        print(f"Time averaging with factor {time_av}")
        if len(merge.ax_time) >= time_av:
            merge.ax_time = running_mean(merge.ax_time, time_av)[::int(time_av)]
        else:
            print("WARNING: Time averaging factor larger than time axis, no averaging applied")

    if freq_av:
        print(f"Frequency averaging with factor {freq_av}")
        if len(merge.ax_freq) >= freq_av:
            merge.ax_freq = running_mean(merge.ax_freq, freq_av)[::int(freq_av)]
        else:
            print("WARNING: Frequency averaging factor larger than frequency axis, no averaging applied")

    merge.get_allkeys()

    # merge the soltabs group by group
    print(merge.all_soltabs)
    for st_group in merge.all_soltabs:
        if len(st_group) == 0:
            continue
        for st in st_group:
            if 'rotation' in st:
                continue
            merge.get_model_h5('sol000', st)
            merge.merge_tables('sol000', st, min_distance)
        if not merge.doublefulljones:
            if merge.convert_tec and any(t in st_group[0] for t in ('phase', 'tec', 'delay')):
                # tec and delay are merged in phase
                merge.create_new_dataset('sol000', 'phase')
            elif 'rotation' not in st:
                merge.create_new_dataset('sol000', st)

    if merge.doublefulljones:
        merge.matrix_multiplication()
        merge.create_new_dataset('sol000', 'phase')
        merge.create_new_dataset('sol000', 'amplitude')

    merge.release_merged_arrays()  # everything is in the output h5 now
    merge.format_tables()

    if propagate_weights:
        merge.add_weights(same_weights_for_all_dirs=len(h5_tables) > 1)

    # antennas
    if (add_cs or add_ms_stations) and len(merge.ms) == 0:
        sys.exit('ERROR: --add_cs and --add_ms_stations need an MS, given with --ms.')
    if add_cs:
        merge.add_ms_antennas(keep_h5_interstations=True)
    elif add_ms_stations:
        merge.add_ms_antennas(keep_h5_interstations=False)
    else:
        merge.add_h5_antennas()

    tables.file._open_files.close_all()

    merge.add_template()
    merge.reduce_memory_source()

    # name the output polarizations in the basis of the inputs
    if out_basis is not None:
        set_h5_pol_basis(h5_out, out_basis)

    if no_pol:
        print('Remove polarization')
        merge.change_pol(nopol=True)
    elif single_pol or merge.poldim == 0:
        print('Make a single polarization')
        merge.change_pol(single=True)

    # polarization conversion
    if lin2circ and circ2lin:
        sys.exit('Both polarization conversions are given, please choose 1.')
    elif lin2circ or circ2lin:
        if lin2circ:
            h5_polchange = f'{h5_out[:-3]}_circ.h5'
            print('\nPolarization will be converted from linear to circular')
        else:
            h5_polchange = f'{h5_out[:-3]}_lin.h5'
            print('\nPolarization will be converted from circular to linear')

        Pol = PolChange(h5_in=h5_out, h5_out=h5_polchange)
        Pol.create_template('phase')
        if Pol.G.ndim > 1:
            Pol.create_template('amplitude')
        Pol.create_new_gain_table(lin2circ, circ2lin)
        Pol.add_antenna_source_tables()

        shutil.move(h5_polchange, h5_out)

    for h5 in h5_tables:
        if '_temph5merger.h5' in h5:
            os.remove(h5)
    for h5 in temp_tables:
        if os.path.exists(h5):
            os.remove(h5)

    if check_output:
        output_check(h5_out)

    print(f'\nSee output file --> {h5_out}\n\n###################\nEND MERGE H5 TABLES \n###################\n')

    tables.file._open_files.close_all()

    if not merge_all_in_one and len(h5_tables) > 1:
        _copy_config_to_output(h5_out, [temp_tables.get(h5, h5) for h5 in h5_tables])

    if _has_free_space(h5_out):
        repack(h5_out)

    if output_summary:
        h5_check(h5_out)


# --------------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------------

def parse_input():
    """
    Command line argument parser

    :return: arguments in correct format
    """

    parser = ArgumentParser(description='h5parm merger script for merging h5parms containing phase and/or amplitude solutions for calibrating LOFAR observations')
    parser.add_argument('-out', '--h5_out', type=str, help='Solution file output name. This name cannot be in the list of input solution files.')
    parser.add_argument('-in', '--h5_tables', type=str, nargs='+', help='Solution files to merge (can be both given as list with wildcard or string).', required=True)
    parser.add_argument('-ms', '--ms', type=str, help='Measurement Set input files (can be both given as list with wildcard or string).')
    parser.add_argument('--h5_time_freq', type=str, help='Solution file to use time and frequency arrays from. This is useful if the input solution files do not have the preferred time/freq resolution. '
                             'Input can be boolean (true/fals or 1/0) to use all h5 files or input can be 1 specific h5 file (<H5.h5>).')
    parser.add_argument('--time_res', type=float, help='Time resolution of output h5parm in seconds.')
    parser.add_argument('--freq_res', type=float, help='Frequency resolution of output h5parm in kHz.')
    parser.add_argument('--time_av', type=int, help='Time averaging factor.')
    parser.add_argument('--freq_av', type=int, help='Frequency averaging factor.')
    parser.add_argument('--keep_tec', action='store_true', help='Do not convert TEC (and delay) to phase.')
    parser.add_argument('--merge_all_in_one', action='store_true', help='Merge all solutions into one direction.')
    parser.add_argument('--lin2circ', action='store_true', help='Transform linear polarization to circular.')
    parser.add_argument('--circ2lin', action='store_true', help='Transform circular polarization to linear.')
    parser.add_argument('--pol_basis', type=str, default=None, choices=['linear', 'circular'],
                        help='Polarization basis of the input solutions (default: from their polarization names). '
                             'Needed to merge solutions named XX, YY with solutions named RR, LL: solvers that '
                             'always name the polarizations XX, YY also do so for circular data, give circular '
                             'if the XX, YY solutions were solved on circular data. The output polarizations '
                             'are named in this basis.')
    parser.add_argument('--add_directions', default=None, help='Add direction with amplitude 1 and phase 0 (example: --add_directions [0.73,0.12]).')
    parser.add_argument('--single_pol', action='store_true', default=None, help='Return only a single polarization axis if both polarizations are the same.')
    parser.add_argument('--no_pol', action='store_true', default=None, help='Remove polarization axis if both polarizations are the same.')
    parser.add_argument('--usesolset', type=str, default='sol000', help='Choose a solset to merge from your input solution files (only necessary if not sol000 is used).')
    parser.add_argument('--filter_directions', type=str, default=None, help='Keep only these indexed directions of the input solution files (example: --filter_directions [2, 3]).')
    parser.add_argument('--add_cs', action='store_true', default=None, help='Add core stations to antenna output from MS (needs --ms).')
    parser.add_argument('--add_ms_stations', action='store_true', default=None, help='Use only antenna stations from measurement set (needs --ms). Note that this is different from --add_cs, as it does not keep the international stations if these are not in the MS.')
    parser.add_argument('--no_weight_prop', action='store_true', default=None, help='No interpolation of weights.')
    parser.add_argument('--no_antenna_crash', action='store_true', default=None, help='Do not check if antennas are in h5.')
    parser.add_argument('--output_summary', action='store_true', default=None, help='Give output summary.')
    parser.add_argument('--check_output', action='store_true', default=None, help='Check if the output has all the correct output information.')
    parser.add_argument('--merge_diff_freq', action='store_true', default=None, help='Merging tables over different frequency bands --> same as old "freq_concat" setting')
    parser.add_argument('--time_concat', action='store_true', default=None, help='Merging tables over different time slots (ensuring correct interpolation)')
    parser.add_argument('--freq_concat', action='store_true', default=None, help='Merging tables over different frequency bands (ensuring correct interpolation) --> same as old "merge_diff_freq" setting')
    parser.add_argument('--compact_axes', action='store_true', default=None,
                        help='Keep only the times and channels of the --ms grid that nearest-neighbour lookup (as in '
                             'DP3 applycal) needs to give every MS time slot and channel the same solutions as the '
                             'full MS grid: the first and last time and channel of every run with the same '
                             'solutions in all input tables. Needs --ms.')
    parser.add_argument('--ncpu', type=int, default=None, help='Number of threads (default: all CPUs available to the job, also under SLURM; or set H5_MERGER_NCPU).')
    parser.add_argument('--max_memory', type=float, default=None, help='Memory budget in GB (default: memory available to the job, also under SLURM; or set H5_MERGER_MAX_MEMORY_GB).')
    parser.add_argument('--min_distance', type=float, help='Minimal coordinate distance between sources for merging directions (in degrees). If smaller, directions will be merged together.', default=0.)

    args = parser.parse_args()

    if 'sol' not in args.usesolset or sum(c.isdigit() for c in args.usesolset) != 3:
        sys.exit(f'{args.usesolset} not an accepted name. Only sol000, sol001, sol002, ... are accepted names for solsets.')

    if args.filter_directions:
        if not (args.filter_directions.startswith("[") and args.filter_directions.endswith("]")):
            sys.exit('--filter_directions given but no list format. Please pass a list to --filter_directions.')
        filtered_dir = args.filter_directions.replace(' ', '').replace('[', '').replace(']', '').split(',')
        if not all(v.isdigit() for v in filtered_dir):
            sys.exit('--filter_directions can only have integers in the list.')
        args.filter_directions = [int(v) for v in filtered_dir]
    else:
        args.filter_directions = []

    # h5 tables: a list string "[a.h5,b.h5]", one (quoted) space-separated string, wildcards, or separate arguments
    h5_tables = args.h5_tables
    if '[' in h5_tables[0]:
        h5_tables = h5_tables[0].replace('[', '').replace(']', '').replace(' ', '').split(',')
    if len(h5_tables) == 1:
        h5_tables = h5_tables[0].split() if ' ' in h5_tables[0] else glob(h5_tables[0])
        if len(h5_tables) == 0:
            sys.exit("ERROR: parsing of input h5s failed")
    else:
        h5_tables = [f for h5 in h5_tables for f in glob(h5)]
    args.h5_tables = h5_tables

    if args.h5_time_freq is not None:
        if args.h5_time_freq.lower() == 'true' or str(args.h5_time_freq) == '1':
            args.h5_time_freq = True
        elif args.h5_time_freq.lower() == 'false' or str(args.h5_time_freq) == '0':
            args.h5_time_freq = False
    else:
        args.h5_time_freq = False

    return args


def main():
    """
    Main function
    """

    args = parse_input()

    if args.merge_diff_freq:
        print('WARNING: --merge_diff_freq given, please use --freq_concat.')

    merge_h5(h5_out=args.h5_out,
             h5_tables=args.h5_tables,
             ms_files=args.ms,
             h5_time_freq=args.h5_time_freq,
             time_res=args.time_res,
             freq_res=args.freq_res,
             convert_tec=not args.keep_tec,
             merge_all_in_one=args.merge_all_in_one,
             lin2circ=args.lin2circ,
             circ2lin=args.circ2lin,
             add_directions=args.add_directions,
             single_pol=args.single_pol,
             no_pol=args.no_pol,
             use_solset=args.usesolset,
             filtered_dir=args.filter_directions,
             add_cs=args.add_cs,
             add_ms_stations=args.add_ms_stations,
             check_output=args.check_output,
             time_av=args.time_av,
             freq_av=args.freq_av,
             propagate_weights=not args.no_weight_prop,
             freq_concat=args.merge_diff_freq or args.freq_concat,
             time_concat=args.time_concat,
             no_antenna_crash=args.no_antenna_crash,
             output_summary=args.output_summary,
             min_distance=args.min_distance,
             ncpu=args.ncpu,
             max_memory=args.max_memory,
             pol_basis=args.pol_basis,
             compact_axes=args.compact_axes)


if __name__ == '__main__':
    main()
