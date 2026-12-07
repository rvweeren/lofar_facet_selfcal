"""
Lossless compression of h5parm solution files (HDF5 shuffle + gzip).

DP3, losoto and h5_merger write h5parm datasets uncompressed and unchunked. HDF5 compresses
only chunked datasets, and decompression is done by the HDF5 library on reading, so DP3
(applycal, DDECal applycal and initialsolutions), WSClean (-apply-facet-solutions) and the Python
readers (pytables/losoto, h5py) read the compressed files without changes. DP3 cannot write
compressed files itself: a file it writes again (ddecal.h5parm) is replaced by a new
uncompressed one.

compress_h5parm rewrites a file: numeric datasets of at least MIN_DATASET_BYTES become chunked
datasets with the standard HDF5 shuffle and gzip (deflate) filters; everything else is copied
as it is. Only these two filters are used: they are part of every HDF5 build, unlike plugin
filters such as blosc, zstd or bitshuffle. The rewritten file is read back and compared with
the original (values, attributes and structure) before it replaces it. How well solution values
and weights compress depends on the solutions: smooth or constant values compress well, noisy
ones less.

The chunks are compressed in parallel: worker processes read blocks of whole chunks from the
original file, apply the shuffle and deflate filters themselves (byte shuffle, then zlib, as
the HDF5 filters do) and return the compressed chunks, which the main process writes with
H5Dwrite_chunk (h5py write_direct_chunk). The comparison with the original is done in parallel
blocks as well; memory use is bounded by the block size per process.
"""

import multiprocessing
import os
import time
import zlib
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

GZIP_LEVEL = 4
MIN_FILE_BYTES = 1 << 20  # smaller files are left alone (the chunk overhead can make them larger)
MIN_DATASET_BYTES = 1 << 16
MAX_WORKERS = 16  # chunk compression scales to about this many processes (then I/O bound)
BLOCK_BYTES = 32 << 20  # work unit: blocks of whole chunks of about this size (also bounds the memory)


def _say(*msg):
    """Print with the facetselfcal terminal printer if available."""
    try:
        from submods.runtime_utils import terminal_print
        terminal_print(*msg)
    except ImportError:
        print(*msg, flush=True)


def _compressible(dset, min_bytes=MIN_DATASET_BYTES):
    """True for a numeric dataset that is large enough to compress."""
    return (dset.dtype.kind in 'fiuc' and dset.ndim >= 1 and dset.size > 0
            and dset.size * dset.dtype.itemsize >= min_bytes)


def is_compressed(path, min_dataset_bytes=MIN_DATASET_BYTES):
    """True if every compressible dataset of the HDF5 file is already compressed."""
    found = []

    def visit(_, obj):
        if isinstance(obj, h5py.Dataset) and _compressible(obj, min_dataset_bytes):
            found.append(obj.compression is not None)
    with h5py.File(path, 'r') as h:
        h.visititems(visit)
    return all(found)


def _copy_attrs(src, dst):
    """Copy all attributes with their HDF5 types."""
    for key in src.attrs:
        dst.attrs.create(key, src.attrs[key], dtype=src.attrs.get_id(key).dtype)


def _blocks(shape, itemsize, rows_multiple=1):
    """
    Slices along the first axis that cover a dataset in blocks of about BLOCK_BYTES, with a number
    of rows that is a multiple of rows_multiple (the chunk size along that axis), so that every
    chunk is written once and completely.
    """
    row_bytes = max(1, int(np.prod(shape[1:], dtype=np.int64)) * itemsize)
    rows = max(rows_multiple, (BLOCK_BYTES // row_bytes) // rows_multiple * rows_multiple)
    return [slice(i, min(i + rows, shape[0])) for i in range(0, shape[0], rows)]


def _compress_block(job):
    """
    Worker: read rows start:stop of a dataset and return its chunks compressed with the HDF5
    shuffle and deflate filters, as (chunk offset, bytes).
    """
    path, name, start, stop, chunks, level = job
    with h5py.File(path, 'r') as h:
        block = np.ascontiguousarray(h[name][start:stop])
    itemsize = block.dtype.itemsize
    out = []
    for offset in product(*[range(0, n, c) for n, c in zip(block.shape, chunks)]):
        part = block[tuple(slice(o, o + c) for o, c in zip(offset, chunks))]
        if part.shape != tuple(chunks):  # edge chunk: HDF5 stores chunks at full size
            full = np.zeros(chunks, dtype=block.dtype)
            full[tuple(slice(0, n) for n in part.shape)] = part
            part = full
        raw = np.ascontiguousarray(part).view(np.uint8)
        if itemsize > 1:  # HDF5 shuffle filter: byte 0 of all elements, then byte 1, ...
            raw = raw.reshape(-1, itemsize).T
        out.append(((start + offset[0],) + tuple(offset[1:]),
                    zlib.compress(np.ascontiguousarray(raw).tobytes(), level)))
    return out


def _compare_block(job):
    """Worker: True if rows start:stop of a dataset are the same in both files (NaN-aware)."""
    path_a, path_b, name, start, stop = job
    with h5py.File(path_a, 'r') as a, h5py.File(path_b, 'r') as b:
        u, v = a[name][start:stop], b[name][start:stop]
    if u.dtype.kind in 'fc':
        return bool(np.array_equal(u, v, equal_nan=True))
    return bool(np.array_equal(u, v))


def _noop(i):
    return i


def _h5py_open_files():
    """Number of HDF5 files h5py (its HDF5 library) has open in this process."""
    return h5py.h5f.get_obj_count(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE)


def _run(pool, func, jobs):
    """Map func over jobs, in the pool if there is one."""
    return map(func, jobs) if pool is None else pool.map(func, jobs)


def _copy_group(src, dst, level, min_bytes, path, pool):
    """Copy a group recursively, compressing the large numeric datasets (chunks in parallel)."""
    _copy_attrs(src, dst)
    for name, obj in src.items():
        link = src.get(name, getlink=True)
        if not isinstance(link, h5py.HardLink):  # soft/external links (not used in h5parm files)
            dst[name] = link
        elif isinstance(obj, h5py.Group):
            _copy_group(obj, dst.create_group(name), level, min_bytes, path, pool)
        elif _compressible(obj, min_bytes):
            new = dst.create_dataset(name, shape=obj.shape, dtype=obj.dtype, chunks=True, shuffle=True,
                                     compression='gzip', compression_opts=level)
            jobs = [(path, obj.name, sl.start, sl.stop, new.chunks, level)
                    for sl in _blocks(obj.shape, obj.dtype.itemsize, new.chunks[0])]
            for chunks in _run(pool, _compress_block, jobs):
                for offset, data in chunks:
                    new.id.write_direct_chunk(offset, data)
            _copy_attrs(obj, new)
            if 'CLASS' in new.attrs:  # pytables: a chunked array is a CArray
                new.attrs['CLASS'] = np.bytes_(b'CARRAY')
                new.attrs['VERSION'] = np.bytes_(b'1.1')
        else:
            src.copy(obj, dst, name=name)


def _same_attrs(a, b, ignore=()):
    if set(a.attrs) != set(b.attrs):
        return False
    for key in a.attrs:
        if key in ignore:
            continue
        x, y = a.attrs[key], b.attrs[key]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not np.array_equal(np.asarray(x), np.asarray(y)):
                return False
        elif x != y:
            return False
    return True


def _check_same(path_a, path_b, pool=None):
    """Raise ValueError if the two HDF5 files differ in structure, values or attributes."""
    jobs = []
    with h5py.File(path_a, 'r') as a, h5py.File(path_b, 'r') as b:
        if not _same_attrs(a, b):
            raise ValueError('root attributes differ')
        names_a, names_b = [], []
        a.visit(names_a.append)
        b.visit(names_b.append)
        if names_a != names_b:
            raise ValueError('structure differs')
        for name in names_a:
            x, y = a[name], b[name]
            if isinstance(x, h5py.Dataset):
                if not isinstance(y, h5py.Dataset) or x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError('dataset %s differs in shape or type' % name)
                if x.ndim and x.size and y.chunks is not None:  # compressed: compare in parallel blocks
                    jobs += [(path_a, path_b, name, sl.start, sl.stop)
                             for sl in _blocks(x.shape, x.dtype.itemsize, y.chunks[0])]
                else:
                    u, v = x[()], y[()]
                    same = (np.array_equal(u, v, equal_nan=True) if isinstance(u, np.ndarray) and u.dtype.kind in 'fc'
                            else np.array_equal(u, v))
                    if not same:
                        raise ValueError('dataset %s differs' % name)
            if not _same_attrs(x, y, ignore=('CLASS', 'VERSION')):
                raise ValueError('attributes of %s differ' % name)
    if not all(_run(pool, _compare_block, jobs)):
        raise ValueError('the values of a compressed dataset differ')


def compress_h5parm(path, level=GZIP_LEVEL, min_file_bytes=MIN_FILE_BYTES, min_dataset_bytes=MIN_DATASET_BYTES,
                    pool=None):
    """
    Rewrite an HDF5 (h5parm) file with lossless shuffle + gzip compression of its large
    numeric datasets. Small and already compressed files are left alone.

    Parameters
    ----------
    path : str
        HDF5 file, rewritten in place.
    level : int
        gzip level (1-9).
    min_file_bytes : int
        Files smaller than this are not changed.
    min_dataset_bytes : int
        Datasets smaller than this are copied uncompressed.
    pool : concurrent.futures.Executor or None
        Processes that compress (and compare) the chunks; None does it in this process.

    Returns
    -------
    tuple
        (path, bytes before, bytes after, error message or None); on an error, or when the
        file is not changed, bytes after equals bytes before.
    """
    tmp = path + '.compress.tmp'
    size_in = os.path.getsize(path)
    try:
        if size_in < min_file_bytes or is_compressed(path, min_dataset_bytes):
            return path, size_in, size_in, None
        with h5py.File(path, 'r') as src, h5py.File(tmp, 'w', libver='earliest') as dst:
            _copy_group(src, dst, level, min_dataset_bytes, path, pool)
        _check_same(path, tmp, pool)
        os.replace(tmp, path)
        return path, size_in, os.path.getsize(path), None
    except Exception as exc:  # keep the original file
        Path(tmp).unlink(missing_ok=True)
        return path, size_in, size_in, '%s: %s' % (type(exc).__name__, exc)


def compress_h5parms(paths, n_parallel=None, verbose=True):
    """
    Compress h5parm files (see compress_h5parm), one after the other, with the chunks of each file
    compressed by n_parallel processes.

    Returns
    -------
    tuple
        (number compressed, bytes before, bytes after, list of (path, error)).
    """
    paths = [p for p in dict.fromkeys(paths) if os.path.isfile(p)]
    if not paths:
        return 0, 0, 0, []
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    n = max(1, min(n_parallel or MAX_WORKERS, ncpu))
    t0 = time.time()
    # the files one after the other, the chunks of each file in parallel
    # The workers are forked before any HDF5 file is opened: HDF5 in a forked child reuses an
    # inherited file descriptor when it opens a file that was open in the parent at the fork, and
    # its reads then move the file offset of the parent, which corrupts the file the parent writes.
    # So all workers are started first (a no-op task each), and only when h5py has no open files.
    parallel = (n > 1 and any(os.path.getsize(p) >= MIN_FILE_BYTES for p in paths)
                and 'fork' in multiprocessing.get_all_start_methods() and _h5py_open_files() == 0)
    if parallel:
        with ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context('fork')) as pool:
            list(pool.map(_noop, range(n)))  # start every worker now, before the files are opened
            results = [compress_h5parm(p, pool=pool) for p in paths]
    else:
        if n > 1 and _h5py_open_files():
            _say('h5parm compression in one process: HDF5 files are open in this process')
        results = [compress_h5parm(p) for p in paths]
    failed = [(p, err) for p, _, _, err in results if err]
    changed = [r for r in results if not r[3] and r[2] != r[1]]
    for p, err in failed[:5]:
        _say('WARNING: could not compress %s (kept as it is): %s' % (p, err))
    if len(failed) > 5:
        _say('WARNING: %d more h5parm files could not be compressed' % (len(failed) - 5))
    size_in = sum(r[1] for r in changed)
    size_out = sum(r[2] for r in changed)
    if verbose and changed:
        _say('Compressed %d h5parm files (%d processes, %.0f s): %.1f MB -> %.1f MB (factor %.1f)'
             % (len(changed), n if parallel else 1, time.time() - t0, size_in / 1e6, size_out / 1e6,
                size_in / max(1, size_out)))
    return len(changed), size_in, size_out, failed


def compress_h5_directory(directory='h5_solutions', n_parallel=None):
    """Compress all uncompressed h5parm files (*.h5) of at least MIN_FILE_BYTES in a directory."""
    if not os.path.isdir(directory):
        return 0, 0, 0, []
    paths = sorted(os.path.join(directory, f) for f in os.listdir(directory)
                   if f.endswith('.h5') and os.path.isfile(os.path.join(directory, f))
                   and not os.path.islink(os.path.join(directory, f)))
    return compress_h5parms([p for p in paths if os.path.getsize(p) >= MIN_FILE_BYTES], n_parallel=n_parallel)
