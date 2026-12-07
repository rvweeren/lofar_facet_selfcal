#!/usr/bin/env python3
"""
fits_compression.py -- FITS tile compression of the per-channel and beam images of a run.

WSClean writes one image and one primary-beam corrected image per output channel
(<name>-NNNN-image.fits, <name>-NNNN-image-pb.fits, and <name>_coresub-NNNN-image*.fits with
WR-NNLS). With large images, many output channels and many cycles these can take up a large
part of the disk space of a run. Lossless compression (gzip) saves little on noise-like float
images, so the images are tile compressed (the FITS standard compression used by fpack) instead:

  * channel images: RICE compression of values quantised with a step of (tile noise)/q per
    image row, with subtractive dithering (SUBTRACTIVE_DITHER_2, which keeps zeros exact).
    The quantisation error is uniform within half a step, so its rms is about
    noise/(q sqrt(12)). The tile noise is estimated from pixel differences, which for the
    beam-correlated noise of restored images is below the image noise, so the error relative to
    the image noise is smaller still; how much depends on the number of pixels per beam. The
    compression factor depends on q, the pixels per beam and the fraction of blanked pixels.
    NaN pixels stay NaN.
  * beam images (<name>-MFS-beam-N.fits): lossless GZIP_2 compression.

The compressed image is written to <file>.fz (the fpack convention) and the original is removed.
The image is stored in the first FITS extension (HDU 1); the primary HDU is empty. astropy
(fits.getdata, or fits.open(...)[1]) and ds9 read the files directly; CASA and WSClean do not.
funpack <file>.fits.fz writes a plain FITS file again.

facetselfcal compresses the images of every cycle after the cycle is done
(--compress-channel-images, --channel-image-quantize-level). This module can also be run on
an existing run; there it also compresses the WR-NNLS positive models (wrnnls/positive_*.npz) of
runs made before these were written compressed (lossless, np.savez_compressed) and the solution
files in h5_solutions/ (lossless HDF5 shuffle + gzip, see submods/h5_helpers/h5_compression.py):

  compress_fits_images .                      # run directory: fits_images/, wrnnls/, h5_solutions/
  compress_fits_images -q 4 -j 16 --dry-run fits_images/

Documentation: submods/documentation/disk_space.md
"""

import argparse
import glob
import multiprocessing
import os
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits

DEFAULT_QUANTIZE_LEVEL = 4.0
MAX_WORKERS = 8

# basenames of the images that are compressed (lossy) and of the beam images (lossless)
# (optionally with a polarisation, -NNNN-I-image.fits, -NNNN-XX-image-pb.fits; never -MFS-)
CHANNEL_IMAGE_RE = re.compile(r'-\d{4}-(?:[A-Z]{1,2}-)?image(?:-pb)?\.fits$')
BEAM_IMAGE_RE = re.compile(r'-(?:MFS-)?beam-\d+\.fits$')

# header keywords that astropy rewrites (or that change) when the image moves to a compressed extension
_STRUCTURAL_KEYS = {'SIMPLE', 'XTENSION', 'BITPIX', 'NAXIS', 'EXTEND', 'PCOUNT', 'GCOUNT',
                    'BSCALE', 'BZERO', 'CHECKSUM', 'DATASUM', 'COMMENT', 'HISTORY', ''}


def _say(*msg):
    """Print with the facetselfcal terminal printer if available."""
    try:
        from submods.runtime_utils import terminal_print
        terminal_print(*msg)
    except ImportError:
        print(*msg, flush=True)


def is_channel_image(name):
    """True for a per-channel image (-NNNN-image.fits, -NNNN-image-pb.fits, -NNNN-I-image.fits, ...)."""
    return bool(CHANNEL_IMAGE_RE.search(os.path.basename(name)))


def is_beam_image(name):
    """True for a WSClean beam image (-MFS-beam-N.fits, or -beam-N.fits with one output channel)."""
    return bool(BEAM_IMAGE_RE.search(os.path.basename(name)))


def _row_noise(rows):
    """
    Noise per image row as cfitsio estimates it for the quantisation: noise3, the MAD of the
    differences 2 x[i] - x[i-2] - x[i+2] scaled to a Gaussian sigma, or where that is zero noise2
    (from x[i] - x[i+2]), as cfitsio falls back. NaNs are ignored.

    Parameters
    ----------
    rows : numpy.ndarray
        Image rows (nrow, nx).

    Returns
    -------
    numpy.ndarray
        Noise per row (nrow,); NaN for rows with too few finite pixels.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN rows
        noise3 = 0.6052697 * np.nanmedian(np.abs(2.0 * rows[:, 2:-2] - rows[:, :-4] - rows[:, 4:]), axis=1)
        noise2 = 1.0483579 * np.nanmedian(np.abs(rows[:, :-2] - rows[:, 2:]), axis=1)
    return np.where(np.nan_to_num(noise3) > 0, noise3, noise2)


def _check_roundtrip(orig, new, quantize_level, lossless):
    """
    Raise ValueError if the decompressed data differs from the original by more than the
    quantisation allows (or at all, for lossless compression).
    """
    if orig.shape != new.shape:
        raise ValueError('shape %s -> %s' % (orig.shape, new.shape))
    finite = np.isfinite(orig)
    if not np.array_equal(finite, np.isfinite(new)):
        raise ValueError('NaN/Inf pixels changed')
    if lossless:
        if not np.array_equal(orig[finite], new[finite]):
            raise ValueError('lossless compression changed the data')
        return
    if orig.ndim < 2 or orig.shape[-1] < 8:
        return
    if not np.any(finite):
        return
    nx = orig.shape[-1]
    o = orig.reshape(-1, nx).astype(np.float64)
    o[~np.isfinite(o)] = np.nan
    err = np.abs(new.reshape(-1, nx).astype(np.float64) - o)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN rows
        maxerr = np.nanmax(err, axis=1)
        scale = np.nanmax(np.abs(o), axis=1)
    step = _row_noise(o) / quantize_level
    # the error is within half a step with dithering; allow 2 steps (the noise estimate here is
    # not computed exactly as in cfitsio) plus float32 rounding of the values
    tol = 2.0 * np.nan_to_num(step) + 1e-6 * np.nan_to_num(scale)
    bad = np.nan_to_num(maxerr) > tol
    # cfitsio skips runs of identical values (zeros, for example) in its noise estimate: redo the
    # estimate that way for the rows that fail
    for r in np.flatnonzero(bad):
        v = o[r][np.isfinite(o[r])]
        v = v[np.r_[True, v[1:] != v[:-1]]]
        if v.size >= 5:
            tol[r] = max(tol[r], 2.0 * np.nan_to_num(_row_noise(v[np.newaxis, :])[0]) / quantize_level)
    bad = np.nan_to_num(maxerr) > tol
    if np.any(bad):
        r = int(np.argmax(bad))
        raise ValueError('quantisation error %.3g in row %d exceeds %.3g' % (maxerr[r], r, tol[r]))


def _check_header(orig, new):
    """Raise ValueError if a (non-structural) header keyword got lost or changed."""
    for key in orig:
        if key in _STRUCTURAL_KEYS or key.startswith('NAXIS'):
            continue
        if key not in new or new[key] != orig[key]:
            raise ValueError('header keyword %s changed' % key)
    for key in ('HISTORY', 'COMMENT'):
        if len(orig.get(key, [])) != len(new.get(key, [])):
            raise ValueError('header %s cards changed' % key)


def compress_fits_file(path, quantize_level=DEFAULT_QUANTIZE_LEVEL, lossless=False):
    """
    Tile compress one FITS image to <path>.fz and remove <path>.

    Parameters
    ----------
    path : str
        Uncompressed FITS image (image in the primary HDU).
    quantize_level : float
        Quantisation step is (tile noise)/quantize_level; 0 or less means lossless.
    lossless : bool
        Lossless GZIP_2 compression (byte shuffled) regardless of quantize_level.

    Returns
    -------
    tuple
        (path, bytes before, bytes after, error message or None). On an error the original
        file is kept and bytes after equals bytes before.
    """
    lossless = lossless or quantize_level <= 0
    out = path + '.fz'
    tmp = out + '.tmp'
    size_in = os.path.getsize(path)
    try:
        with fits.open(path, memmap=False) as hdul:
            header = hdul[0].header.copy()
            data = hdul[0].data
            if data is None or data.dtype.kind != 'f':
                raise ValueError('no floating point image in the primary HDU')
            if lossless:
                hdu = fits.CompImageHDU(data=data, header=header, compression_type='GZIP_2',
                                        quantize_level=0.0)
            else:
                hdu = fits.CompImageHDU(data=data, header=header, compression_type='RICE_1',
                                        quantize_level=float(quantize_level),
                                        quantize_method=2, dither_seed=-1)  # -1: seed from the data checksum (reproducible)
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp, overwrite=True)
            with fits.open(tmp, memmap=False) as new:
                _check_roundtrip(data, new[1].data, float(quantize_level), lossless)
                _check_header(header, new[1].header)
        os.replace(tmp, out)
        Path(path).unlink()
        return path, size_in, os.path.getsize(out), None
    except Exception as exc:  # keep the original image
        Path(tmp).unlink(missing_ok=True)
        return path, size_in, size_in, '%s: %s' % (type(exc).__name__, exc)


def is_uncompressed_npz(path):
    """True for a WR-NNLS positive model (wrnnls/positive_*.npz) written without compression."""
    name = os.path.basename(path)
    if not (name.startswith('positive_') and name.endswith('.npz')
            and os.path.basename(os.path.dirname(os.path.abspath(path))) == 'wrnnls'):
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            return all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())
    except (OSError, zipfile.BadZipFile):
        return False


def compress_npz_file(path):
    """
    Rewrite an uncompressed .npz file with np.savez_compressed (lossless; np.load reads both).

    Returns
    -------
    tuple
        (path, bytes before, bytes after, error message or None); on an error the file is not changed.
    """
    tmp = path + '.tmp'
    size_in = os.path.getsize(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        with open(tmp, 'wb') as fp:
            np.savez_compressed(fp, **arrays)
        with np.load(tmp, allow_pickle=False) as z:
            if sorted(z.files) != sorted(arrays) or not all(np.array_equal(z[k], arrays[k]) for k in arrays):
                raise ValueError('the compressed file differs')
        os.replace(tmp, path)
        return path, size_in, os.path.getsize(path), None
    except Exception as exc:
        Path(tmp).unlink(missing_ok=True)
        return path, size_in, size_in, '%s: %s' % (type(exc).__name__, exc)


def _h5_compression():
    """The h5parm compression module (also when this file is run as a script)."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from submods.h5_helpers import h5_compression
    return h5_compression


def _compress_one(job):
    """Worker: job = (path, quantize_level, lossless), or (path, None, None) for an npz file."""
    if job[0].endswith('.npz'):
        return compress_npz_file(job[0])
    return compress_fits_file(*job)


def default_workers(paths):
    """
    Number of parallel compressions: at most MAX_WORKERS and the number of CPUs, and fewer for
    very large images (each worker holds the image about three times in memory, kept below
    about a quarter of the memory of the machine).
    """
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    n = max(1, min(MAX_WORKERS, ncpu, len(paths)))
    try:
        memory = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        largest = max(os.path.getsize(p) for p in paths)
        n = max(1, min(n, int(0.25 * memory // max(1, 3 * largest))))
    except (ValueError, OSError, AttributeError):
        pass
    return n


def compress_files(channel_images, beam_images=(), quantize_level=DEFAULT_QUANTIZE_LEVEL,
                   n_parallel=None, verbose=True, npz_files=(), h5_files=()):
    """
    Compress FITS images in parallel: channel_images with quantisation (or lossless for
    quantize_level <= 0), beam_images lossless. Existing <file>.fz files are replaced.
    npz_files (uncompressed WR-NNLS positive models) are rewritten compressed, in place, and
    h5_files (solution files) with lossless HDF5 compression.

    Returns
    -------
    tuple
        (number compressed, bytes before, bytes after, list of (path, error)).
    """
    jobs = [(p, quantize_level, False) for p in channel_images] + [(p, quantize_level, True) for p in beam_images]
    for path, _, _ in jobs:  # remove stale compressed versions to avoid confusion
        Path(path + '.fz').unlink(missing_ok=True)
    jobs += [(p, None, None) for p in npz_files]
    h5_result = (0, 0, 0, [])
    if h5_files:  # one file after the other, the chunks of each file in parallel
        h5_result = _h5_compression().compress_h5parms(list(h5_files), n_parallel=n_parallel, verbose=verbose)
    if not jobs:
        return h5_result
    n = n_parallel or default_workers([j[0] for j in jobs])
    n = max(1, min(n, len(jobs)))
    t0 = time.time()
    if n > 1 and 'fork' in multiprocessing.get_all_start_methods():
        with ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context('fork')) as pool:
            results = list(pool.map(_compress_one, jobs, chunksize=max(1, len(jobs) // (8 * n))))
    else:
        results = [_compress_one(j) for j in jobs]
    failed = [(p, err) for p, _, _, err in results if err]
    done = len(results) - len(failed)
    size_in = sum(r[1] for r in results if not r[3])
    size_out = sum(r[2] for r in results if not r[3])
    failed_h5 = h5_result[3]
    for path, err in failed[:5]:
        _say('WARNING: could not compress %s (kept uncompressed): %s' % (path, err))
    if len(failed) > 5:
        _say('WARNING: %d more FITS images could not be compressed (kept uncompressed)' % (len(failed) - 5))
    if verbose and done:
        _say('Compressed %d files (%d parallel, %.0f s): %.2f GB -> %.2f GB (factor %.1f)'
             % (done, n, time.time() - t0, size_in / 1e9, size_out / 1e9, size_in / max(1, size_out)))
    return (done + h5_result[0], size_in + h5_result[1], size_out + h5_result[2], failed + failed_h5)


def find_compressible(imagebase):
    """
    Channel images and beam images WSClean wrote for -name imagebase (and for the images of the
    core-subtracted data with WR-NNLS, <imagebase>_coresub).

    Returns
    -------
    tuple
        (channel images, beam images), sorted lists of paths.
    """
    names = set()
    for base in (imagebase, imagebase + '_coresub'):
        names.update(glob.glob(glob.escape(base) + '-*.fits'))
    channel, beam = [], []
    for name in sorted(names):
        rest = name[len(imagebase):]
        if rest.startswith('_coresub'):
            rest = rest[len('_coresub'):]
        if not rest.startswith('-'):
            continue
        if is_channel_image(rest):
            channel.append(name)
        elif is_beam_image(rest):
            beam.append(name)
    return channel, beam


def compress_fits_images(imagebase, quantize_level=DEFAULT_QUANTIZE_LEVEL, n_parallel=None):
    """
    Compress the channel images (quantised, see the module docstring) and the beam images
    (lossless) of the WSClean run -name imagebase. The MFS images and the model images are
    not changed.

    Parameters
    ----------
    imagebase : str
        WSClean -name of the images (for example 'fits_images/image_003').
    quantize_level : float
        Quantisation level q of the channel images; 0 means lossless.
    n_parallel : int or None
        Number of parallel compressions (default: default_workers).
    """
    channel, beam = find_compressible(imagebase)
    compress_files(channel, beam, quantize_level=quantize_level, n_parallel=n_parallel)


# per-channel direction-dependent PSF: <name>-dNNNN-NNNN-psf.fits (with -dd-psf-grid; not the -dNNNN-MFS-psf.fits)
DDPSF_CHANNEL_RE = re.compile(r'-d\d{4}-\d{4}-psf\.fits$')


def _collect(paths, min_age):
    """
    Channel images, beam images, uncompressed WR-NNLS positive models (wrnnls/positive_*.npz) and
    uncompressed solution files (h5_solutions/*.h5) in the given files/directories (recursive), not
    modified in the last min_age minutes.
    """
    found = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                found.extend(os.path.join(root, f) for f in files)
        elif os.path.isfile(p):
            found.append(p)
        else:
            _say('WARNING: %s does not exist' % p)
    now = time.time()
    channel, beam, npz, h5, young = [], [], [], [], 0
    for f in sorted(set(found)):
        if os.path.islink(f):
            continue
        if f.endswith('.fits'):
            kind = 'channel' if is_channel_image(f) else ('beam' if is_beam_image(f) else None)
        elif f.endswith('.npz'):
            kind = 'npz' if is_uncompressed_npz(f) else None
        elif f.endswith('.h5') and os.path.basename(os.path.dirname(os.path.abspath(f))) == 'h5_solutions':
            hc = _h5_compression()
            kind = 'h5' if os.path.getsize(f) >= hc.MIN_FILE_BYTES and not hc.is_compressed(f) else None
        else:
            kind = None
        if kind is None:
            continue
        if now - os.path.getmtime(f) < 60.0 * min_age:
            young += 1
            continue
        {'channel': channel, 'beam': beam, 'npz': npz, 'h5': h5}[kind].append(f)
    return channel, beam, npz, h5, young


def _remove_ddpsf_cli(paths, min_age, dry_run):
    """
    Delete (or list) the per-channel DD PSFs in the given paths, for run directories that still
    contain them (facetselfcal deletes them right after each WSClean run; nothing reads them after
    the run that made them). The MFS DD PSFs are kept.
    """
    found = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                found.extend(os.path.join(root, f) for f in files if DDPSF_CHANNEL_RE.search(f))
        elif os.path.isfile(p) and DDPSF_CHANNEL_RE.search(p):
            found.append(p)
    now = time.time()
    old = sorted(f for f in set(found) if not os.path.islink(f) and now - os.path.getmtime(f) >= 60.0 * min_age)
    size = sum(os.path.getsize(f) for f in old)
    print('%d per-channel DD PSF images (%.2f GB) to %s' % (
        len(old), size / 1e9, 'delete' if not dry_run else 'delete (dry run)'), flush=True)
    if dry_run:
        for f in old:
            print('  ' + f)
        return
    for f in old:
        Path(f).unlink(missing_ok=True)


def main(argv=None):
    """Command line interface: compress the channel and beam images of existing runs."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('paths', nargs='+', help='Run directories or fits_images directories (searched recursively), or files.')
    p.add_argument('-q', '--quantize-level', type=float, default=DEFAULT_QUANTIZE_LEVEL,
                   help='Quantisation level q of the channel images: step = (tile noise)/q. 0 means lossless. '
                        'The default is %(default)s.')
    p.add_argument('-j', '--jobs', type=int, default=None,
                   help='Number of parallel compressions. The default depends on the number of CPUs, the '
                        'memory and the image size (at most %d).' % MAX_WORKERS)
    p.add_argument('--min-age', type=float, default=60.,
                   help='Skip files modified less than this many minutes ago, so the images of a running '
                        'cycle are not touched. The default is %(default)s.')
    p.add_argument('--remove-ddpsf', action='store_true',
                   help='Also delete the per-channel direction-dependent PSFs (-dNNNN-NNNN-psf.fits; nothing '
                        'reads them after the WSClean run that made them). The MFS DD PSFs are kept.')
    p.add_argument('--dry-run', action='store_true', help='Only list what would be compressed (or deleted).')
    a = p.parse_args(argv)
    if a.quantize_level < 0:
        p.error('--quantize-level must be >= 0')
    channel, beam, npz, h5, young = _collect(a.paths, a.min_age)
    if a.remove_ddpsf:
        _remove_ddpsf_cli(a.paths, a.min_age, a.dry_run)
    total = sum(os.path.getsize(f) for f in channel + beam + npz + h5)
    print('%d channel images, %d beam images, %d WR-NNLS npz files and %d h5parm files (%.2f GB) to compress%s' % (
        len(channel), len(beam), len(npz), len(h5), total / 1e9,
        '; %d skipped (modified less than %g min ago)' % (young, a.min_age) if young else ''), flush=True)
    if a.dry_run or not (channel or beam or npz or h5):
        for f in channel + beam + npz + h5:
            print('  ' + f)
        return 0
    _, _, _, failed = compress_files(channel, beam, quantize_level=a.quantize_level, n_parallel=a.jobs,
                                     npz_files=npz, h5_files=h5)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
