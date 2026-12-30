#!/usr/bin/env python3
"""
Strength of horizontal stripes in the residual image of a selfcal cycle.

Interference that is constant in time does not average out on baselines with u close to 0 and gives horizontal
stripes. The power of the residual image near u=0 is divided by the power at larger u on the same angular scales:
1 means no excess. The value also depends on the uv-coverage and the weighting, so it is mainly useful to compare the
cycles of one run. It is stored per cycle in misc/image_stripes.json and shown on the imaging page of the HTML report.
"""
import json
import os
import sys

import numpy as np

STATE_FILE = os.path.join('misc', 'image_stripes.json')
SCALES = ((800., 1300.), (1300., 2900.), (2900., 6000.))  # wavelengths
U_NEAR = 200.         # wavelengths: |u| below which constant interference does not average out
U_FAR = 600.          # wavelengths: |u| of the comparison
MAX_SIZE = 4096       # pixels: the centre of larger images is used
MAX_CELL = 100.       # wavelengths: coarser uv cells (small images) cannot separate u=0 from the rest
MIN_CELLS = 20
WARN_LEVEL = 1.5      # an increase is only reported above this strength
WARN_INCREASE = 1.5   # ratio to the lowest earlier cycle


def get_logger():
    """Logger of the run; imported here because this file can also be used as a script."""
    from submods.runtime_utils import get_logger as run_logger
    return run_logger()


def stripe_strength(image, cell):
    """
    Power near u=0 relative to larger u in the ranges of SCALES.

    Parameters
    ----------
    image : ndarray
        Residual image, 2-D, with the first axis along declination.
    cell : float
        Pixel size in radian.

    Returns
    -------
    list of (float or None)
        One value per range; None if the image is too small to measure it.
    """
    from scipy import fft
    n = min(MAX_SIZE, *image.shape) // 2 * 2
    if n < 64 or 1. / (n * cell) > MAX_CELL:
        return [None] * len(SCALES)
    top, left = ((size - n) // 2 for size in image.shape)
    data = np.nan_to_num(np.asarray(image[top:top + n, left:left + n], dtype=np.float32))
    noise = 1.4826 * np.median(np.abs(data[::3, ::3]))
    if not noise > 0:
        return [None] * len(SCALES)
    window = np.hanning(n).astype(np.float32)
    data = np.where(np.abs(data) < 5. * noise, data / noise, 0.) * window[:, None] * window[None]
    power = np.abs(fft.rfft2(data, workers=4)) ** 2
    v = np.abs(np.fft.fftfreq(n, d=cell))[:, None]
    u = np.fft.rfftfreq(n, d=cell)[None]
    uv = np.hypot(u, v)
    result = []
    for low, high in SCALES:
        ring = (uv > low) & (uv < high)
        near, far = power[ring & (u < U_NEAR)], power[ring & (u > U_FAR)]
        good = len(near) >= MIN_CELLS and len(far) >= MIN_CELLS and far.mean() > 0
        result.append(float(near.mean() / far.mean()) if good else None)
    return result


def measure_file(filename):
    """Stripe strength of a FITS image."""
    from astropy.io import fits
    with fits.open(filename) as hdus:
        hdu = next(h for h in hdus if h.data is not None)
        data = hdu.data
        while data.ndim > 2:
            data = data[0]
        return stripe_strength(data, abs(hdu.header['CDELT2']) * np.pi / 180.)


def increased(cycles, cycle):
    """Indices of the ranges in which the stripes of a cycle are clearly stronger than in an earlier cycle."""
    found = []
    for k in range(len(SCALES)):
        value = cycles[cycle][k]
        earlier = [values[k] for number, values in cycles.items() if number < cycle and values[k] is not None]
        if value is not None and earlier and value > WARN_LEVEL and value > WARN_INCREASE * min(earlier):
            found.append(k)
    return found


def read_state(filename=STATE_FILE):
    """misc/image_stripes.json as {cycle: values per range}, sorted by cycle."""
    try:
        with open(filename) as f:
            cycles = json.load(f)['cycles']
        return {int(cycle): cycles[cycle] for cycle in sorted(cycles, key=int) if len(cycles[cycle]) == len(SCALES)}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def record(filename, cycle, final=False, state_file=STATE_FILE):
    """
    Measure the residual image of a cycle and store it; problems are logged and do not stop the run.

    Parameters
    ----------
    filename : str
        Residual image (FITS).
    cycle : int
        Selfcal cycle; results of this and later cycles, from an earlier run, are replaced.
    final : bool
        Last image of the run: also warn if the stripes increased.
    """
    try:
        cycles = {number: values for number, values in read_state(state_file).items() if number < cycle}
        cycles[cycle] = measure_file(filename)
        if all(value is None for value in cycles[cycle]):
            return
        os.makedirs(os.path.dirname(state_file) or '.', exist_ok=True)
        with open(state_file + '.tmp', 'w') as f:
            json.dump(dict(scales=SCALES, cycles=cycles, stronger=increased(cycles, cycle)), f)
        os.replace(state_file + '.tmp', state_file)  # the live report can read the file during the run
        get_logger().info('Horizontal stripes in %s (1: no excess): %s', filename, ', '.join(
            '%.2f (%g-%g wavelengths)' % (value, *scale) for value, scale in zip(cycles[cycle], SCALES)
            if value is not None))
        if final and increased(cycles, cycle):
            get_logger().warning('Horizontal stripes in the last image are clearly stronger than in an earlier cycle: %s',
                           ', '.join('%g-%g wavelengths' % SCALES[k] for k in increased(cycles, cycle)))
    except Exception:
        get_logger().warning('Could not measure the stripes in %s', filename, exc_info=True)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        print(' '.join('   - ' if v is None else '%5.2f' % v for v in measure_file(name)), name)
