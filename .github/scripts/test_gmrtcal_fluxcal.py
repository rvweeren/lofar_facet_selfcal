"""Outlier flagging and the merging of scans in the flux calibrator stage of --gmrtcal."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip('casacore')
tables = pytest.importorskip('tables')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods.gmrt_cal import fluxcal as flux  # noqa: E402
from submods.gmrt_cal.rfi import residual_outliers  # noqa: E402

FREQS = 307e6 + 97656.25 * np.arange(1792)
ANTS = ['C00', 'C01', 'E02']


def residual(nrow=200, seed=2):
    """Noise plus a slow fringe of another source in the field, which is larger than the noise."""
    rng = np.random.default_rng(seed)
    shape = (nrow, len(FREQS), 2)
    noise = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * 0.05
    delay = np.linspace(20e-9, 200e-9, nrow)[:, None, None]
    return noise + 0.5 * np.exp(2j * np.pi * delay * (FREQS - 400e6)[None, :, None])


def test_other_sources_are_not_outliers():
    narrow, broad, _ = residual_outliers(residual(), np.full((200, len(FREQS), 2), 20.))
    assert narrow.mean() < 1e-3 and not broad.any()


def test_outliers_are_found():
    data = residual()
    data[10:20, 500:503] += 3.
    data[50, 960:1152] += 8.                  # 40 per cent of the model over a whole block
    data[:, 700:800] = np.nan
    narrow, broad, _ = residual_outliers(data, np.full(data.shape, 20.))
    assert narrow[10:20, 500:503].all() and broad[50, 960:1152].all()
    assert not broad[51:].any() and not (narrow | broad)[:, 700:800].any()
    assert narrow.mean() < 2e-3


def write(path, gains):
    """h5parm with diagonal gains (time, freq, ant, pol)."""
    with tables.open_file(path, 'w') as H:
        sol = H.create_group('/', 'sol000')
        for name, values in (('amplitude000', np.abs(gains)), ('phase000', np.angle(gains))):
            st = H.create_group(sol, name)
            for axis, x in (('time', np.arange(gains.shape[0], dtype=float)), ('freq', FREQS),
                            ('ant', np.array(ANTS, dtype='S')), ('pol', np.array([b'RR', b'LL']))):
                H.create_array(st, axis, x)
            for column, x in (('val', values), ('weight', np.isfinite(values).astype(float))):
                H.create_array(st, column, x).attrs['AXES'] = b'time,freq,ant,pol'
    return path


def bandpass():
    f = (FREQS - FREQS.mean()) / np.ptp(FREQS)
    return ((1 + 0.3 * f + 0.1 * np.sin(30 * f)) * np.exp(1j * 0.4 * np.cos(9 * f)))[None, :, None, None] * np.ones((1, 1, 3, 2))


def test_align_and_merge(tmp_path):
    first, second = bandpass(), bandpass()
    delays = np.array([[0., 0.], [3e-9, -5e-9], [12e-9, 1e-9]])
    second = 1.1 * second * np.exp(1j * (0.7 + 2 * np.pi * delays[None, None] * (FREQS - FREQS.mean())[None, :, None, None]))
    first[:, 100:300, 1] = np.nan            # flagged in the first scan only
    second[:, :, 2, 0] *= 1.5
    files = [write(str(tmp_path / 'a.h5'), first), write(str(tmp_path / 'b.h5'), second)]
    removed = flux.align_scans(files)
    assert removed[0] == {} and removed[1]['C01'] == pytest.approx([3., -5.], abs=0.02)
    ratios = flux.amplitude_ratios(files)
    assert ratios[0]['C00'] == pytest.approx(1.) and ratios[1]['C00'] == pytest.approx(1.1, rel=1e-3)
    merged = str(tmp_path / 'm.h5')
    flux.merge_bandpasses(files, merged)
    with tables.open_file(merged) as H:
        gain = H.root.sol000.amplitude000.val[:] * np.exp(1j * H.root.sol000.phase000.val[:])
    ratio = gain[0, :, 1] / bandpass()[0, :, 1]
    assert np.all(np.isfinite(ratio))        # filled from the second scan, without a step
    assert np.max(np.abs(ratio / ratio[1000] - 1)) < 0.01


def test_best_interval(tmp_path):
    gains = np.concatenate([bandpass(), 2 * bandpass(), 3 * bandpass()])
    gains[0, :500] = gains[2, :100] = np.nan
    out = str(tmp_path / 'best.h5')
    flux.best_interval(write(str(tmp_path / 'all.h5'), gains), out)
    with tables.open_file(out) as H:
        for name in ('amplitude000', 'phase000'):
            st = H.root.sol000._v_children[name]
            assert st.time[:].tolist() == [1.] and st.val.shape == (1, len(FREQS), 3, 2)
            assert st.val.attrs['AXES'] == b'time,freq,ant,pol'
        assert np.allclose(H.root.sol000.amplitude000.val[0], 2 * np.abs(bandpass()[0]))
