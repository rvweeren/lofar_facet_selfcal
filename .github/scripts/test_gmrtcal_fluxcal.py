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


def test_align_antenna_dead_in_first_scan(tmp_path):
    """Such an antenna is aligned to the first scan that has solutions, not averaged with arbitrary phases."""
    x = (FREQS - FREQS.mean())[None, :, None]
    scans = [bandpass(), bandpass() * np.exp(1j * 2.), bandpass()]
    scans[2][:, :, 2] *= np.exp(1j * (3. + 2 * np.pi * 4e-9 * x))
    scans[0][:, :, 2] = np.nan
    files = [write(str(tmp_path / f'{i}.h5'), g) for i, g in enumerate(scans)]
    flux.align_scans(files)
    merged = str(tmp_path / 'm.h5')
    flux.merge_bandpasses(files, merged)
    with tables.open_file(merged) as H:
        amp, phase = (H.root.sol000._v_children[n].val[0, :, 2] for n in ('amplitude000', 'phase000'))
    ratio = amp * np.exp(1j * phase) / bandpass()[0, :, 2]
    assert np.allclose(np.abs(ratio), 1, atol=0.01) and np.allclose(np.angle(ratio / ratio[0]), 0, atol=0.02)


def test_interpolate_bandpass_gaps(tmp_path):
    """Short gaps are filled, also with a delay; wide gaps, band edges and dead antennas are not."""
    from submods.h5_helpers.solution_qa import interpolate_bandpass_gaps
    truth = bandpass() * np.exp(2j * np.pi * 60e-9 * (FREQS - FREQS[0]))[None, :, None, None]
    gains = truth.copy()
    short, wide = (FREQS > 400e6) & (FREQS < 410e6), (FREQS > 340e6) & (FREQS < 360e6)
    gains[:, short, 0] = gains[:, wide, 1] = np.nan
    gains[:, 900, 1, 0] = gains[:, :50, 1] = gains[:, :, 2] = np.nan
    h5 = write(str(tmp_path / 'gap.h5'), gains)
    result = interpolate_bandpass_gaps(h5)
    with tables.open_file(h5) as H:
        soltabs = [H.root.sol000._v_children[n] for n in ('amplitude000', 'phase000')]
        values = soltabs[0].val[:] * np.exp(1j * soltabs[1].val[:])
        weights = [st.weight[:] for st in soltabs]
    assert len(result) == 2 and ['C00'] in result.values() and ['C01'] in result.values()
    assert np.allclose(values[:, short, 0], truth[:, short, 0], atol=0.02)
    assert np.allclose(values[:, 900, 1], truth[:, 900, 1], atol=0.01)
    filled = np.isfinite(gains)
    filled[:, short, 0] = filled[:, 900, 1] = True
    assert np.array_equal(np.isfinite(values), filled) and all(np.array_equal(w > 0, filled) for w in weights)
    before = np.isfinite(gains)
    assert np.allclose(values[before], truth[before])
    assert interpolate_bandpass_gaps(h5) == {}


def test_cleanest_interval(tmp_path):
    from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table
    ms, nbl, nslot, step = str(tmp_path / 'x.ms'), 3, 50, 10.
    slots = np.delete(np.arange(nslot), [5, 6])  # two time slots are missing
    flag = np.zeros((nslot, 4, 2), dtype=bool)
    flag[:24] = flag[36:48, :2] = True           # the last two slots are clean, but too short for an interval
    default_ms(ms, maketabdesc([makearrcoldesc('FLAG', False, shape=[4, 2])])).close()
    with table(ms, readonly=False, ack=False) as t:
        t.addrows(len(slots) * nbl)
        t.putcol('TIME', np.repeat(5e9 + slots * step, nbl))
        t.putcol('INTERVAL', np.full(len(slots) * nbl, step))
        t.putcol('FLAG', np.repeat(flag[slots], nbl, axis=0))
    assert flux.cleanest_interval(ms, 120.) == (24, 12)
    assert flux.cleanest_interval(ms, 1e4) == (0, 50)


@pytest.mark.parametrize('source, count', [('3C196', 2813), ('3C380', 34)])
def test_linc_models(source, count, tmp_path):
    """The total flux density is that of Perley & Butler (2017), the components stay at the source."""
    from submods.calibrator_models import SETJY_LOWFREQ_CALIBRATORS, pb2017_coefficients
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          'facetselfcal', 'data', 'setjy')
    _, coeffs = pb2017_coefficients(source, 2023., folder)
    with open(os.path.join(folder, source + '_L.skymodel')) as f:
        lines = [x for x in f if not x.startswith(('Format', '#'))]
    assert len(lines) == count
    fields = [x.split('[')[0].split(',') for x in lines]
    fluxes = np.array([float(x[4]) for x in fields])
    spectra = np.array([[float(c) for c in x.split('[')[1].split(']')[0].split(',')] for x in lines])
    assert np.isfinite(fluxes).all() and np.isfinite(spectra).all()
    logf = np.log10(np.array([0.12, 0.15, 0.327, 0.4, 0.65, 0.75, 1.0, 1.4, 1.7]))
    components = fluxes[:, None] * 10**sum(spectra[:, [i]] * logf**(i + 1) for i in range(spectra.shape[1]))
    total = 10**sum(c * logf**i for i, c in enumerate(coeffs))
    assert components.sum(axis=0) == pytest.approx(total, rel=1e-4 if source == '3C196' else 0.01)
    if source == '3C380':  # the extended lobes have a steeper spectrum than the compact parts
        fraction = components[int(np.argmax(components[:, 1]))] / total
        assert fraction[1] > 0.4 and fraction[4] < 0.2
    ra, dec = SETJY_LOWFREQ_CALIBRATORS[source]
    for x in fields:
        h, m, s = (float(v) for v in x[2].split(':'))
        d, dm, ds = x[3].split('.', 2)
        assert abs(15 * (h + m / 60 + s / 3600) - ra) * np.cos(np.radians(dec)) < 0.01
        assert abs(float(d) + float(dm) / 60 + float(ds) / 3600 - dec) < 0.01


@pytest.mark.parametrize('frequency, message', [(650e6, None), (3e9, 'below 1.7 GHz')])
def test_lowfreq_calibrator_band(frequency, message, monkeypatch):
    from submods import calibrator_models as models

    class Table:
        def __init__(self, name, **_):
            self.name = name

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def getcol(self, column):
            if column == 'CHAN_FREQ':
                return np.array([[frequency]])
            return np.radians([[models.SETJY_LOWFREQ_CALIBRATORS['3C380']]])
    monkeypatch.setattr(models, 'table', Table)
    if message is None:
        assert models.find_setjy_calibrator('x.ms') == ('3C380', 'L')
        with pytest.raises(Exception, match='no model image'):
            models.setjy_casa('x.ms')
    else:
        with pytest.raises(Exception, match=message):
            models.find_setjy_calibrator('x.ms')
