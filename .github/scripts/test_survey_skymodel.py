"""Starting model from LoTSS DR3 and RACS-low DR1 (submods/survey_skymodel.py)."""
import io
import os
import sys

import numpy as np
import pytest

pytest.importorskip('casacore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from submods import survey_skymodel as ss  # noqa: E402
from submods.primary_beam import primary_beam_model  # noqa: E402

RATIO = ss.RACS_FREQ / ss.LOTSS_FREQ


def lotss(ra, dec, flux, major=0.):
    n = len(ra)
    return dict(ra=np.array(ra, float), dec=np.array(dec, float), flux=np.array(flux, float), major=np.full(n, major),
                minor=np.full(n, major / 2), pa=np.full(n, 30.))


def racs(ra, dec, flux, source=None):
    return dict(lotss(ra, dec, flux), source=np.arange(len(ra)) if source is None else np.array(source))


def field(n=400):
    rng = np.random.default_rng(3)
    # north of the equator and across RA 0; far enough apart
    x, y = np.meshgrid(np.linspace(-1.9, 1.9, 20), np.linspace(-1.9, 1.9, 20))
    return (x.ravel()[:n] / np.cos(np.radians(20.)) + rng.uniform(-.02, .02, n)) % 360., 20. + y.ravel()[:n], rng.uniform(0.05, 1., n)


def test_spectral_indices_and_positions():
    ra, dec, flux = (v[:100] for v in field())
    shift = 1.5 / 3600.
    r = racs((ra[:80] - shift) % 360., dec[:80], flux[:80] * RATIO**-0.9)
    cat = ss.combine(lotss(ra[10:], dec[10:], flux[10:]), r)       # the first 10 are not in LoTSS
    assert cat['matched'] == 70 and cat['racs_only'] == 10
    assert cat['index'][:70] == pytest.approx(np.full(70, -0.9)) and np.all(cat['index'][70:90] == ss.SPECTRAL_INDEX)
    assert ((cat['ra'][-10:] - ra[:10] + 180) % 360 - 180) == pytest.approx(np.zeros(10), abs=1e-6)
    assert np.all(cat['freq'][-10:] == ss.RACS_FREQ) and np.all(cat['freq'][:90] == ss.LOTSS_FREQ)


def test_double_source():
    """Two LoTSS components of one RACS source share its spectral index."""
    d = 6. / 3600.
    cat = ss.combine(lotss([10., 10. + 2 * d], [5., 5.], [0.3, 0.1]), racs([10. + d], [5.], [0.4 * RATIO**-0.7]))
    assert cat['index'] == pytest.approx([-0.7, -0.7]) and cat['racs_only'] == 0


def test_one_survey_only():
    ra, dec, flux = field()
    none = lotss([], [], [])
    assert ss.combine(lotss(ra, dec, flux), racs([], [], []))['racs_only'] == 0
    cat = ss.combine(none, racs(ra, dec, flux))
    assert len(cat['ra']) == 400 and cat['matched'] == 0
    empty = ss.combine(none, racs([], [], []))
    assert ss.missing_coverage(empty, 0., 20., 0.5) == 1.


def dense(west=-2., east=2., n=9000):
    """Survey sources between two offsets in right ascension (deg)."""
    rng = np.random.default_rng(5)
    x, y = rng.uniform(-2, 2, n), rng.uniform(-2, 2, n)
    keep = (x > west) & (x < east)
    return lotss((x[keep] / np.cos(np.radians(60.))) % 360., 60. + y[keep], np.full(keep.sum(), 0.01))


def test_partial_coverage():
    beam = primary_beam_model('GMRT', 400e6)

    def missing(cat):
        return ss.missing_coverage(cat, 0., 60., 1.2, lambda r: beam(r, 400e6))
    assert missing(dense()) == 0.
    assert missing(dense(east=0.)) > 0.35                     # one half of the field is outside the survey
    assert missing(dense(east=0.5)) > ss.MAX_MISSING          # the edge is within the beam
    assert missing(dense(west=-1.2, east=1.2)) < ss.MAX_MISSING


def test_racs_fills_the_part_without_lotss():
    half, whole = dense(east=0.), dense()
    faint = racs(whole['ra'], whole['dec'], np.full(len(whole['ra']), 0.002))
    cat = ss.combine(half, faint)
    assert ss.missing_coverage(cat, 0., 60., 1.2) == 0.
    x = (cat['ra'][len(half['ra']):] + 180) % 360 - 180
    assert len(x) > 1000 and np.all(x > 0)                    # also the faint sources, but not next to LoTSS sources


def test_apparent_flux_densities():
    beam = primary_beam_model('GMRT', 400e6)
    assert beam(0., 400e6) == pytest.approx(1.) and beam(37. / 60, 400e6) == pytest.approx(0.5, abs=0.05)
    assert beam(5., 400e6) == 0. and primary_beam_model('LOFAR', 144e6) is None
    assert primary_beam_model('MeerKAT', 1.5e9)(57.5 / 120, 1.5e9) == pytest.approx(0.5)
    cat = ss.combine(lotss([0., 0., 0.], [20., 20.6, 23.], [1., 1., 50.]), racs([], [], []))
    seen = ss.apparent(cat, 0., 20., 400e6, 160e6, beam)
    assert len(seen['ra']) == 2                                    # the bright source is far outside the beam
    central = (400 / 144)**ss.SPECTRAL_INDEX
    assert seen['flux'] == pytest.approx([central, central * float(beam(0.6, 400e6))], rel=1e-3)
    assert seen['index'][0] == pytest.approx(ss.SPECTRAL_INDEX) and seen['index'][1] < ss.SPECTRAL_INDEX - 0.5
    assert len(ss.apparent(cat, 0., 20., 400e6, 160e6)['ra']) == 3


LOTSS_CSV = 'ra,dec,total_flux,dc_maj,dc_min,dc_pa\n'
RACS_CSV = 'source_id,ra,dec,total_flux_gaussian,dc_maj,dc_min,dc_pa\n'


def server(monkeypatch, lotss_rows, racs_rows):
    """Replace the two servers; None: cannot be reached."""
    asked = []

    def urlopen(url, data, timeout):
        rows = lotss_rows if 'astron' in url else racs_rows
        asked.append(data.decode())
        if rows is None or 'galacticregion' in data.decode():
            if rows is None:
                raise OSError('no connection')
            return io.BytesIO(RACS_CSV.encode())
        return io.BytesIO(rows.encode())
    monkeypatch.setattr(ss.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(ss.time, 'sleep', lambda s: None)
    return asked


@pytest.fixture
def rows():
    ra, dec, flux = field()
    return (LOTSS_CSV + ''.join(f'{a},{d},{1e3 * f},8.0,4.0,20.0\n' for a, d, f in zip(ra, dec, flux)),
            RACS_CSV + ''.join(f'R{i},{a},{d},{250 * f},0.0,0.0,0.0\n' for i, (a, d, f) in enumerate(zip(ra, dec, flux))))


def test_model_file(monkeypatch, tmp_path, rows):
    path = str(tmp_path / 's.skymodel')
    server(monkeypatch, *rows)
    assert ss.survey_skymodel(0., 20., 400e6, 160e6, 1.5, path)
    lines = [line for line in open(path) if line.startswith('s')]
    assert "ReferenceFrequency='400000000.0'" in open(path).readline()   # DP3 needs this default
    assert len(lines) == 400 and all('GAUSSIAN' in line for line in lines)
    lsmtool = pytest.importorskip('lsmtool')
    model = lsmtool.load(path)
    assert len(model) == 400 and np.all(np.asarray(model.getColValues('I')) > 0)
    # south of the equator
    ss.write_model(dict(ra=np.array([10.]), dec=np.array([-0.25]), flux=np.array([1.]), index=np.array([-.7]),
                        freq=np.array([4e8]), major=np.zeros(1), minor=np.zeros(1), pa=np.zeros(1)), path)
    assert float(lsmtool.load(path).getColValues('Dec')[0]) == pytest.approx(-0.25, abs=1e-5)


def test_servers_that_fail(monkeypatch, tmp_path, rows):
    path = str(tmp_path / 's.skymodel')
    server(monkeypatch, None, rows[1])
    assert ss.survey_skymodel(0., 20., 400e6, 160e6, 1.5, path)
    server(monkeypatch, rows[0], None)
    assert ss.survey_skymodel(0., 20., 400e6, 160e6, 1.5, path)
    os.remove(path)
    server(monkeypatch, None, None)
    assert not ss.survey_skymodel(0., 20., 400e6, 160e6, 1.5, path) and not os.path.exists(path)
    half = LOTSS_CSV + ''.join(r + '\n' for r in rows[0].splitlines()[1:] if float(r.split(',')[0]) < 180)
    server(monkeypatch, half, None)                              # one side of the field is missing
    assert not ss.survey_skymodel(0., 20., 400e6, 160e6, 1.5, path) and not os.path.exists(path)
    server(monkeypatch, '<VOTABLE>error</VOTABLE>', RACS_CSV)
    assert not ss.survey_skymodel(0., 20., 400e6, 160e6, 1.5, path)


@pytest.mark.parametrize('dec,surveys', [(60., ['lotss']), (20., ['lotss', 'cut', 'region']), (-40., ['cut', 'region'])])
def test_only_surveys_that_see_the_field(monkeypatch, tmp_path, dec, surveys):
    asked = server(monkeypatch, LOTSS_CSV, RACS_CSV)
    assert not ss.survey_skymodel(0., dec, 400e6, 160e6, 1.5, str(tmp_path / 's.skymodel'))
    assert len(asked) == len(surveys) and all(name in query for name, query in zip(surveys, asked))
