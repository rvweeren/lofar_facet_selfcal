"""Tests of the stripe strength (submods/image_stripes.py) and the data quality (submods/data_quality.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submods import data_quality, image_stripes  # noqa: E402

CELL = np.radians(4. / 3600)
SIZE = 1024


def noise_image(seed=1):
    return np.random.default_rng(seed).normal(size=(SIZE, SIZE))


def test_stripes_only_count_in_their_range():
    image = noise_image()
    assert all(0.6 < value < 1.5 for value in image_stripes.stripe_strength(image, CELL))
    y = np.arange(SIZE)[:, None] * CELL
    horizontal = image + 0.05 * np.sin(2 * np.pi * 2000. * y)
    values = image_stripes.stripe_strength(horizontal, CELL)
    assert values[1] > 5. and values[0] < 1.5 and values[2] < 1.5
    # vertical stripes are not counted
    assert image_stripes.stripe_strength((image + 0.05 * np.sin(2 * np.pi * 2000. * y.T)), CELL)[1] < 1.


def test_small_or_empty_images_are_skipped():
    assert image_stripes.stripe_strength(noise_image()[:300, :300], CELL / 10) == [None] * 3
    assert image_stripes.stripe_strength(np.zeros((SIZE, SIZE)), CELL) == [None] * 3


def test_record_replaces_later_cycles_and_warns_at_the_end(tmp_path, caplog):
    fits = pytest.importorskip('astropy.io.fits')
    y = np.arange(SIZE)[:, None] * CELL
    names = []
    for k, amplitude in enumerate((0.2, 0., 0.2)):
        header = fits.Header(dict(CDELT1=-np.degrees(CELL), CDELT2=np.degrees(CELL)))
        names.append(str(tmp_path / f'im{k}.fits'))
        fits.writeto(names[-1], (noise_image() + amplitude * np.sin(2 * np.pi * 2000. * y))[None, None], header)
    state = str(tmp_path / 'misc' / 'stripes.json')
    for cycle, name in ((0, names[0]), (1, names[1]), (2, names[2])):
        image_stripes.record(name, cycle, state_file=state)
    assert list(image_stripes.read_state(state)) == [0, 1, 2] and 'stronger' not in caplog.text
    image_stripes.record(names[2], 2, final=True, state_file=state)
    assert 'clearly stronger' in caplog.text and '1300-2900' in caplog.text
    image_stripes.record(names[1], 1, state_file=state)
    assert list(image_stripes.read_state(state)) == [0, 1]
    image_stripes.record(str(tmp_path / 'missing.fits'), 2, state_file=state)  # does not raise
    assert list(image_stripes.read_state(state)) == [0, 1]


def test_data_quality(tmp_path):
    tables = pytest.importorskip('casacore.tables')
    ms, nant, ntime, nchan = str(tmp_path / 'a.ms'), 6, 40, 16
    tables.default_ms(ms, tables.maketabdesc([tables.makearrcoldesc('WEIGHT_SPECTRUM', 0., ndim=2)])).close()
    pairs = np.array([(i, j) for i in range(nant) for j in range(i, nant)])
    ant1, ant2 = np.tile(pairs, (ntime, 1)).T
    shape = (len(ant1), nchan, 2)
    flag, weight = np.zeros(shape, dtype=bool), np.ones(shape)
    flag[:, 0] = True                  # one channel
    flag[ant1 == ant2] = True          # autocorrelations do not count
    weight[(ant1 == 5) | (ant2 == 5)] = 4.
    weight[:, 0] = 1e6                 # flagged data do not count
    times = np.repeat(np.arange(ntime), len(pairs))
    flag[times == 0] = True            # the first and last slot are not typical
    flag[times == ntime - 1] = True
    with tables.table(ms, readonly=False, ack=False) as t:
        t.addrows(shape[0])
        for name, values in dict(TIME=5e9 + 10. * times, ANTENNA1=ant1.astype(np.int32), ANTENNA2=ant2.astype(np.int32),
                                 UVW=np.stack([100. * (ant2 - ant1) ** 2, 0. * ant1, 0. * ant1], 1), FLAG=flag,
                                 WEIGHT_SPECTRUM=weight).items():
            t.putcol(name, values)
    with tables.table(ms + '::ANTENNA', readonly=False, ack=False) as t:
        t.addrows(nant)
        t.putcol('NAME', [f'A{k}' for k in range(nant)])
    with tables.table(ms + '::SPECTRAL_WINDOW', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('CHAN_FREQ', 0, 400e6 + 1e6 * np.arange(nchan))
    slots, data_quality.SLOTS = data_quality.SLOTS, 10
    try:
        state = str(tmp_path / 'misc' / 'quality.json')
        data_quality.record([ms, str(tmp_path / 'missing.ms')], 'start', state)
        with tables.table(ms, readonly=False, ack=False) as t:
            flag[ant2 - ant1 == 1] = True  # the shortest baselines
            t.putcol('FLAG', flag)
        result = data_quality.record([ms], 'end', state)[ms]
    finally:
        data_quality.SLOTS = slots
    start, end = result['start'], result['end']
    assert start['slots'] == 10 and start['flagged'] == pytest.approx(1 / nchan)
    assert start['flagged_freq'][0] == 1. and start['flagged_freq'][1] == 0. and start['weight_freq'][0] is None
    assert start['weight_antenna'][5] == pytest.approx(4.) and start['weight_antenna'][0] == pytest.approx(8 / 5)
    assert end['edges'] == start['edges'] and end['flagged_length'][0] == 1. and end['flagged_length'][-1] < 0.1
