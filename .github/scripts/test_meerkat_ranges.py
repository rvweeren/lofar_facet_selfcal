"""Standard frequency ranges of the MeerKAT bands, used by --auto and for the --meerkatcal targets."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from submods.meerkat_cal import pipeline, prepare  # noqa: E402
from submods.meerkat_cal.discover import (NOMINAL_BANDS, STANDARD_RANGES, channels_in_range,  # noqa: E402
                                          edge_channels, meerkat_band)

# lowest frequency and bandwidth (MHz) of the digitised bands
BANDS = {'UHF': (544., 544.), 'L': (856., 856.), 'S0': (1750., 875.), 'S1': (1968.75, 875.),
         'S2': (2187.5, 875.), 'S3': (2406.25, 875.), 'S4': (2625., 875.)}


def channels(band, nchan):
    start, width = BANDS[band]
    return (start + np.arange(nchan) * width / nchan) * 1e6


@pytest.mark.parametrize('nchan', [1024, 4096, 32768])
@pytest.mark.parametrize('band', list(BANDS))
def test_every_band_gets_its_own_range(band, nchan):
    freqs = channels(band, nchan)
    assert meerkat_band(freqs) == band
    low, high = STANDARD_RANGES[band]
    start, number = channels_in_range(freqs, (low, high))
    used, width = freqs[start:start + number] / 1e6, BANDS[band][1] / nchan
    assert low <= used[0] < low + width and high - width < used[-1] <= high
    assert meerkat_band(used * 1e6) == band  # the band is still recognised after the cut


@pytest.mark.parametrize('band', list(BANDS))
def test_archive_data_without_band_edges(band):
    freqs = channels(band, 4096)
    trimmed = freqs[82:-83]  # the archive can leave out channels at both edges
    assert meerkat_band(trimmed) == band
    used = []
    for f in (freqs, trimmed):
        start, number = channels_in_range(f, STANDARD_RANGES[band])
        used.append(f[start:start + number])
    assert np.array_equal(*used)


@pytest.mark.parametrize('nchan', [1024, 2048, 4096, 32768])
@pytest.mark.parametrize('band', list(BANDS))
def test_edge_channels_full_band(band, nchan):
    width = BANDS[band][1] / nchan
    assert NOMINAL_BANDS[band] == (BANDS[band][0], sum(BANDS[band]))
    nedge = round(0.05 * nchan)
    # the first channel centred on the band edge, or starting there (after averaging)
    for shift in (0., width / 2):
        assert edge_channels(channels(band, nchan) / 1e6 + shift, width, band, 0.05) == (nedge, nedge)
    assert edge_channels(channels(band, nchan) / 1e6, width, band, 0.) == (0, 0)


@pytest.mark.parametrize('band', list(BANDS))
def test_edge_channels_count_the_removed_ones(band):
    freqs, width = channels(band, 4096) / 1e6, BANDS[band][1] / 4096
    full = freqs[205:-205]
    for low, high in ((163, 210), (0, 100), (300, 0), (205, 205)):
        data = freqs[low:4096 - high]
        nlow, nhigh = edge_channels(data, width, band, 0.05)
        assert (nlow, nhigh) == (max(0, 205 - low), max(0, 205 - high))
        kept = data[nlow:len(data) - nhigh]
        assert np.array_equal(kept, full[(full >= data[0]) & (full <= data[-1])])


def test_edge_channels_averaged_archive_data():
    # the first and last channels removed, then averaged by 2: the same frequencies within a channel
    freqs, width = channels('L', 4096) / 1e6, 856. / 4096
    data = freqs[163:163 + 3722].reshape(-1, 2).mean(axis=1)
    nlow, nhigh = edge_channels(data, 2 * width, 'L', 0.05)
    assert abs(data[nlow] - freqs[205]) <= 2 * width and nhigh == 0


class FakeTable:
    freqs = None

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def getcol(self, name):
        return FakeTable.freqs[None, :]


def test_target_channels(monkeypatch, capsys):
    monkeypatch.setattr(pipeline, 'table', FakeTable)
    FakeTable.freqs = channels('S1', 4096)
    start, number = pipeline.target_channels('a.ms', 'S1')
    assert (start, number) == channels_in_range(FakeTable.freqs, (2046., 2773.))
    assert 'WARNING' not in capsys.readouterr().out
    # the user's range is used without a warning
    start, number = pipeline.target_channels('a.ms', 'S1', [2100., 2200.])
    assert 2100e6 <= FakeTable.freqs[start] and FakeTable.freqs[start + number - 1] <= 2200e6
    assert 'WARNING' not in capsys.readouterr().out
    # data that do not cover the range: what is there, with a warning
    FakeTable.freqs = FakeTable.freqs[1000:]
    start, number = pipeline.target_channels('a.ms', 'S1')
    assert start == 0 and FakeTable.freqs[start + number - 1] <= 2773e6
    assert 'does not cover the standard range of band S1' in capsys.readouterr().out
    with pytest.raises(ValueError, match='no channels'):
        pipeline.target_channels('a.ms', 'S1', [600., 700.])
    with pytest.raises(ValueError, match='lowest,highest'):
        pipeline.target_channels('a.ms', 'S1', [600.])


class FakeWindow(FakeTable):
    def getcol(self, name):
        return FakeTable.freqs[None, :] if name == 'CHAN_FREQ' else np.full((1, len(FakeTable.freqs)), 856e6 / 4096)


def test_preflag_parset_edges(monkeypatch):
    monkeypatch.setattr(prepare, 'table', FakeWindow)
    FakeTable.freqs = channels('L', 4096)
    args, steps = prepare.preflag_parset('a.ms', 'L', 0.05, include_hi=False)
    assert 'pf2.chan=[0..204,3891..4095] ' in args and 'pf2' in steps
    FakeTable.freqs = channels('L', 4096)[163:-210]  # nothing left to flag at the high edge
    args, steps = prepare.preflag_parset('a.ms', 'L', 0.05, include_hi=False)
    assert 'pf2.chan=[0..41] ' in args and 'pf2' in steps
    FakeTable.freqs = channels('L', 4096)[205:-205]  # nor at the low edge: no step, an empty selection flags all
    args, steps = prepare.preflag_parset('a.ms', 'L', 0.05, include_hi=False)
    assert 'pf2' not in args and 'pf2' not in steps
