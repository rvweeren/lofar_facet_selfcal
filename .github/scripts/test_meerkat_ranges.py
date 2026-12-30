"""Standard frequency ranges of the MeerKAT bands, used by --auto and for the --meerkatcal targets."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from submods.meerkat_cal import pipeline  # noqa: E402
from submods.meerkat_cal.discover import STANDARD_RANGES, channels_in_range, meerkat_band  # noqa: E402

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
