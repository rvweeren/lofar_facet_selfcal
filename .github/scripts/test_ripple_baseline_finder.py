"""Tests of the WSClean options that submods/ripple_baseline_finder.py takes from an image header."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from submods.ripple_baseline_finder import sanitize_wsclean_command  # noqa: E402


@pytest.mark.parametrize('inputs', ['target.ms', 'target.ms.copy', 'run/target.ms.avg/', 'a.ms.copy b.MS.copy', 'other.ms'])
def test_input_measurement_sets_are_removed(inputs):
    command = f'wsclean -size 512 512 -weight briggs -0.5 -niter 100 -name im -pol i -scale 1.25arcsec {inputs}'
    assert sanitize_wsclean_command(command, 'other.ms') == [
        '-size', '512', '512', '-weight', 'briggs', '-0.5', '-pol', 'i', '-scale', '1.25arcsec']
