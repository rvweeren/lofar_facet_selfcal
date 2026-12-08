"""
Tests for submods/polconv.py, the DP3 Python step that converts visibilities between linear and
circular polarisation (lin2circ, circ2lin) or swaps the X and Y feeds (swapxy).

DP3 is run with the step on .github/data/test.ms (Dysco-compressed data and weights) and on a copy
with standard storage managers and flags/weights that differ per polarisation, writing the output
with DP3's default storage managers, with flags per correlation, and with Dysco.

Run inside the flocs container:  python -m pytest .github/scripts/test_polconv.py
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from casacore.tables import makecoldesc, maketabdesc, table

REPO = Path(__file__).resolve().parents[2]
SUBMODS = REPO / "submods"
MS = REPO / ".github" / "data" / "test.ms"
COLUMNS = ("DATA", "FLAG", "WEIGHT_SPECTRUM")

# output storage managers: DP3's default (flags with one value for all correlations), flags per
# correlation, and Dysco compression. (DP3 itself flags all correlations when one is flagged, so
# flags differ per correlation only in the input, never in what a DP3 step gets.)
OUTPUT_STORAGE = {"default": [], "full_flags": ["msout.scalarflags=false"], "dysco": ["msout.storagemanager=dysco"]}
# Stokes-I storage keeps one value for all correlations; Dysco compresses lossy and stochastically
# (two Dysco copies of the same visibilities differ), so Dysco columns are compared with a tolerance
STOKES_I = "StokesIStMan"
DYSCO = "DyscoStMan"

# lin2circ and circ2lin as matrices on (XX, XY, YX, YY) and (RR, RL, LR, LL), from the docstring of polconv.py
LIN2CIRC = 0.5 * np.array([[1, -1j, 1j, 1],
                           [1, 1j, 1j, -1],
                           [1, -1j, -1j, -1],
                           [1, 1j, -1j, 1]])
CIRC2LIN = 0.5 * np.array([[1, 1, 1, 1],
                           [1j, -1j, 1j, -1j],
                           [-1j, -1j, 1j, 1j],
                           [1, -1, -1, 1]])


def run_dp3(workdir, name, steps, msin=MS, msout_options=(), expect_failure=False):
    """
    Run DP3 on msin with polconv steps, e.g. [{'lin2circ': 1}] (no steps: just copy). Returns the
    output MS and the log (or only the log if expect_failure).
    """
    out = Path(workdir) / f"{name}.ms"
    step_names = [f"pol{n}" for n in range(len(steps))]
    cmd = ["DP3", f"msin={msin}", f"msout={out}", "msout.overwrite=true", *msout_options,
           f"steps=[{','.join(step_names)}]"]
    for step, options in zip(step_names, steps):
        cmd += [f"{step}.type=PythonDPPP", f"{step}.python.module=polconv", f"{step}.python.class=PolConv"]
        cmd += [f"{step}.{key}={value}" for key, value in options.items()]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SUBMODS), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    log = result.stdout + result.stderr
    if expect_failure:
        assert result.returncode != 0 or not out.exists(), f"DP3 should have failed: {' '.join(cmd)}"
        return log
    assert result.returncode == 0, f"DP3 failed: {' '.join(cmd)}\n{log[-4000:]}"
    return out, log


def read_ms(ms):
    with table(str(ms), ack=False) as t:
        return {col: t.getcol(col) for col in COLUMNS}


def storage_managers(ms):
    with table(str(ms), ack=False) as t:
        return {col: t.getdminfo(col)["TYPE"] for col in COLUMNS}


def same_bits(a, b):
    """Identical arrays (NaNs at the same places count as equal)."""
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")


def assert_same(actual, expected, manager, what):
    """
    actual == expected, exactly; for a Dysco column within Dysco's error: relative to the RMS over the
    correlations, the median error is below 1% and 75% of the values are within 5% (errors are
    heavy-tailed). Anything that mixes up correlations moves almost all values far more.
    """
    if manager != DYSCO:
        assert same_bits(actual, expected), f"{what} ({manager}) differs"
        return
    assert actual.shape == expected.shape, f"{what}: shape {actual.shape} != {expected.shape}"
    rms = np.sqrt(np.mean(np.abs(expected.astype(np.complex128)) ** 2, axis=-1, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.abs(actual.astype(np.complex128) - expected) / rms
    error = error[np.isfinite(error)]
    assert error.size > 0.5 * actual.size, f"{what}: too few finite values to compare"
    assert np.median(error) < 0.01 and np.mean(error < 0.05) > 0.75, \
        f"{what} ({manager}): median error {np.median(error):.3g}, within 5%: {np.mean(error < 0.05):.1%}"


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("polconv")


@pytest.fixture(scope="module")
def plain_ms(workdir):
    """
    Copy of test.ms with DATA and WEIGHT_SPECTRUM on the standard storage manager (in test.ms they use
    Dysco, which keeps one weight per channel), and flags and weights that differ per polarisation.
    """
    ms = Path(workdir) / "plain_storage_polarised.ms"
    with table(str(MS), ack=False) as t:
        t.copy(str(ms), deep=True, valuecopy=True).close()
    with table(str(ms), readonly=False, ack=False) as t:
        values = {col: t.getcol(col) for col in COLUMNS}
        for col in ("DATA", "WEIGHT_SPECTRUM"):
            description = t.getcoldesc(col)
            description.pop("dataManagerGroup", None)
            description.pop("dataManagerType", None)
            t.removecols(col)
            t.addcols(maketabdesc(makecoldesc(col, description)),
                      dminfo={"TYPE": "StandardStMan", "NAME": f"plain_{col}", "SPEC": {}})
        values["FLAG"][::7, :, 1] = True  # flag XY in some rows
        values["WEIGHT_SPECTRUM"][:, :, 0] *= 2.  # different weights for XX ...
        values["WEIGHT_SPECTRUM"][:, :, 2] *= 0.5  # ... and YX
        for col in COLUMNS:
            t.putcol(col, values[col])
    stored = read_ms(ms)
    for col in ("FLAG", "WEIGHT_SPECTRUM"):  # otherwise swapping them would not be tested
        assert not np.array_equal(stored[col], stored[col][:, :, ::-1]), f"{col} is the same for all polarisations"
    return ms


@pytest.fixture(scope="module")
def inputs(plain_ms):
    return {"test.ms": MS, "plain": plain_ms}


@pytest.fixture(scope="module")
def unchanged(workdir, inputs):
    """DP3 output without the step, per (input, output storage): what the step's output is compared with."""
    cache = {}

    def get(ms_in, output):
        if (ms_in, output) not in cache:
            cache[ms_in, output] = run_dp3(workdir, f"copy_{ms_in}_{output}", [], msin=inputs[ms_in],
                                           msout_options=OUTPUT_STORAGE[output])[0]
        return cache[ms_in, output]

    return get


def test_input_is_what_the_tests_expect():
    data = read_ms(MS)["DATA"]
    assert data.ndim == 3 and data.shape[2] == 4 and data.dtype == np.complex64
    assert np.isfinite(data).any() and np.abs(data[np.isfinite(data)]).max() > 0


@pytest.mark.parametrize("output", list(OUTPUT_STORAGE))
@pytest.mark.parametrize("ms_in", ["test.ms", "plain"])
def test_swapxy_swaps(workdir, inputs, unchanged, ms_in, output):
    """XX, XY, YX, YY -> YY, YX, XY, XX for the data, flags and weights."""
    out, log = run_dp3(workdir, f"swapxy_{ms_in}_{output}", [{"swapxy": 1}], msin=inputs[ms_in],
                       msout_options=OUTPUT_STORAGE[output])
    assert "Swapped the X and Y feeds" in log
    reference, swapped, managers = read_ms(unchanged(ms_in, output)), read_ms(out), storage_managers(out)
    for col in COLUMNS:
        if managers[col] == STOKES_I:  # one value for all correlations: nothing to swap
            assert same_bits(swapped[col], reference[col]), f"{col} ({managers[col]}) changed"
        else:
            assert_same(swapped[col], reference[col][:, :, ::-1], managers[col], f"swapped {col}")
    if ms_in == "plain" and output == "default":  # here the swap is checked exactly
        assert managers["DATA"] != DYSCO and managers["WEIGHT_SPECTRUM"] not in (DYSCO, STOKES_I), managers


@pytest.mark.parametrize("output", list(OUTPUT_STORAGE))
@pytest.mark.parametrize("ms_in", ["test.ms", "plain"])
def test_swapxy_twice_changes_nothing(workdir, inputs, unchanged, ms_in, output):
    """Swapping twice gives exactly what DP3 writes without the step, for any storage manager."""
    out, _ = run_dp3(workdir, f"swapxy2_{ms_in}_{output}", [{"swapxy": 1}, {"swapxy": 1}], msin=inputs[ms_in],
                     msout_options=OUTPUT_STORAGE[output])
    reference, twice, managers = read_ms(unchanged(ms_in, output)), read_ms(out), storage_managers(out)
    for col in COLUMNS:
        assert_same(twice[col], reference[col], managers[col], f"{col} after swapping twice")


@pytest.mark.parametrize("ms_in", ["test.ms", "plain"])
@pytest.mark.parametrize("mode, matrix", [("lin2circ", LIN2CIRC), ("circ2lin", CIRC2LIN)])
def test_conversion_matches_matrix(workdir, inputs, unchanged, mode, matrix, ms_in):
    """The converted visibilities are the docstring's matrix applied to (XX, XY, YX, YY) or (RR, RL, LR, LL)."""
    out, _ = run_dp3(workdir, f"{mode}_{ms_in}", [{mode: 1}], msin=inputs[ms_in])
    reference, converted = read_ms(unchanged(ms_in, "default")), read_ms(out)
    expected = reference["DATA"].astype(np.complex128) @ matrix.T
    finite = np.isfinite(expected)
    scale = np.abs(expected[finite]).max()
    np.testing.assert_allclose(converted["DATA"][finite], expected[finite], rtol=1e-5, atol=1e-6 * scale)
    for col in ("FLAG", "WEIGHT_SPECTRUM"):
        assert same_bits(converted[col], reference[col]), f"{col} should not change with {mode}"


@pytest.mark.parametrize("output", list(OUTPUT_STORAGE))
@pytest.mark.parametrize("ms_in", ["test.ms", "plain"])
def test_lin2circ_then_circ2lin_restores_data(workdir, inputs, unchanged, ms_in, output):
    out, _ = run_dp3(workdir, f"roundtrip_{ms_in}_{output}", [{"lin2circ": 1}, {"circ2lin": 1}],
                     msin=inputs[ms_in], msout_options=OUTPUT_STORAGE[output])
    data, restored = read_ms(unchanged(ms_in, output))["DATA"], read_ms(out)["DATA"]
    manager = storage_managers(out)["DATA"]
    if manager == DYSCO:
        assert_same(restored, data, manager, "DATA after lin2circ and circ2lin")
    else:  # only float32 rounding
        finite = np.isfinite(data)
        scale = np.abs(data[finite]).max()
        np.testing.assert_allclose(restored[finite], data[finite], rtol=1e-5, atol=1e-6 * scale)


def test_lin2circ_and_circ2lin_together_are_refused(workdir):
    log = run_dp3(workdir, "both", [{"lin2circ": 1, "circ2lin": 1}], expect_failure=True)
    assert "Cannot do both lin2circ and circ2lin" in log


def test_no_conversion_chosen_is_refused(workdir):
    log = run_dp3(workdir, "none", [{"lin2circ": 0}], expect_failure=True)
    assert "Choose one of lin2circ, circ2lin or swapxy" in log
