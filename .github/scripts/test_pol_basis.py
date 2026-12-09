"""
Tests for the polarization basis of solution files: submods/h5_helpers/pol_basis.py and its use in
h5_merger.py (basis checks, --pol_basis, output names) and solution_qa.py (circular leakage names).

Solutions of circular data are named RR, LL (RR, RL, LR, LL); solvers that always write XX, YY
also do so for circular data, so XX, YY can be circular (the full-Jones test files are such files).

Run inside the flocs container from the repository root:
    python -m pytest -v .github/scripts/test_pol_basis.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tables

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from submods.h5_helpers.pol_basis import (h5_pol_basis, merge_pol_basis, pol_names,  # noqa: E402
                                          pols_basis, set_h5_pol_basis)
from submods.h5_helpers.solution_qa import _cross_indices  # noqa: E402

MERGER = REPO / "submods" / "h5_merger.py"
DATA = REPO / ".github" / "data"
DIR1 = DATA / "dirtest1.h5"  # phase + amplitude, pol XX, YY, 1 direction
DIR2 = DATA / "dirtest2.h5"  # same grid as DIR1, different direction
FJ1 = DATA / "fulljones1.h5"  # full-Jones solutions of circular data, named XX, XY, YX, YY
FJ2 = DATA / "fulljones2.h5"


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("pol_basis")


def circular_copy(workdir, h5):
    """Copy of a test file with its polarizations named in the circular basis."""
    out = Path(workdir) / (h5.stem + "_circ.h5")
    if not out.exists():
        shutil.copy(h5, out)
        set_h5_pol_basis(str(out), "circular")
    return out


def merger(workdir, out_name, inputs, *options):
    """Run h5_merger.py; return (exit code, output text, output path)."""
    out = Path(workdir) / out_name
    out.unlink(missing_ok=True)
    cmd = [sys.executable, str(MERGER), "-in", *map(str, inputs), "-out", str(out), *options]
    result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr, out


def merged(workdir, out_name, inputs, *options):
    code, log, out = merger(workdir, out_name, inputs, *options)
    assert code == 0, f"h5_merger failed:\n{log[-4000:]}"
    return out


def soltab(h5, name):
    with tables.open_file(str(h5)) as H:
        st = H.root.sol000._f_get_child(name)
        return st.val[:], st.weight[:], [p.decode() for p in st.pol[:]]


# ---------------------------------------------------------------- names

def test_pols_basis():
    assert pols_basis([b"XX", b"YY"]) == "linear"
    assert pols_basis(["RR", "RL", "LR", "LL"]) == "circular"
    assert pols_basis([b"I"]) is None
    assert pols_basis([]) is None
    with pytest.raises(ValueError):
        pols_basis(["XX", "LL"])


def test_pol_names():
    assert pol_names([b"XX", b"XY", b"YX", b"YY"], "circular") == ["RR", "RL", "LR", "LL"]
    assert pol_names(["RR", "LL"], "linear") == ["XX", "YY"]
    assert pol_names(["LL", "RR"], "linear") == ["YY", "XX"]  # by name, not by position
    assert pol_names(["I"], "circular") == ["I"]
    assert pol_names(["XX", "YY"], "linear") == ["XX", "YY"]
    with pytest.raises(ValueError):
        pol_names(["XX"], "stokes")


def test_set_h5_pol_basis_changes_names_only(workdir):
    h5 = Path(workdir) / "relabel.h5"
    shutil.copy(FJ1, h5)
    before = {st: soltab(h5, st) for st in ("phase000", "amplitude000")}
    assert h5_pol_basis(str(h5)) == "linear"
    assert set_h5_pol_basis(str(h5), "circular")
    assert h5_pol_basis(str(h5)) == "circular"
    assert not set_h5_pol_basis(str(h5), "circular")  # already circular: nothing changed
    for st, (val, weight, _) in before.items():
        val2, weight2, pols2 = soltab(h5, st)
        assert pols2 == ["RR", "RL", "LR", "LL"]
        np.testing.assert_array_equal(val2, val)
        np.testing.assert_array_equal(weight2, weight)
    set_h5_pol_basis(str(h5), "linear")
    assert soltab(h5, "phase000")[2] == ["XX", "XY", "YX", "YY"]


def test_merge_pol_basis_rules(workdir):
    lin, circ = str(DIR1), str(circular_copy(workdir, DIR2))
    assert merge_pol_basis([lin]) == "linear"
    assert merge_pol_basis([circ]) == "circular"
    assert merge_pol_basis([lin, circ], pol_basis="circular") == "circular"
    assert merge_pol_basis([lin], circ2lin=True) == "circular"  # XX, YY input of a circular solve
    assert merge_pol_basis([lin], lin2circ=True) == "linear"
    for kwargs in (dict(), dict(pol_basis="linear"), dict(pol_basis="stokes")):
        with pytest.raises(SystemExit):
            merge_pol_basis([lin, circ], **kwargs)
    with pytest.raises(SystemExit):
        merge_pol_basis([circ], lin2circ=True)
    with pytest.raises(SystemExit):
        merge_pol_basis([lin], lin2circ=True, pol_basis="circular")
    with pytest.raises(SystemExit):
        merge_pol_basis([lin], circ2lin=True, pol_basis="linear")


# ---------------------------------------------------------------- h5_merger

def test_mixed_names_stop_the_merge(workdir):
    code, log, out = merger(workdir, "mixed.h5", [DIR1, circular_copy(workdir, DIR2)])
    assert code != 0
    assert "--pol_basis circular" in log
    assert not out.exists()


def test_mixed_names_with_pol_basis(workdir):
    """--pol_basis circular merges XX, YY with RR, LL inputs; same values as the all-XX merge."""
    reference = merged(workdir, "ref_lin.h5", [DIR1, DIR2])
    out = merged(workdir, "mixed_circ.h5", [DIR1, circular_copy(workdir, DIR2)], "--pol_basis", "circular")
    for st in ("phase000", "amplitude000"):
        val, weight, pols = soltab(out, st)
        val_ref, weight_ref, pols_ref = soltab(reference, st)
        assert pols_ref == ["XX", "YY"]
        assert pols == ["RR", "LL"]
        np.testing.assert_array_equal(val, val_ref)
        np.testing.assert_array_equal(weight, weight_ref)


def test_contradicting_pol_basis_stops(workdir):
    code, log, _ = merger(workdir, "contradict.h5", [circular_copy(workdir, DIR1)], "--pol_basis", "linear")
    assert code != 0 and "circular polarization names" in log


def test_circular_inputs_give_circular_output(workdir):
    """RR, LL inputs: circular output names, same values as for XX, YY names."""
    reference = merged(workdir, "ref_lin.h5", [DIR1, DIR2])
    out = merged(workdir, "circ_circ.h5", [circular_copy(workdir, DIR1), circular_copy(workdir, DIR2)])
    val, _, pols = soltab(out, "phase000")
    assert pols == ["RR", "LL"]
    np.testing.assert_array_equal(val, soltab(reference, "phase000")[0])


def test_fulljones_product_keeps_circular_names(workdir):
    reference = merged(workdir, "fj_lin.h5", [FJ1, FJ2])
    out = merged(workdir, "fj_circ.h5", [circular_copy(workdir, FJ1), circular_copy(workdir, FJ2)])
    for st in ("phase000", "amplitude000"):
        val, _, pols = soltab(out, st)
        assert pols == ["RR", "RL", "LR", "LL"]
        np.testing.assert_array_equal(val, soltab(reference, st)[0])


def test_circ2lin_of_circular_names(workdir):
    """--circ2lin gives the same result for RR, LL names as for XX, YY names of circular solutions."""
    reference = merged(workdir, "fj1_lin_from_xx.h5", [FJ1], "--circ2lin")
    out = merged(workdir, "fj1_lin_from_rr.h5", [circular_copy(workdir, FJ1)], "--circ2lin")
    for st in ("phase000", "amplitude000"):
        val, weight, pols = soltab(out, st)
        assert pols == ["XX", "XY", "YX", "YY"]
        np.testing.assert_array_equal(val, soltab(reference, st)[0])
        np.testing.assert_array_equal(weight, soltab(reference, st)[1])


def test_lin2circ_of_circular_names_stops(workdir):
    code, log, _ = merger(workdir, "twice_circ.h5", [circular_copy(workdir, FJ1)], "--lin2circ")
    assert code != 0 and "--lin2circ converts linear solutions" in log


def test_single_pol_keeps_I(workdir):
    """A single-polarization merge of circular solutions keeps the name I."""
    out = merged(workdir, "single_circ.h5", [circular_copy(workdir, DIR1)], "--single_pol")
    assert soltab(out, "phase000")[2] == ["I"]


# ---------------------------------------------------------------- solution_qa

def test_cross_indices():
    assert _cross_indices(["XX", "XY", "YX", "YY"]) == (1, 2)
    assert _cross_indices(["RR", "RL", "LR", "LL"]) == (1, 2)
    assert _cross_indices(["LL", "LR", "RL", "RR"]) == (2, 1)


# ---------------------------------------------------------------- treeMF writers

def test_treemf_diagonal_pols():
    from submods.treemf.h5out import diagonal_pols
    assert diagonal_pols([5, 6, 7, 8]) == ["RR", "LL"]
    assert diagonal_pols(np.array([5, 8], np.int32)) == ["RR", "LL"]
    assert diagonal_pols([9, 10, 11, 12]) == ["XX", "YY"]


def test_treemf_phasediff_is_circular(workdir):
    """The RR - LL phase-difference solutions are named RR, LL (also when solved on linear data)."""
    from submods.treemf.h5out import write_h5parm_phasediff
    from submods.treemf.polalign_merge import read_layout
    fn = str(Path(workdir) / "treemf_pdiff.h5")
    names, nu = ["CS001HBA0", "RS106HBA"], np.array([120e6, 130e6])
    phase = np.full((1, len(nu), len(names), 1), 0.2)
    write_h5parm_phasediff(fn, names, np.zeros((2, 3)), [0, 1], ["[MODEL_DATA]"], [[0.0, 0.0]], [1.0], nu,
                           phase, np.ones_like(phase), "")
    val, _, pols = soltab(fn, "phase000")
    assert pols == ["RR", "LL"] and h5_pol_basis(fn) == "circular"
    np.testing.assert_allclose(val[..., 0], 0.2)
    np.testing.assert_allclose(val[..., 1], 0.0)
    assert read_layout(fn)["pols"] == ["RR", "LL"]  # polalign_merge keeps the names of its inputs
