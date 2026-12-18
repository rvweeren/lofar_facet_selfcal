"""
Output tests for submods/h5_merger.py.

Each test runs h5_merger.py through its command line (as users and facetselfcal do) on the
solution files in .github/data and checks the content of the output h5parm, not only that it ran.

Run inside the flocs container from the repository root:
    python -m pytest -v .github/scripts/test_h5_merger_output.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tables

REPO = Path(__file__).resolve().parents[2]
MERGER = REPO / "submods" / "h5_merger.py"
DATA = REPO / ".github" / "data"

DIR1 = DATA / "dirtest1.h5"  # scalar-like (XX == YY) phase+amplitude, 1 direction, 29 stations
DIR2 = DATA / "dirtest2.h5"  # same grid as DIR1, different direction
FJ1 = DATA / "fulljones1.h5"  # full-Jones (circular), 33 times x 3 freqs, 76 stations
FJ2 = DATA / "fulljones2.h5"  # full-Jones (circular), 7 times x 25 freqs, same direction as FJ1

TEC_TO_PHASE = -8.44797245e9  # phase = TEC_TO_PHASE * TEC / freq


# ---------------------------------------------------------------- helpers

@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("h5_merger")


def run_merger(workdir, out_name, inputs, *options):
    """Run h5_merger.py and return the path of the output file (fails the test on a non-zero exit)."""
    out = Path(workdir) / out_name
    if out.exists():  # module-scoped outputs are made once
        return out
    cmd = [sys.executable, str(MERGER), "-in", *map(str, inputs), "-out", str(out), *options]
    result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    assert result.returncode == 0, (
        f"h5_merger failed ({result.returncode}): {' '.join(cmd)}\n"
        f"--- stdout (tail) ---\n{result.stdout[-4000:]}\n--- stderr (tail) ---\n{result.stderr[-4000:]}"
    )
    assert out.exists(), f"h5_merger exited 0 but did not write {out}"
    return out


def read_soltab(h5, soltab, solset="sol000"):
    """Return a dict with values, weights, axes and axis arrays of one soltab."""
    with tables.open_file(str(h5)) as H:
        st = H.root._f_get_child(solset)._f_get_child(soltab)
        axes = st.val.attrs["AXES"].decode().split(",")
        out = {"val": st.val[:], "weight": st.weight[:], "axes": axes}
        for ax in axes:
            out[ax] = st._f_get_child(ax)[:]
    return out


def read_sources(h5, solset="sol000"):
    with tables.open_file(str(h5)) as H:
        return H.root._f_get_child(solset).source[:]


def read_antennas(h5, solset="sol000"):
    with tables.open_file(str(h5)) as H:
        return H.root._f_get_child(solset).antenna[:]["name"]


def complex_gains(h5):
    """amplitude * exp(i phase), with axes (time, freq, ant, dir, pol)."""
    amp = read_soltab(h5, "amplitude000")
    phase = read_soltab(h5, "phase000")
    assert amp["axes"] == phase["axes"]
    return amp["val"] * np.exp(1j * phase["val"])


def same_phase(a, b, atol=1e-6):
    """Compare phases modulo 2 pi."""
    return np.allclose(np.exp(1j * a), np.exp(1j * b), atol=atol)


def assert_valid_h5parm(h5):
    """Structural checks that every merged output must pass."""
    sources = read_sources(h5)
    antennas = read_antennas(h5)
    with tables.open_file(str(h5)) as H:
        soltabs = list(H.root.sol000._v_groups.keys())
    assert soltabs, f"{h5} has no solution tables"
    for soltab in soltabs:
        st = read_soltab(h5, soltab)
        val, weight, axes = st["val"], st["weight"], st["axes"]
        assert val.shape == weight.shape, f"{soltab}: val {val.shape} != weight {weight.shape}"
        assert val.ndim == len(axes), f"{soltab}: AXES {axes} do not match val.ndim {val.ndim}"
        for n, ax in enumerate(axes):
            assert len(st[ax]) == val.shape[n], f"{soltab}: axis {ax} has length {len(st[ax])}, val has {val.shape[n]}"
        assert np.all(np.isfinite(val)), f"{soltab} has non-finite values"
        assert np.all((weight >= 0) & (weight <= 1)), f"{soltab} has weights outside [0, 1]"
        assert np.all(np.diff(st["time"]) > 0), f"{soltab}: time axis not increasing"
        if len(st["freq"]) > 1:
            assert np.all(np.diff(st["freq"]) > 0), f"{soltab}: freq axis not increasing"
        assert len(st["dir"]) == len(sources), f"{soltab}: {len(st['dir'])} dirs but {len(sources)} sources"
        assert set(st["dir"]) <= set(sources["name"]), f"{soltab}: dir names not in source table"
        assert set(st["ant"]) <= set(antennas), f"{soltab}: antennas not in antenna table"
        if "amplitude" in soltab:
            assert np.all(val >= 0), f"{soltab} has negative amplitudes"


# ---------------------------------------------------------------- multi-direction (scalar) merges

@pytest.fixture(scope="module")
def dir_inputs():
    return read_soltab(DIR1, "phase000"), read_soltab(DIR2, "phase000"), \
        read_soltab(DIR1, "amplitude000"), read_soltab(DIR2, "amplitude000")


def test_inputs_are_what_the_tests_expect(dir_inputs):
    p1, p2, a1, a2 = dir_inputs
    # --single_pol and --no_pol are only allowed when XX == YY
    assert np.allclose(p1["val"][..., 0], p1["val"][..., -1])
    assert np.allclose(p2["val"][..., 0], p2["val"][..., -1])
    np.testing.assert_array_equal(p1["time"], p2["time"])
    np.testing.assert_array_equal(p1["freq"], p2["freq"])


def test_multidir_merge_keeps_values(workdir, dir_inputs):
    """Two directions on the same grid: each output direction equals its input."""
    p1, p2, a1, a2 = dir_inputs
    out = run_merger(workdir, "multidir.h5", [DIR1, DIR2], "--check_output")
    assert_valid_h5parm(out)

    sources = read_sources(out)
    assert len(sources) == 2
    np.testing.assert_allclose(sources["dir"][0], read_sources(DIR1)["dir"][0], atol=1e-6)
    np.testing.assert_allclose(sources["dir"][1], read_sources(DIR2)["dir"][0], atol=1e-6)

    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert phase["axes"] == ["time", "freq", "ant", "dir", "pol"]
    assert phase["val"].shape == (48, 12, 29, 2, 2)
    assert list(phase["pol"]) == [b"XX", b"YY"]
    np.testing.assert_array_equal(phase["time"], p1["time"])
    np.testing.assert_array_equal(phase["freq"], p1["freq"])
    assert list(phase["ant"]) == list(p1["ant"])

    assert same_phase(phase["val"][..., 0, :], p1["val"][..., 0, :])
    assert same_phase(phase["val"][..., 1, :], p2["val"][..., 0, :])
    np.testing.assert_allclose(amp["val"][..., 0, :], a1["val"][..., 0, :], rtol=1e-6)
    np.testing.assert_allclose(amp["val"][..., 1, :], a2["val"][..., 0, :], rtol=1e-6)


def test_multidir_single_pol_add_direction(workdir, dir_inputs):
    """--single_pol --add_directions: 3 directions, pol 'I', extra direction is unity gain."""
    p1, p2, _, _ = dir_inputs
    out = run_merger(workdir, "merged_singlepol.h5", [DIR1, DIR2], "--single_pol", "--add_directions", "[0,0]")
    assert_valid_h5parm(out)

    sources = read_sources(out)
    assert len(sources) == 3
    np.testing.assert_allclose(sources["dir"][2], [0.0, 0.0], atol=1e-9)

    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert phase["val"].shape == (48, 12, 29, 3, 1)
    assert list(phase["pol"]) == [b"I"]
    assert same_phase(phase["val"][..., 0, 0], p1["val"][..., 0, 0])
    assert same_phase(phase["val"][..., 1, 0], p2["val"][..., 0, 0])
    # regression value (was asserted in the previous version of this script)
    assert phase["val"][0, 0, 0, 0, 0] == pytest.approx(1.2157, abs=1e-3)
    # added direction: phase 0, amplitude 1
    np.testing.assert_allclose(phase["val"][..., 2, :], 0.0, atol=1e-9)
    np.testing.assert_allclose(amp["val"][..., 2, :], 1.0, atol=1e-9)


def test_multidir_no_pol(workdir, dir_inputs):
    """--no_pol removes the polarisation axis entirely."""
    p1, p2, _, _ = dir_inputs
    out = run_merger(workdir, "merged_nopol.h5", [DIR1, DIR2], "--no_pol")
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    assert "pol" not in phase["axes"]
    # reorder to (time, freq, ant, dir) to compare with the input
    val = np.transpose(phase["val"], [phase["axes"].index(a) for a in ["time", "freq", "ant", "dir"]])
    assert val.shape == (48, 12, 29, 2)
    assert same_phase(val[..., 0], p1["val"][..., 0, 0])
    assert same_phase(val[..., 1], p2["val"][..., 0, 0])


def test_merge_all_in_one(workdir, dir_inputs):
    """--merge_all_in_one: one direction, phases add and amplitudes multiply."""
    p1, p2, a1, a2 = dir_inputs
    out = run_merger(workdir, "merged_allinone.h5", [DIR1, DIR2], "--merge_all_in_one")
    assert_valid_h5parm(out)
    assert len(read_sources(out)) == 1
    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert phase["val"].shape == (48, 12, 29, 1, 2)
    assert same_phase(phase["val"], p1["val"] + p2["val"])
    np.testing.assert_allclose(amp["val"], a1["val"] * a2["val"], rtol=1e-6)


def test_same_direction_is_combined(workdir, dir_inputs):
    """Merging a table with itself: same source coordinates, so one direction with doubled phase."""
    p1, _, a1, _ = dir_inputs
    out = run_merger(workdir, "merged_self.h5", [DIR1, DIR1])
    assert_valid_h5parm(out)
    assert len(read_sources(out)) == 1
    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert same_phase(phase["val"], 2 * p1["val"])
    np.testing.assert_allclose(amp["val"], a1["val"] ** 2, rtol=1e-6)


def test_filter_directions(workdir):
    """--filter_directions keeps the listed direction indices of a multi-direction input."""
    three_dirs = run_merger(workdir, "merged_3dirs.h5", [DIR1, DIR2], "--add_directions", "[0,0]")
    out = run_merger(workdir, "merged_filtered.h5", [three_dirs], "--filter_directions", "[0,2]")
    assert_valid_h5parm(out)

    full = read_soltab(three_dirs, "phase000")
    filtered = read_soltab(out, "phase000")
    assert filtered["val"].shape == (48, 12, 29, 2, 2)
    np.testing.assert_allclose(filtered["val"], full["val"][..., [0, 2], :], atol=1e-9)
    np.testing.assert_allclose(read_sources(out)["dir"], read_sources(three_dirs)["dir"][[0, 2]], atol=1e-6)


def test_time_freq_averaging(workdir, dir_inputs):
    """--time_av/--freq_av reduce the axes by the given factors, keeping them inside the input range."""
    p1, _, _, _ = dir_inputs
    out = run_merger(workdir, "merged_avg.h5", [DIR1], "--time_av", "2", "--freq_av", "3")
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    assert len(phase["time"]) == len(p1["time"]) // 2
    assert len(phase["freq"]) == len(p1["freq"]) // 3
    assert p1["time"].min() <= phase["time"].min() and phase["time"].max() <= p1["time"].max()
    assert p1["freq"].min() <= phase["freq"].min() and phase["freq"].max() <= p1["freq"].max()


# ---------------------------------------------------------------- full-Jones merges

def test_single_fulljones_is_unchanged(workdir):
    """Merging a single full-Jones table returns the same gains."""
    out = run_merger(workdir, "fj1_only.h5", [FJ1])
    assert_valid_h5parm(out)
    assert list(read_soltab(out, "phase000")["pol"]) == [b"XX", b"XY", b"YX", b"YY"]
    np.testing.assert_allclose(complex_gains(out), complex_gains(FJ1), atol=1e-6)


def test_lin2circ_circ2lin_roundtrip(workdir):
    """--lin2circ followed by --circ2lin gives back the input gains."""
    circ = run_merger(workdir, "fj1_circ.h5", [FJ1], "--lin2circ")
    assert_valid_h5parm(circ)
    assert list(read_soltab(circ, "phase000")["pol"]) == [b"RR", b"RL", b"LR", b"LL"]
    # the conversion must actually change something
    assert not np.allclose(complex_gains(circ), complex_gains(FJ1), atol=1e-3)

    back = run_merger(workdir, "fj1_roundtrip.h5", [circ], "--circ2lin")
    assert_valid_h5parm(back)
    assert list(read_soltab(back, "phase000")["pol"]) == [b"XX", b"XY", b"YX", b"YY"]
    np.testing.assert_allclose(complex_gains(back), complex_gains(FJ1), atol=1e-6)


def test_h5_time_freq_grid(workdir):
    """--h5_time_freq puts the output on the time/freq grid of the given table."""
    out = run_merger(workdir, "fj_grid.h5", [FJ1, FJ2], "--h5_time_freq", str(FJ1))
    assert_valid_h5parm(out)
    ref = read_soltab(FJ1, "phase000")
    phase = read_soltab(out, "phase000")
    np.testing.assert_allclose(phase["time"], ref["time"])
    np.testing.assert_allclose(phase["freq"], ref["freq"])
    assert phase["val"].shape == (33, 3, 76, 1, 4)


def test_fulljones_merge_circ2lin(workdir):
    """Two full-Jones tables on different grids, merged and converted to linear (as in facetselfcal)."""
    out = run_merger(workdir, "fulljonesmerged.h5", [FJ1, FJ2], "--circ2lin")
    assert_valid_h5parm(out)
    assert len(read_sources(out)) == 1

    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert list(phase["pol"]) == [b"XX", b"XY", b"YX", b"YY"]
    # output grid is the union of both input grids
    t1, t2 = read_soltab(FJ1, "phase000"), read_soltab(FJ2, "phase000")
    np.testing.assert_allclose(phase["time"], np.union1d(t1["time"], t2["time"]))
    np.testing.assert_allclose(phase["freq"], np.union1d(t1["freq"], t2["freq"]))
    assert phase["val"].shape == (40, 28, 76, 1, 4)

    # regression values (were asserted in the previous version of this script)
    np.testing.assert_allclose(phase["val"][0, 0, 0, 0], [0.138, -2.417, -0.199, 0.039], atol=5e-3)
    np.testing.assert_allclose(amp["val"][0, 0, 0, 0], [0.987, 0.105, 0.170, 0.940], atol=5e-3)


def test_fulljones_conversion_commutes_with_merge(workdir):
    """lin2circ(circ2lin(merge)) == merge: the basis change must be a similarity transform of the product."""
    plain = run_merger(workdir, "fulljones_plain.h5", [FJ1, FJ2])
    linear = run_merger(workdir, "fulljonesmerged.h5", [FJ1, FJ2], "--circ2lin")
    back = run_merger(workdir, "fulljones_back.h5", [linear], "--lin2circ")
    assert_valid_h5parm(plain)
    assert_valid_h5parm(back)

    g_plain = complex_gains(plain)
    g_back = complex_gains(back)
    # fulljones2.h5 has a few singular (rank-1) Jones matrices; in the linear basis these get an
    # exact-zero diagonal amplitude, which h5_merger treats as invalid and resets to 1. Skip those cells.
    det = g_plain[..., 0] * g_plain[..., 3] - g_plain[..., 1] * g_plain[..., 2]
    regular = np.abs(det) > 1e-9
    assert regular.mean() > 0.99
    np.testing.assert_allclose(g_back[regular], g_plain[regular], atol=1e-5)


# ---------------------------------------------------------------- single-polarisation inputs
# The repository has no single-polarisation test files, so they are derived here from the
# diagonal (XX == YY) and full-Jones files: 'scalar' tables have no pol axis (DP3 scalarphase /
# scalarcomplexgain), 'I' tables have a pol axis of length 1 (e.g. h5_merger --single_pol output).

def make_variant(src, dst, keep=("phase000", "amplitude000"), pol="none"):
    """Copy src to dst keeping only the soltabs in keep, and reduce their polarisation axis.

    pol='none': drop the pol axis (scalar), pol='I': keep a length-1 pol axis, pol='keep': unchanged.
    The first polarisation (XX) is used for the reduced table.
    """
    shutil.copy(src, dst)
    with tables.open_file(str(dst), "r+") as H:
        ss = H.root.sol000
        for name in list(ss._v_groups.keys()):
            if name not in keep:
                H.remove_node(ss, name, recursive=True)
                continue
            if pol == "keep":
                continue
            st = ss._f_get_child(name)
            axes = st.val.attrs["AXES"].decode().split(",")
            assert axes[-1] == "pol"
            new_axes = axes[:-1] if pol == "none" else axes
            for arr in ("val", "weight"):
                values = st._f_get_child(arr)[:][..., :1]
                if pol == "none":
                    values = values[..., 0]
                st._f_get_child(arr)._f_remove()
                H.create_array(st, arr, values)
                st._f_get_child(arr).attrs["AXES"] = ",".join(new_axes).encode()
            st.pol._f_remove()
            if pol == "I":
                H.create_array(st, "pol", np.array([b"I"], dtype="|S2"))
    return dst


@pytest.fixture(scope="module")
def singlepol(workdir):
    d = Path(workdir) / "singlepol_inputs"
    d.mkdir(exist_ok=True)
    return {
        "scalarphase1": make_variant(DIR1, d / "scalarphase1.h5", keep=("phase000",)),
        "scalarphase2": make_variant(DIR2, d / "scalarphase2.h5", keep=("phase000",)),
        "scalarcomplex1": make_variant(DIR1, d / "scalarcomplex1.h5"),
        "polI1": make_variant(DIR1, d / "polI1.h5", pol="I"),
        "diagamp1": make_variant(DIR1, d / "diagamp1.h5", keep=("amplitude000",), pol="keep"),
        "fj_scalarphase": make_variant(FJ1, d / "fj_scalarphase.h5", keep=("phase000",)),
    }


def test_singlepol_inputs_are_what_the_tests_expect(singlepol):
    st = read_soltab(singlepol["scalarphase1"], "phase000")
    assert st["axes"] == ["time", "freq", "ant", "dir"]
    st = read_soltab(singlepol["polI1"], "phase000")
    assert st["axes"] == ["time", "freq", "ant", "dir", "pol"] and list(st["pol"]) == [b"I"]
    with tables.open_file(str(singlepol["diagamp1"])) as H:
        assert list(H.root.sol000._v_groups.keys()) == ["amplitude000"]


def test_scalarphase_only(workdir, singlepol, dir_inputs):
    """A scalar phase table: output has pol 'I', the same phases and a unity amplitude table."""
    p1 = dir_inputs[0]
    out = run_merger(workdir, "sp_only.h5", [singlepol["scalarphase1"]])
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert phase["val"].shape == (48, 12, 29, 1, 1)
    assert list(phase["pol"]) == [b"I"]
    assert same_phase(phase["val"][..., 0], p1["val"][..., 0])
    np.testing.assert_allclose(amp["val"], 1.0)


def test_scalarcomplexgain_only(workdir, singlepol, dir_inputs):
    p1, _, a1, _ = dir_inputs
    out = run_merger(workdir, "scg_only.h5", [singlepol["scalarcomplex1"]])
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert list(phase["pol"]) == [b"I"]
    assert same_phase(phase["val"][..., 0], p1["val"][..., 0])
    np.testing.assert_allclose(amp["val"][..., 0], a1["val"][..., 0], rtol=1e-6)


@pytest.mark.parametrize("option", [None, "--single_pol", "--no_pol"])
def test_scalarphase_multidir(workdir, singlepol, dir_inputs, option):
    """Two scalar phase directions, with and without polarisation options."""
    p1, p2, _, _ = dir_inputs
    options = [option] if option else []
    out = run_merger(workdir, f"sp_2dir{option or ''}.h5",
                     [singlepol["scalarphase1"], singlepol["scalarphase2"]], *options)
    assert_valid_h5parm(out)
    assert len(read_sources(out)) == 2
    phase = read_soltab(out, "phase000")
    if option == "--no_pol":
        assert "pol" not in phase["axes"]
        val = np.transpose(phase["val"], [phase["axes"].index(a) for a in ["time", "freq", "ant", "dir"]])
    else:
        assert list(phase["pol"]) == [b"I"]
        val = phase["val"][..., 0]
    assert val.shape == (48, 12, 29, 2)
    assert same_phase(val[..., 0], p1["val"][..., 0, 0])
    assert same_phase(val[..., 1], p2["val"][..., 0, 0])


def test_scalarphase_merge_all_in_one(workdir, singlepol, dir_inputs):
    p1, p2, _, _ = dir_inputs
    out = run_merger(workdir, "sp_allinone.h5",
                     [singlepol["scalarphase1"], singlepol["scalarphase2"]], "--merge_all_in_one")
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    assert phase["val"].shape == (48, 12, 29, 1, 1)
    assert same_phase(phase["val"][..., 0], p1["val"][..., 0] + p2["val"][..., 0])


def test_scalarphase_plus_diagonal(workdir, singlepol, dir_inputs):
    """Scalar phase + diagonal phase/amplitude (same direction): scalar phase is added to XX and YY."""
    p1, _, a1, _ = dir_inputs
    out = run_merger(workdir, "sp_plus_diag.h5", [singlepol["scalarphase1"], DIR1])
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert list(phase["pol"]) == [b"XX", b"YY"]
    assert phase["val"].shape == (48, 12, 29, 1, 2)
    assert same_phase(phase["val"], p1["val"][..., :1] + p1["val"])
    np.testing.assert_allclose(amp["val"], a1["val"], rtol=1e-6)


def test_scalarphase_plus_diagonal_amplitude_only(workdir, singlepol, dir_inputs):
    """Scalar phase + amplitude-only table with XX/YY (crashed before commit c725480)."""
    p1, _, a1, _ = dir_inputs
    out = run_merger(workdir, "sp_plus_diagamp.h5", [singlepol["scalarphase1"], singlepol["diagamp1"]])
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert list(phase["pol"]) == [b"XX", b"YY"]
    for pol in range(2):
        assert same_phase(phase["val"][..., pol], p1["val"][..., 0])
    np.testing.assert_allclose(amp["val"], a1["val"], rtol=1e-6)


def test_pol_I_only(workdir, singlepol, dir_inputs):
    """A table with a length-1 pol axis is kept as is."""
    p1, _, a1, _ = dir_inputs
    out = run_merger(workdir, "polI_only.h5", [singlepol["polI1"]])
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    assert list(phase["pol"]) == [b"I"]
    assert same_phase(phase["val"], p1["val"][..., :1])
    np.testing.assert_allclose(read_soltab(out, "amplitude000")["val"], a1["val"][..., :1], rtol=1e-6)


def test_pol_I_plus_diagonal_other_direction(workdir, singlepol, dir_inputs):
    """pol 'I' direction + XX/YY direction: the 'I' solutions are copied to both XX and YY."""
    p1, p2, _, _ = dir_inputs
    out = run_merger(workdir, "polI_plus_diag.h5", [singlepol["polI1"], DIR2])
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    assert list(phase["pol"]) == [b"XX", b"YY"]
    assert phase["val"].shape == (48, 12, 29, 2, 2)
    for pol in range(2):
        assert same_phase(phase["val"][..., 0, pol], p1["val"][..., 0, 0])
    assert same_phase(phase["val"][..., 1, :], p2["val"][..., 0, :])


def test_scalarphase_plus_fulljones(workdir, singlepol):
    """Scalar phase * full-Jones: every Jones element gets the scalar phase factor."""
    out = run_merger(workdir, "sp_plus_fj.h5", [singlepol["fj_scalarphase"], FJ1])
    assert_valid_h5parm(out)
    assert list(read_soltab(out, "phase000")["pol"]) == [b"XX", b"XY", b"YX", b"YY"]
    scalar = read_soltab(singlepol["fj_scalarphase"], "phase000")["val"]
    expected = np.exp(1j * scalar)[..., None] * complex_gains(FJ1)
    np.testing.assert_allclose(complex_gains(out), expected, atol=1e-6)


# ---------------------------------------------------------------- rotation, rotation measure and TEC

def add_soltab(src, dst, name, title, axes, values, drop=(), extra_axis_values=None):
    """Copy src to dst, remove the soltabs in drop and add a new soltab (axis arrays taken from src phase000)."""
    shutil.copy(src, dst)
    extra_axis_values = extra_axis_values or {}
    with tables.open_file(str(dst), "r+") as H:
        ref = H.root.sol000.phase000
        st = H.create_group("/sol000", name, title)
        for ax in set(axes) | set(extra_axis_values):
            H.create_array(st, ax, extra_axis_values.get(ax, ref._f_get_child(ax)[:] if ax in ref._v_children else None))
        for arr, data in (("val", values), ("weight", np.ones_like(values))):
            H.create_array(st, arr, data)
            st._f_get_child(arr).attrs["AXES"] = ",".join(axes).encode()
        for soltab in drop:
            H.remove_node("/sol000", soltab, recursive=True)
    return dst


def rotation_matrix(theta):
    """Jones elements (XX, XY, YX, YY) of a Faraday rotation by theta (Eq. B1 of de Gasperin+ 2019)."""
    return np.stack([np.cos(theta), -np.sin(theta), np.sin(theta), np.cos(theta)], axis=-1)


@pytest.fixture(scope="module")
def special_inputs(workdir):
    d = Path(workdir) / "special_inputs"
    d.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    ref = read_soltab(DIR1, "phase000")
    nt, nf, na, nd = ref["val"].shape[:4]
    rotation = rng.uniform(-1, 1, (nt, nf, na, nd))
    rm = rng.uniform(-2, 2, (nt, na, nd))
    tec = rng.uniform(-0.05, 0.05, (nt, 1, na, nd)).repeat(nf, axis=1)  # TEC constant over frequency
    return {
        "rotation": add_soltab(DIR1, d / "rotation.h5", "rotation000", "rotation",
                               ["time", "freq", "ant", "dir"], rotation, drop=("phase000", "amplitude000")),
        "rotation_val": rotation,
        # DP3-like rotation measure: no frequency axis, only a reference frequency
        "rm": add_soltab(DIR1, d / "rm.h5", "rotationmeasure000", "rotationmeasure",
                         ["time", "ant", "dir"], rm, drop=("phase000", "amplitude000"),
                         extra_axis_values={"freq": np.array([1.4e8])}),
        "rm_val": rm,
        "tec": add_soltab(DIR1, d / "tec.h5", "tec000", "tec",
                          ["time", "freq", "ant", "dir"], tec, drop=("phase000", "amplitude000")),
        "tec_val": tec,
    }


def test_rotation_to_fulljones(workdir, special_inputs):
    """A rotation table becomes the full-Jones rotation matrix."""
    out = run_merger(workdir, "rotation.h5", [special_inputs["rotation"]])
    assert_valid_h5parm(out)
    assert list(read_soltab(out, "phase000")["pol"]) == [b"XX", b"XY", b"YX", b"YY"]
    np.testing.assert_allclose(complex_gains(out), rotation_matrix(special_inputs["rotation_val"]), atol=1e-6)


def test_rotation_times_diagonal(workdir, special_inputs):
    """Rotation merged with phase/amplitude solutions (XX == YY, so the product order does not matter)."""
    out = run_merger(workdir, "rotation_diag.h5", [special_inputs["rotation"], DIR1])
    assert_valid_h5parm(out)
    gain = complex_gains(DIR1)[..., :1]
    np.testing.assert_allclose(complex_gains(out), gain * rotation_matrix(special_inputs["rotation_val"]), atol=1e-6)


def test_rotationmeasure_to_fulljones(workdir, special_inputs):
    """A rotation measure table is evaluated as RM * lambda^2 on the frequencies of the other input."""
    out = run_merger(workdir, "rotationmeasure.h5", [special_inputs["rm"], DIR1])
    assert_valid_h5parm(out)
    freqs = read_soltab(DIR1, "phase000")["freq"]
    theta = special_inputs["rm_val"][:, None, :, :] * (299792458.0 / freqs[None, :, None, None]) ** 2
    gain = complex_gains(DIR1)[..., :1]
    np.testing.assert_allclose(read_soltab(out, "phase000")["freq"], freqs)
    np.testing.assert_allclose(complex_gains(out), gain * rotation_matrix(theta), atol=1e-6)


def test_tec_converted_to_phase(workdir, special_inputs, dir_inputs):
    """TEC is converted to phase = -8.44797245e9 * TEC / freq and added to the other phases."""
    p1 = dir_inputs[0]
    out = run_merger(workdir, "tec.h5", [special_inputs["tec"], DIR1])
    assert_valid_h5parm(out)
    with tables.open_file(str(out)) as H:
        assert "tec000" not in H.root.sol000._v_groups
    freqs = p1["freq"][None, :, None, None]
    tec_phase = TEC_TO_PHASE * special_inputs["tec_val"] / freqs
    assert same_phase(read_soltab(out, "phase000")["val"], p1["val"] + tec_phase[..., None])


def test_tec_without_freq_axis(workdir, dir_inputs):
    """A TEC table without frequency axis is evaluated on the output frequencies (crashed before the refactor)."""
    p1 = dir_inputs[0]
    tec = np.random.default_rng(3).uniform(-0.05, 0.05, (48, 29, 1))
    tec_h5 = add_soltab(DIR1, Path(workdir) / "tec_nofreq_input.h5", "tec000", "tec",
                        ["time", "ant", "dir"], tec, drop=("phase000", "amplitude000"))
    out = run_merger(workdir, "tec_nofreq.h5", [tec_h5, DIR1])
    assert_valid_h5parm(out)
    freqs = p1["freq"][None, :, None, None]
    tec_phase = TEC_TO_PHASE * tec[:, None, :, :] / freqs
    assert same_phase(read_soltab(out, "phase000")["val"], p1["val"] + tec_phase[..., None])


def test_keep_tec(workdir, special_inputs, dir_inputs):
    """--keep_tec keeps a separate tec000 table and leaves the phases alone."""
    p1 = dir_inputs[0]
    out = run_merger(workdir, "keep_tec.h5", [special_inputs["tec"], DIR1], "--keep_tec")
    assert_valid_h5parm(out)
    tec = read_soltab(out, "tec000")
    np.testing.assert_allclose(tec["val"][..., 0], special_inputs["tec_val"], atol=1e-9)
    assert same_phase(read_soltab(out, "phase000")["val"], p1["val"])


@pytest.fixture(scope="module")
def clock_inputs(workdir):
    """Clock-only tables (axes time,ant: no freq or dir axis) in the directions of DIR1 and DIR2."""
    d = Path(workdir) / "clock_inputs"
    d.mkdir(exist_ok=True)
    rng = np.random.default_rng(455)
    clocks = [rng.normal(0, 5e-9, (48, 29)) for _ in range(2)]
    files = [add_soltab(src, d / f"clock{n}.h5", "clock000", "clock", ["time", "ant"], clock,
                        drop=("phase000", "amplitude000"))
             for n, (src, clock) in enumerate(zip((DIR1, DIR2), clocks))]
    return files, clocks


def test_clock_only_needs_frequencies(workdir, clock_inputs):
    """Tables without frequency axis need the frequencies of an MS or h5 (issue #455)."""
    output = run_merger_expect_failure(workdir, clock_inputs[0], "clock_nofreq.h5")
    assert "--ms" in output and "--h5_time_freq" in output


def test_clock_only_converted_to_phase(workdir, clock_inputs, dir_inputs):
    """Clock tables are delays: phase = 2 pi freq clock, one output direction per input (issue #455)."""
    files, clocks = clock_inputs
    out = run_merger(workdir, "clock_phase.h5", files, "--h5_time_freq", str(DIR1))
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    assert phase["axes"] == ["time", "freq", "ant", "dir", "pol"] and len(phase["dir"]) == 2
    freqs = dir_inputs[0]["freq"][None, :, None]
    for n, clock in enumerate(clocks):
        assert same_phase(phase["val"][:, :, :, n, 0], 2 * np.pi * clock[:, None, :] * freqs)
    assert not list(Path(workdir).glob("*_temph5merger.h5")), "temporary copies left behind"


def test_clock_only_keep_tec(workdir, clock_inputs):
    """--keep_tec writes the clock tables as a delay table (DP3 reads clock as delay)."""
    files, clocks = clock_inputs
    out = run_merger(workdir, "clock_keep.h5", files, "--h5_time_freq", str(DIR1), "--keep_tec")
    assert_valid_h5parm(out)
    with tables.open_file(str(out)) as H:
        assert set(H.root.sol000._v_groups) == {"delay000"}
    delay = read_soltab(out, "delay000")
    for n, clock in enumerate(clocks):
        np.testing.assert_array_equal(delay["val"][:, 0, :, n, 0], clock)


# ---------------------------------------------------------------- concatenation, flags, min_distance

def slice_h5(src, dst, axis_name, sl):
    """Copy src to dst keeping only the slice sl along the time or freq axis of every soltab."""
    shutil.copy(src, dst)
    with tables.open_file(str(dst), "r+") as H:
        for st in H.root.sol000._v_groups.values():
            axes = st.val.attrs["AXES"].decode().split(",")
            idx = [slice(None)] * len(axes)
            idx[axes.index(axis_name)] = sl
            for arr in ("val", "weight"):
                values = st._f_get_child(arr)[:][tuple(idx)]
                attrs = st._f_get_child(arr).attrs["AXES"]
                st._f_get_child(arr)._f_remove()
                H.create_array(st, arr, values)
                st._f_get_child(arr).attrs["AXES"] = attrs
            axis_values = st._f_get_child(axis_name)[:][sl]
            st._f_get_child(axis_name)._f_remove()
            H.create_array(st, axis_name, axis_values)
    return dst


@pytest.mark.parametrize("axis_name, option", [("time", "--time_concat"), ("freq", "--freq_concat")])
def test_concat_restores_original(workdir, dir_inputs, axis_name, option):
    """Splitting a table in two halves and concatenating them gives back the original."""
    p1, _, a1, _ = dir_inputs
    d = Path(workdir) / f"split_{axis_name}"
    d.mkdir(exist_ok=True)
    half = len(p1[axis_name]) // 2
    first = slice_h5(DIR1, d / "first.h5", axis_name, slice(0, half))
    second = slice_h5(DIR1, d / "second.h5", axis_name, slice(half, None))
    out = run_merger(workdir, f"concat_{axis_name}.h5", [first, second], option)
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    np.testing.assert_allclose(phase[axis_name], p1[axis_name])
    assert same_phase(phase["val"], p1["val"])
    np.testing.assert_allclose(read_soltab(out, "amplitude000")["val"], a1["val"], rtol=1e-6)


def test_flags_and_nans(workdir):
    """Zero weights are propagated; NaN values become phase 0 / amplitude 1."""
    flagged = Path(workdir) / "flagged_input.h5"
    shutil.copy(DIR1, flagged)
    with tables.open_file(str(flagged), "r+") as H:
        weight = H.root.sol000.phase000.weight[:]
        weight[5:10, :, 3] = 0
        H.root.sol000.phase000.weight[:] = weight
        phase = H.root.sol000.phase000.val[:]
        phase[20, 2, 7, 0, :] = np.nan
        H.root.sol000.phase000.val[:] = phase
        amp = H.root.sol000.amplitude000.val[:]
        amp[30, 4, 9, 0, :] = np.nan
        H.root.sol000.amplitude000.val[:] = amp

    out = run_merger(workdir, "flagged.h5", [flagged])
    assert_valid_h5parm(out)  # includes: no NaN left
    phase = read_soltab(out, "phase000")
    amp = read_soltab(out, "amplitude000")
    assert np.all(phase["weight"][5:10, :, 3] == 0)
    assert phase["weight"].sum() == phase["weight"].size - phase["weight"][5:10, :, 3].size
    np.testing.assert_allclose(phase["val"][20, 2, 7, 0], 0.0)
    np.testing.assert_allclose(amp["val"][30, 4, 9, 0], 1.0)


def test_min_distance_merges_close_directions(workdir, dir_inputs):
    """Directions closer than --min_distance (deg) are merged into one; further ones are kept apart."""
    p1, p2, a1, a2 = dir_inputs
    # dirtest1 and dirtest2 are ~2 degrees apart
    far = run_merger(workdir, "min_distance_1.h5", [DIR1, DIR2], "--min_distance", "1")
    assert len(read_sources(far)) == 2
    close = run_merger(workdir, "min_distance_3.h5", [DIR1, DIR2], "--min_distance", "3")
    assert_valid_h5parm(close)
    assert len(read_sources(close)) == 1
    assert same_phase(read_soltab(close, "phase000")["val"], p1["val"] + p2["val"])
    np.testing.assert_allclose(read_soltab(close, "amplitude000")["val"], a1["val"] * a2["val"], rtol=1e-6)


# ---------------------------------------------------------------- stations from a measurement set

MS = DATA / "test.ms"  # different observation than dirtest*.h5: use --h5_time_freq true for the time/freq grid


def ms_antennas():
    from casacore import tables as ct
    with ct.table(f"{MS}::ANTENNA", ack=False) as t:
        return [a.encode() for a in t.getcol("NAME")]


def test_add_cs(workdir, dir_inputs):
    """--add_cs replaces the superstation ST001 by the core stations of the MS, with ST001's solutions."""
    p1 = dir_inputs[0]
    out = run_merger(workdir, "add_cs.h5", [DIR1], "--ms", str(MS), "--add_cs", "--h5_time_freq", "true")
    assert_valid_h5parm(out)
    phase = read_soltab(out, "phase000")
    ants = list(phase["ant"])
    core = [n for n, a in enumerate(ants) if a.startswith(b"CS")]
    assert [ants[n] for n in core] == [a for a in ms_antennas() if a.startswith(b"CS")]
    assert b"ST001" not in ants
    st001 = list(p1["ant"]).index(b"ST001")
    for n in core:
        assert same_phase(phase["val"][:, :, n], p1["val"][:, :, st001])
    # the other stations keep their own solutions
    for n_in, ant in enumerate(p1["ant"]):
        if ant != b"ST001":
            assert same_phase(phase["val"][:, :, ants.index(ant)], p1["val"][:, :, n_in])


def test_add_ms_stations(workdir):
    """--add_ms_stations gives exactly the stations of the MS, in MS order."""
    out = run_merger(workdir, "add_ms_stations.h5", [DIR1], "--ms", str(MS), "--add_ms_stations", "--h5_time_freq", "true")
    assert_valid_h5parm(out)
    assert list(read_soltab(out, "phase000")["ant"]) == ms_antennas()
    assert list(read_antennas(out)) == ms_antennas()


# ---------------------------------------------------------------- Python API and error handling

def test_python_api_matches_cli(workdir, monkeypatch):
    """merge_h5() (as imported by facetselfcal) gives the same result as the command line."""
    sys.path.insert(0, str(REPO))
    from submods.h5_merger import merge_h5
    monkeypatch.chdir(workdir)  # --add_directions writes a temporary template h5 in the working directory
    api_out = str(Path(workdir) / "api_merged.h5")
    merge_h5(h5_out=api_out, h5_tables=[str(DIR1), str(DIR2)], add_directions=[0, 0], single_pol=True)
    cli_out = run_merger(workdir, "merged_singlepol.h5", [DIR1, DIR2], "--single_pol", "--add_directions", "[0,0]")
    assert_valid_h5parm(api_out)
    for soltab in ("phase000", "amplitude000"):
        np.testing.assert_allclose(read_soltab(api_out, soltab)["val"], read_soltab(cli_out, soltab)["val"], atol=1e-9)


def test_threads_and_memory_budget_do_not_change_output(workdir):
    """Threads (--ncpu) and the memory budget (--max_memory, a tiny one disables reading ahead) only change speed."""
    outputs = [run_merger(workdir, f"resources_{n}.h5", [DIR1, DIR2], "--add_directions", "[0,0]", *options)
               for n, options in enumerate([("--ncpu", "1"), ("--ncpu", "4", "--max_memory", "0.000001")])]
    for soltab in ("phase000", "amplitude000"):
        a, b = (read_soltab(out, soltab) for out in outputs)
        np.testing.assert_array_equal(a["val"], b["val"])
        np.testing.assert_array_equal(a["weight"], b["weight"])


def run_merger_expect_failure(workdir, inputs, out_name, *options):
    cmd = [sys.executable, str(MERGER), "-in", *map(str, inputs), "-out", out_name, *options]
    result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    assert result.returncode != 0, f"h5_merger should have failed: {' '.join(cmd)}"
    return result.stdout + result.stderr


def test_single_pol_refuses_different_xx_yy(workdir):
    xx_yy = Path(workdir) / "xx_ne_yy.h5"
    shutil.copy(DIR1, xx_yy)
    with tables.open_file(str(xx_yy), "r+") as H:
        phase = H.root.sol000.phase000.val[:]
        phase[..., 1] += 0.5
        H.root.sol000.phase000.val[:] = phase
    log = run_merger_expect_failure(workdir, [xx_yy], "xx_ne_yy_out.h5", "--single_pol")
    assert "does not have the same values for XX and YY" in log


@pytest.mark.parametrize("absolute_input", [False, True])
def test_output_in_input_is_refused(workdir, absolute_input):
    """The output may not be one of the inputs, also when written as a different path to the same file;
    the input file must be left untouched."""
    target = Path(workdir) / "do_not_overwrite.h5"
    shutil.copy(DIR1, target)
    before = target.read_bytes()
    in_name = str(target) if absolute_input else target.name
    log = run_merger_expect_failure(workdir, [DIR2, in_name], target.name)
    assert "output h5 file cannot be in your input h5 files" in log
    assert target.exists() and target.read_bytes() == before


# ---------------------------------------------------------------- compact axes (--compact_axes)

def _nearest(axis, values):
    return np.argmin(np.abs(np.asarray(values)[:, None] - np.asarray(axis)[None, :]), axis=1)


def _block_centres(x, n):
    return np.array([x[i:i + n].mean() for i in range(0, len(x), n)])


def test_compact_axis_keeps_run_ends():
    """compact_axis keeps the ends of every run with the same nearest solutions; nearest lookup on the
    kept values gives every MS value the solutions of the full MS axis."""
    sys.path.insert(0, str(REPO))
    from submods.h5_merger import compact_axis
    ms_axis = 100.0 + 8.0 * np.arange(41)
    sol_axes = [_block_centres(ms_axis, 6), _block_centres(ms_axis, 11)]  # non-nesting, uneven last blocks
    kept = compact_axis(ms_axis, sol_axes)
    assert len(kept) < len(ms_axis) and kept[0] == ms_axis[0] and kept[-1] == ms_axis[-1]
    via_kept = _nearest(kept, ms_axis)
    for axis in sol_axes:
        np.testing.assert_array_equal(_nearest(axis, kept)[via_kept], _nearest(axis, ms_axis))
    # a solution axis on the MS grid (per-channel solutions) keeps every value
    np.testing.assert_array_equal(compact_axis(ms_axis, sol_axes + [ms_axis]), ms_axis)
    # solutions without variation along the axis: only the two ends
    np.testing.assert_array_equal(compact_axis(ms_axis, [[150.0]]), ms_axis[[0, -1]])


def _write_scalar(fn, soltype, times, freqs, values):
    from losoto.h5parm import h5parm
    names = [a.decode() for a in read_antennas(DIR1)]
    H = h5parm(str(fn), readonly=False)
    ss = H.makeSolset("sol000")
    ss.obj.antenna.append([(n, [0.0, 0.0, 0.0]) for n in names])
    ss.obj.source.append([("pointing", [0.0, 0.0])])
    ss.makeSoltab(soltype, axesNames=["time", "freq", "ant", "dir"],
                  axesVals=[times, freqs, names, ["pointing"]], vals=values, weights=np.ones_like(values))
    H.close()
    return fn


def test_compact_axes_merge_matches_ms_grid(workdir):
    """--compact_axes: nearest lookup on the compact output gives every MS time slot the gains of the
    merge on the full MS grid, for non-nesting time intervals; tec keeps every MS channel."""
    from casacore import tables as ct
    with ct.table(str(MS), ack=False) as t:
        ms_time = np.unique(t.getcol("TIME"))
    with ct.table(f"{MS}::SPECTRAL_WINDOW", ack=False) as t:
        ms_freq = t.getcol("CHAN_FREQ")[0]
    rng = np.random.default_rng(11)
    nant = len(read_antennas(DIR1))
    ph_t, amp_t = _block_centres(ms_time, 4), _block_centres(ms_time, 5)
    ph = _write_scalar(Path(workdir) / "compact_ph.h5", "phase", ph_t, ms_freq[:1],
                       rng.uniform(-np.pi, np.pi, (len(ph_t), 1, nant, 1)))
    amp = _write_scalar(Path(workdir) / "compact_amp.h5", "amplitude", amp_t, ms_freq[:1],
                        rng.uniform(0.5, 1.5, (len(amp_t), 1, nant, 1)))
    full = run_merger(workdir, "compact_full.h5", [ph, amp], "--ms", str(MS), "--merge_all_in_one")
    comp = run_merger(workdir, "compact_comp.h5", [ph, amp], "--ms", str(MS), "--merge_all_in_one",
                      "--compact_axes")
    assert_valid_h5parm(comp)
    g_full, g_comp = complex_gains(full), complex_gains(comp)
    t_full, t_comp = read_soltab(full, "phase000")["time"], read_soltab(comp, "phase000")["time"]
    np.testing.assert_allclose(t_full, ms_time)
    assert len(t_comp) < len(t_full)
    np.testing.assert_allclose(g_comp[_nearest(t_comp, ms_time)], g_full, rtol=1e-6, atol=1e-9)

    # tec becomes a phase per channel: every MS channel is kept
    from submods.h5_merger import _compact_time_freq
    tec = Path(workdir) / "compact_tec.h5"
    shutil.copy(ph, tec)
    with tables.open_file(str(tec), "r+") as H:
        H.root.sol000.phase000._f_rename("tec000")
        H.root.sol000.tec000._v_attrs.TITLE = "tec"
    many = np.linspace(ms_freq[0], ms_freq[0] + 1e6, 9)
    _, freq_tec = _compact_time_freq([str(tec)], ms_time, many)
    _, freq_ph = _compact_time_freq([str(ph)], ms_time, many)
    np.testing.assert_array_equal(freq_tec, many)
    np.testing.assert_array_equal(freq_ph, many[[0, -1]])


def test_compact_axes_needs_ms_grid(workdir):
    """--compact_axes is refused without --ms and with --time_res."""
    log = run_merger_expect_failure(workdir, [DIR1], "compact_no_ms.h5", "--compact_axes")
    assert "compact axes need the measurement sets" in log
    log = run_merger_expect_failure(workdir, [DIR1], "compact_res.h5", "--ms", str(MS), "--compact_axes",
                                    "--time_res", "10")
    assert "compact axes need the measurement sets" in log
