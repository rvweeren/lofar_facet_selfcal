"""
Tests for submods/h5_helpers/polchange.py, which converts h5parm gains between linear (XX, XY, YX, YY)
and circular (RR, RL, LR, LL) polarisation (used by h5_merger.py --lin2circ / --circ2lin).

The conversions are checked against the matrices in polchange's docstrings, on arrays and on small
synthetic h5parms (full-Jones, diagonal, without a polarisation axis, phase only, other axis orders,
weights that differ per value), run the way h5_merger runs PolChange.

Run inside the flocs container:  python -m pytest .github/scripts/test_polchange.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tables
from losoto.h5parm import h5parm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "submods"))
from h5_helpers import polchange  # noqa: E402
from h5_helpers.polchange import PolChange, overwrite_table  # noqa: E402

AXES = ["time", "freq", "ant", "dir", "pol"]
LINEAR = ["XX", "XY", "YX", "YY"]
CIRCULAR = ["RR", "RL", "LR", "LL"]

# lin2circ and circ2lin as matrices on (XX, XY, YX, YY) and (RR, RL, LR, LL), from polchange's docstrings
LIN2CIRC = 0.5 * np.array([[1, -1j, 1j, 1],
                           [1, 1j, 1j, -1],
                           [1, -1j, -1j, -1],
                           [1, 1j, -1j, 1]])
CIRC2LIN = 0.5 * np.array([[1, 1, 1, 1],
                           [1j, -1j, 1j, -1j],
                           [-1j, -1j, 1j, 1j],
                           [1, -1, -1, 1]])
MATRIX = {"lin2circ": LIN2CIRC, "circ2lin": CIRC2LIN}
OUTPUT_POLS = {"lin2circ": CIRCULAR, "circ2lin": LINEAR}

SHAPE = {"time": 5, "freq": 3, "ant": 4, "dir": 2}
ANTENNAS = np.array([(f"ST{n:03d}".encode(), [n, 2. * n, 3. * n]) for n in range(SHAPE["ant"])],
                    dtype=[("name", "S16"), ("position", "<f4", (3,))])
SOURCES = np.array([(f"Dir{n:02d}".encode(), [0.1 * n, 0.2 + n]) for n in range(SHAPE["dir"])],
                   dtype=[("name", "S128"), ("dir", "<f4", (2,))])


def random_gains(rng, shape):
    return (0.5 + rng.random(shape)) * np.exp(1j * rng.uniform(-np.pi, np.pi, shape))


def as_full_jones(G, n_pol):
    """(XX, YY) -> (XX, 0, 0, YY); no polarisation axis (n_pol 0) -> (G, 0, 0, G)."""
    if n_pol == 4:
        return G
    if n_pol == 2:
        XX, YY = G[..., 0], G[..., 1]
    else:
        XX = YY = G
    zero = np.zeros_like(XX)
    return np.stack([XX, zero, zero, YY], axis=-1)


def make_h5(path, pols, soltabs=("phase", "amplitude"), axes_order=AXES, seed=0, weights="random"):
    """
    Write a synthetic h5parm with one solset and the given soltabs (pols=None: no polarisation axis).
    Returns the complex gains, the product of the weights (both with axes time, freq, ant, dir[, pol]),
    and the axis values.
    """
    rng = np.random.default_rng(seed)
    axes = [ax for ax in AXES if ax != "pol" or pols is not None]
    order = [ax for ax in axes_order if ax in axes]
    shape = tuple(len(pols) if ax == "pol" else SHAPE[ax] for ax in axes)
    axis_values = {"time": 4.9e9 + 8. * np.arange(SHAPE["time"]), "freq": 1.2e8 + 2e6 * np.arange(SHAPE["freq"]),
                   "ant": ANTENNAS["name"].astype(str), "dir": SOURCES["name"].astype(str), "pol": pols}
    G = random_gains(rng, shape)
    if "amplitude" not in soltabs:
        G = np.exp(1j * np.angle(G))
    total_weight = np.ones(shape)

    H = h5parm(str(path), readonly=False)
    solset = H.makeSolset("sol000")
    for soltab in soltabs:
        values = np.angle(G) if soltab == "phase" else np.abs(G)
        if weights in ("random", "flags"):  # flags (0) and partial weights, the same for all polarisations
            choices = [0., 0.5, 1.] if weights == "random" else [0., 1., 1.]
            weight = rng.choice(choices, size=shape[:-1] if pols else shape, p=[0.2, 0.3, 0.5])
            if pols:
                weight = np.repeat(weight[..., None], len(pols), axis=-1)
                if len(pols) == 4:  # full-Jones: also differ per polarisation
                    weight[..., 1] *= rng.choice(choices[1:], size=shape[:-1])
        else:
            weight = np.ones(shape)
        total_weight *= weight
        transpose = [axes.index(ax) for ax in order]
        solset.makeSoltab(soltab, f"{soltab}000", axesNames=order, axesVals=[axis_values[ax] for ax in order],
                          vals=values.transpose(transpose), weights=weight.transpose(transpose))
    H.close()
    with tables.open_file(str(path), "r+") as T:  # antenna and source tables as LOFAR writes them
        for name, values, title in (("antenna", ANTENNAS, "Antenna names and positions"),
                                    ("source", SOURCES, "Source names and directions")):
            T.remove_node("/sol000", name)
            T.create_table("/sol000", name, values, title=title)
    return G, total_weight, axis_values


def convert(h5_in, h5_out, mode, amplitude_template=True):
    """
    Run PolChange as h5_merger.py does. (h5_merger always gives PolChange an amplitude table; without
    one, create_template("amplitude") would empty the template, so phase-only input needs
    amplitude_template=False.)
    """
    pol = PolChange(h5_in=str(h5_in), h5_out=str(h5_out))
    pol.create_template("phase")
    if pol.G.ndim > 1 and amplitude_template:
        pol.create_template("amplitude")
    pol.create_new_gain_table(lin2circ=mode == "lin2circ", circ2lin=mode == "circ2lin")
    pol.add_antenna_source_tables()
    return h5_out


def read_soltab(h5, soltab, solset="sol000"):
    with tables.open_file(str(h5)) as H:
        st = H.root._f_get_child(solset)._f_get_child(soltab)
        axes = st.val.attrs["AXES"].decode().split(",")
        out = {"val": st.val[:], "weight": st.weight[:], "axes": axes}
        for ax in axes:
            out[ax] = st._f_get_child(ax)[:]
    return out


def read_gains(h5):
    phase, amplitude = read_soltab(h5, "phase000"), read_soltab(h5, "amplitude000")
    for st in (phase, amplitude):
        assert st["axes"] == AXES, st["axes"]
    np.testing.assert_array_equal(phase["weight"], amplitude["weight"])
    return amplitude["val"] * np.exp(1j * phase["val"]), phase


def soltab_names(h5):
    with tables.open_file(str(h5)) as H:
        return sorted(H.root.sol000._v_groups.keys())


# ---------------------------------------------------------------- conversions on arrays

@pytest.mark.parametrize("mode", ["lin2circ", "circ2lin"])
def test_conversion_matches_matrix(mode):
    G = random_gains(np.random.default_rng(1), (3, 2, 5, 4))
    converted = getattr(PolChange, mode)(G)
    assert converted.shape == G.shape and converted.dtype == np.complex128
    np.testing.assert_allclose(converted, G @ MATRIX[mode].T, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("mode", ["lin2circ", "circ2lin"])
def test_two_polarisations_are_diagonal_full_jones(mode):
    """(XX, YY) converts as (XX, 0, 0, YY), and gives 4 polarisations."""
    G = random_gains(np.random.default_rng(2), (3, 2, 5, 2))
    converted = getattr(PolChange, mode)(G)
    assert converted.shape == G.shape[:-1] + (4,)
    np.testing.assert_allclose(converted, as_full_jones(G, 2) @ MATRIX[mode].T, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("first, second", [("lin2circ", "circ2lin"), ("circ2lin", "lin2circ")])
def test_conversions_are_inverse(first, second):
    G = random_gains(np.random.default_rng(3), (4, 3, 2, 4))
    restored = getattr(PolChange, second)(getattr(PolChange, first)(G))
    np.testing.assert_allclose(restored, G, rtol=1e-12, atol=1e-14)


def test_rounding_errors_are_set_to_zero():
    """
    XX == YY up to rounding (0.1 + 0.2 vs 0.3) gives exactly zero RL and LR: values below 10 eps are
    set to 0. Small values that are not rounding errors are kept.
    """
    G = np.zeros((2, 3, 4), dtype=np.complex128)
    G[..., 0], G[..., 3] = 0.1 + 0.2, 0.3
    assert G[0, 0, 0] != G[0, 0, 3]
    circular = PolChange.lin2circ(G)
    assert np.all(circular[..., 1:3] == 0)
    np.testing.assert_allclose(circular[..., [0, 3]], 0.3, rtol=1e-15)

    G[..., 1] = 1e-6  # XY
    circular = PolChange.lin2circ(G)
    np.testing.assert_allclose(circular[..., 1], 0.5e-6j + (0.1 + 0.2 - 0.3) / 2, rtol=1e-9)
    np.testing.assert_allclose(circular[..., 2], -0.5e-6j + (0.1 + 0.2 - 0.3) / 2, rtol=1e-9)


def test_memory_mapped_conversion_gives_the_same(tmp_path, monkeypatch, capsys):
    """Without enough free memory the conversion goes through a memory-mapped file: same result."""
    G = random_gains(np.random.default_rng(4), (3, 2, 5, 4))
    in_memory = {mode: getattr(PolChange, mode)(G) for mode in MATRIX}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(polchange.psutil, "virtual_memory", lambda: SimpleNamespace(available=0))
    for mode in MATRIX:
        mapped = getattr(PolChange, mode)(G)
        assert isinstance(mapped, np.memmap)
        np.testing.assert_array_equal(np.asarray(mapped), in_memory[mode])
    assert "memory-mapped" in capsys.readouterr().out


def test_add_polarization():
    values = np.random.default_rng(5).random((3, 2, 4))
    with_pol = PolChange.add_polarization(values, 2)
    assert with_pol.shape == (3, 2, 4, 2)
    np.testing.assert_array_equal(with_pol[..., 0], values)
    np.testing.assert_array_equal(with_pol[..., 1], values)


# ---------------------------------------------------------------- conversions of h5parms

# (name, polarisations of the input, soltabs, axis order in the input)
H5_CASES = {
    "fulljones": (LINEAR, ("phase", "amplitude"), AXES),
    "diagonal": (["XX", "YY"], ("phase", "amplitude"), AXES),
    "no_pol": (None, ("phase", "amplitude"), AXES),
    "phase_only": (["XX", "YY"], ("phase",), AXES),
    "fulljones_reordered": (LINEAR, ("phase", "amplitude"), ["pol", "dir", "time", "ant", "freq"]),
    "no_pol_reordered": (None, ("phase", "amplitude"), ["ant", "time", "dir", "freq"]),
}


@pytest.mark.parametrize("mode", ["lin2circ", "circ2lin"])
@pytest.mark.parametrize("case", list(H5_CASES))
def test_h5parm_conversion(tmp_path, case, mode):
    pols, soltabs, order = H5_CASES[case]
    if pols is not None and mode == "circ2lin":
        pols = CIRCULAR if len(pols) == 4 else ["RR", "LL"]
    G, weight, axis_values = make_h5(tmp_path / "in.h5", pols, soltabs, order, seed=len(case))
    out = convert(tmp_path / "in.h5", tmp_path / "out.h5", mode, amplitude_template="amplitude" in soltabs)

    assert soltab_names(out) == ["amplitude000", "phase000"]
    converted, phase = read_gains(out)
    expected = as_full_jones(G, len(pols or [])) @ MATRIX[mode].T
    assert converted.shape == expected.shape
    np.testing.assert_allclose(converted, expected, rtol=1e-6, atol=1e-12)

    assert [p.decode() for p in phase["pol"]] == OUTPUT_POLS[mode]
    for ax in ("time", "freq"):
        np.testing.assert_array_equal(phase[ax], axis_values[ax])
    for ax in ("ant", "dir"):
        assert [v.decode() for v in phase[ax]] == list(axis_values[ax])

    # weights: the product of the input weights; without full-Jones the same for all polarisations
    # (taken from the first polarisation: the inputs have the same weights for XX and YY)
    weight = weight[..., None] if pols is None else weight[..., :1] if len(pols) == 2 else weight
    np.testing.assert_array_equal(phase["weight"], np.broadcast_to(weight, phase["weight"].shape))

    with tables.open_file(str(out)) as H:
        np.testing.assert_array_equal(H.root.sol000.antenna[:], ANTENNAS)
        np.testing.assert_array_equal(H.root.sol000.source[:], SOURCES)
        assert H.root.sol000.antenna.dtype == ANTENNAS.dtype and H.root.sol000.source.dtype == SOURCES.dtype


@pytest.mark.parametrize("case", ["fulljones", "fulljones_reordered"])
def test_h5parm_lin2circ_then_circ2lin_restores(tmp_path, case):
    """
    Gains and flags come back. (Weights of 0 and 1 only: each conversion gives both output tables
    the product of the phase and amplitude weights, so other weights get multiplied again.)
    """
    pols, soltabs, order = H5_CASES[case]
    G, weight, _ = make_h5(tmp_path / "in.h5", pols, soltabs, order, seed=7, weights="flags")
    convert(tmp_path / "in.h5", tmp_path / "circ.h5", "lin2circ")
    convert(tmp_path / "circ.h5", tmp_path / "lin.h5", "circ2lin")
    restored, phase = read_gains(tmp_path / "lin.h5")
    np.testing.assert_allclose(restored, G, rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(phase["weight"], weight)
    assert [p.decode() for p in phase["pol"]] == LINEAR


def test_h5parm_from_repository_data(tmp_path):
    """fulljones1.h5 (76 stations, 4 polarisations) converts as the matrix says."""
    h5 = REPO / ".github" / "data" / "fulljones1.h5"
    G, _ = read_gains(h5)
    out = convert(h5, tmp_path / "out.h5", "circ2lin")
    converted, phase = read_gains(out)
    np.testing.assert_allclose(converted, G @ CIRC2LIN.T, rtol=1e-5, atol=1e-6 * np.abs(G).max())
    assert [p.decode() for p in phase["pol"]] == LINEAR


def test_no_conversion_is_refused(tmp_path):
    make_h5(tmp_path / "in.h5", LINEAR)
    pol = PolChange(h5_in=str(tmp_path / "in.h5"), h5_out=str(tmp_path / "out.h5"))
    pol.create_template("phase")
    try:
        with pytest.raises(SystemExit, match="No conversion given"):
            pol.create_new_gain_table(lin2circ=False, circ2lin=False)
    finally:
        pol.h5_in.close()
        pol.h5_out.close()


# ---------------------------------------------------------------- overwrite_table

@pytest.mark.parametrize("table, values, title", [
    ("antenna", ANTENNAS[::-1][:2], "Antenna names and positions"),
    ("source", SOURCES[:1], "Source names and directions"),
])
def test_overwrite_table_replaces(tmp_path, table, values, title):
    make_h5(tmp_path / "in.h5", LINEAR)
    with tables.open_file(str(tmp_path / "in.h5"), "r+") as H:
        overwrite_table(H, "sol000", table, values.tolist())  # also from a list of tuples
    with tables.open_file(str(tmp_path / "in.h5")) as H:
        new = H.root.sol000._f_get_child(table)
        np.testing.assert_array_equal(new[:], values)
        assert new.dtype == values.dtype and new.title == title
        assert soltab_names(tmp_path / "in.h5") == ["amplitude000", "phase000"]  # nothing else changed


def test_overwrite_table_other_table_and_title(tmp_path):
    make_h5(tmp_path / "in.h5", LINEAR)
    values = np.array([(1, 2.5), (3, 4.5)], dtype=[("a", "<i4"), ("b", "<f8")])
    with tables.open_file(str(tmp_path / "in.h5"), "r+") as H:
        overwrite_table(H, "sol000", "extra", values, title="my title")
    with tables.open_file(str(tmp_path / "in.h5")) as H:
        np.testing.assert_array_equal(H.root.sol000.extra[:], values)
        assert H.root.sol000.extra.title == "my title"


def test_overwrite_table_needs_pytables():
    with pytest.raises(SystemExit, match="tables"):
        overwrite_table(object(), "sol000", "antenna", ANTENNAS)
