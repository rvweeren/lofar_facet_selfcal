"""
Tests for the polarisation-angle alignment solver: submods/polalign_fit.py (estimator, psi0 + RM fit,
uncertainties, gauge, h5parm) and submods/polalign.py (the DP3 Python step).

The DP3 tests write a random polarised model and data rotated from it by a known
beta = psi0 + RM_t lambda^2 into a copy of .github/data/test.ms (circular, and converted to linear with
polconv.py), solve with the PolAlign step, apply the h5parm with DP3 applycal and check that the
corrected data equal the model. This fixes the sign convention of rotation000 (linear) and
phase000 (circular) end to end.

Run inside the flocs container:  python -m pytest .github/scripts/test_polalign.py
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SUBMODS = REPO / "submods"
MS = REPO / ".github" / "data" / "test.ms"
sys.path.insert(0, str(REPO))

from submods.polalign_fit import (beta_model, cell_terms, fill_rm_gaps, fit_psi0_rm, gauge_offsets,  # noqa: E402
                                  polarised_vis, rotate_model, write_h5parm)

C_LIGHT = 299792458.0
# lin2circ on (XX, XY, YX, YY) -> (RR, RL, LR, LL), as in polconv.py
LIN2CIRC = 0.5 * np.array([[1, -1j, 1j, 1],
                           [1, 1j, 1j, -1],
                           [1, -1j, -1j, -1],
                           [1, 1j, -1j, 1]])


def stokes_to_linear(i, q, u, v):
    return np.stack([i + q, u + 1j * v, u - 1j * v, i - q], axis=-1)


def random_model(rng, shape, pfrac=0.05):
    def c(scale):
        return scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    return stokes_to_linear(c(1.), c(pfrac), c(pfrac), c(0.001))


def simulate(rng, feedtype, nt=5, nf=16, nbl=200, psi0=np.radians(12.), rm=None, noise=0.05, freqs=None):
    freqs = np.linspace(0.9e9, 1.67e9, nf) if freqs is None else np.asarray(freqs, dtype=float)
    nf = len(freqs)
    lam2 = (C_LIGHT / freqs) ** 2
    rm = np.linspace(-0.5, 1.5, nt) if rm is None else rm
    beta = beta_model(psi0, rm, lam2)
    model = random_model(rng, (nt, nf, nbl))
    data = rotate_model(model, beta[:, :, None], 'linear')
    data = data + noise * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape)) / np.sqrt(2)
    if feedtype == 'circular':
        model, data = model @ LIN2CIRC.T, data @ LIN2CIRC.T
    s, dpow, mpow, n = cell_terms(data, model, np.ones(data.shape), np.zeros(data.shape, bool), feedtype)
    return dict(S=s.sum(-1), dpow=dpow.sum(-1), mpow=mpow.sum(-1), nvis=n.sum(-1), lam2=lam2, psi0=psi0, rm=rm)


@pytest.mark.parametrize("feedtype", ["linear", "circular"])
def test_rotation_turns_p(feedtype):
    """P = Q + iU of the rotated model is exp(2i beta) P, Pbar is exp(-2i beta) Pbar; I, V unchanged."""
    rng = np.random.default_rng(0)
    model = random_model(rng, (50,))
    if feedtype == 'circular':
        model = model @ LIN2CIRC.T
    beta = 0.37
    rot = rotate_model(model, beta, feedtype)
    p, pb = polarised_vis(model, feedtype)
    pr, pbr = polarised_vis(rot, feedtype)
    np.testing.assert_allclose(pr, np.exp(2j * beta) * p, atol=1e-12)
    np.testing.assert_allclose(pbr, np.exp(-2j * beta) * pb, atol=1e-12)
    if feedtype == 'linear':
        np.testing.assert_allclose(rot[:, 0] + rot[:, 3], model[:, 0] + model[:, 3], atol=1e-12)  # I
        np.testing.assert_allclose(rot[:, 1] - rot[:, 2], model[:, 1] - model[:, 2], atol=1e-12)  # V
    else:
        np.testing.assert_allclose(rot[:, [0, 3]], model[:, [0, 3]], atol=1e-12)


def test_circular_rotation_is_linear_rotation_converted():
    """diag(e^{i beta}, e^{-i beta}) on circular data is R(beta) on the linear data converted with polconv."""
    rng = np.random.default_rng(1)
    model = random_model(rng, (40,))
    beta = -0.61
    np.testing.assert_allclose(rotate_model(model, beta, 'linear') @ LIN2CIRC.T,
                               rotate_model(model @ LIN2CIRC.T, beta, 'circular'), atol=1e-12)


@pytest.mark.parametrize("feedtype", ["linear", "circular"])
def test_fit_recovers_psi0_and_rm(feedtype):
    sim = simulate(np.random.default_rng(2), feedtype)
    fit = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5)
    assert abs(fit['psi0'] - sim['psi0']) < 5 * fit['psi0_err']
    assert np.all(np.abs(fit['rm'] - sim['rm']) < 5 * fit['rm_err'])
    assert fit['psi0_err'] < np.radians(1.) and np.all(fit['rm_err'] < 0.2)


def test_uncertainties_are_calibrated():
    """The spread of psi0 and RM over noise realisations matches the reported uncertainties."""
    rng = np.random.default_rng(3)
    pull_p, pull_r = [], []
    for _ in range(60):
        sim = simulate(rng, 'linear', nbl=100)
        fit = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5)
        pull_p.append((fit['psi0'] - sim['psi0']) / fit['psi0_err'])
        pull_r.extend((fit['rm'] - sim['rm']) / fit['rm_err'])
    assert 0.7 < np.std(pull_p) < 1.35 and abs(np.mean(pull_p)) < 0.4
    assert 0.8 < np.std(pull_r) < 1.2 and abs(np.mean(pull_r)) < 0.2


def test_robust_fit_rejects_rfi_cells():
    """Cells rotated by RFI in part of the band and some time blocks are down-weighted."""
    rng = np.random.default_rng(11)
    sim = simulate(rng, 'linear', nt=8, nf=48, nbl=100)
    S = sim['S'].copy()
    bad = np.zeros(S.shape, bool)
    bad[2, 3:9] = bad[5, 30:34] = True
    S[bad] *= np.exp(2j * np.radians(40.))  # 40 deg extra rotation
    plain = fit_psi0_rm(S, sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5, robust=False)
    rob = fit_psi0_rm(S, sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5)
    assert abs(plain['rm'][2] - sim['rm'][2]) > 5 * rob['rm_err'][2]  # the RFI biases the plain fit
    assert np.all(np.abs(rob['rm'] - sim['rm']) < 4 * rob['rm_err'])
    assert abs(rob['psi0'] - sim['psi0']) < 4 * rob['psi0_err']
    assert rob['group_weight'][2].min() < 0.1 and 0 < rob['downweighted'] < 0.2


def test_error_scale_follows_frequency_structure():
    """Structure in frequency that psi0 + RM lambda^2 does not describe enlarges the uncertainties."""
    rng = np.random.default_rng(12)
    pull, scales = [], []
    for _ in range(30):
        sim = simulate(rng, 'linear', nt=6, nf=48, nbl=100)
        # a smooth, time-independent angle error of a few degrees across the band
        wiggle = np.radians(4.) * np.sin(np.linspace(0, 6 * np.pi, 48) + rng.uniform(0, 2 * np.pi))
        S = sim['S'] * np.exp(2j * wiggle)[None, :]
        fit = fit_psi0_rm(S, sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5, robust=False)
        pull.extend((fit['rm'] - sim['rm']) / fit['rm_err'])
        scales.append(np.median(fit['err_scale']))
    # unscaled, the pulls spread by about the median scale; a smooth pattern projects onto the RM
    # slope somewhat more than white noise of the same size
    assert np.median(scales) > 2.
    assert np.std(pull) < 2.


def test_fixed_psi0():
    sim = simulate(np.random.default_rng(4), 'linear', psi0=0.)
    fit = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], fitpsi0=False)
    assert fit['psi0'] == 0. and fit['psi0_err'] == 0.
    assert np.all(np.abs(fit['rm'] - sim['rm']) < 5 * fit['rm_err'])


def test_empty_time_block():
    """A time block without data gets RM NaN and does not disturb the others."""
    sim = simulate(np.random.default_rng(5), 'linear')
    for key in ('S', 'dpow', 'mpow', 'nvis'):
        sim[key][2] = 0.
    fit = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5)
    assert np.isnan(fit['rm'][2]) and not fit['valid'][2]
    keep = np.arange(len(sim['rm'])) != 2
    assert np.all(np.abs(fit['rm'][keep] - sim['rm'][keep]) < 5 * fit['rm_err'][keep])


def test_fill_rm_gaps():
    t = np.array([0., 10., 20., 30., 40.])
    np.testing.assert_allclose(fill_rm_gaps(t, [np.nan, 1., np.nan, 3., np.nan]), [1., 1., 2., 3., 3.])
    with pytest.raises(ValueError):
        fill_rm_gaps(t, np.full(5, np.nan))


def test_gauge():
    fits = [dict(psi0=0.10, psi0_err=0.01, rm=np.array([1.0, 1.2]), rm_err=np.array([0.1, 0.1])),
            dict(psi0=0.30, psi0_err=0.01, rm=np.array([2.0, 2.0]), rm_err=np.array([0.1, 0.1]))]
    psi_c, rm_c = gauge_offsets(fits, reference=1)
    assert psi_c == pytest.approx(0.30) and rm_c == pytest.approx(2.0)
    psi_c, rm_c = gauge_offsets(fits, reference='mean')
    assert psi_c == pytest.approx(0.20, abs=1e-3) and rm_c == pytest.approx(1.55)
    # psi0 is defined modulo pi: -89 deg and +89 deg average to 90 deg, not 0
    fits[0]['psi0'], fits[1]['psi0'] = np.radians(-89.), np.radians(89.)
    psi_c, _ = gauge_offsets(fits, reference='mean')
    assert abs(abs(np.degrees(psi_c)) - 90.) < 1e-6


@pytest.mark.parametrize("feedtype", ["linear", "circular"])
def test_h5parm_layout(tmp_path, feedtype):
    tables = pytest.importorskip("tables")
    pytest.importorskip("losoto")
    beta = np.array([[0.1, 0.2, np.nan], [0.3, 0.4, 0.5]])
    h5 = str(tmp_path / f"{feedtype}.h5")
    write_h5parm(h5, beta, np.array([1., 2.]), np.array([1e9, 1.2e9, 1.4e9]), ['a', 'b'],
                 np.zeros((2, 3)), [0., 0.], feedtype)
    with tables.open_file(h5) as H:
        if feedtype == 'linear':
            st = H.root.sol000.rotation000
            assert st.val.attrs['AXES'].decode() == 'time,freq,ant,dir'
            np.testing.assert_allclose(st.val[:, :, 1, 0], np.nan_to_num(beta))
        else:
            st = H.root.sol000.phase000
            assert st.val.attrs['AXES'].decode() == 'time,freq,ant,dir,pol'
            np.testing.assert_allclose(st.val[:, :, 1, 0, 0], np.nan_to_num(beta))
            np.testing.assert_allclose(st.val[:, :, 1, 0, 1], -np.nan_to_num(beta))
        assert st.weight[0, 2].max() == 0. and st.weight[1].min() == 1.


# ----------------------------------------------------------------------------------------------
# DP3 step

DP3 = shutil.which('DP3')
needs_dp3 = pytest.mark.skipif(DP3 is None, reason="DP3 not available")
PSI0, RMS, SOLINT = 0.3, [0.5, 1.0, 1.5], 6  # test.ms has 18 time slots: 3 blocks of 6


def run(cmd, workdir):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SUBMODS), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    log = result.stdout + result.stderr
    assert result.returncode == 0, f"{' '.join(cmd)} failed:\n{log[-4000:]}"
    return log


@pytest.fixture(scope="module", params=["circular", "linear"])
def simulated_ms(request, tmp_path_factory):
    """
    test.ms (circular) or its polconv circ2lin conversion, plain storage, channel frequencies 1.0 and
    1.6 GHz (so that psi0 and RM separate), MODEL_POL = random polarised model, DATA = the model rotated
    by beta = PSI0 + RM_t lambda^2 (RM_t per block of SOLINT time slots).
    """
    from casacore.tables import makecoldesc, maketabdesc, table
    feedtype = request.param
    workdir = tmp_path_factory.mktemp(f"polalign_{feedtype}")
    ms = workdir / f"{feedtype}.ms"
    cmd = [DP3, f"msin={MS}", f"msout={ms}", "msout.overwrite=true", "msout.scalarflags=false"]
    if feedtype == 'linear':
        cmd += ["steps=[pc]", "pc.type=PythonDPPP", "pc.python.module=polconv", "pc.python.class=PolConv",
                "pc.circ2lin=1"]
    else:
        cmd += ["steps=[]"]
    run(cmd, workdir)
    with table(str(ms / "SPECTRAL_WINDOW"), readonly=False, ack=False) as t:
        t.putcol('CHAN_FREQ', np.array([[1.0e9, 1.6e9]]))
    if feedtype == 'linear':  # polconv converts the visibilities only, not the correlation labels
        with table(str(ms / "POLARIZATION"), readonly=False, ack=False) as t:
            t.putcol('CORR_TYPE', np.array([[9, 10, 11, 12]], dtype=np.int32))
    with table(str(ms), readonly=False, ack=False) as t:
        nrow = t.nrows()
        times = t.getcol('TIME')
        utimes = np.unique(times)
        assert len(utimes) == SOLINT * len(RMS)
        block = np.searchsorted(utimes, times) // SOLINT
        lam2 = (C_LIGHT / np.array([1.0e9, 1.6e9])) ** 2
        beta = PSI0 + np.array(RMS)[block][:, None] * lam2[None, :]
        rng = np.random.default_rng(7)
        model = random_model(rng, (nrow, 2), pfrac=0.1)
        if feedtype == 'circular':
            model = model @ LIN2CIRC.T
        data = rotate_model(model, beta, feedtype)
        description = t.getcoldesc('DATA')
        description.pop("dataManagerGroup", None)
        description.pop("dataManagerType", None)
        t.addcols(maketabdesc(makecoldesc('MODEL_POL', description)),
                  dminfo={"TYPE": "StandardStMan", "NAME": "plain_MODEL_POL", "SPEC": {}})
        t.putcol('MODEL_POL', model.astype(np.complex64))
        t.putcol('DATA', data.astype(np.complex64))
        t.putcol('FLAG', np.zeros((nrow, 2, 4), bool))
        t.putcol('WEIGHT_SPECTRUM', np.ones((nrow, 2, 4), np.float32))
    return feedtype, ms, workdir


@needs_dp3
def test_dp3_polalign_solves_and_applycal_corrects(simulated_ms):
    from casacore.tables import table
    feedtype, ms, workdir = simulated_ms
    h5 = workdir / "polalign.h5"
    run([DP3, f"msin={ms}", "msout=", "steps=[pa]", "pa.type=PythonDPPP", "pa.python.module=polalign",
         "pa.python.class=PolAlign", f"pa.h5parm={h5}", "pa.modelcolumn=MODEL_POL", f"pa.solint={SOLINT}",
         "pa.rmmax=5"], workdir)
    fit = json.load(open(str(h5) + '.fit.json'))
    assert fit['feedtype'] == feedtype
    assert fit['psi0_deg'] == pytest.approx(np.degrees(PSI0), abs=1e-3)
    np.testing.assert_allclose(fit['rm'], RMS, atol=1e-4)
    with table(str(ms), ack=False) as t:  # the step leaves DATA unchanged
        assert 'CORRECTED_POL' not in t.colnames()
    soltab = 'rotation000' if feedtype == 'linear' else 'phase000'
    run([DP3, f"msin={ms}", "msout=.", "msout.datacolumn=CORRECTED_POL", "steps=[ac]", "ac.type=applycal",
         f"ac.parmdb={h5}", f"ac.correction={soltab}"], workdir)
    with table(str(ms), ack=False) as t:
        corrected, model = t.getcol('CORRECTED_POL'), t.getcol('MODEL_POL')
    np.testing.assert_allclose(corrected, model, atol=2e-5 * np.abs(model).max())


def test_dp3_polalign_frequency_range(simulated_ms):
    """Channels outside freqmin/freqmax do not enter the sums (a wrong model there is ignored)."""
    from casacore.tables import makecoldesc, maketabdesc, table
    feedtype, ms, workdir = simulated_ms
    with table(str(ms), ack=False, readonly=False) as t:
        if 'MODEL_BAD' not in t.colnames():
            model = t.getcol('MODEL_POL')
            model[:, 0, :] *= -1.  # P changes sign in the first channel: a 90 deg rotation
            description = t.getcoldesc('MODEL_POL')
            description.pop("dataManagerGroup", None)
            description.pop("dataManagerType", None)
            t.addcols(maketabdesc(makecoldesc('MODEL_BAD', description)),
                      dminfo={"TYPE": "StandardStMan", "NAME": "plain_MODEL_BAD", "SPEC": {}})
            t.putcol('MODEL_BAD', model)
    sums = {}
    for name, column, extra in [('good', 'MODEL_POL', []),
                                ('range', 'MODEL_BAD', ["pa.freqmin=1.3e9", "pa.freqmax=1.7e9"])]:
        h5 = workdir / f"polalign_{name}.h5"
        run([DP3, f"msin={ms}", "msout=", "steps=[pa]", "pa.type=PythonDPPP", "pa.python.module=polalign",
             "pa.python.class=PolAlign", f"pa.h5parm={h5}", f"pa.modelcolumn={column}",
             f"pa.solint={SOLINT}", "pa.rmmax=5"] + extra, workdir)
        sums[name] = np.load(str(h5) + '.sums.npz')
    assert np.all(sums['range']['nvis'][:, 0] == 0) and np.all(sums['range']['sum'][:, 0] == 0)
    assert np.all(sums['good']['nvis'][:, 0] > 0)
    np.testing.assert_allclose(sums['range']['sum'][:, 1], sums['good']['sum'][:, 1], rtol=1e-6)


def test_dp3_polalign_uv_cut(simulated_ms):
    """uvlambdamin/uvlambdamax leave out the baselines and channels outside the uv range, as DDECal."""
    from casacore.tables import table
    feedtype, ms, workdir = simulated_ms
    with table(str(ms), ack=False) as t:
        uvw, a1, a2, times = t.getcol('UVW'), t.getcol('ANTENNA1'), t.getcol('ANTENNA2'), t.getcol('TIME')
        used = (a1 != a2) & ~t.getcol('FLAG_ROW')  # DP3 flags the rows with FLAG_ROW set
    freqs = np.array([1.0e9, 1.6e9])
    uvl = np.hypot(uvw[:, 0], uvw[:, 1])[:, None] * freqs[None, :] / C_LIGHT
    uvmin, uvmax = np.percentile(uvl[used, 0], 30), np.percentile(uvl[used, 1], 80)
    keep = used[:, None] & (uvl >= uvmin) & (uvl <= uvmax)
    assert 0 < keep.sum() < 2 * used.sum()
    block = np.searchsorted(np.unique(times), times) // SOLINT
    expected = np.array([[keep[block == b, c].sum() for c in range(2)] for b in range(block.max() + 1)])
    h5 = workdir / "polalign_uvcut.h5"
    run([DP3, f"msin={ms}", "msout=", "steps=[pa]", "pa.type=PythonDPPP", "pa.python.module=polalign",
         "pa.python.class=PolAlign", f"pa.h5parm={h5}", "pa.modelcolumn=MODEL_POL", f"pa.solint={SOLINT}",
         "pa.rmmax=5", f"pa.uvlambdamin={uvmin}", f"pa.uvlambdamax={uvmax}"], workdir)
    np.testing.assert_array_equal(np.load(str(h5) + '.sums.npz')['nvis'], expected)
    fit = json.load(open(str(h5) + '.fit.json'))  # noiseless data: the cut keeps the solution
    np.testing.assert_allclose(fit['rm'], RMS, atol=1e-4)
    # XfSolve (sums with unit weights per cross-hand: 2 per kept visibility)
    h5 = workdir / "xf_uvcut.h5"
    run([DP3, f"msin={ms}", "msout=", "steps=[xf]", "xf.type=PythonDPPP", "xf.python.module=xfsolve",
         "xf.python.class=XfSolve", f"xf.h5parm={h5}", "xf.modelcolumn=MODEL_POL",
         f"xf.uvlambdamin={uvmin}", f"xf.uvlambdamax={uvmax}"], workdir)
    np.testing.assert_allclose(np.load(str(h5) + '.sums.npz')['weight'][0], 2 * keep.sum(axis=0))


def test_model_freqrange_and_solve_command():
    from submods.polalign_run import model_freqrange, solve_command
    lo, hi = model_freqrange([np.array([1.0e9, 1.1e9, 1.2e9]), np.array([0.95e9, 1.0e9])])
    assert lo == pytest.approx(0.925e9) and hi == pytest.approx(1.25e9)
    cmd = solve_command('a.ms', 'a.h5', 10, 1, 10., freqrange=(lo, hi))
    assert 'pa.freqmin=925000000.0' in cmd and 'pa.freqmax=1250000000.0' in cmd
    assert 'freqmin' not in solve_command('a.ms', 'a.h5', 10, 1, 10.)
    cmd = solve_command('a.ms', 'a.h5', 10, 1, 10., uvlambdamin=350., uvlambdamax=2e5)
    assert 'pa.uvlambdamin=350.0' in cmd and 'pa.uvlambdamax=200000.0' in cmd
    assert 'uvlambda' not in solve_command('a.ms', 'a.h5', 10, 1, 10., uvlambdamin=0., uvlambdamax=None)


def test_blocks_split_as_ddecal_and_uv_mask():
    """Channel blocks as DDECal splits them (floor(b n / n_block)); the uv cut on sqrt(u^2 + v^2)."""
    from submods.xfsolve import balanced_blocks, uv_cut_mask
    for n, size in [(10, 4), (125, 8), (3723, 16), (7, 7), (5, 0), (4, 10)]:
        nb = 1 if size <= 0 else -(-n // size)
        starts = [b * n // nb for b in range(nb + 1)]  # DDECal: SolveData.cc
        expected = np.repeat(np.arange(nb), np.diff(starts))
        np.testing.assert_array_equal(balanced_blocks(n, size), expected)
    uvw = np.array([[30., 40., 1000.], [300., 400., 0.]])  # 50 m and 500 m
    freqs = np.array([299792458.0, 2 * 299792458.0])  # 1 m and 0.5 m wavelength
    assert uv_cut_mask(uvw, freqs) is None
    np.testing.assert_array_equal(uv_cut_mask(uvw, freqs, 60.), [[True, False], [False, False]])
    np.testing.assert_array_equal(uv_cut_mask(uvw, freqs, 0., 600.), [[False, False], [False, True]])


def test_model_radius():
    from submods.polalign_run import DEFAULT_RADIUS_HPBW, model_radius
    assert model_radius(hpbw=1.2)[0] == pytest.approx(DEFAULT_RADIUS_HPBW * 1.2)
    assert model_radius(radius_hpbw=0.5, hpbw=1.2)[0] == pytest.approx(0.6)
    assert model_radius(radius=0.2, radius_hpbw=0.5, hpbw=1.2)[0] == 0.2
    assert model_radius(region='a.reg', hpbw=1.2)[0] is None
    assert model_radius(radius_hpbw=0.5, region='a.reg', hpbw=1.2)[0] == pytest.approx(0.6)
    assert 'HPBW' in model_radius(hpbw=1.2)[1]


def test_model_imaging_multiscale():
    from submods.polalign_run import model_imaging_command
    common = (['a.ms'], 'm', [], 1, 1024, 1.5, -0.5, 1000, 'DATA')
    assert '-multiscale' not in model_imaging_command(*common)
    cmd = model_imaging_command(*common, multiscale=True, multiscale_bias=0.7, multiscale_maxscales=3)
    assert '-multiscale -multiscale-scale-bias 0.7 -multiscale-max-scales 3 ' in cmd
    assert '-fit-rm' not in model_imaging_command(*common)  # one output channel
    multichan = (['a.ms'], 'm', [1.1e9, 1.3e9], 3) + common[4:]
    assert '-join-channels -squared-channel-joining ' in model_imaging_command(*multichan)
    assert '-fit-rm' not in model_imaging_command(*multichan)
    assert '-rm-deconvolution' not in model_imaging_command(*multichan)
    assert '-squared-channel-joining -rm-deconvolution ' in model_imaging_command(*multichan, rm_deconvolution=True)
    assert '-rm-deconvolution' not in model_imaging_command(*common, rm_deconvolution=True)  # one channel
    assert '-parallel-deconvolution' not in model_imaging_command(*common)
    assert '-parallel-gridding' not in model_imaging_command(*common, parallel_gridding=1)
    cmd = model_imaging_command(*multichan, parallel_deconvolution=1200, parallel_gridding=4)
    assert '-parallel-deconvolution 1200 ' in cmd and '-parallel-gridding 4 ' in cmd and ' -reorder ' in cmd
    assert '-rm-deconvolution' in model_imaging_command(*multichan, rm_deconvolution=True, multiscale=True)
    assert '-rm-deconvolution' in model_imaging_command(*multichan, rm_deconvolution=True, parallel_deconvolution=1200)
    import submods.polalign_run as pr
    assert pr.rm_deconvolution_available() == (pr.USE_RM_DECONVOLUTION and pr.wsclean_has_option('-rm-deconvolution'))
    # WSClean hangs with all three
    assert '-rm-deconvolution' not in model_imaging_command(*multichan, rm_deconvolution=True, multiscale=True,
                                                            parallel_deconvolution=1200)


def test_predict_channel_options():
    """polalign_run.predict_command: shared grid, or only -channels-out without division frequencies."""
    from submods.polalign_run import predict_command
    assert '-channel-division-frequencies 1100000000,1300000000 -channels-out 3 ' in \
        predict_command('a.ms', 'm', [1.1e9, 1.3e9], 3)
    cmd = predict_command('a.ms', 'm', [], 8)
    assert '-channels-out 8 ' in cmd and '-channel-division-frequencies' not in cmd
    assert '-channels-out' not in predict_command('a.ms', 'm', [], 1)
    assert '-model-storage-manager' not in cmd
    assert '-model-storage-manager sisco ' in predict_command('a.ms', 'm', [], 8, storagemanager='sisco')


def test_model_channel_grid():
    """polalign_run.channel_grid: channels equally spaced in lambda^2 with the divisions on channel
    boundaries, none without data; one output channel per channel where the data are coarser."""
    from submods.polalign_run import channel_grid

    def nonempty(divfreqs, n, freqs):
        return np.all(np.bincount(np.searchsorted(divfreqs, freqs, side='right'), minlength=n) > 0)

    chans = np.linspace(900e6, 1670e6, 4096)
    divfreqs, n = channel_grid([chans])
    lam2 = np.concatenate([[(C_LIGHT / chans.max()) ** 2], np.sort((C_LIGHT / np.array(divfreqs)) ** 2),
                           [(C_LIGHT / chans.min()) ** 2]])
    assert len(divfreqs) == n - 1 and np.all(np.diff(divfreqs) > 0)
    mids = 0.5 * (chans[1:] + chans[:-1])
    assert np.allclose([np.min(np.abs(mids - d)) for d in divfreqs], 0.)  # on channel boundaries
    assert np.allclose(np.diff(lam2), np.diff(lam2)[0], atol=1e-4)    # equal within a channel
    assert np.diff(lam2).max() <= 0.5 / 100. + 1e-4  # phimax 100 rad/m^2: phimax * dlam2 <= 0.5 rad
    assert n == int(np.ceil((lam2[-1] - lam2[0]) * 100. / 0.5))
    assert channel_grid([chans], phimax=20.)[1] == int(np.ceil((lam2[-1] - lam2[0]) * 20. / 0.5))
    coarse = chans[::512]  # at most one output channel per channel, none empty
    divfreqs, n = channel_grid([coarse])
    assert n <= 8 and nonempty(divfreqs, n, coarse)
    assert channel_grid([chans], channelsout=5)[1] == 5
    assert channel_grid([chans], channelsout=1) == ([], 1)
    assert channel_grid([chans[:1]]) == ([], 1)
    # a second MS with a smaller band: the grid only needs channels of one of the MSs
    narrow = np.linspace(950e6, 1650e6, 1000)
    divfreqs, n = channel_grid([chans, narrow])
    assert nonempty(divfreqs, n, np.concatenate([chans, narrow]))
    # LOFAR HBA, 390.6 kHz channels: the lambda^2 steps of phimax 100 are narrower than a channel
    hba = np.arange(125) * 390625. + 115.135e6
    divfreqs, n = channel_grid([hba, hba[:100]], phimax=100.)
    assert n == 125 and nonempty(divfreqs, n, hba)
    # two bands with a gap
    gap = np.concatenate([np.linspace(900e6, 1000e6, 50), np.linspace(1400e6, 1670e6, 50)])
    divfreqs, n = channel_grid([gap])
    assert nonempty(divfreqs, n, gap)
    # few wide channels
    wide = np.array([950e6, 1150e6, 1350e6, 1550e6])
    divfreqs, n = channel_grid([wide], channelsout=4)
    assert nonempty(divfreqs, n, wide) and n == 4


def test_subgrid_and_predict_links(tmp_path, monkeypatch):
    """polalign_run.subgrid and predict_model_links: each MS gets the channels of the shared grid that
    hold its channels (none empty), and its predict the matching model images, renumbered from 0."""
    from submods.polalign_run import channel_grid, predict_model_links, subgrid
    wide = np.arange(125) * 390625. + 115.135e6           # 115.1-163.6 MHz
    short = wide[:100]                                     # 115.1-153.8 MHz
    divfreqs, n = channel_grid([wide, short], phimax=100.)
    assert n == 125
    div_s, used_s = subgrid(divfreqs, [short])
    assert used_s == list(range(len(used_s))) and len(used_s) < n and len(div_s) == len(used_s) - 1
    counts = np.bincount(np.searchsorted(div_s, short, side='right'), minlength=len(used_s))
    assert np.all(counts > 0)                              # WSClean refuses an empty output channel
    assert subgrid(divfreqs, [wide]) == (divfreqs, list(range(n)))
    # imaged from the short MS only (first cycle): the predict into the wide MS uses the nearest channel
    monkeypatch.chdir(tmp_path)
    nimg = len(used_s)
    for k in range(nimg):
        for pol in 'IQUV':
            (tmp_path / ('m-%04d-%s-model.fits' % (k, pol))).write_text(str(k))
    pred_div, npred = predict_model_links('m', (divfreqs, used_s), wide, 'p')
    assert npred == n and pred_div == divfreqs
    assert (tmp_path / 'p-0000-Q-model.fits').read_text() == '0'
    assert (tmp_path / ('p-%04d-U-model.fits' % (n - 1))).read_text() == str(nimg - 1)
    pred_div, npred = predict_model_links('m', (divfreqs, used_s), short, 'p')
    assert npred == nimg and len(list(tmp_path.glob('p-*-Q-model.fits'))) == nimg  # earlier links replaced
    assert all((tmp_path / ('p-%04d-V-model.fits' % k)).read_text() == str(k) for k in range(nimg))


def test_mask_model(tmp_path):
    """polalign_run.mask_model: keeps the model within the radius, zeroes NaNs, writes zero I and V."""
    from astropy.io import fits
    from submods.polalign_run import mask_model
    n = 101
    hdr = fits.Header()
    hdr.update(NAXIS=4, NAXIS1=n, NAXIS2=n, NAXIS3=1, NAXIS4=1, CTYPE1='RA---SIN', CTYPE2='DEC--SIN',
               CRVAL1=150., CRVAL2=30., CRPIX1=51, CRPIX2=51, CDELT1=-1. / 60, CDELT2=1. / 60,
               CUNIT1='deg', CUNIT2='deg', CTYPE3='FREQ', CRVAL3=1.3e9, CRPIX3=1, CDELT3=1e6,
               CTYPE4='STOKES', CRVAL4=2, CRPIX4=1, CDELT4=1)
    name = str(tmp_path / 'm')
    for pol in ('Q', 'U'):
        data = np.ones((1, 1, n, n))
        data[0, 0, 0, 0] = np.nan
        fits.PrimaryHDU(data, hdr).writeto(name + '-0000-' + pol + '-model.fits')
    kept = mask_model(name, (150., 30.), radius=20. / 60)
    assert abs(kept - np.pi * 20 ** 2 / n ** 2) < 0.01
    q = fits.getdata(name + '-0000-Q-model.fits')[0, 0]
    assert q[50, 50] == 1 and q[50, 75] == 0 and q[50, 69] == 1 and np.all(np.isfinite(q))
    for pol in ('I', 'V'):
        assert np.all(fits.getdata(name + '-0000-' + pol + '-model.fits') == 0)


def test_diagnostic_plots_and_report_section(tmp_path):
    """summarise + the three plots of polalign_run, and the polalign section of calibration.html."""
    pytest.importorskip("matplotlib")
    from submods.polalign_run import plot_lambda2, plot_solutions, plot_weights, summarise
    from facetselfcal.report import _polalign_section
    rng = np.random.default_rng(21)
    run = tmp_path / "run"
    (run / "polalign").mkdir(parents=True)
    fits, names = [], ['a.ms', 'b.ms']
    for name in names:
        sim = simulate(rng, 'linear', nt=6, nf=40, nbl=50)
        fit = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5)
        sumsfile = str(tmp_path / (name + '.sums.npz'))
        freqs = C_LIGHT / np.sqrt(sim['lam2'])
        np.savez(sumsfile, sum=sim['S'], freqs=freqs, chan_freqs=freqs, time=np.arange(6) * 600.)
        plotdir = run / ("solution_plots_" + name)
        plotdir.mkdir()
        plot_solutions(sumsfile, fit, (0., 0.), str(plotdir / "polalign1_selfcalcycle003_nolosoto.png"))
        plot_lambda2(sumsfile, fit, str(plotdir / "polalign1_selfcalcycle003_lambda2_nolosoto.png"))
        plot_weights(sumsfile, fit, str(plotdir / "polalign1_selfcalcycle003_weights_nolosoto.png"))
        fits.append(fit)
    out = summarise(names, fits, (0.01, 0.2), str(run / "polalign" / "polalign_selfcalcycle003.json"))
    assert set(out['ms']['a.ms']) >= {'err_scale', 'err_scale_psi0', 'downweighted', 'rm', 'rm_err'}
    site = run / "html_overview"
    site.mkdir()
    html = _polalign_section(run, site, names)
    assert 'id="polalign"' in html and html.count('<tr>') == 3  # header + 2 MSs
    assert html.count('<img ') == 6
    assert '../solution_plots_a.ms/polalign1_selfcalcycle003_lambda2_nolosoto.png' in html
    assert 'Earlier cycles' not in html and 'Change from cycle' not in html
    # an earlier cycle: collapsed table with the frame offset once per cycle, and the change per MS
    earlier = json.loads(json.dumps(out))
    earlier['ms']['a.ms']['psi0_deg'] += 10. * earlier['ms']['a.ms']['psi0_err_deg']
    (run / "polalign" / "polalign_selfcalcycle002.json").write_text(json.dumps(earlier))
    html = _polalign_section(run, site, names)
    assert 'Change from cycle 2' in html and '<details><summary>Earlier cycles (1)</summary>' in html
    assert html.count('rowspan="2"') == 2 and html.count('<strong>') >= 1
    assert html.count('<img ') == 6  # plots of the latest cycle only
    assert _polalign_section(tmp_path / "empty", site, names) == ""


def test_short_ms_labels():
    """polalign_run.short_ms_labels: the part of the names that differs, cut at '_' or '.'."""
    from submods.polalign_run import short_ms_labels
    assert short_ms_labels(['F_sub6_L798074_uv.ms.copy', 'F_sub6_L798092_uv.ms.copy']) == ['L798074', 'L798092']
    assert short_ms_labels(['obs1.ms', 'obs2.ms']) == ['obs1', 'obs2']
    assert short_ms_labels(['a.ms']) == ['a.ms']
    assert short_ms_labels(['x.ms', 'x.ms.copy']) == ['x.ms', 'x.ms']  # same name after plot_name


def test_per_ms_plot_and_report(tmp_path):
    """One solution interval per MS: one plot with the MSs along x, shown first in the report gallery."""
    pytest.importorskip("matplotlib")
    from submods.polalign_run import plot_solutions_per_ms, summarise
    from facetselfcal.report import _polalign_section
    rng = np.random.default_rng(5)
    run = tmp_path / "run"
    (run / "polalign").mkdir(parents=True)
    names, sumsfiles, fits = ['f_L1.ms', 'f_L2.ms', 'f_L3.ms'], [], []
    for name in names:
        sim = simulate(rng, 'linear', nt=1, nf=40, nbl=50)
        fits.append(fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5))
        freqs = C_LIGHT / np.sqrt(sim['lam2'])
        sumsfiles.append(str(tmp_path / (name + '.sums.npz')))
        np.savez(sumsfiles[-1], sum=sim['S'], freqs=freqs, chan_freqs=freqs, time=np.array([0.]),
                 time_edges=np.array([[-1800., 1800.]]))
    overview = run / "polalign" / "polalign1_selfcalcycle003_per_ms_nolosoto.png"
    plot_solutions_per_ms(names, sumsfiles, fits, (0., 0.), str(overview), msgroup=[0, 0, 1])
    assert overview.stat().st_size > 0
    summarise(names, fits, (0., 0.), str(run / "polalign" / "polalign_selfcalcycle003.json"))
    site = run / "html_overview"
    site.mkdir()
    html = _polalign_section(run, site, names)
    assert html.count('<img ') == 1 and 'polalign1_selfcalcycle003_per_ms_nolosoto.png' in html


def test_report_settings_block():
    """The settings of the polalign step in the report: chips, the Q/U model and the solve panels."""
    from facetselfcal.report import _polalign_settings_html, _short_labels
    assert _short_labels(['F_sub6_L798074_uv.ms', 'F_sub6_L798092_uv.ms']) == ['L798074', 'L798092']
    assert _polalign_settings_html({}, 1, []) == '' and _polalign_settings_html(None, 1, []) == ''
    names = ['F_sub6_L798074_uv.ms', 'F_sub6_L798092_uv.ms']
    settings = {
        'reference': names[1], 'groups_option': 'auto', 'n_groups': 2, 'first_cycle': True,
        'imaged_ms': names[1:], 'datacolumn': 'DATA', 'imsize': 600, 'imsize_option': False,
        'pixelscale_arcsec': 1.5, 'channels_out': 24, 'channelsout_option': None, 'phimax': 20.0,
        'channel_width_mhz': [1.2, 2.9], 'band_mhz': [120.0, 168.0], 'fit_band_mhz': [119.9, 168.1],
        'multiscale': True, 'multiscale_maxscales': 4, 'rm_deconvolution': True, 'niter': 5000,
        'robust': [-0.5, 0.0], 'uvmin_lambda': 80.0, 'uvmax_lambda': None, 'radius_deg': 0.75,
        'hpbw_deg': 2.5, 'region': '/data/pol.reg', 'kept_fraction': 0.25, 'rmmax': 10.0,
        'psi0_solint': '1h', 'solint': {names[0]: '20min', names[1]: '30min'}, 'nchan': {names[0]: '1', names[1]: '1'},
        'solve_uvmin_lambda': {names[0]: 350.0, names[1]: 350.0}, 'solve_uvmax_lambda': None}
    html = _polalign_settings_html(settings, 3, names, {names[0]: 12, names[1]: 8})
    assert '350–∞ λ' in html
    for text in ('Settings of cycle 3', '2 observations', 'frame: L798092', '600 × 600 px at 1.5″',
                 '24 model channels', '15.0′ across', 'multi-scale (up to 4 scales), RM deconvolution',
                 'robust -0.5 / 0', 'within 45.0′ and in pol.reg', '25.0% of the image pixels kept',
                 'width:25.0%', '0.30 × the primary-beam HPBW', '20min', '30min', '1h',
                 '--polalign-groups auto', 'first polalign cycle'):
        assert text in html, text
    assert html.count('class="pa-panel"') == 2


def test_input_check_refuses_dde_and_two_radii():
    """input_checks.check_polalign: polalign is direction independent; one radius option only."""
    from submods.input_checks import check_polalign
    base = {'polalign_radius': None, 'polalign_radius_hpbw': None, 'soltype_list': ['scalarphase', 'polalign'],
            'DDE': True, 'stack': False}
    try:
        check_polalign(dict(base), ['a.ms', 'b.ms'])
    except Exception as err:
        assert '--DDE' in str(err)
    else:
        raise AssertionError('polalign with --DDE was accepted')
    try:
        check_polalign(dict(base, DDE=False, soltype_list=['scalarphase'], polalign_radius=0.3,
                            polalign_radius_hpbw=0.5), ['a.ms'])
    except Exception as err:
        assert '--polalign-radius-hpbw' in str(err)
    else:
        raise AssertionError('both radius options were accepted')


def _save_sums(path, sim, tsl, fsl, times, freqs, edges=None):
    """Write part of a simulation as a PolAlign sums file."""
    out = dict(sum=sim['S'][tsl, fsl], mpow=sim['mpow'][tsl, fsl], dpow=sim['dpow'][tsl, fsl],
               nvis=sim['nvis'][tsl, fsl], freqs=freqs[fsl], lam2=sim['lam2'][fsl], time=times[tsl],
               chan_freqs=freqs[fsl], feedtype='linear', ant_names=np.array(['A', 'B']),
               ant_positions=np.zeros((2, 3)), phase_center=np.array([0.1, 0.5]))
    if edges is not None:
        out['time_edges'] = edges[tsl]
    np.savez(path, **out)
    return str(path)


def test_grouped_fit_equals_unsplit_fit(tmp_path):
    """MSs of one observation split in time or in frequency give the fit of the unsplit MS."""
    from submods.polalign_fit import fit_groups
    sim = simulate(np.random.default_rng(21), 'linear', nt=9, nf=24, nbl=100)
    freqs = C_LIGHT / np.sqrt(sim['lam2'])
    times = 1e9 + 600. * np.arange(9)
    edges = np.stack([times - 300., times + 300.], axis=1)
    ref = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=5)
    tsplit = [_save_sums(tmp_path / ('t%d.npz' % i), sim, sl, slice(None), times, freqs, edges)
              for i, sl in enumerate([slice(0, 3), slice(3, 7), slice(7, 9)])]
    fits, groupfits = fit_groups(tsplit, [0, 0, 0], rmmax=5)
    assert np.allclose([f['psi0'] for f in fits], ref['psi0'], atol=1e-10)
    assert np.allclose(np.concatenate([f['rm'] for f in fits]), ref['rm'], atol=1e-10)
    assert np.isclose(groupfits[0]['psi0_err'], ref['psi0_err'], rtol=1e-8) and len(groupfits[0]['rm']) == 9
    fsplit = [_save_sums(tmp_path / ('f%d.npz' % i), sim, slice(None), sl, times, freqs, edges)
              for i, sl in enumerate([slice(0, 10), slice(10, 24)])]
    fits, groupfits = fit_groups(fsplit, [0, 0], rmmax=5)
    assert len(groupfits[0]['rm']) == 9  # the two MSs share the RM of each interval
    assert np.allclose(fits[0]['rm'], ref['rm'], atol=1e-10) and np.allclose(fits[1]['rm'], ref['rm'], atol=1e-10)
    assert np.isclose(fits[0]['psi0'], ref['psi0'], atol=1e-10)
    # each MS its own group: its own psi0
    fits, groupfits = fit_groups(tsplit, [0, 1, 2], rmmax=5)
    assert len(groupfits) == 3 and len({round(f['psi0'], 8) for f in fits}) == 3


def test_parameter_maps():
    """RM shared only by MSs at the same time; psi0 intervals with equal amounts of data."""
    from submods.polalign_fit import parameter_maps
    t = 600. * np.arange(6)
    d = np.full(6, 600.)
    w = np.ones(6)
    # two MSs split in frequency (same times) and a third one later in time, one group
    rm_of_row, psi_of_rm, group_of_psi = parameter_maps([t, t, t + 7200.], [d, d, d], [w, w, w], [0, 0, 0])
    assert np.array_equal(rm_of_row[0], rm_of_row[1]) and not set(rm_of_row[2]) & set(rm_of_row[0])
    assert len(psi_of_rm) == 12 and np.all(psi_of_rm == 0) and list(group_of_psi) == [0]
    # two groups: own psi0 each
    rm_of_row, psi_of_rm, group_of_psi = parameter_maps([t, t + 7200.], [d, d], [w, w], [0, 1])
    assert list(group_of_psi) == [0, 1] and set(psi_of_rm[rm_of_row[1]]) == {1}
    # psi0 interval of 30 min over 1 h of data: two parts of three intervals
    rm_of_row, psi_of_rm, _ = parameter_maps([t], [d], [w], [0], psi0_solint=1800.)
    assert list(psi_of_rm) == [0, 0, 0, 1, 1, 1]
    # with a gap (two MSs of 30 min, 2 h apart) and a 1 h psi0 interval: parts follow the data
    rm_of_row, psi_of_rm, _ = parameter_maps([t[:3], t[:3] + 9000.], [d[:3], d[:3]], [w[:3], w[:3]], [0, 0],
                                             psi0_solint=3600.)
    assert len(set(psi_of_rm)) == 3 and np.all(np.bincount(psi_of_rm) == 2)


def test_psi0_solint_recovers_drift(tmp_path):
    """A psi0 that drifts in time is recovered with --polalign-psi0-solint; one psi0 puts it into RM."""
    from submods.polalign_fit import fit_groups
    nt = 12
    psi_true = np.radians(np.linspace(10., -10., nt))
    sim = simulate(np.random.default_rng(22), 'linear', nt=nt, nf=32, nbl=200, psi0=psi_true,
                   rm=np.full(nt, 0.5), noise=0.02)
    freqs = C_LIGHT / np.sqrt(sim['lam2'])
    times = 1e9 + 600. * np.arange(nt)
    f = [_save_sums(tmp_path / 'a.npz', sim, slice(None), slice(None), times, freqs)]
    one, _ = fit_groups(f, [0], rmmax=5)
    var, gf = fit_groups(f, [0], psi0_solint=1200., rmmax=5)
    assert gf[0]['n_psi0'] == 6
    true_part = psi_true.reshape(6, 2).mean(axis=1)
    assert np.all(np.abs(gf[0]['psi0_t'] - true_part) < 5 * gf[0]['psi0_err_t'] + np.radians(1.))
    assert np.all(np.abs(var[0]['rm'] - 0.5) < 5 * var[0]['rm_err'] + 0.15)
    assert np.ptp(one[0]['rm']) > 3 * np.ptp(var[0]['rm'])  # with one psi0 the drift goes into RM


def test_observation_groups(monkeypatch):
    """Automatic groups: same observation metadata and data close in time; manual labels; 'ms'."""
    import submods.polalign_run as pr
    keys = {'a': ('MeerKAT', 'SB1'), 'b': ('MeerKAT', 'SB1'), 'c': ('MeerKAT', 'SB2'), 'd': ('MeerKAT', 'SB1')}
    ranges = {'a': (0., 1200.), 'b': (1800., 3000.), 'c': (0., 3000.), 'd': (90000., 91000.)}
    monkeypatch.setattr(pr, '_observation_key', lambda ms: keys[ms])
    monkeypatch.setattr(pr, '_time_range', lambda ms: ranges[ms])
    assert pr.observation_groups(['a', 'b', 'c', 'd']) == [0, 0, 1, 2]
    assert pr.observation_groups(['a', 'b', 'c', 'd'], 'ms') == [0, 1, 2, 3]
    assert pr.observation_groups(['a', 'b', 'c', 'd'], '[5, 5, 7, 7]') == [0, 0, 1, 1]
    with pytest.raises(ValueError):
        pr.observation_groups(['a', 'b'], [0])


def test_parse_duration():
    from submods.polalign_run import parse_duration
    assert parse_duration(None) is None and parse_duration('none') is None
    assert parse_duration('60') == 3600. and parse_duration(30) == 1800.
    assert parse_duration('60min') == 3600. and parse_duration('1h') == 3600. and parse_duration('900s') == 900.
    with pytest.raises(ValueError):
        parse_duration('soon')


def test_grouped_h5parm_follows_psi0_t(tmp_path):
    """The h5parm of a grouped fit with psi0 intervals holds psi0_t + RM lambda^2 after the gauge."""
    from losoto.h5parm import h5parm as H5parm
    from submods.polalign_fit import align_and_write
    nt = 8
    sim = simulate(np.random.default_rng(23), 'linear', nt=nt, nf=16, nbl=100,
                   psi0=np.radians(np.linspace(5., -5., nt)))
    freqs = C_LIGHT / np.sqrt(sim['lam2'])
    times = 1e9 + 600. * np.arange(nt)
    files = [_save_sums(tmp_path / ('s%d.npz' % i), sim, sl, slice(None), times, freqs)
             for i, sl in enumerate([slice(0, 4), slice(4, 8)])]
    h5s = [str(tmp_path / 'a.h5'), str(tmp_path / 'b.h5')]
    fits, (psi_c, rm_c), groupfits = align_and_write(files, h5s, rmmax=5, msgroup=[0, 0], psi0_solint=1200.)
    assert abs(psi_c - groupfits[0]['psi0']) < 1e-12  # one group: its own mean is the frame
    for h5, fit, sl in zip(h5s, fits, [slice(0, 4), slice(4, 8)]):
        H = H5parm(h5, readonly=True)
        vals = H.getSolset('sol000').getSoltab('rotation000').getValues(retAxesVals=False)[:, :, 0, 0]
        H.close()
        expect = (fit['psi0_t'] - psi_c)[:, None] + (fit['rm'] - rm_c)[:, None] * sim['lam2'][None, :]
        assert np.allclose(vals, expect, atol=1e-10)


def test_changes_nothing():
    """polalign_run.changes_nothing: one group with a single RM interval is aligned to itself (zero)."""
    from submods.polalign_run import changes_nothing
    t0 = 5.0e9
    one = [(t0, t0 + 3600.)]
    assert changes_nothing([1], one, [0])
    assert not changes_nothing([2], one, [0])                       # RM(t) within the observation
    scans = [(t0, t0 + 1200.), (t0 + 1500., t0 + 2700.)]
    assert not changes_nothing([1, 1], scans, [0, 0])               # MSs split in time: one RM each
    bands = [(t0, t0 + 3600.), (t0, t0 + 3600.)]
    assert changes_nothing([1, 1], bands, [0, 0])                   # split in frequency: one shared RM
    assert not changes_nothing([1, 1], bands, [0, 1])               # two observations


def test_reference_index_finds_working_copies():
    """polalign_run.reference_index: --polalign-reference names an input MS; the working MSs carry suffixes."""
    from submods.polalign_run import reference_index
    inputs = ['/data/obsA.ms', '/data/obsB.ms']
    work = ['/run/obsA.ms.copy.avg.phaseup', '/run/obsB.ms.copy.avg.phaseup']
    assert reference_index(work, '/data/obsB.ms', inputs=inputs) == 1
    assert reference_index(work, 'obsA.ms', inputs=inputs) == 0
    assert reference_index(work, work[1], inputs=inputs) == 1                     # a working name
    split = ['/run/split_measurements/obsA.ms.copy_chunk_002.ms', '/run/obsB.ms.avg']
    assert reference_index(split, 'obsA.ms', inputs=inputs) == 0                  # time-split parts
    # an input whose name starts with the name of another input is not mistaken for it
    nested = ['/data/obs.ms', '/data/obs.ms.sub']
    work = ['/run/obs.ms.sub.copy', '/run/obs.ms.copy']
    assert reference_index(work, 'obs.ms', inputs=nested) == 1
    assert reference_index(work, 'obs.ms.sub', inputs=nested) == 0
    with pytest.raises(ValueError):
        reference_index(work, 'other.ms', inputs=nested)


def test_plot_name():
    from submods.polalign_run import plot_name
    assert plot_name('/data/P5.avg.ms.copy') == 'P5.avg.ms'
    assert plot_name('obs.scan003.avg.ms.copy.avg') == 'obs.scan003.avg.ms'
    assert plot_name('obs.ms.copy.avg.extracted.copy.avg/') == 'obs.ms.copy.avg.extracted'
    assert plot_name('obs.ms') == 'obs.ms'


def test_model_imsize():
    """Q/U model image: model diameter plus 25%, even, at most --imsize; region only: --imsize."""
    from submods.polalign_run import MODEL_IMSIZE_MIN, model_imsize
    assert model_imsize(0.525, 1.8, 12000) == 2626        # 2 * 0.525 * 3600 * 1.25 / 1.8 = 2625 -> even
    assert model_imsize(0.337, 1.0, 12000) % 2 == 0
    assert model_imsize(0.5, 1.0, 1024) == 1024           # capped at --imsize
    assert model_imsize(None, 1.0, 5000) == 5000          # region only
    assert model_imsize(0.001, 1.0, 5000) == MODEL_IMSIZE_MIN


def test_last_cycles_start():
    """--auto: polalign in the last two cycles; follows --stop until it has been solved once."""
    from submods.polalign_run import last_cycles_start
    assert last_cycles_start(3, 0, 999) == 1          # cycles 1, 2
    assert last_cycles_start(6, 0, 1) == 4            # high dynamic range: --stop 3 -> 6 after cycle 0
    assert last_cycles_start(6, 1, 1) == 4            # detected in cycle 1, before the polalign solve
    assert last_cycles_start(8, 2, 1) == 1            # raised after polalign started: kept
    assert last_cycles_start(2, 1, 4) == 1            # lowered: from the current cycle on
    assert last_cycles_start(2, 0, 999) == 1          # never cycle 0
    assert last_cycles_start(5, 4, 3) == 3


def test_auto_solint():
    from submods.polalign_run import AUTO_SOLINT, auto_solint
    assert auto_solint(816e6, [3600.]) == AUTO_SOLINT['UHF']
    assert auto_solint(1.28e9, [3600.]) == AUTO_SOLINT['L']
    assert auto_solint(2.4e9, [3600., 18000.5]) == '302min'  # S-band: longer than the longest MS


def _copy_ms(tmp_path, name='a.ms'):
    out = tmp_path / name
    shutil.copytree(MS, out)
    return str(out)


def test_meerkatcal_angle_and_polalign_keywords(tmp_path):
    """MEERKATCAL_APPLIED lists the angle table; POLALIGN_APPLIED marks data with polalign."""
    from casacore.tables import table
    from submods.polalign_run import mark_polalign_applied, polalign_applied
    from submods.telescopes import meerkatcal_angle_calibrated
    ms = _copy_ms(tmp_path)
    assert not meerkatcal_angle_calibrated(ms)
    with table(ms, ack=False, readonly=False) as t:
        t.putkeyword('MEERKATCAL_APPLIED', 'feedswap,meerkatcal_bpcal_complexgain.h5,'
                                           'meerkatcal_bpcal_leakage.h5,parang')
    assert not meerkatcal_angle_calibrated(ms)              # leakage only
    with table(ms, ack=False, readonly=False) as t:
        t.putkeyword('MEERKATCAL_APPLIED', 'feedswap,meerkatcal_bpcal_complexgain.h5,meerkatcal_bpcal_leakage.h5,'
                                           'meerkatcal_polcal_xfsolve.h5,parang')
    assert meerkatcal_angle_calibrated(ms)
    assert polalign_applied(ms) is None
    mark_polalign_applied(ms, 'facetselfcal polalign, cycle 2, /run')
    assert polalign_applied(ms) == 'facetselfcal polalign, cycle 2, /run'


@needs_dp3
def test_dp3_copies_polalign_keyword(tmp_path):
    """DP3 copies main-table keywords to the MS it writes (averaged and extracted copies keep the mark)."""
    from submods.polalign_run import mark_polalign_applied, polalign_applied
    ms = _copy_ms(tmp_path)
    mark_polalign_applied(ms, 'mark')
    out = str(tmp_path / 'avg.ms')
    subprocess.run([DP3, 'msin=' + ms, 'msout=' + out, 'steps=[avg]', 'avg.type=averager', 'avg.timestep=2'],
                   check=True, capture_output=True)
    assert polalign_applied(out) == 'mark'


def test_h5_polalign_attribute(tmp_path):
    """Merged h5parms with polalign solutions carry the root attribute polalign."""
    import tables
    from submods.polalign_run import h5_polalign, set_h5_polalign
    h5 = str(tmp_path / 'merged.h5')
    with tables.open_file(h5, mode='w') as f:
        f.create_group('/', 'sol000')
    assert h5_polalign(h5) is None
    set_h5_polalign(h5, 'facetselfcal polalign, cycle 2, /run')
    assert h5_polalign(h5) == 'facetselfcal polalign, cycle 2, /run'
    assert h5_polalign(str(tmp_path / 'missing.h5')) is None


def test_auto_blocker(tmp_path, monkeypatch):
    """--auto polalign: requirements, S-band rule, already applied, field size; forced skips the soft checks."""
    import submods.polalign_run as pr
    import submods.solints as solints
    import submods.telescopes as telescopes
    from casacore.tables import table
    ms = _copy_ms(tmp_path)
    with table(ms, ack=False, readonly=False) as t:
        t.putkeyword('MEERKATCAL_APPLIED', 'feedswap,meerkatcal_polcal_xfsolve.h5,parang')
        t.putkeyword('MEERKATCAL_FRAME', 'sky')
    monkeypatch.setattr(solints, 'format_solint', lambda solint, ms, return_ntimes=False: ('10', 100))
    monkeypatch.setattr(pr, 'observation_groups', lambda mslist, groups='auto': [0] * len(mslist))
    args = dict(DDE=False, bandpass=False, stack=False, docircular=False, dolinear=False, stop=3,
                polalign_groups='auto', polalign_radius=None, polalign_radius_hpbw=None, polalign_region=None,
                imsize=12000, pixelscale=1.8)
    hpbw = 1.75
    assert pr.auto_blocker(args, [ms], 816e6, 'MeerKAT', hpbw, '10min') is None
    assert 'MeerKAT' in pr.auto_blocker(args, [ms], 816e6, 'LOFAR', hpbw, '10min')
    assert '--DDE' in pr.auto_blocker(dict(args, DDE=True), [ms], 816e6, 'MeerKAT', hpbw, '10min')
    assert '--stop' in pr.auto_blocker(dict(args, stop=1), [ms], 816e6, 'MeerKAT', hpbw, '10min')
    assert 'S-band' in pr.auto_blocker(args, [ms], 2.4e9, 'MeerKAT', 0.6, '400min')
    # field smaller than the model radius (0.3 * 1.75 deg): a soft check
    small = dict(args, imsize=512)
    assert 'does not cover' in pr.auto_blocker(small, [ms], 816e6, 'MeerKAT', hpbw, '10min')
    assert pr.auto_blocker(small, [ms], 816e6, 'MeerKAT', hpbw, '10min', forced=True) is None
    # already applied: a soft check
    pr.mark_polalign_applied(ms, 'earlier run')
    assert 'already applied' in pr.auto_blocker(args, [ms], 816e6, 'MeerKAT', hpbw, '10min')
    assert pr.auto_blocker(args, [ms], 816e6, 'MeerKAT', hpbw, '10min', forced=True) is None
    # pre-applied solutions with polalign: a soft check
    import tables
    h5 = str(tmp_path / 'pre.h5')
    with tables.open_file(h5, mode='w') as f:
        f.create_group('/', 'sol000')
    pr.set_h5_polalign(h5, 'earlier run')
    fresh = _copy_ms(tmp_path, 'b.ms')
    with table(fresh, ack=False, readonly=False) as t:
        t.putkeyword('MEERKATCAL_APPLIED', 'feedswap,meerkatcal_polcal_xfsolve.h5,parang')
    assert pr.auto_blocker(args, [fresh], 816e6, 'MeerKAT', hpbw, '10min') is None
    assert 'preapplyH5' in pr.auto_blocker(dict(args, preapplyH5_list=[h5]), [fresh], 816e6, 'MeerKAT', hpbw,
                                           '10min')
    # one observation with one interval changes nothing (a requirement, also when forced)
    monkeypatch.setattr(solints, 'format_solint', lambda solint, ms, return_ntimes=False: ('1000', 100))
    assert 'not longer' in pr.auto_blocker(args, [ms], 816e6, 'MeerKAT', hpbw, '1000min', forced=True)
    # not a meerkatcal output with a calibrated angle
    monkeypatch.setattr(telescopes, 'meerkatcal_angle_calibrated', lambda ms: False)
    assert 'calibrated polarisation angle' in pr.auto_blocker(args, [ms], 816e6, 'MeerKAT', hpbw, '10min',
                                                               forced=True)


def test_check_polalign_cells_warns(tmp_path, capsys):
    """Solve cells wide in lambda^2 compared with --polalign-rmmax give a warning."""
    from submods.input_checks import check_polalign_cells
    ms = _copy_ms(tmp_path)
    args = dict(soltype_list=['scalarphase', 'polalign'], nchan_list=[1, 1], polalign_rmmax=10.)
    check_polalign_cells(dict(args, polalign_rmmax=1e-6), [ms])
    assert 'WARNING' not in capsys.readouterr().out
    check_polalign_cells(dict(args, nchan_list=[1, 100000]), [ms])
    assert 'WARNING' in capsys.readouterr().out


def test_rm_start_grid_contains_zero():
    """The starting RM grid is symmetric around 0 within +-rmmax, also with a step larger than rmmax."""
    from submods.polalign_fit import fit_psi0_rm
    sim = simulate(np.random.default_rng(31), 'linear', rm=np.full(5, 0.3), noise=0.01)
    fit = fit_psi0_rm(sim['S'], sim['lam2'], mpow=sim['mpow'], dpow=sim['dpow'], nvis=sim['nvis'],
                      rmmax=0.01, rmstep=1.0)
    assert np.allclose(fit['rm'], 0.3, atol=0.05)


# ---------------------------------------------------------------------------------------------------
# time-resolved fit with the random-walk prior (fit_joint rm_time/rmrate)

HBA = np.linspace(115e6, 164e6, 48)


def contaminate(rng, sim, blocks, ratio=1.5, phi=-6.):
    """Add to the sums of some intervals a component at Faraday depth phi with a random phase per
    interval, ratio times the signal of the model: like leakage at Faraday depth 0 against a model
    source at -phi."""
    S = sim['S'].copy()
    for k in blocks:
        base = np.abs(np.sum(S[k])) / S.shape[1]
        S[k] = S[k] + ratio * base * np.exp(2j * (phi * sim['lam2'] + rng.uniform(0, np.pi)))
    return S


def test_leakage_fraction():
    """Stokes I leaking into Q + iU (real fraction per Stokes parameter) is measured by the leakage terms."""
    from submods.polalign_fit import leakage_fraction
    rng = np.random.default_rng(31)
    shape = (4, 8, 300)
    i = rng.normal(size=shape) + 1j * rng.normal(size=shape) + 3.
    lq, lu = 0.012, -0.007
    for feedtype in ('linear', 'circular'):
        data = stokes_to_linear(i, lq * i, lu * i, 0. * i)
        model = random_model(rng, shape)
        if feedtype == 'circular':
            data, model = data @ LIN2CIRC.T, model @ LIN2CIRC.T
        out = cell_terms(data, model, np.ones(data.shape), np.zeros(data.shape, bool), feedtype, leakage=True)
        assert len(out) == 6
        np.testing.assert_allclose(out[0], cell_terms(data, model, np.ones(data.shape), np.zeros(data.shape, bool),
                                                      feedtype)[0])
        lsum, ipow = out[4].sum(-1), out[5].sum(-1)
        np.testing.assert_allclose(leakage_fraction(lsum, ipow), np.hypot(lq, lu), rtol=1e-6)
        np.testing.assert_allclose(leakage_fraction(lsum, ipow, np.array([0, 0, 1, 1]), 2), np.hypot(lq, lu),
                                   rtol=1e-6)


def _track_fit(sim, S=None, rmrate=0.3, rmmax=10., dt=900., **kw):
    times = 1e9 + dt * np.arange(sim['S'].shape[0])
    return fit_psi0_rm(sim['S'] if S is None else S, sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=rmmax,
                       times=times, rmrate=rmrate, **kw)


def test_track_ignores_alias_block():
    """A block of intervals dominated by a component at -6 rad/m^2 is not followed (the plain fit locks
    onto it); the intervals are marked as contaminated."""
    rng = np.random.default_rng(32)
    nt = 24
    rm = 0.05 * np.sin(np.linspace(0, 3, nt))
    sim = simulate(rng, 'linear', nt=nt, nbl=60, rm=rm, psi0=0.2, noise=0.15, freqs=HBA)
    blocks = [3, 4, 5, 6]
    S = contaminate(rng, sim, blocks)
    plain = fit_psi0_rm(S, sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=10.)
    assert np.sum(np.abs(plain['rm'] - rm) > 3.) >= 3  # locked on the alias
    fit = _track_fit(sim, S)
    assert fit['track'] and not np.any(fit['fallback'])
    assert np.all(fit['contaminated'][blocks]) and np.all(fit['contamination'][blocks] >= 1)
    assert np.sum(fit['contaminated']) == len(blocks)
    assert np.all(np.abs(fit['rm'] - rm) < np.maximum(5 * fit['rm_err'], 0.03))
    assert abs(fit['psi0'] - 0.2) < 5 * fit['psi0_err']


def test_track_bridges_first_and_last_interval():
    rng = np.random.default_rng(33)
    nt = 16
    rm = np.linspace(-0.05, 0.05, nt)
    sim = simulate(rng, 'linear', nt=nt, nbl=60, rm=rm, psi0=-0.4, noise=0.15, freqs=HBA)
    S = contaminate(rng, sim, [0, nt - 1], ratio=2.)
    fit = _track_fit(sim, S)
    assert fit['contaminated'][0] and fit['contaminated'][-1]
    assert np.all(np.abs(fit['rm'] - rm) < np.maximum(5 * fit['rm_err'], 0.03))


def test_track_rejects_inconsistent_interval():
    """An interval whose own RM disagrees with its neighbours (here: shifted by 0.4 rad/m^2) gets weight 0
    and the RM the others predict; the plain fit follows it."""
    rng = np.random.default_rng(41)
    nt = 20
    rm = np.full(nt, 0.05)
    rm_data = rm.copy()
    rm_data[8] += 0.4
    sim = simulate(rng, 'linear', nt=nt, nbl=100, rm=rm_data, psi0=0.1, noise=0.05, freqs=HBA)
    fit = _track_fit(sim)
    assert fit['interval_weight'][8] == 0 and np.all(np.delete(fit['interval_weight'], 8) > 0.5)
    # half a lobe away: the data of the interval have no maximum near the track (rm_own NaN)
    assert abs(fit['rm'][8] - 0.05) < 0.05 and not abs(fit['rm_own'][8] - 0.05) < 0.2
    assert not fit['contaminated'][8]


def test_track_follows_real_change():
    """A real, well measured RM change faster than the prior's typical rate is followed."""
    rng = np.random.default_rng(34)
    nt = 32
    rm = 0.4 * np.sin(np.linspace(0, 2 * np.pi, nt))  # up to ~0.4 rad/m^2 per hour
    sim = simulate(rng, 'linear', nt=nt, nbl=200, rm=rm, psi0=0.3, noise=0.05, freqs=HBA)
    plain = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=10.)
    fit = _track_fit(sim)
    assert np.all(fit['interval_weight'] > 0.5)
    assert np.all(np.abs(fit['rm'] - rm) < 5 * fit['rm_err'])
    np.testing.assert_allclose(fit['rm'], plain['rm'], atol=3 * np.max(plain['rm_err']))


def test_track_avoids_lobe_jumps_at_low_snr():
    """At low S/N per interval, single intervals of the plain fit jump to other maxima of the RM
    spectrum; the track does not, and a tighter prior lowers the scatter further."""
    rng = np.random.default_rng(35)
    nt = 40
    rm = np.full(nt, 0.1)
    sim = simulate(rng, 'linear', nt=nt, nbl=8, rm=rm, psi0=0.1, noise=1.0, freqs=HBA)
    plain = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=10.)
    fit = _track_fit(sim)
    tight = _track_fit(sim, rmrate=0.02)
    jumps_plain = np.sum(np.abs(plain['rm'] - rm) > 0.3)
    assert jumps_plain >= 2
    assert np.sum(np.abs(fit['rm'] - rm) > 0.3) == 0
    good = np.abs(plain['rm'] - rm) < 0.3
    assert np.std(tight['rm'] - rm) < 0.7 * np.std((plain['rm'] - rm)[good])


def test_track_high_snr_unchanged():
    """At high S/N the prior changes the solutions by much less than their uncertainties."""
    rng = np.random.default_rng(36)
    nt = 20
    rm = np.linspace(-0.1, 0.1, nt) + 0.02 * rng.normal(size=nt)
    sim = simulate(rng, 'linear', nt=nt, nbl=200, rm=rm, psi0=0.1, noise=0.02, freqs=HBA)
    plain = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=10.)
    fit = _track_fit(sim)
    assert np.all(np.abs(fit['rm'] - plain['rm']) < 0.3 * plain['rm_err'])


def test_track_fallback_when_all_intervals_contaminated():
    rng = np.random.default_rng(37)
    nt = 12
    sim = simulate(rng, 'linear', nt=nt, nbl=60, rm=np.full(nt, 0.2), psi0=0.1, noise=0.1, freqs=HBA)
    S = contaminate(rng, sim, range(nt), ratio=1.3)
    fit = _track_fit(sim, S)
    assert np.all(fit['fallback'])
    assert np.ptp(fit['rm']) < 1e-3 and abs(fit['rm'][0] - 0.2) < 0.05


def test_track_wide_rmsf_offset():
    """L band (wide RM resolution): an RM offset of 5 rad/m^2 with a slow drift is fitted as without the
    prior."""
    rng = np.random.default_rng(38)
    nt = 16
    rm = 5. + np.linspace(-1., 1., nt)
    sim = simulate(rng, 'linear', nt=nt, nf=32, nbl=100, rm=rm, psi0=0.5, noise=0.05)
    plain = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=10.)
    fit = _track_fit(sim)
    assert np.all(np.abs(fit['rm'] - rm) < 5 * fit['rm_err'])
    assert np.all(np.abs(fit['rm'] - plain['rm']) < plain['rm_err'])


def test_no_times_is_the_plain_fit():
    sim = simulate(np.random.default_rng(39), 'linear', nt=8, freqs=HBA, rm=np.full(8, 0.3))
    a = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=10.)
    b = fit_psi0_rm(sim['S'], sim['lam2'], sim['mpow'], sim['dpow'], sim['nvis'], rmmax=10., rmrate=0.3)
    c = _track_fit(sim, rmrate=0.)
    for other in (b, c):
        assert not other['track']
        for key in ('rm', 'rm_err', 'psi0', 'psi0_err', 'err_scale'):
            np.testing.assert_array_equal(a[key], other[key])


def test_track_in_fit_groups_summary_plots_and_report(tmp_path):
    """fit_groups with rmrate: frequency-split MSs share the track; leakage and the track diagnostics
    reach the summary, the log lines, the quality plot and the report."""
    pytest.importorskip("matplotlib")
    from submods.polalign_fit import align_and_write, fit_groups
    from submods.polalign_run import plot_quality, plot_solutions, summarise, track_messages
    from facetselfcal.report import _polalign_section, _polalign_settings_html
    rng = np.random.default_rng(40)
    nt = 16
    rm = np.linspace(-0.05, 0.05, nt)
    sim = simulate(rng, 'linear', nt=nt, nbl=60, rm=rm, psi0=0.2, noise=0.15, freqs=HBA)
    sim['S'] = contaminate(rng, sim, [4, 5])
    freqs = HBA
    times = 1e9 + 900. * np.arange(nt)
    edges = np.stack([times - 450., times + 450.], axis=1)
    files = [_save_sums(tmp_path / ('f%d.npz' % i), sim, slice(None), sl, times, freqs, edges)
             for i, sl in enumerate([slice(0, 24), slice(24, 48)])]
    for f in files:  # leakage terms: 1% leakage
        d = dict(np.load(f))
        d['ipow'] = np.ones_like(d['dpow'])
        d['lsum'] = 0.01 * np.ones_like(d['dpow']) * np.exp(0.3j)
        np.savez(f, **d)
    fits, groupfits = fit_groups(files, [0, 0], rmmax=10., rmrate=0.3)
    for fit in fits:
        assert fit['track'] and np.all(fit['contaminated'][[4, 5]])
        np.testing.assert_allclose(fit['leakage'], 0.01)
        assert np.all(np.abs(fit['rm'] - rm) < np.maximum(5 * fit['rm_err'], 0.02))
    plain, _ = fit_groups(files, [0, 0], rmmax=10.)
    assert not plain[0]['track'] and 'interval_weight' not in plain[0]
    h5 = [str(tmp_path / 'a.h5'), str(tmp_path / 'b.h5')]
    fits, gauge, _ = align_and_write(files, h5, rmmax=10., msgroup=[0, 0], rmrate=0.3)
    lines = track_messages('a.ms', files[0], fits[0])
    assert any('leakage' in line and '1.00%' in line for line in lines)
    assert any('2 of 16 intervals dominated' in line and '1.00-1.50 h' in line for line in lines)
    run = tmp_path / 'run'
    (run / 'polalign').mkdir(parents=True)
    names = ['a.ms', 'b.ms']
    out = summarise(names, fits, gauge, str(run / 'polalign' / 'polalign_selfcalcycle002.json'),
                    settings={'rmrate': 0.3, 'rmmax': 10.})
    entry = out['ms']['a.ms']
    assert entry['contaminated'][4] and entry['leakage'][0] == pytest.approx(0.01)
    assert entry['rmrate'] == 0.3 and entry['fallback'] is False and len(entry['contamination']) == nt
    for name, fit, f in zip(names, fits, files):
        plotdir = run / ('solution_plots_' + name)
        plotdir.mkdir()
        plot_solutions(f, fit, gauge, str(plotdir / 'polalign1_selfcalcycle002_nolosoto.png'))
        plot_quality(f, fit, str(plotdir / 'polalign1_selfcalcycle002_quality_nolosoto.png'), title=name)
    site = run / 'html_overview'
    site.mkdir()
    html = _polalign_section(run, site, names)
    assert 'leakage, contamination and interval weights' in html
    assert html.index('_selfcalcycle002_nolosoto.png') < html.index('_quality_nolosoto.png')
    assert 'random walk, 0.3 rad/m² per hour' in html and 'intervals left out and bridged' in html
    html = _polalign_settings_html({'rmrate': 0.0, 'reference': 'mean'}, 2, names)
    assert 'each interval on its own' in html
