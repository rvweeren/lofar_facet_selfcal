"""Tests for the treeMF summaries (facetselfcal/plotting/plot_treemf.py), the treeMF section of the HTML report
and the solution-plot series of the blink page (facetselfcal/report.py)."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from facetselfcal.plotting import plot_treemf  # noqa: E402
from facetselfcal.report import (  # noqa: E402
    _series_count_label, _series_cycle_label, _series_label, _solution_series, _solution_series_key,
    _treemf_section,
)

MS = "test.ms"
STATIONS = ["ST001", "RS106LBA", "RS205LBA", "DE601LBA", "UK608LBA"]
NTIME = 40
HISTORY = "\n".join([
    "CREATE by DP3_Python_treeMF", "step ddecal. in parset: ",
    "ddecal.antenna_averaging_factors=[[RS106LBA,RS205LBA]:4,[DE601LBA,UK608LBA,ST001]:1]",
    "ddecal.modeldatacolumns=[MODEL_DATA]", "ddecal.solint=8", "ddecal.solutions_per_direction=[4]",
    "ddecal.treemf.delaymax=70.0", "ddecal.treemf.dirs=[[1.0,0.5]]", "ddecal.treemf.model=tec+phase+delay",
    "ddecal.treemf.tecmax=4.0", "ddecal.treemf.tecprior=geometric", "ddecal.treemf.tecsig100=0.25",
    "ddecal.treemf.tiecore=True", "ddecal.uvlambdamin=5000", "msin.datacolumn=DATA", "steps=[ddecal]",
])


def write_h5(path, shift=0.0, ndir=1, seed=1):
    """A treeMF h5parm in the tec/phase/delay layout: the reference at zero, the international
    stations with the larger TEC, the last station unsolved in the first half."""
    rng = np.random.default_rng(seed)
    times = 5.0e9 + 8.0 * np.arange(NTIME)
    shape = (NTIME, len(STATIONS), ndir, 1)
    tec = np.zeros(shape)
    tec[:, 1:3] = 0.05 + 0.01 * rng.standard_normal((NTIME, 2, ndir, 1))
    tec[:, 3:] = 0.5 + shift + 0.01 * rng.standard_normal((NTIME, 2, ndir, 1))
    phase = 0.3 * rng.standard_normal(shape)
    phase[:, 0] = 0.0
    delay = 1e-9 * rng.standard_normal(shape)
    delay[:, 0] = 0.0
    weight = np.ones(shape)
    weight[:NTIME // 2 + 4, 4] = 0.0
    with h5py.File(path, "w") as f:
        for name, values in (("tec000", tec), ("phase000", phase), ("delay000", delay)):
            group = f.create_group("sol000/" + name)
            group["time"] = times
            group["ant"] = np.array(STATIONS, dtype="S")
            group["dir"] = np.array(["[Dir{:02d}]".format(d) for d in range(ndir)], dtype="S")
            val = group.create_dataset("val", data=values)
            val.attrs["AXES"] = b"time,ant,dir,freq"
            val.attrs["HISTORY000"] = HISTORY
            group.create_dataset("weight", data=weight)


class TreemfReport(unittest.TestCase):
    def setUp(self):
        self.run = Path(tempfile.mkdtemp())
        (self.run / "h5_solutions").mkdir()

    def tearDown(self):
        shutil.rmtree(self.run)

    def solve(self, name, **kwargs):
        h5file = str(self.run / "h5_solutions" / "{}_{}.h5".format(name, MS))
        write_h5(h5file, **kwargs)
        plot_treemf.plot_treemf_solutions(h5file, MS, name, str(self.run))
        return json.loads((self.run / "treemf" / "{}_{}.json".format(name, MS)).read_text())

    def test_summary(self):
        sky = self.solve("treemf0_skyselfcalcycle000", seed=1)
        cycle0 = self.solve("treemf0_selfcalcycle000", shift=0.1, seed=2)
        self.assertIsNone(sky["previous"])
        self.assertEqual(cycle0["previous"], "treemf0_skyselfcalcycle000")
        self.assertEqual(cycle0["reference"], "ST001")
        self.assertAlmostEqual(cycle0["time_step"], 8.0)
        self.assertEqual(cycle0["settings"]["treemf.model"], "tec+phase+delay")
        self.assertEqual(cycle0["settings"]["solint"], "8")
        self.assertEqual(cycle0["settings"]["msin.datacolumn"], "DATA")
        self.assertNotIn("treemf.dirs", cycle0["settings"])
        direction = cycle0["directions"][0]
        # the international stations moved by 0.1 TECU from the solve before, the Dutch ones did not
        self.assertAlmostEqual(direction["tec_change"]["international"], 1.4826 * 0.1, delta=0.03)
        self.assertLess(direction["tec_change"]["dutch"], 0.03)
        stations = {station["name"]: station for station in direction["stations"]}
        self.assertEqual(list(stations)[0], "ST001")
        self.assertEqual(stations["RS106LBA"]["group"], "remote")
        self.assertEqual(stations["UK608LBA"]["group"], "international")
        self.assertAlmostEqual(stations["UK608LBA"]["solved"], 0.4)
        self.assertAlmostEqual(stations["DE601LBA"]["tec"]["median_abs"], 0.6, delta=0.02)
        self.assertIn("delay", stations["DE601LBA"])

    def test_section(self):
        self.solve("treemf0_skyselfcalcycle000", seed=1)
        self.solve("treemf0_selfcalcycle000", shift=0.1, seed=2)
        self.solve("treemf0_selfcalcycle001", shift=0.1, seed=3)
        page = _treemf_section(self.run, self.run / "html_overview", [MS])
        self.assertEqual(page.count('class="tmf-card"'), 1)
        self.assertNotIn("Latest solve</th>", page)  # the overview table is for several solves or measurement sets
        for text in ("Key settings", "Key diagnostics", "Cycle 0 (sky model)", "3 solves", "reference ST001",
                     "4&times; for 2 stations", "≥ 5000 λ", "bound ±70 ns", "geometric prior (0.25 TECU at 100 km)",
                     "Diagnostics per station, cycle 1 (5 stations, 1 marked)"):
            self.assertIn(text, page)
        # the sky-model solve first, the latest cycle marked; one tab per plot, the solves as frames
        self.assertLess(page.index("Cycle 0 (sky model)</th>"), page.index("Cycle 0</th>"))
        self.assertEqual(page.count('class="tmf-latest"'), 1)
        self.assertEqual(page.count("data-blink-series-tab="), 4)  # overview, TEC, phase offset, delay
        series = json.loads(self._attribute(page, "data-blink-series"))
        self.assertEqual([label for label, _ in series["tec"]], ["Cycle 0 (sky model)", "Cycle 0", "Cycle 1"])
        self.assertIn("treemf0_selfcalcycle001_tec_nolosoto.png", series["tec"][-1][1])

    def test_blink_frames_share_axes_and_layout(self):
        names = ["treemf0_skyselfcalcycle000", "treemf0_selfcalcycle000"]
        figures = {}

        def capture(fig, path, *, dpi):
            ax = [ax for ax in fig.axes if ax.get_visible()]
            figures[Path(path).name] = (
                tuple(fig.get_size_inches() * dpi),
                [(a.get_position().bounds, a.get_xlim(), a.get_ylim()) for a in ax],
            )

        def plot_frame(solve, shift, time_shift, factor):
            path = str(self.run / "h5_solutions" / f"{solve}_{MS}.h5")
            write_h5(path, shift=shift)
            par = plot_treemf.read_treemf_parameters(path)
            tec = par["tec"]
            sidecar = dict(times=par["times"] + time_shift, ant=par["ant"], tec=tec, offset=par["offset"],
                           delay=par["delay"], weight=np.isfinite(tec), rm=tec * 0.1, slow_rm=tec * factor)
            if factor > 1:
                sidecar["kappa_factor"] = np.full(NTIME, factor)
            np.savez(path + ".fr.npz", **sidecar)
            return plot_treemf.plot_treemf_solutions(path, MS, solve, str(self.run))

        with patch.object(plot_treemf.plt.Figure, "savefig", capture):
            plot_frame(names[0], 0, 0, 0.05)
            original = figures.copy()
            figures.clear()
            written = plot_frame(names[1], 2, 8, 2)

        self.assertTrue(all(Path(path).name.startswith(names[1]) for path in written))
        for kind in ("overview", "tec", "rm"):
            first, second = [f"{solve}_{kind}_nolosoto.png" for solve in names]
            self.assertEqual(figures[first], figures[second])
            self.assertNotEqual(figures[first], original[first])
        _, rm_axes = figures[f"{names[0]}_rm_nolosoto.png"]
        self.assertLess(rm_axes[1][2][1], rm_axes[3][2][1])  # Dutch retain their own scale
        self.assertGreater(rm_axes[3][2][1], 5.0)  # include the slow RM curve

    def test_section_several_and_old_summaries(self):
        """Several solves get an overview table; a summary without settings and stations still shows."""
        self.solve("treemf0_selfcalcycle000", seed=1)
        self.solve("treemf2_selfcalcycle000", ndir=8, seed=2)
        old = self.run / "treemf" / "treemf0_selfcalcycle000_{}.json".format(MS)
        data = json.loads(old.read_text())
        for key in ("settings", "reference", "time_step", "previous", "tracker"):
            del data[key]
        for direction in data["directions"]:
            del direction["stations"]
        old.write_text(json.dumps(data))
        page = _treemf_section(self.run, self.run / "html_overview", [MS])
        self.assertEqual(page.count('class="tmf-card"'), 2)
        self.assertIn("Latest solve</th>", page)
        self.assertIn("lists no settings", page)
        self.assertIn("8 directions", page)
        self.assertIn("<optgroup", page)  # many plots: a select instead of tabs
        self.assertIn('href="#treemf-02" data-open-details', page)

    @staticmethod
    def _attribute(page, name):
        import html
        start = page.index(name + '="') + len(name) + 2
        return html.unescape(page[start:page.index('"', start)])


class SolutionSeries(unittest.TestCase):
    def test_sky_solve_joins_the_series(self):
        names = ["treemf0_skyselfcalcycle000dir[MODEL_DATA].png", "treemf0_selfcalcycle000dir[MODEL_DATA].png",
                 "treemf0_selfcalcycle001dir[MODEL_DATA].png", "merged_skyselfcalcycle000phasedirDir00_polXX.png",
                 "merged_selfcalcycle000phasedirDir00_polXX.png", "scalarphase1_selfcalcycle001phase.png"]
        entries = [(Path(name), name.split("selfcalcycle")[1][:3]) for name in names]
        series = _solution_series(entries)
        key = "treemf0_selfcalcycle*dir[MODEL_DATA].png"
        self.assertEqual(_solution_series_key(names[0]), key)
        self.assertEqual([(cycle, sky, path.name) for cycle, sky, path in series[key]],
                         [("000", True, names[0]), ("000", False, names[1]), ("001", False, names[2])])
        self.assertEqual(_series_count_label(series[key]), "sky model + 2 cycles")
        self.assertEqual(_series_count_label(series["merged_selfcalcycle*phasedirDir00_polXX.png"]),
                         "sky model + 1 cycle")
        self.assertNotIn("scalarphase1_selfcalcycle*phase.png", series)  # one solve only
        self.assertEqual(_series_cycle_label("000", True), "Cycle 0 (sky model)")
        self.assertEqual(_series_cycle_label("001"), "Cycle 1")

    def test_treemf_plot_labels(self):
        self.assertEqual(_series_label("treemf0_selfcalcycle*_tec_nolosoto.png"), "TEC per station")
        self.assertEqual(_series_label("treemf0_selfcalcycle*_dirDir03_rm_nolosoto.png"),
                         "rotation measure per station · Dir03")


if __name__ == "__main__":
    unittest.main()
