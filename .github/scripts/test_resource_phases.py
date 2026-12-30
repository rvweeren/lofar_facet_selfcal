"""Tests for the resource-monitor phases, step labels and phase coverage of the HTML report."""

import ast
import csv
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from facetselfcal.monitor import ResourceMonitor  # noqa: E402
from facetselfcal import report  # noqa: E402
from facetselfcal.report_support import read_phase_events  # noqa: E402
from facetselfcal.resource_chart import (  # noqa: E402
    GAP_WIDTH_PX,
    _BrokenTimeAxis,
    describe_command,
    downsample_resource_samples,
    dp3_workflow_step_kinds,
    find_resource_gaps,
    generate_resource_svg,
    phase_coverage,
    phase_intervals_from_events,
)


class DescribeCommandTests(unittest.TestCase):
    def test_labels(self):
        cases = {
            "DP3 msin=a.ms msout=. msin.datacolumn=CORRECTED_DATA msout.datacolumn=DATA steps=[]":
                "DP3 copy column",
            "DP3 numthreads=24 msin=a.ms msout=. steps=[beam] beam.type=applybeam":
                "DP3 applybeam",
            "DP3 msin=a steps=[av,ps] av.type=averager ps.type=phaseshifter":
                "DP3 averager + phaseshifter",
            "python /x/submods/treemf/DP3_Python_treeMF.py msin=a steps=[ddecal] ddecal.type=ddecal":
                "treeMF ddecal",
            "wsclean -predict -name img a.ms": "WSClean predict",
            "wsclean -size 100 100 -name img a.ms": "WSClean imaging",
            "losoto h5_solutions/x.h5 losoto_parsets/losoto_plotfastphase.parset":
                "LoSoTo losoto_plotfastphase",
            "taql 'update a.ms set FLAG=False'": "TaQL",
            "python /x/submods/BLsmooth.py -r -s 0.1 a.ms": "python BLsmooth",
            'python3 -c "import time; time.sleep(1)"': "python (inline code)",
            "python -m losoto.something x": "python -m losoto.something",
            "": "",
        }
        for command, label in cases.items():
            with self.subTest(command=command):
                self.assertEqual(describe_command(command), label)


class WorkflowStepKindTests(unittest.TestCase):
    def test_python_solve_steps(self):
        cases = {
            "DP3 msin=a.ms msout= steps=[pa] pa.type=PythonDPPP pa.python.module=polalign "
            "pa.python.class=PolAlign pa.h5parm=x.h5": ["solve"],
            "DP3 msin=a.ms msout= steps=[pa,xf] pa.type=PythonDPPP pa.python.class=ParAng "
            "xf.type=PythonDPPP xf.python.module=xfsolve xf.python.class=XfSolve": ["solve"],
            "DP3 msin=a.ms msout= steps=[bl] bl.type=PythonDPPP bl.python.class=BlCal "
            "bl.mode=solve": ["solve"],
            "DP3 msin=a.ms msout=. steps=[bl] bl.type=PythonDPPP bl.python.class=BlCal "
            "bl.mode=apply": ["apply"],
            "DP3 msin=a.ms msout=. steps=[ddecal,closurechi2] ddecal.type=ddecal "
            "closurechi2.type=PythonDPPP closurechi2.python.class=ClosureChi2": ["solve"],
            "DP3 msin=a.ms msout=. steps=[p] p.type=PythonDPPP p.python.class=PolConv": [],
            "python /x/submods/treemf/DP3_Python_treeMF.py msin=a steps=[ddecal] "
            "ddecal.type=ddecal": ["solve"],
        }
        for command, kinds in cases.items():
            with self.subTest(command=command):
                self.assertEqual(dp3_workflow_step_kinds(command), kinds)

    def test_python_solver_named_on_step(self):
        from datetime import datetime
        from facetselfcal.report import _dp3_workflow_step_record
        now = datetime(2026, 1, 1)
        xf = ("DP3 msin=a.ms msout= steps=[pa,xf] pa.type=PythonDPPP pa.python.class=ParAng "
              "xf.type=PythonDPPP xf.python.class=XfSolve")
        self.assertEqual(_dp3_workflow_step_record("solve", xf, now, ".")["solver"], "xfsolve")
        ddecal = "DP3 msin=a.ms msout=. steps=[ddecal] ddecal.type=ddecal"
        self.assertNotIn("solver", _dp3_workflow_step_record("solve", ddecal, now, "."))


def _event(epoch, phase, event, cycle=0, detail=""):
    return {"epoch": epoch, "cycle": cycle, "phase": phase, "event": event, "detail": detail}


class PhaseIntervalTests(unittest.TestCase):
    def test_step_details_in_interval(self):
        events = [
            _event(0, "prepare", "start", detail="Beam correction (MS 1/2)"),
            _event(1, "prepare", "step", detail="DP3 applybeam"),
            _event(2, "prepare", "step", detail="DP3 applybeam"),
            _event(3, "prepare", "step", detail="LoSoTo losotobeam"),
            _event(4, "prepare", "end"),
        ]
        intervals = phase_intervals_from_events(events)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(
            intervals[0]["detail"], "Beam correction (MS 1/2), DP3 applybeam, LoSoTo losotobeam"
        )
        svg = generate_resource_svg(
            [{"epoch": 0, "cycle": 0, "tree_cpu_pct": 10.0, "tree_rss_gib": 1.0},
             {"epoch": 4, "cycle": 0, "tree_cpu_pct": 10.0, "tree_rss_gib": 1.0}],
            intervals,
        )
        self.assertIn("Preparation: Beam correction (MS 1/2), DP3 applybeam", svg)

    def test_many_details_are_shortened(self):
        events = [_event(0, "analysis", "start")]
        events += [_event(1 + index, "analysis", "step", detail="step {}".format(index)) for index in range(7)]
        events.append(_event(10, "analysis", "end"))
        detail = phase_intervals_from_events(events)[0]["detail"]
        self.assertTrue(detail.endswith("+3 more"), detail)

    def test_interval_without_detail(self):
        events = [_event(0, "imaging", "start"), _event(5, "imaging", "end")]
        self.assertNotIn("detail", phase_intervals_from_events(events)[0])


class PhaseCoverageTests(unittest.TestCase):
    def test_coverage_and_restart_pause(self):
        samples = [{"epoch": float(epoch)} for epoch in range(0, 301, 15)]
        # a restart after a 2 h pause: the pause is not run time
        samples += [{"epoch": 7500.0 + epoch} for epoch in range(0, 151, 15)]
        intervals = [{"phase": "imaging", "start_epoch": 0.0, "end_epoch": 120.0},
                     {"phase": "solve", "start_epoch": 7500.0, "end_epoch": 7650.0}]
        coverage = phase_coverage(samples, intervals)
        self.assertAlmostEqual(coverage["run_seconds"], 450.0)
        self.assertAlmostEqual(coverage["labelled_seconds"], 270.0)
        self.assertEqual(coverage["stretches"], [(120.0, 300.0)])

    def test_too_few_samples(self):
        self.assertIsNone(phase_coverage([{"epoch": 0.0}], []))


def _gap_samples():
    """Two stretches of 15 s samples with a 2-day stop between them (cycles 0 and 1)."""
    first = [{"epoch": float(epoch), "cycle": 0, "tree_cpu_pct": 50.0, "tree_rss_gib": 2.0}
             for epoch in range(0, 3601, 15)]
    restart = 3600.0 + 2 * 86400.0
    second = [{"epoch": restart + epoch, "cycle": 1, "tree_cpu_pct": 80.0, "tree_rss_gib": 3.0}
              for epoch in range(0, 3601, 15)]
    return first + second, restart


class TimeAxisGapTests(unittest.TestCase):
    def test_gap_found(self):
        samples, restart = _gap_samples()
        self.assertEqual(find_resource_gaps(samples), [(3600.0, restart)])

    def test_short_pause_is_not_a_gap(self):
        samples = [{"epoch": float(epoch)} for epoch in range(0, 3601, 15)]
        samples += [{"epoch": 3600.0 + 300.0 + epoch} for epoch in range(0, 3601, 15)]
        self.assertEqual(find_resource_gaps(samples), [])

    def test_broken_axis(self):
        axis = _BrokenTimeAxis(0.0, 1000.0, [(400.0, 900.0)], 100.0, 500.0)
        self.assertAlmostEqual(axis.x(0.0), 100.0)
        self.assertAlmostEqual(axis.x(1000.0), 600.0)
        # 500 s of data on 500 - GAP_WIDTH_PX pixels; the gap takes GAP_WIDTH_PX
        scale = (500.0 - GAP_WIDTH_PX) / 500.0
        self.assertAlmostEqual(axis.x(400.0), 100.0 + 400.0 * scale)
        self.assertAlmostEqual(axis.x(900.0), 100.0 + 400.0 * scale + GAP_WIDTH_PX)
        self.assertIsNone(axis.epoch(100.0 + 400.0 * scale + GAP_WIDTH_PX / 2))
        self.assertAlmostEqual(axis.epoch(axis.x(950.0)), 950.0)
        self.assertEqual(axis.segments(), [(0.0, 400.0), (900.0, 1000.0)])

    def test_svg_breaks_curves_and_bars(self):
        samples, restart = _gap_samples()
        intervals = [{"phase": "imaging", "cycle": 0, "start_epoch": 0.0, "end_epoch": restart + 100.0}]
        svg = generate_resource_svg(samples, intervals)
        self.assertIn("No resource samples for 2.0d", svg)
        # CPU and RAM curves in two pieces each, the imaging bar in two pieces
        self.assertEqual(svg.count("<polyline"), 4)
        self.assertEqual(svg.count('fill="#2563EB"><title>'), 2)

    def test_downsampled_chart_with_gaps_of_all_samples(self):
        samples, restart = _gap_samples()
        reduced = downsample_resource_samples(samples, 40)
        self.assertIn(3600.0, [s["epoch"] for s in reduced])
        self.assertIn(restart, [s["epoch"] for s in reduced])
        svg = generate_resource_svg(reduced, None, find_resource_gaps(samples))
        self.assertEqual(svg.count("<polyline"), 4)


class PhaseMarkingTests(unittest.TestCase):
    """The phase marks in main.py, read from the source (importing it needs casacore)."""

    @classmethod
    def setUpClass(cls):
        source = (Path(__file__).resolve().parents[2] / "facetselfcal" / "main.py").read_text()
        cls.functions = {node.name: node for node in ast.walk(ast.parse(source))
                         if isinstance(node, ast.FunctionDef)}

    def test_decorated_functions(self):
        marked = {}
        for name, node in self.functions.items():
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call) and \
                        getattr(decorator.func, "id", None) == "_track_resource_phase":
                    marked[name] = decorator.args[0].value
        self.assertEqual(marked.get("calibrateandapplycal"), "solutions")
        self.assertEqual([name for name in marked if name.startswith("polalign")], [])

    def test_polalign_commands(self):
        phases = {}
        for block in ast.walk(self.functions["polalign_solve"]):
            if not isinstance(block, ast.With):
                continue
            call = block.items[0].context_expr
            if getattr(getattr(call, "func", None), "id", None) != "resource_phase":
                continue
            for node in ast.walk(block):
                if isinstance(node, ast.Call) and str(getattr(node.func, "id", "")).endswith("_command"):
                    phases[node.func.id] = call.args[0].value
        self.assertEqual(phases, {"polalign_model_imaging_command": "imaging",
                                  "polalign_predict_command": "predict",
                                  "polalign_solve_command": "solve"})


class ChartDrawingTests(unittest.TestCase):
    def setUp(self):
        self.samples = [{"epoch": 600.0 * index, "cycle": index // 5, "tree_cpu_pct": 10.0,
                         "tree_rss_gib": 1.0} for index in range(1000)]

    def test_short_phases_in_a_long_run(self):
        intervals = [{"phase": "imaging", "cycle": 0, "start_epoch": 0.0, "end_epoch": 90000.0},
                     {"phase": "predict", "cycle": 0, "start_epoch": 90000.0, "end_epoch": 90120.0},
                     {"phase": "report", "cycle": 0, "start_epoch": 90120.0, "end_epoch": 90125.0}]
        svg = generate_resource_svg(self.samples, intervals)
        # two minutes are far below a pixel but keep a bar; a phase without a bar has no row
        self.assertIn(">Predict<", svg)
        self.assertIn("Cycle 0 - Predict (2.0m)", svg)
        self.assertNotIn(">Report<", svg)

    def test_cycle_labels_do_not_overlap(self):
        svg = generate_resource_svg(self.samples, None)
        self.assertGreater(svg.count(">Cycle "), 5)
        self.assertLess(svg.count(">Cycle "), 20)

    def test_svg_height(self):
        self.assertNotIn('height="auto"', generate_resource_svg(self.samples, None))


class WorkflowLogTests(unittest.TestCase):
    """Workflow steps of the report, from the execution markers in the log."""

    def scan(self, events):
        lines, minute = [], 0

        def add(message):
            lines.append("INFO:01/02/2026 {:02d}:{:02d}:00 ---- {}".format(minute // 60, minute % 60, message))

        for number, event in enumerate(events):
            if isinstance(event, int):
                add("Starting self-calibration cycle {}".format(event))
                continue
            if len(event) == 2:  # a command of a version without markers for it
                add(event[0])
                minute += event[1]
                continue
            command, minutes, returncode = event
            marker = {"id": "step{}".format(number), "command": command}
            add("FACETSELFCAL_DP3_STEP_START " + json.dumps(marker))
            minute += minutes
            if returncode is not None:
                add("FACETSELFCAL_DP3_STEP_END " + json.dumps({"id": marker["id"], "returncode": returncode}))
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "logs").mkdir()
            (Path(directory) / "logs" / "selfcal.log").write_text("\n".join(lines) + "\n")
            return report._scan_logs(Path(directory))

    @staticmethod
    def steps(details):
        return [(step["kind"], step.get("solver"), step.get("runs"), step["duration"], step["outcome"])
                for step in details if step["kind"] in ("imaging", "predict")]

    def test_image_after_the_last_cycle(self):
        def events(number):
            command = "wsclean -name fits_images/im_12_{:03d} a.ms".format(number)
            return [("WSCLEAN IMAGING: " + command, 0), (command, 10, 0),
                    ("fits_images/im_12_{:03d}-MFS-image.fits RMS noise: 1e-05".format(number), 1)]

        scanned = self.scan([6, *events(6), 7, *events(7), ("DP3 solve: DP3 msin=a.ms msout=. ddecal.type=ddecal", 5),
                             *events(8)])
        self.assertEqual([(c["cycle"], bool(c.get("after_last_cycle")), c["duration_str"]) for c in scanned["cycle_timeline"]],
                         [("006", False, report._format_duration(660)), ("007", False, report._format_duration(960)),
                          ("008", True, report._format_duration(600))])
        self.assertEqual([m["cycle"] for m in scanned["image_metrics"]], ["006", "007", "008"])
        # a run continued later with --start=8 --stop=12: 008 becomes a normal cycle, and 012 is the last image
        first = [6, *events(6), 7, *events(7), *events(8)]
        restart = [("facetselfcal -i img --start=8 --stop=12 a.ms", 1)]
        cycles = [event for k in range(8, 12) for event in (k, *events(k))]
        later = self.scan([*first, *restart, *cycles, *events(12)])["cycle_timeline"]
        self.assertEqual([(c["cycle"], bool(c.get("after_last_cycle"))) for c in later],
                         [(str(k).zfill(3), k == 12) for k in range(6, 13)])
        self.assertEqual(later[1]["duration_str"], report._format_duration(660))  # cycle 7 did not get longer
        # also before the new cycle 8 has started, the image of the earlier run is no longer listed
        waiting = self.scan([*first, *restart])["cycle_timeline"]
        started = report._log_timestamp_epoch(waiting[-1]["start_str"]) + 3600
        self.assertEqual([c["cycle"] for c in report._filter_restart_cycle_timeline(waiting, started, 8)], ["006", "007"])

    def test_wsclean_runs(self):
        scanned = self.scan([
            ("wsclean -name cal a.ms", 3, 0), 0,
            ("wsclean -name img_000 a.ms", 30, 0),
            ("wsclean -predict -name i0 a.ms", 5, 0),
            ("wsclean -predict -name i1 a.ms", 7, 1),
            ("wsclean -predict -name polalign/model a.ms", 2, 0),
            1, ("wsclean -name img_001 a.ms", 10, None),
        ])
        duration = report._format_duration
        # WSClean before the first cycle belongs to the setup
        self.assertEqual(self.steps(scanned["setup_step_details"]),
                         [("imaging", None, 1, duration(180), "completed")])
        first, second = scanned["cycle_timeline"]
        self.assertEqual(self.steps(first["step_details"]), [
            ("imaging", None, 1, duration(1800), "completed"),
            ("predict", None, 2, duration(720), "failed"),
            ("predict", "polalign", 1, duration(120), "completed"),
        ])
        self.assertEqual(second["step_details"][0]["outcome"], "in-progress")
        panel = report._workflow_steps_html(first["step_details"])
        self.assertIn("(2 runs)", panel)
        self.assertIn("4 steps", report._workflow_steps_summary(first["step_details"]))

    def test_solve_without_marker_ends_at_the_next_wsclean_run(self):
        solve = ("DP3 msin={}.ms msout= steps=[pa] pa.type=PythonDPPP pa.python.module=polalign "
                 "pa.python.class=PolAlign pa.h5parm=x.h5")
        predict = "wsclean -predict -name polalign/model {}.ms"
        scanned = self.scan([0, (predict.format("a"), 5, 0), (solve.format("a"), 9), (predict.format("b"), 4, 0),
                             (solve.format("b"), 6), 1])
        solves = [step for step in scanned["cycle_timeline"][0]["step_details"] if step["kind"] == "solve"]
        self.assertEqual([step["duration"] for step in solves],
                         [report._format_duration(540), report._format_duration(360)])

    def test_working_copy_is_the_same_ms(self):
        steps = [{"ms_key": "/data/a.ms"}, {"ms_key": "/run/a.ms"}, {"ms_key": "/data/b.ms"}, {"ms_key": None}]
        report._merge_working_copy_keys(steps, Path("/run"))
        self.assertEqual([step["ms_key"] for step in steps], ["/run/a.ms", "/run/a.ms", "/data/b.ms", None])


class PerMsSettingTests(unittest.TestCase):
    def test_collapse(self):
        self.assertEqual(report._collapse_per_ms([[4, 4], [4, 4]]), 4)
        self.assertEqual(report._collapse_per_ms("32sec"), "32sec")
        value = report._collapse_per_ms([[2, 1], [23, 4]])
        self.assertEqual(value, "1–23")
        self.assertEqual(value.detail, "per measurement set: 2, 1, 23, 4")
        self.assertEqual(report._first_solve_cycle([3, 2]), 2)

    def test_cycle_config(self):
        config = {"soltype_list": ["scalarphase", "complexgain"], "soltypecycles_list": [[0, 0], [3, 3]],
                  "solint_list": [[1, 2], [60, 60]], "smoothnessconstraint_list": [[5.0, 5.0], [10.0, 10.0]]}
        self.assertEqual(len(report._get_cycle_config(config, 0)["soltype"]), 1)
        self.assertEqual(report._get_cycle_config(config, 3)["solint"], ["1–2", 60])
        cards = report._solve_chain_html(config, True, 5)
        self.assertIn("solint 1–2", cards)
        self.assertIn('title="solint per measurement set: 1, 2"', cards)
        self.assertIn("from cycle 3", cards)

    def test_settings_that_change_during_the_run(self):
        first = {"soltype_list": ["scalarphase", "complexgain"], "soltypecycles_list": [0, 2],
                 "solint_list": ["16s", "1min"], "nchan_list": ["2.3MHz", "7.0MHz"], "smoothnessconstraint_list": [0.0, 0.0]}
        last = dict(first, solint_list=[["32s"], ["2min"]], nchan_list=[[1], [1]], smoothnessconstraint_list=[[30.0], [30.0]])
        timeline = [{"cycle": str(k).zfill(3), "config": last if k > 5 else first} for k in range(8)]
        cards = report._solve_chain_html(last, True, 7, timeline)
        self.assertIn("no smoothness constraint, smoothness 30 MHz from cycle 6", cards)
        self.assertIn("nchan 2.3MHz, 1 from cycle 6", cards)
        self.assertIn("solint 1 min, 2 min from cycle 6", cards)
        self.assertNotIn("from cycle 6", report._solve_chain_html(first, True, 5, timeline[:6]))


class DataBandTests(unittest.TestCase):
    @staticmethod
    def record(start, end, channels):
        return {"Start frequency (MHz)": start, "End frequency (MHz)": end, "Number of channels": channels}

    def test_band_groups(self):
        groups = report._band_groups([
            self.record(900, 1670, 215), self.record(880, 1650, 223), self.record(2000, 2800, 100)])
        self.assertEqual([len(group["records"]) for group in groups], [2, 1])

    def test_bands_of_a_telescope(self):
        uhf, lband = self.record(580, 1010, 100), self.record(890, 1670, 100)
        self.assertEqual(report._telescope_band_text("MeerKAT", [lband]), "L-band")
        both = report._telescope_band_text("MeerKAT", [lband, uhf])
        self.assertTrue(both.startswith("UHF") and both.endswith("L-band"), both)


class ReportTextTests(unittest.TestCase):
    def test_texts(self):
        self.assertEqual(report._ateam_source_text({"source": "VirA", "distance": "16.8 deg"}), "VirA (16.8 deg)")
        self.assertEqual(report._page_title({"imagename": "fits_images/target_"}, Path("/run")), "target")
        self.assertEqual(report._page_title({}, Path("/run")), "run")
        self.assertEqual(report._strip_ms_processing_suffixes("a.ms.regularised.copy"), "a.ms")


class PhaseLogTests(unittest.TestCase):
    def test_old_log_is_upgraded_on_append(self):
        with tempfile.TemporaryDirectory() as directory:
            log_dir = Path(directory) / "logs"
            log_dir.mkdir()
            path = log_dir / "resource_phases.csv"
            now = time.time()
            path.write_text(
                "timestamp,epoch,cycle,phase,event\n"
                "2026-01-01 00:00:00,{:.2f},0,imaging,start\n"
                "2026-01-01 00:00:10,{:.2f},0,imaging,end\n".format(now - 20, now - 10),
                encoding="utf-8",
            )
            monitor = ResourceMonitor(log_dir=str(log_dir), start_cycle=1)
            monitor._setup_phase_file()
            try:
                monitor.set_cycle(1)
                monitor.set_phase("analysis")
                token = monitor.push_step("Direction finding (error maps)")
                monitor.pop_step(token)
                monitor.set_phase(None)
            finally:
                monitor._phase_file.close()
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ResourceMonitor.PHASE_CSV_HEADER)
            events = read_phase_events(path)
            self.assertEqual([event["event"] for event in events], ["start", "end", "start", "step", "end"])
            self.assertEqual(events[3]["detail"], "Direction finding (error maps)")
            intervals = phase_intervals_from_events(events)
            self.assertEqual(intervals[-1]["detail"], "Direction finding (error maps)")

    def test_steps_from_other_process_are_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = ResourceMonitor(log_dir=str(Path(directory) / "logs"))
            monitor._owner_pid = os.getpid() + 1
            self.assertIsNone(monitor.push_step("DP3 applybeam"))

    def test_current_activity(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = ResourceMonitor(log_dir=str(Path(directory) / "logs"))
            monitor.set_phase("solutions")
            token = monitor.push_step("Merge solutions")
            label, step, started = monitor.current_activity()
            self.assertEqual((label, step), ("Solutions", "Merge solutions"))
            self.assertIsNotNone(started)
            monitor.pop_step(token)
            self.assertEqual(monitor.current_activity()[1], None)


if __name__ == "__main__":
    unittest.main()
