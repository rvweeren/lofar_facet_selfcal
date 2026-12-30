"""Generate a browsable, offline HTML report from a facetselfcal run directory."""

import argparse
import ast
import html
import json
import math
import os
import re
import shlex
import shutil
from collections import defaultdict, deque
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from .report_support import (
    DerivedDataCache,
    atomic_write_text,
    read_phase_events,
    read_resource_samples,
    report_context,
    report_warning,
    stage_page,
)
from .resource_chart import (
    COMMAND_MARKER,
    DEFAULT_RESOURCE_SAMPLE_COUNT,
    DP3_EXECUTION_END_MARKER,
    DP3_EXECUTION_START_MARKER,
    RESOURCE_PHASE_STYLES,
    RESOURCE_RAM_COLOR,
    clip_phase_intervals_to_window,
    dp3_command_phases,
    dp3_workflow_step_kinds,
    generate_resource_svg,
    phase_coverage,
    phase_intervals_from_events,
    resource_chart_browser_js,
    resource_chart_data_json,
    downsample_resource_samples,
    find_resource_gaps,
    wsclean_workflow_step_kind,
)

_FULL_RESOURCE_CHART_POINT_LIMIT = 300


# Navigation order. Pages in _OPTIONAL_PAGES are shown only when the run
# uses the matching mode (see _optional_pages).
_PAGE_NAMES = {
    "index.html": "Overview",
    "imaging.html": "Imaging",
    "extraction.html": "Extraction",
    "directions.html": "Directions",
    "calibration.html": "Calibration solutions",
    "solutions.html": "Solution intervals",
    "bandpass.html": "Bandpass",
    "polarisation.html": "Polarisation",
    "datasets.html": "Measurement sets",
    "run-details.html": "Run details",
}
_OPTIONAL_PAGES = frozenset({
    "extraction.html", "directions.html", "bandpass.html", "polarisation.html", "solutions.html",
})

_MS_METADATA_FIELDS = (
    ("Telescope", ("Telescope",)),
    ("VLA configuration", ("VLA configuration",)),
    ("Integration time (s)", ("Integration time [s]",)),
    ("Observation duration (hr)", ("Observation duration [hr]",)),
    ("Number of channels", ("Number of channels",)),
    ("Bandwidth (MHz)", ("Bandwidth [MHz]",)),
    ("Channel width (kHz)", ("Channel width [kHz]",)),
    ("Start frequency (MHz)", ("Start frequnecy [MHz]", "Start frequency [MHz]")),
    ("End frequency (MHz)", ("End frequency [MHz]",)),
)

_IMAGE_METRIC_FIELDS = (
    ("max_image", "Max image"),
    ("min_image", "Min image"),
    ("rms_noise", "RMS noise"),
    ("dynamic_range", "Max / |Min|"),
)
_JY_IMAGE_METRICS = frozenset(("max_image", "min_image", "rms_noise"))
_CYCLE_IMAGE_METRIC_FIELDS = (
    ("rms_noise", "RMS noise"),
    ("dynamic_range", "Max / |Min|"),
)

# selfcal.log line with the suggested WSClean -dd-psf-grid size of a cycle; must match
# DDPSFGRID_SUGGESTION_MARKER and the message in update_ddpsfgrid (submods/imaging_params.py)
DDPSFGRID_SUGGESTION_MARKER = "dd-psf-grid suggestion:"
_DDPSFGRID_SUGGESTION_RE = re.compile(
    r"^dd-psf-grid suggestion:\s*cycle (\d+), used (\d+), suggested (\d+)"
)
# selfcal.log line with how deep WSClean cleaned the image of a cycle; must match
# NITER_CHECK_MARKER and the message in niter_check (submods/auto_niter.py)
NITER_CHECK_MARKER = "niter check:"
_NITER_CHECK_RE = re.compile(
    r"^niter check:\s*cycle (\d+), used (\d+), iterations (\d+|-), reason ([a-z -]+), "
    r"ratio ([0-9.]+|-), suggested (\d+|-)(?:, next (\d+|-))?(, reset)?"
)
# per-cycle diagnostics written by submods/auto_niter.py
AUTO_NITER_STATE = "misc/auto_niter.json"
AUTO_NITER_LOG_DIR = "misc/wsclean_logs"

_CSS = r"""
:root {
  color-scheme: light;
  --paper: #f8fafc;
  --surface: #ffffff;
  --surface-alt: #f1f5f9;
  --ink: #0f172a;
  --ink-secondary: #334155;
  --muted: #64748b;
  --line: #e2e8f0;
  --line-light: #f1f5f9;
  --teal: #0d9488;
  --teal-dark: #0f766e;
  --teal-deep: #134e4a;
  --teal-light: #f0fdfa;
  --teal-border: #99f6e4;
  --blue: #0284c7;
  --blue-pale: #f0f9ff;
  --blue-border: #bae6fd;
  --amber: #b45309;
  --amber-pale: #fffbeb;
  --amber-border: #fde68a;
  --red: #b91c1c;
  --red-pale: #fef2f2;
  --red-border: #fecaca;
  --green: #15803d;
  --green-pale: #f0fdf4;
  --green-border: #bbf7d0;
  /* RESOURCE_PHASE_COLORS */
  --workflow-imaging-pale: #EFF6FF;
  --workflow-imaging-ink: #1D4ED8;
  --workflow-predict-pale: #F1F3FE;
  --workflow-predict-ink: #4655A0;
  --workflow-solve-pale: #F0FDFA;
  --workflow-solve-ink: #115E59;
  --workflow-applycal-pale: #F0FAF7;
  --workflow-applycal-ink: #276658;
  --workflow-average-pale: #FFF0FA;
  --workflow-average-ink: #8A2E72;
  --workflow-phaseup-pale: #FFF5F5;
  --workflow-phaseup-ink: #7A4242;
  --workflow-phaseshift-pale: #F5F3FF;
  --workflow-phaseshift-ink: #5B21B6;
  --workflow-filter-pale: #F1F5F9;
  --workflow-filter-ink: #334155;
  --workflow-aoflagger-pale: #FFF1F2;
  --workflow-aoflagger-ink: #9F1239;
  --code: #f1f5f9;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  color: var(--ink);
  background: var(--paper);
  font: 14px/1.6 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
a { color: var(--teal-dark); text-underline-offset: 3px; }
a:hover { color: var(--teal-deep); }
.site-header { background: var(--teal-deep); color: #f8fafc; border-bottom: 1px solid #115e59; }
.masthead, nav, main, footer { width: min(1320px, calc(100% - 40px)); margin: 0 auto; }
.masthead { padding: 22px 0 18px; display: flex; justify-content: space-between; align-items: center; gap: 20px; }
.masthead-text { min-width: 0; flex: 1 1 auto; }
.masthead-telescopes { flex: 0 1 auto; display: flex; gap: 10px; margin: 0; min-width: 0; }
.telescope-photo { display: flex; flex-direction: column; align-items: flex-end; min-width: 0; }
.telescope-photo img { display: block; height: 104px; width: auto; max-width: 100%; aspect-ratio: 480 / 274; object-fit: cover; border-radius: 6px; border: 1px solid #2dd4bf55; box-shadow: 0 2px 10px #0003; }
.telescope-credit { margin-top: 4px; color: #99f6e4; font-size: 10px; line-height: 1.3; text-align: right; }
.telescope-credit a { color: inherit; }
.masthead-telescopes.compact { flex-wrap: wrap; justify-content: flex-end; }
.masthead-telescopes.compact .telescope-photo img { height: 72px; }
.eyebrow { margin: 0 0 6px; color: #5eead4; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; }
h1, h2, h3 { line-height: 1.25; color: var(--ink); }
h1 { margin: 0; font-size: 28px; font-weight: 700; color: #ffffff; }
.header-subtitle { max-width: 900px; margin: 8px 0 0; color: #ccfbf1; font-size: 13px; overflow-wrap: anywhere; }
nav { display: flex; gap: 4px; overflow-x: auto; border-top: 1px solid #115e59; }
nav a { flex: 0 0 auto; padding: 11px 16px; color: #ccfbf1; text-decoration: none; font-size: 13px; font-weight: 600; border-bottom: 3px solid transparent; }
nav a[aria-current="page"] { color: #ffffff; background: #115e59; border-bottom-color: #5eead4; }
nav a:hover { color: #ffffff; background: #166e66; }
main { padding: 26px 0 58px; }
.page-intro { margin: 0 0 20px; color: var(--muted); max-width: 960px; font-size: 14px; }
.page-intro strong { color: var(--ink); }
h2 { margin: 0; font-size: 20px; font-weight: 700; }
h3 { margin: 0 0 10px; font-size: 15px; font-weight: 600; color: var(--ink-secondary); }
section { margin: 26px 0 0; }
.section-heading { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; border-bottom: 1px solid var(--line); padding-bottom: 8px; margin-bottom: 14px; }
.section-heading p { margin: 0; color: var(--muted); font-size: 13px; }
.statusline { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-top: 14px; }
.status { display: inline-block; border-radius: 4px; padding: 4px 10px; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; }
.status-completed { color: #166534; background: var(--green-pale); border: 1px solid var(--green-border); }
.status-running { color: #075985; background: var(--blue-pale); border: 1px solid var(--blue-border); }
.status-failed { color: #991b1b; background: var(--red-pale); border: 1px solid var(--red-border); }
.status-interrupted, .status-stopped, .status-unknown { color: #92400e; background: var(--amber-pale); border: 1px solid var(--amber-border); }
.status-detail { color: var(--ink-secondary); font-size: 13px; }
.status-live-frame { display: block; flex: 1 1 320px; min-width: 0; height: 28px; border: 0; background: transparent; }
/* live styling of a running facetselfcal: report.js sets html.run-live while the resource
   monitor's live pages are rewritten (heartbeat), so a killed run does not look active */
.status-pulse { display: inline-block; position: relative; width: 7px; height: 7px; margin-right: 7px; border-radius: 50%; background: #94a3b8; vertical-align: 1px; }
.status-pulse::after { content: ""; position: absolute; inset: -3px; border-radius: 50%; background: #7dd3fc; z-index: -1; opacity: 0; }
html.run-live .status-pulse { background: #0284c7; }
html.run-live .status-pulse::after { animation: live-dot-pulse 1.6s ease-out infinite; }
html.run-live .status-running { animation: live-badge-breathe 2.6s ease-in-out infinite; }
html.run-live .site-header { position: relative; }
html.run-live .site-header::after { content: ""; position: absolute; left: 0; right: 0; bottom: -1px; height: 3px; pointer-events: none; background: linear-gradient(90deg, rgba(94,234,212,0) 0%, #5eead4 50%, rgba(94,234,212,0) 100%) no-repeat; background-size: 30% 100%; animation: live-header-bar 2.8s cubic-bezier(.45,0,.25,1) infinite; }
.live-pill { display: none; align-items: center; gap: 5px; margin-left: 10px; padding: 2px 8px 2px 7px; border: 1px solid var(--teal-border); border-radius: 999px; background: var(--teal-light); color: var(--teal-dark); font-size: 10.5px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; vertical-align: 3px; }
html.run-live .live-pill { display: inline-flex; }
.live-pill-dot { position: relative; width: 6px; height: 6px; border-radius: 50%; background: var(--teal); }
.live-pill-dot::after { content: ""; position: absolute; inset: -3px; border-radius: 50%; background: var(--teal-border); z-index: -1; animation: live-dot-pulse 1.6s ease-out infinite; }
@keyframes live-dot-pulse { 0% { transform: scale(.6); opacity: .9; } 70%, 100% { transform: scale(2.2); opacity: 0; } }
@keyframes live-badge-breathe { 0%, 100% { box-shadow: 0 0 0 0 rgba(2,132,199,0); } 50% { box-shadow: 0 0 0 5px rgba(2,132,199,.16); } }
@keyframes live-header-bar { 0% { background-position: -45% 0; } 100% { background-position: 145% 0; } }
@media (prefers-reduced-motion: reduce) {
  html.run-live .status-pulse::after, html.run-live .status-running, .live-pill-dot::after { animation: none; }
  html.run-live .site-header::after { animation: none; background-size: 100% 100%; opacity: .5; }
}
.metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); grid-auto-rows: 1fr; align-items: stretch; gap: 10px; margin: 16px 0 24px; }
.metric { min-width: 0; padding: 10px 12px; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); border-top: 3px solid var(--teal); }
.metric-link { color: inherit; text-decoration: none; }
.metric-link:hover { color: inherit; border-color: var(--teal-dark); }
.metric-link:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
.metric-value { display: block; font-size: 20px; font-weight: 700; color: var(--ink); overflow-wrap: anywhere; line-height: 1.1; }
.metric-label { display: block; margin-top: 4px; color: var(--muted); font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
.env-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin: 12px 0; }
.env-card { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 10px 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.03); }
.env-card strong { display: block; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-bottom: 4px; }
.env-card span { font-size: 13px; color: var(--ink); font-weight: 600; word-break: break-word; }
.run-summary { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }
.summary-band { display: grid; grid-template-columns: 96px minmax(0, 1fr); gap: 14px; padding: 10px 16px; border-top: 1px solid var(--line-light); }
.summary-band:first-child { border-top: 0; }
.summary-label { padding-top: 2px; color: var(--muted); font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.summary-facts { display: flex; flex-wrap: wrap; align-items: baseline; row-gap: 2px; font-size: 13.5px; color: var(--ink); font-variant-numeric: tabular-nums; }
.summary-fact { white-space: nowrap; }
.summary-fact + .summary-fact::before { content: "\00b7"; margin: 0 9px; color: var(--muted); }
.summary-fact strong { font-weight: 650; }
.summary-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
.chip { display: inline-block; padding: 1px 9px; font-size: 11.5px; line-height: 18px; color: var(--teal-deep); background: var(--teal-light); border: 1px solid var(--teal-border); border-radius: 999px; overflow-wrap: anywhere; }
.solve-chain { display: flex; flex-wrap: wrap; gap: 8px 26px; margin: 0; padding: 0; list-style: none; counter-reset: none; }
.solve-step { position: relative; display: flex; flex-direction: column; min-width: 150px; max-width: 230px; padding: 7px 11px 7px 34px; background: var(--surface-alt); border: 1px solid var(--line); border-top: 3px solid var(--teal); border-radius: 6px; font-variant-numeric: tabular-nums; }
.solve-step + .solve-step::before { content: "\2192"; position: absolute; left: -20px; top: 50%; transform: translateY(-50%); color: var(--muted); font-size: 15px; }
.solve-index { position: absolute; left: 9px; top: 8px; width: 18px; height: 18px; border-radius: 50%; background: var(--teal); color: #fff; font-size: 11px; font-weight: 700; line-height: 18px; text-align: center; }
.solve-type { align-self: flex-start; padding: 0; background: none; font-size: 12.5px; font-weight: 650; color: var(--ink); overflow-wrap: anywhere; }
.solve-detail { font-size: 12px; color: var(--ink-secondary); }
.solve-start { margin-top: auto; padding-top: 2px; font-size: 11px; color: var(--muted); }
.solve-options { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
.solve-options .chip { font-size: 11px; line-height: 16px; padding: 0 7px; }
.summary-pending, .summary-note { margin: 0; color: var(--muted); font-size: 12.5px; }
.summary-note { margin-top: 6px; }
.summary-command { margin-top: 10px; }
@media (max-width: 560px) {
  .summary-band { grid-template-columns: minmax(0, 1fr); gap: 4px; padding: 10px 12px; }
  .summary-facts { column-gap: 14px; }
  .summary-fact { white-space: normal; }
  .summary-fact + .summary-fact::before { content: none; }
  .solve-chain { flex-direction: column; gap: 22px; }
  .solve-step { max-width: none; }
  .solve-step + .solve-step::before { content: "\2193"; left: 50%; top: -21px; transform: translateX(-50%); }
}
.notice { margin: 16px 0; border: 1px solid var(--amber-border); border-left: 4px solid var(--amber); background: var(--amber-pale); border-radius: 6px; padding: 12px 16px; color: #78350f; }
.notice.error { border-color: var(--red-border); border-left-color: var(--red); background: var(--red-pale); color: #7f1d1d; }
.notice.info { border-color: var(--blue-border); border-left-color: var(--blue); background: var(--blue-pale); color: #0c4a6e; }
.notice.success { border-color: var(--green-border); border-left-color: var(--green); background: var(--green-pale); color: #14532d; }
.notice p { margin: 4px 0 0; }
.data-table { width: 100%; border-collapse: separate; border-spacing: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.data-table.progression-table { table-layout: fixed; min-width: 1200px; }
.data-table.progression-table thead th:nth-child(1) { width: 10%; }
.data-table.progression-table thead th:nth-child(2) { width: 10%; }
.data-table.progression-table thead th:nth-child(3) { width: 7%; white-space: nowrap; }
.data-table.progression-table thead th:nth-child(4) { width: 8%; }
.data-table.progression-table thead th:nth-child(5) { width: 9%; white-space: nowrap; }
.data-table.progression-table thead th:nth-child(6) { width: 6%; }
.data-table.progression-table thead th:nth-child(7) { width: 11%; }
.data-table.progression-table thead th:nth-child(8) { width: 12%; }
.data-table.progression-table thead th:nth-child(9) { width: 7%; }
.data-table.progression-table thead th:nth-child(10) { width: 10%; white-space: nowrap; }
.data-table.progression-table thead th:nth-child(11) { width: 10%; }
.wrnnls-facts { margin: 4px 0 12px; padding-left: 20px; }
.wrnnls-facts li { margin: 3px 0; }
.wrnnls-figure { margin: 12px 0; }
.wrnnls-figure img { display: block; max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 4px; }
.wrnnls-figure figcaption { margin-top: 6px; font-size: 13px; color: var(--ink-secondary); }
.wrnnls-chart svg { max-width: 100%; height: auto; }
.wrnnls-chart-line { fill: none; stroke: var(--teal-dark); stroke-width: 1.5; stroke-linejoin: round; }
.wrnnls-chart-point { fill: var(--teal-dark); }
.wrnnls-chart-anchored { fill: var(--surface, #fff); stroke: #b2182b; stroke-width: 2; }
.niter-limit { display: inline-block; white-space: nowrap; padding: 0 6px; border-radius: 4px; color: #78350f; background: var(--amber-pale); border: 1px solid var(--amber-border); }
.niter-chart-earlier { fill: none; stroke: #cbd5e1; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.niter-chart-latest { fill: none; stroke: var(--teal-dark); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.niter-chart-extrapolation { fill: none; stroke: var(--teal-dark); stroke-width: 2; stroke-dasharray: 5 4; }
.niter-chart-niter { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 2 3; }
.niter-chart-point-earlier { fill: #cbd5e1; stroke: var(--surface); stroke-width: 2; }
.niter-chart-point-latest { fill: var(--teal-dark); stroke: var(--surface); stroke-width: 2; }
.niter-chart-target { fill: var(--surface); stroke: var(--teal-dark); stroke-width: 2; }
.run-chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr)); gap: 14px; }
.run-chart { width: fit-content; }
.run-chart-line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.run-chart-point { stroke: var(--surface); stroke-width: 1; }
.run-chart-point-dense { fill: transparent; stroke: none; }
.run-chart-line-start { stroke: #94a3b8; }
.run-chart-point-start { fill: #94a3b8; }
.run-chart-line-end { stroke: var(--teal-dark); }
.run-chart-point-end { fill: var(--teal-dark); }
.run-chart-line-a { stroke: #257de0; }
.run-chart-point-a { fill: #257de0; }
.run-chart-line-b { stroke: #f47230; }
.run-chart-point-b { fill: #f47230; }
.run-chart-line-c { stroke: #00b894; }
.run-chart-point-c { fill: #00b894; }
.niter-chart-legend { fill: var(--ink-secondary); font-size: 11px; }
.niter-rule { display: block; min-width: 11em; color: var(--muted); font-size: 12px; }
.ddpsf-mismatch { display: inline-block; white-space: nowrap; padding: 0 6px; border-radius: 4px; color: #78350f; background: var(--amber-pale); border: 1px solid var(--amber-border); }
.data-table.progression-table th, .data-table.progression-table td { overflow-wrap: anywhere; }
.data-table.progression-table thead th { overflow-wrap: normal; }
/* right-aligned like their (numeric) cells: Duration, RMS noise, Max / |Min|, DD PSF grid,
   Niter, Interval, Smoothness; Solution Type and Workflow Steps are text */
.data-table.progression-table thead th:nth-child(3),
.data-table.progression-table thead th:nth-child(4),
.data-table.progression-table thead th:nth-child(5),
.data-table.progression-table thead th:nth-child(6),
.data-table.progression-table thead th:nth-child(7),
.data-table.progression-table thead th:nth-child(9),
.data-table.progression-table thead th:nth-child(10) { text-align: right; }
.data-table.progression-table td.numeric { white-space: normal; }
.data-table.progression-table .niter-limit { max-width: 100%; box-sizing: border-box; white-space: normal; overflow-wrap: normal; text-align: right; }
/* one line per solve in the soltype/solint/smoothness cells, so the lines
   of the three columns stay aligned; overlong values are cut with an ellipsis */
.data-table.progression-table td.cycle-config { overflow-wrap: normal; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.data-table.progression-table td.cycle-config code { overflow-wrap: normal; white-space: nowrap; }
.data-table.progression-table tbody:nth-of-type(even) tr.progression-summary-row th,
.data-table.progression-table tbody:nth-of-type(even) tr.progression-summary-row td { background: #fafcff; }
.data-table.progression-table tr.progression-summary-row > th[scope="row"] { border-left: 3px solid var(--teal); padding-left: 9px; }
.data-table.progression-table tbody:not(:last-of-type) tr:last-child th,
.data-table.progression-table tbody:not(:last-of-type) tr:last-child td { border-bottom: 1px solid var(--line); }
.data-table.progression-table tr.progression-workflow-row td { padding: 6px 12px 10px; background: var(--surface); }
.data-table.progression-table .workflow-panel { padding: 8px 10px; border: 1px solid var(--line-light); border-left: 3px solid var(--teal); border-radius: 4px; background: var(--surface-alt); }
.data-table.progression-table .workflow-panel-heading { margin-bottom: 6px; color: var(--muted); font-size: 10px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; }
.data-table.progression-table .workflow-shared-label { flex-basis: 100px; }
.table-scroll { max-width: 100%; overflow-x: auto; margin-bottom: 14px; }
.data-table th, .data-table td { padding: 9px 12px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
.data-table thead th { background: var(--surface-alt); color: var(--ink-secondary); font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }
.data-table tbody th { width: 220px; color: var(--muted); font-size: 12px; font-weight: 600; }
.data-table tbody th code { overflow-wrap: anywhere; }
.data-table td { overflow-wrap: break-word; word-break: normal; }
.data-table td code { overflow-wrap: anywhere; }
.data-table thead th.numeric { text-align: right; }
.data-table td.numeric { white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; }
.data-table td.nowrap { white-space: nowrap; }
.data-table td span.nowrap { white-space: nowrap; }
.image-metrics-table { table-layout: fixed; }
.image-metrics-table tr > :nth-child(1) { width: 13%; }
.image-metrics-table tr > :nth-child(2) { width: 24%; }
.image-metrics-table tr > :nth-child(3) { width: 14%; }
.image-metrics-table tr > :nth-child(n+4) { width: 12.25%; }
.image-metrics-table th, .image-metrics-table td { padding: 6px 4px; }
.image-metrics-table tbody th { font-size: 12px; overflow-wrap: anywhere; }
.image-metrics-table td.numeric { white-space: normal; overflow-wrap: anywhere; font-size: 12px; }
.image-metrics-table thead th { font-size: 11px; letter-spacing: 0.02em; }
.image-metrics-table thead th:nth-child(n+4) { text-align: right; }
.image-restoring-beam { display: block; font-size: 12px; font-variant-numeric: tabular-nums; }
.image-restoring-beam .image-beam-angle { display: block; }
.cycle-label { color: var(--teal-deep); font-size: 14px; font-weight: 700; font-style: normal; }
.cycle-duration { font-size: 14px; font-weight: 400; }
.data-table tr:last-child th, .data-table tr:last-child td { border-bottom: none; }
.data-table tbody tr:nth-child(even) td, .data-table tbody tr:nth-child(even) th { background: #fafcff; }
code, pre, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace; }
code { font-size: .9em; background: var(--code); padding: 2px 5px; border-radius: 3px; }
pre { max-width: 100%; margin: 0; padding: 12px 14px; overflow: auto; background: var(--code); border: 1px solid var(--line); border-radius: 6px; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; }
.file-list { margin: 0; padding: 0; list-style: none; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.file-list li { display: flex; justify-content: space-between; align-items: baseline; gap: 14px; padding: 8px 12px; border-bottom: 1px solid var(--line); background: var(--surface); }
.file-list li:last-child { border-bottom: none; }
.file-list li:nth-child(even) { background: #fafcff; }
/* long lists (e.g. one WSClean log per cycle) scroll inside a box of about seven rows */
.file-list-scroll { max-height: 420px; overflow-y: auto; overscroll-behavior: contain; scrollbar-gutter: stable; }
.file-size { flex: 0 0 auto; color: var(--muted); font-size: 12px; }
.search-row { display: flex; align-items: center; gap: 12px; margin: 12px 0; }
.config-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); grid-auto-flow: row dense; margin: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.config-grid .config-row { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; min-width: 0; padding: 5px 12px; border-bottom: 1px solid var(--line-light); border-right: 1px solid var(--line-light); }
.config-grid .config-row[hidden] { display: none; }
.config-grid .config-row.config-wide { grid-column: 1 / -1; justify-content: flex-start; align-items: flex-start; }
.config-grid .config-row.config-wide dt { width: 200px; }
.config-grid .config-row.config-wide dd { flex: 1 1 auto; text-align: left; }
.config-list { margin: 0; padding: 0; list-style: none; }
.config-list li { margin: 1px 0; }
.config-grid dt { flex: 0 0 auto; color: var(--ink-secondary); font-size: 13px; font-weight: 600; white-space: nowrap; }
.config-grid dd { flex: 0 1 auto; min-width: 0; margin: 0; font-size: 13px; text-align: right; overflow-wrap: anywhere; }
.config-grid dd code { white-space: normal; overflow-wrap: anywhere; }
.config-defaults { margin-top: 12px; }
.config-defaults > summary { margin-bottom: 8px; }
.search-row label { color: var(--muted); font-size: 13px; font-weight: 500; }
.search-row input { width: min(440px, 100%); min-height: 36px; border: 1px solid #cbd5e1; border-radius: 4px; padding: 7px 11px; color: var(--ink); background: white; font: inherit; }
.search-row input:focus { outline: 2px solid var(--teal); outline-offset: 1px; }
.pill-group { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 14px; align-items: center; }
.pill-label { font-size: 12px; font-weight: 600; color: var(--muted); margin-right: 4px; }
.pill-btn { border: 1px solid #cbd5e1; background: var(--surface); color: var(--ink-secondary); padding: 4px 12px; border-radius: 16px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.15s ease; }
.pill-btn:hover { background: var(--surface-alt); border-color: var(--muted); }
.pill-btn.active { background: var(--teal-dark); color: white; border-color: var(--teal-dark); }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; }
.solint-gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(560px, 100%), 1fr)); gap: 14px; margin: 10px 0; }
.solint-gallery figure img { height: auto; }
.solint-flags { margin: 0; padding-left: 16px; font-size: 12px; color: var(--muted); }
figure { min-width: 0; margin: 0; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); overflow: hidden; box-shadow: 0 1px 2px rgba(15,23,42,0.03); }
figure a { display: block; background: #e2e8f0; }
figure img { display: block; width: 100%; height: 180px; object-fit: contain; background: #ffffff; }
figcaption { padding: 8px 10px; font-size: 12px; overflow-wrap: anywhere; border-top: 1px solid var(--line); }
figcaption .caption-detail { display: block; color: var(--muted); margin-top: 3px; font-size: 11px; }
.blink-tool { border: 1px solid var(--line); border-radius: 6px; background: var(--surface); padding: 12px; margin: 14px 0; }
.blink-controls { display: flex; flex-wrap: wrap; align-items: end; gap: 12px; padding-bottom: 12px; }
.blink-controls label { display: grid; gap: 4px; min-width: 0; color: var(--muted); font-size: 12px; font-weight: 500; }
.blink-rate { min-width: 190px; }
.blink-rate input { width: 150px; vertical-align: middle; }
.blink-rate output { margin-left: 5px; color: var(--ink); font-weight: 600; }
.blink-controls button { min-height: 36px; border: 1px solid var(--teal-dark); border-radius: 4px; padding: 6px 14px; color: white; background: var(--teal-dark); font: inherit; font-size: 13px; font-weight: 600; cursor: pointer; }
.blink-controls button:hover { background: var(--teal-deep); }
.blink-frame { display: grid; gap: 4px; min-width: 0; color: var(--muted); font-size: 12px; font-weight: 500; }
.blink-frame > span { display: flex; align-items: center; gap: 6px; }
.blink-frame input { width: 200px; margin: 0; }
.blink-frame output { color: var(--ink); font-weight: 600; white-space: nowrap; }
.blink-controls button.blink-step { min-height: 28px; padding: 2px 10px; color: var(--teal-dark); background: var(--surface); font-size: 15px; line-height: 1; }
.blink-controls button.blink-step:hover { color: white; background: var(--teal-dark); }
.overlay-toggle { align-self: center; color: var(--ink-secondary); font-size: 13px; font-weight: 600; cursor: pointer; }
.overlay-toggle input { vertical-align: middle; margin: 0 4px 0 0; }
.blink-preview { margin: 0; }
.blink-preview img { height: min(65vh, 640px); object-fit: contain; }
.blink-zoom .blink-viewport { max-height: 85vh; overflow: auto; background: #e2e8f0; }
.blink-zoom .blink-preview img { width: auto; max-width: none; height: auto; margin: 0 auto; image-rendering: pixelated; }
.blink-zoom .blink-preview img.blink-fit { width: 100%; height: min(80vh, 900px); object-fit: contain; image-rendering: auto; }
.blink-series { flex: 1 1 320px; }
.blink-series select { width: 100%; max-width: 640px; }
.blink-preview a[data-blink-link] { display: block; }
.blink-link { display: inline-block; margin-top: 2px; font-size: 12px; }
.blink-controls select { padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 4px; background: white; color: var(--ink); font: inherit; font-size: 13px; }
.compare-zoom .compare-views figure img { height: auto; }
.compare-tool { border: 1px solid var(--line); border-radius: 6px; background: var(--surface); padding: 14px; margin: 14px 0; }
.compare-controls { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; margin-bottom: 12px; }
.compare-controls label { display: grid; gap: 4px; font-size: 12px; font-weight: 600; color: var(--ink-secondary); }
.compare-controls select { padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 4px; background: white; font: inherit; font-size: 13px; min-width: 220px; }
.compare-views { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.compare-views figure img { height: min(55vh, 520px); object-fit: contain; }
@media (max-width: 768px) { .compare-views { grid-template-columns: 1fr; } }
.dataset-card { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; margin: 16px 0; padding: 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.03); }
.dataset-header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--line); padding-bottom: 8px; margin-bottom: 12px; }
.dataset-role { display: inline-block; padding: 2px 8px; border: 1px solid var(--line); border-radius: 999px; color: var(--muted); font-size: 11px; font-weight: 650; white-space: nowrap; }
.dataset-title { font-size: 15px; font-weight: 700; color: var(--teal-deep); margin: 0; font-family: ui-monospace, monospace; overflow-wrap: anywhere; }
.dataset-meta-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 14px; }
.dataset-meta-item { font-size: 12px; }
.dataset-meta-item strong { display: block; color: var(--muted); text-transform: uppercase; font-size: 10px; letter-spacing: 0.04em; }
.dataset-meta-item span { color: var(--ink); font-weight: 600; overflow-wrap: anywhere; }
.dataset-plots-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-top: 12px; }
.ms-quality-placeholder { box-sizing: border-box; min-height: 235px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; padding: 16px; border: 1px dashed var(--line); border-radius: 6px; background: var(--surface); color: var(--muted); text-align: center; font-size: 13px; }
.ms-quality-placeholder strong { color: var(--ink-secondary); }
.image-metrics-chart { max-width: 100%; margin: 12px 0; overflow-x: auto; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.image-metrics-chart svg { display: block; font-family: inherit; }
.metric-chart-grid { stroke: var(--line); stroke-width: 1; }
.metric-chart-axis { fill: var(--muted); font-size: 11px; }
.metric-chart-title { fill: var(--ink); font-size: 13px; font-weight: 700; }
.metric-chart-line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.metric-chart-line-max-image { stroke: var(--teal-dark); }
.metric-chart-line-min-image { stroke: #2563eb; stroke-dasharray: 6 3; }
.metric-chart-line-rms-noise { stroke: #b45309; stroke-dasharray: 2 3; }
.metric-chart-line-dynamic-range { stroke: #be123c; stroke-dasharray: 8 3 2 3; }
.metric-chart-point { stroke: var(--surface); stroke-width: 1; }
.metric-chart-point-max-image { fill: var(--teal); }
.metric-chart-point-min-image { fill: #2563eb; }
.metric-chart-point-rms-noise { fill: #b45309; }
.metric-chart-point-dynamic-range { fill: #be123c; }
.image-metrics-note { margin: 8px 0 12px; color: var(--muted); font-size: 12px; }
.bandpass-controls { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 12px; margin: 14px 0; padding: 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.bandpass-controls > label { display: grid; gap: 4px; min-width: 180px; color: var(--muted); font-size: 12px; font-weight: 600; }
.bandpass-controls > label select { min-height: 36px; padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 4px; background: white; color: var(--ink); font: inherit; }
.bandpass-range-group { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; flex: 1 1 640px; max-width: 760px; min-width: 0; }
.bandpass-range-controls { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); align-content: start; gap: 5px 8px; min-width: 220px; margin: 0; padding: 6px 10px 8px; border: 1px solid var(--line-light); border-radius: 4px; }
.bandpass-range-controls legend { padding: 0 4px; color: var(--ink-secondary); font-size: 11px; font-weight: 700; }
.bandpass-range-controls label { display: grid; gap: 3px; min-width: 0; color: var(--muted); font-size: 10px; font-weight: 600; }
.bandpass-range-controls input { box-sizing: border-box; width: 100%; min-height: 34px; padding: 5px 7px; border: 1px solid #cbd5e1; border-radius: 4px; background: white; color: var(--ink); font: inherit; font-variant-numeric: tabular-nums; }
.bandpass-range-controls input:focus-visible { outline: 2px solid var(--blue); outline-offset: 1px; }
.bandpass-range-hint, .bandpass-range-error { grid-column: 1 / -1; margin: 0; font-size: 10px; }
.bandpass-range-hint { color: var(--muted); }
.bandpass-range-error { color: #7f1d1d; font-size: 11px; font-weight: 600; }
.bandpass-summary { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 14px 0 20px; }
.bandpass-stat { min-width: 0; padding: 10px 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.bandpass-stat strong { display: block; color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: .04em; }
.bandpass-stat span { display: block; margin-top: 3px; color: var(--ink); font-size: 15px; font-weight: 650; overflow-wrap: anywhere; }
.bandpass-chart-card { margin: 14px 0; padding: 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.bandpass-chart-card h2 { margin: 0 0 2px; font-size: 16px; }
.bandpass-chart-card p { margin: 0 0 8px; color: var(--muted); font-size: 12px; }
.bandpass-chart { display: block; width: 100%; height: auto; overflow: visible; font-family: inherit; }
.bandpass-grid { stroke: var(--line); stroke-width: 1; }
.bandpass-axis { fill: var(--muted); font-size: 11px; }
.bandpass-axis-title { fill: var(--ink-secondary); font-size: 12px; font-weight: 600; }
.bandpass-line { fill: none; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.bandpass-empty { fill: var(--muted); font-size: 14px; }
.bandpass-note { margin: 8px 0 14px; color: var(--muted); font-size: 12px; }
.bandpass-error { color: #7f1d1d; }
.step-badge { display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; background: var(--teal-light); color: var(--teal-deep); border: 1px solid var(--teal-border); white-space: nowrap; }
.workflow-step-grid { display: grid; gap: 5px; min-width: 0; }
.workflow-step-aggregates { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; min-width: 0; }
.workflow-step-aggregate { cursor: default; }
.workflow-step-aggregate-count { font-size: 10px; font-variant-numeric: tabular-nums; }
.workflow-detail-disclosure { min-width: 0; margin-top: 5px; border-top: 1px solid var(--line-light); }
.workflow-detail-summary { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; min-width: 0; padding: 5px 0 0; list-style: none; color: var(--ink-secondary); font-size: 11px; cursor: pointer; }
.workflow-detail-summary::-webkit-details-marker { display: none; }
.workflow-detail-summary::before { content: "\25B8"; flex: 0 0 10px; color: var(--muted); font-size: 12px; }
.workflow-detail-disclosure[open] > .workflow-detail-summary::before { content: "\25BE"; }
.workflow-detail-summary:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; border-radius: 2px; }
.workflow-detail-summary-label { font-weight: 700; }
.workflow-detail-summary-count { color: var(--muted); font-size: 10px; }
.workflow-detail-summary-hint { margin-left: auto; color: var(--muted); font-size: 10px; }
.workflow-detail-disclosure[open] .workflow-detail-summary-hint { display: none; }
.workflow-detail-content { display: grid; gap: 5px; padding-top: 6px; }
.image-command-trigger { appearance: none; display: inline; max-width: 100%; padding: 0; border: 0; background: transparent; color: var(--ink); font: inherit; font-size: 12px; text-align: left; text-decoration: underline dotted; text-underline-offset: 2px; overflow-wrap: anywhere; cursor: pointer; }
.image-command-trigger:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; border-radius: 2px; }
.image-command-name { font-size: 12px; }
.image-command-unavailable { display: block; margin-top: 4px; color: var(--muted); font-size: 11px; }
.workflow-ms-list-heading { display: flex; justify-content: space-between; gap: 8px; margin-top: 5px; color: var(--muted); font-size: 10px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; }
.workflow-ms-list { display: grid; grid-template-columns: minmax(0, 1fr); gap: 4px; min-width: 0; }
.workflow-ms-row { display: grid; grid-template-columns: minmax(180px, 32%) minmax(0, 1fr); align-items: start; gap: 8px; min-width: 0; padding: 5px 6px; border-top: 1px solid var(--line-light); }
.workflow-ms-name-container { min-width: 0; }
.workflow-ms-name { display: block; width: 100%; min-width: 0; padding: 0; overflow: hidden; border: 0; background: transparent; color: var(--ink-secondary); font: 11px/1.5 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; text-align: left; text-overflow: ellipsis; white-space: nowrap; cursor: pointer; }
.workflow-ms-name:hover { color: var(--teal-dark); text-decoration: underline dotted; text-underline-offset: 2px; }
.workflow-ms-name:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; border-radius: 2px; }
.workflow-ms-name-popover { position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%); box-sizing: border-box; width: min(640px, calc(100vw - 32px)); max-width: calc(100vw - 32px); max-height: min(70vh, 520px); margin: 0; padding: 12px 14px; overflow: auto; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--ink); box-shadow: 0 6px 18px rgba(15,23,42,.16); }
.workflow-ms-name-popover dl { margin: 0; }
.workflow-ms-name-popover dt { margin-top: 9px; color: var(--muted); font-size: 10px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; }
.workflow-ms-name-popover dt:first-child { margin-top: 0; }
.workflow-ms-name-popover dd { margin: 2px 0 0; color: var(--ink); font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; overflow-wrap: anywhere; }
.workflow-ms-name-popover code { font: inherit; white-space: pre-wrap; overflow-wrap: anywhere; }
.workflow-ms-badges, .workflow-step-chain { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 5px; min-width: 0; }
.workflow-step-item { display: inline-flex; align-items: center; gap: 5px; min-width: 0; }
.workflow-step-badge { display: inline-flex; align-items: baseline; gap: 4px; max-width: 100%; padding: 2px 6px; border: 1px solid var(--line); border-radius: 4px; background: var(--surface-alt); color: var(--ink-secondary); font-size: 11px; font-weight: 600; line-height: 1.35; white-space: nowrap; }
.workflow-step-badge-imaging { border-color: var(--workflow-imaging); background: var(--workflow-imaging-pale); color: var(--workflow-imaging-ink); }
.workflow-step-badge-predict { border-color: var(--workflow-predict); background: var(--workflow-predict-pale); color: var(--workflow-predict-ink); }
.workflow-step-badge-solve { border-color: var(--workflow-solve); background: var(--workflow-solve-pale); color: var(--workflow-solve-ink); }
.workflow-step-badge-apply { border-color: var(--workflow-applycal); background: var(--workflow-applycal-pale); color: var(--workflow-applycal-ink); }
.workflow-step-badge-average { border-color: var(--workflow-average); background: var(--workflow-average-pale); color: var(--workflow-average-ink); }
.workflow-step-badge-phaseup { border-color: var(--workflow-phaseup); background: var(--workflow-phaseup-pale); color: var(--workflow-phaseup-ink); }
.workflow-step-badge-phaseshift { border-color: var(--workflow-phaseshift); background: var(--workflow-phaseshift-pale); color: var(--workflow-phaseshift-ink); }
.workflow-step-badge-filter { border-color: var(--workflow-filter); background: var(--workflow-filter-pale); color: var(--workflow-filter-ink); }
.workflow-step-badge-aoflagger { border-color: var(--workflow-aoflagger); background: var(--workflow-aoflagger-pale); color: var(--workflow-aoflagger-ink); }
.workflow-command-trigger { appearance: none; font-family: inherit; text-align: left; cursor: pointer; }
.workflow-command-trigger:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
.workflow-command-text { position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%); box-sizing: border-box; width: min(760px, calc(100vw - 32px)); max-width: calc(100vw - 32px); max-height: min(70vh, 640px); margin: 0; padding: 12px 14px; overflow: auto; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--ink); box-shadow: 0 6px 18px rgba(15,23,42,.16); font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
.workflow-step-duration { color: var(--ink-secondary); font-size: 10px; font-weight: 500; }
.workflow-step-arrow { color: var(--muted); font-size: 12px; }
.workflow-shared-steps { display: flex; align-items: start; gap: 8px; padding: 0 0 4px; }
.workflow-shared-label { flex: 0 0 100px; color: var(--muted); font-size: 10px; font-weight: 700; text-transform: uppercase; }
@media (max-width: 600px) { .workflow-detail-summary-hint { margin-left: 18px; } .workflow-ms-list-heading { flex-wrap: wrap; } .workflow-ms-row { grid-template-columns: minmax(0, 1fr); gap: 3px; } .workflow-shared-steps { flex-wrap: wrap; gap: 5px; } .workflow-shared-label, .data-table.progression-table .workflow-shared-label { flex-basis: 85px; } }
.resource-summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }
.resource-phase-note { margin: 8px 0 0; color: var(--muted); font-size: 12px; }
.resource-card { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 12px 14px; box-shadow: 0 1px 3px rgba(15,23,42,0.03); }
.resource-card strong { display: block; font-size: 11px; text-transform: uppercase; color: var(--muted); letter-spacing: .05em; margin-bottom: 4px; }
.resource-card span { font-size: 18px; font-weight: 700; color: var(--ink); }
.resource-live-frame { display: block; width: 100%; height: 142px; margin: 0 0 14px; border: 1px solid var(--line); border-radius: 6px; background: var(--paper); }
.resource-live-frame.compact { height: 34px; margin: 0; border: 0; border-radius: 0; background: transparent; }
.summary-body > .resource-live-frame:not(.compact) { margin: 0; }
.summary-band:has(.resource-live-frame.compact) .summary-label { padding-top: 9px; }
.resource-chart-live-frame { display: block; width: 100%; height: 360px; margin: 0 0 14px; border: 1px solid var(--line); border-radius: 6px; background: var(--paper); }
.log-tail-live-frame { display: block; width: 100%; height: 480px; border: 1px solid var(--line); border-radius: 6px; background: var(--paper); }
.resource-chart-box { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 16px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.03); }
.resource-chart-legend { display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 12px; font-size: 12px; font-weight: 600; }
.resource-range-switch { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; margin: 0 0 10px; }
.resource-range-label { margin-right: 2px; color: var(--muted); font-size: 12px; font-weight: 600; }
.resource-range-button { min-height: 30px; padding: 4px 12px; border: 1px solid #cbd5e1; border-radius: 16px; color: var(--ink-secondary); background: var(--surface); font: inherit; font-size: 12px; font-weight: 600; cursor: pointer; }
.resource-range-button:hover { border-color: var(--teal); background: var(--surface-alt); }
.resource-range-button[aria-pressed="true"] { border-color: var(--teal-dark); color: white; background: var(--teal-dark); }
.resource-range-button:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
.resource-range-count { display: inline-flex; align-items: center; gap: 5px; color: var(--ink-secondary); font-size: 12px; font-weight: 600; }
.resource-range-count input { width: 82px; min-height: 30px; padding: 4px 7px; border: 1px solid #cbd5e1; border-radius: 5px; color: var(--ink); background: var(--surface); font: inherit; font-weight: 400; }
.resource-range-count input[aria-invalid="true"] { border-color: var(--red); }
.resource-range-count input:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
.resource-range-count-status { flex-basis: 100%; margin: 0 0 2px; color: var(--muted); font-size: 11px; font-weight: 400; }
.resource-range-count-status:empty { display: none; }
.resource-chart-range-view[hidden] { display: none; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.legend-swatch { width: 14px; height: 4px; border-radius: 2px; display: inline-block; }
.chart-container { width: 100%; overflow-x: auto; }
details { margin: 11px 0; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); overflow: hidden; }
details > summary { cursor: pointer; padding: 10px 14px; color: var(--teal-deep); font-weight: 600; font-size: 14px; background: #fafcff; }
details[open] > summary { border-bottom: 1px solid var(--line); }
details > :not(summary) { margin: 12px 14px; }
details > .data-table, details > .file-list { margin: 0 0 12px; }
.stack-metric-details { margin: 0; border: 0; border-radius: 0; background: transparent; overflow: visible; }
.stack-metric-details > summary { padding: 0; border-bottom: 0; color: var(--muted); background: transparent; font-size: 11px; }
.stack-metric-details[open] > summary { border-bottom: 0; }
.stack-metric-details > div { margin: 6px 0 0; text-align: left; }
.stack-metric-details span { display: block; }
.stack-metric-chart { margin: 16px 0; }
.stack-metric-chart h4 { margin: 0 0 8px; color: var(--teal-deep); font-size: 14px; }
.log-events { display: grid; gap: 8px; }
.log-event { border-left: 3px solid var(--amber); border: 1px solid var(--amber-border); border-left-width: 4px; border-radius: 4px; padding: 8px 12px; background: var(--amber-pale); font-size: 13px; overflow-wrap: anywhere; }
.log-event.error { border-color: var(--red-border); border-left-color: var(--red); background: var(--red-pale); }
.log-event small { display: block; color: var(--muted); margin-bottom: 3px; font-size: 11px; }
.page-links { display: flex; flex-wrap: wrap; gap: 9px; margin: 16px 0; }
.page-links a { padding: 8px 12px; border: 1px solid var(--line); border-radius: 4px; background: white; text-decoration: none; font-size: 13px; font-weight: 500; color: var(--teal-dark); box-shadow: 0 1px 2px rgba(15,23,42,0.03); }
.page-links a:hover { background: var(--surface-alt); color: var(--teal-deep); }
.empty { padding: 16px; color: var(--muted); background: var(--surface); border: 1px dashed #cbd5e1; border-radius: 6px; font-size: 13px; }
[hidden] { display: none !important; }
footer { border-top: 1px solid var(--line); padding: 18px 0 26px; color: var(--muted); font-size: 12px; }
@media (max-width: 850px) { .metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 640px) { .bandpass-range-group { grid-template-columns: minmax(0, 1fr); flex-basis: 100%; max-width: none; } }
@media (max-width: 720px) { .masthead { flex-wrap: wrap; } .telescope-photo img { height: 80px; } .telescope-photo { align-items: flex-start; } .telescope-credit { text-align: left; } }
@media (max-width: 600px) {
  .masthead, nav, main, footer { width: min(100% - 24px, 1320px); }
  .masthead { padding-top: 18px; }
  h1 { font-size: 24px; }
  main { padding-top: 20px; }
  .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .resource-live-frame { height: 196px; }
    .resource-live-frame.compact { height: 92px; }
    .resource-chart-live-frame { height: 250px; }
  .metric { padding: 12px; }
  .metric-value { font-size: 20px; }
  .data-table th, .data-table td { padding: 7px; }
  .data-table th { width: 125px; }
  .section-heading { display: block; }
  .file-list li { display: block; }
  .file-size { display: block; margin-top: 2px; }
}
"""


def _report_css():
    marker = "  /* RESOURCE_PHASE_COLORS */"
    if marker not in _CSS:
        raise RuntimeError("Report stylesheet is missing its resource phase color marker")
    phase_colors = "\n".join(
        "  --workflow-{}: {};".format(phase, color)
        for phase, (_, color) in RESOURCE_PHASE_STYLES.items()
    )
    return _CSS.replace(marker, phase_colors, 1) + """
.workflow-step-outcome { display: block; font-size: 10px; font-weight: 500; }
.data-table.direction-table tr .direction-varies, .data-table.direction-table tbody tr:nth-child(even) td.direction-varies { background: var(--blue-pale); }
.section-note { margin: 8px 0 12px; color: var(--muted); font-size: 13px; max-width: 960px; }
.dircut-controls { display: flex; flex-wrap: wrap; align-items: end; gap: 10px 14px; padding: 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.dircut-controls label { display: grid; gap: 4px; color: var(--muted); font-size: 12px; font-weight: 500; }
.dircut-controls label span { display: flex; align-items: center; gap: 6px; }
.dircut-controls output { color: var(--ink); font-weight: 600; white-space: nowrap; }
.dircut-controls select { padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 4px; background: white; color: var(--ink); font: inherit; font-size: 13px; }
.dircut-slider input { width: min(260px, 50vw); }
.dircut-controls button { min-height: 36px; border: 1px solid var(--teal-dark); border-radius: 4px; padding: 6px 14px; color: white; background: var(--teal-dark); font: inherit; font-size: 13px; font-weight: 600; cursor: pointer; }
.dircut-controls button:hover { background: var(--teal-deep); }
.dircut-controls .dircut-step { padding: 6px 10px; color: var(--teal-dark); background: var(--surface); }
.dircut-controls .dircut-step:hover { color: white; }
.dircut-play { min-width: 76px; }
.dircut-grid { --dircut-size: 260px; display: grid; grid-template-columns: repeat(auto-fill, minmax(min(var(--dircut-size), 100%), 1fr)); gap: 12px; }
.dircut-grid.dircut-native { grid-template-columns: repeat(auto-fill, minmax(min(var(--dircut-size), 100%), max-content)); }
.dircut-tile { position: relative; }
.dircut-tile a { background: #0f172a; }
.dircut-tile img { width: 100%; height: auto; aspect-ratio: 1 / 1; object-fit: contain; background: #0f172a; }
.dircut-native .dircut-tile img { width: auto; max-width: 100%; }
.dircut-tile.dircut-empty img { visibility: hidden; }
.dircut-missing { position: absolute; top: 40%; left: 0; right: 0; color: #cbd5e1; font-size: 12px; text-align: center; }
.dircut-badge { display: inline-block; margin-left: 4px; padding: 0 6px; border-radius: 8px; background: var(--amber); color: #1f2937; font-size: 11px; font-weight: 600; }
.cycdiff + .cycdiff { margin-top: 28px; }
.cycdiff h3 { margin: 0 0 8px; font-size: 15px; }
.cycdiff-controls { align-items: center; }
.cycdiff-choice { display: grid; gap: 4px; color: var(--muted); font-size: 12px; font-weight: 500; }
.cycdiff-choice .pill-group { display: flex; flex-wrap: wrap; gap: 6px; margin: 0; }
.dircut-controls.cycdiff-controls .pill-btn { min-height: 0; padding: 5px 12px; border: 1px solid #cbd5e1; border-radius: 16px; background: var(--surface); color: var(--ink-secondary); font-size: 12px; font-weight: 600; }
.dircut-controls.cycdiff-controls .pill-btn:hover { background: var(--surface-alt); border-color: var(--muted); color: var(--ink); }
.dircut-controls.cycdiff-controls .pill-btn.active { background: var(--teal-dark); border-color: var(--teal-dark); color: white; }
.cycdiff[data-scale="shared"] .cycdiff-panel-only, .cycdiff[data-scale="panel"] .cycdiff-shared-only { display: none; }
.cycdiff-colorbar { display: flex; align-items: flex-start; gap: 10px; max-width: 720px; margin: 14px 0 4px; font-size: 12px; color: var(--ink-secondary); }
.cycdiff-colorbar-end { padding-top: 1px; font-weight: 600; white-space: nowrap; font-variant-numeric: tabular-nums; }
.cycdiff-colorbar-scale { flex: 1; display: grid; gap: 3px; }
.cycdiff-gradient { display: block; height: 14px; border-radius: 3px; border: 1px solid var(--line); }
.cycdiff-colorbar-labels { display: flex; justify-content: space-between; color: var(--muted); font-size: 11px; }
.cycdiff-chart svg { max-width: 100%; height: auto; }
.cycdiff-chart g[hidden] { display: none; }
.cycdiff-chart-rms { fill: none; stroke: var(--teal-dark); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.cycdiff-chart-rms-point { fill: var(--teal-dark); }
.cycdiff-chart-robust { fill: none; stroke: #b2182b; stroke-width: 2; stroke-dasharray: 6 4; stroke-linecap: round; stroke-linejoin: round; }
.cycdiff-chart-robust-point { fill: #b2182b; }
.cycdiff-chart-noise { stroke: #94a3b8; stroke-width: 1.5; stroke-dasharray: 2 4; }
.cycdiff-grid { --cycdiff-size: 220px; display: grid; grid-template-columns: repeat(auto-fill, minmax(min(var(--cycdiff-size), 100%), 1fr)); gap: 14px; margin-top: 12px; }
.cycdiff-tile { margin: 0; padding: 8px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.cycdiff-tile[hidden] { display: none; }
.cycdiff-tile a { display: block; }
.cycdiff-tile img { display: block; width: 100%; height: auto; aspect-ratio: 1 / 1; object-fit: contain; background: #f7f7f7; border-radius: 3px; }
.cycdiff-tile figcaption { margin-top: 6px; font-size: 13px; }
.cycdiff-tile .caption-detail { display: block; color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
.cycdiff-skipped { display: grid; place-items: center; aspect-ratio: 1 / 1; padding: 12px; border-radius: 3px; background: var(--surface-alt); color: var(--muted); font-size: 12px; text-align: center; }
.dirmap { margin: 6px 0 0; }
.dirmap-controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: end; margin-bottom: 6px; }
.dirmap-cycle-select { display: grid; gap: 4px; font-size: 12px; font-weight: 600; color: var(--ink-secondary); }
.dirmap-cycle-select select { padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 4px; background: white; font: inherit; font-size: 13px; min-width: 220px; }
.dirmap-legend { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; margin: 4px 0 8px; color: var(--muted); font-size: 12px; }
.dirmap-key { display: inline-block; width: 12px; height: 12px; margin-right: -8px; border-radius: 50%; vertical-align: middle; }
.dirmap-key-old { background: var(--teal-dark); }
.dirmap-key-new { background: var(--amber); }
.dirmap-key-facet { border-radius: 0; height: 0; border-top: 2px solid #94a3b8; }
.dirmap-figure { position: relative; max-width: 720px; }
.dirmap-svg { display: block; width: 100%; height: auto; font-family: inherit; }
.dirmap-frame { fill: var(--surface); stroke: var(--line); }
.dirmap-grid { fill: none; stroke: #cbd5e1; stroke-width: 0.8; }
.dirmap-axis { fill: var(--muted); font-size: 11px; }
.dirmap-axis-title { fill: var(--ink-secondary); font-size: 12px; font-weight: 600; }
.dirmap-cycle[hidden] { display: none; }
.dirmap-facet { fill: none; stroke: #94a3b8; stroke-width: 1.2; }
.dirmap-marker { cursor: pointer; outline: none; }
.dirmap-marker circle { fill: var(--teal-dark); fill-opacity: 0.75; stroke: white; stroke-width: 1.5; }
.dirmap-marker.dirmap-new circle { fill: var(--amber); }
.dirmap-marker text { fill: var(--ink); font-size: 12px; font-weight: 700; paint-order: stroke; stroke: white; stroke-width: 3px; }
.dirmap-marker:hover circle, .dirmap-marker:focus circle, .dirmap-marker.dirmap-selected circle { stroke: var(--ink); stroke-width: 2.5; fill-opacity: 1; }
.dirmap-popup { position: absolute; z-index: 5; width: min(340px, 92%); max-height: min(520px, 90%); overflow-y: auto; padding: 10px 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); box-shadow: 0 6px 18px rgba(15,23,42,0.18); font-size: 12px; }
.dirmap-popup-subhead { margin: 8px 0 4px; padding-top: 6px; border-top: 1px solid var(--line); color: var(--muted); font-weight: 600; }
.dirmap-popup-links { display: flex; flex-wrap: wrap; gap: 4px; max-height: 150px; overflow-y: auto; }
.dirmap-popup-links a { padding: 1px 7px; border: 1px solid #cbd5e1; border-radius: 10px; background: var(--surface-alt); color: var(--teal-dark); font-size: 11px; text-decoration: none; white-space: nowrap; max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
.dirmap-popup-links a:hover { border-color: var(--teal-dark); background: var(--surface); }
.dirmap-popup h3 { margin: 0 24px 6px 0; font-size: 15px; }
.dirmap-popup table { width: 100%; border-collapse: collapse; }
.dirmap-popup th { padding: 2px 8px 2px 0; color: var(--muted); font-weight: 600; text-align: left; vertical-align: top; white-space: nowrap; }
.dirmap-popup td { padding: 2px 0; overflow-wrap: anywhere; }
.dirmap-popup ul { margin: 6px 0 0; padding-left: 16px; }
.dirmap-popup-close { position: absolute; top: 6px; right: 8px; border: 0; background: none; color: var(--muted); font-size: 18px; line-height: 1; cursor: pointer; }
.gallery-group-heading { grid-column: 1 / -1; margin: 12px 0 0; padding-bottom: 4px; border-bottom: 1px solid var(--line); font-size: 15px; }
.direction-layout { grid-template-columns: minmax(0, 720px); }
.workflow-step-failed { color: var(--red); border: 1px solid var(--red-border); background: var(--red-pale); }
.bandpass-chart-card h3, .bandpass-chart-card h4 { margin: 0 0 2px; font-size: 15px; }
.overlay-view { margin-top: 26px; }
.overlay-layout { display: grid; grid-template-columns: minmax(0, 1fr) 230px; gap: 14px; align-items: start; }
.overlay-charts { min-width: 0; }
.overlay-panel { position: sticky; top: 10px; display: flex; flex-direction: column; max-height: 680px; margin: 14px 0; padding: 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.overlay-panel-head { display: flex; align-items: baseline; gap: 6px; margin-bottom: 6px; color: var(--muted); font-size: 12px; font-weight: 600; }
.overlay-panel-head strong { margin-right: auto; color: var(--ink-secondary); font-size: 13px; }
.overlay-panel-buttons { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
.overlay-panel-buttons button { border: 1px solid #cbd5e1; border-radius: 14px; padding: 3px 10px; background: var(--surface); color: var(--ink-secondary); font: inherit; font-size: 11px; font-weight: 600; cursor: pointer; }
.overlay-panel-buttons button:hover { background: var(--surface-alt); border-color: var(--muted); }
.overlay-list { min-height: 0; margin: 0; padding: 0; overflow-y: auto; list-style: none; }
.overlay-list li { border-radius: 4px; }
.overlay-list li.is-highlighted { background: var(--teal-light); }
.overlay-list label { display: flex; align-items: center; gap: 6px; padding: 2px 4px; color: var(--ink); font-size: 12px; font-variant-numeric: tabular-nums; cursor: pointer; }
.overlay-list li.is-flagged label { color: var(--muted); }
.overlay-swatch { flex: 0 0 auto; width: 16px; height: 4px; border-radius: 2px; }
.overlay-name { min-width: 0; overflow-wrap: anywhere; }
.overlay-flag { display: inline-block; margin-left: auto; padding: 0 5px; border: 1px solid var(--red-border); border-radius: 3px; background: var(--red-pale); color: var(--red); font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .03em; white-space: nowrap; }
.overlay-line { fill: none; stroke-width: 1.2; stroke-opacity: .85; stroke-linecap: round; stroke-linejoin: round; }
.overlay-line.overlay-line-bold { stroke-width: 2.6; stroke-opacity: 1; }
.overlay-hit { fill: none; stroke: transparent; stroke-width: 9; pointer-events: stroke; cursor: crosshair; }
.overlay-highlighting .overlay-line { stroke-opacity: .12; }
.overlay-highlighting .overlay-line.is-highlighted { stroke-opacity: 1; stroke-width: 2.8; }
.overlay-hover-label { fill: var(--ink); font-size: 13px; font-weight: 700; }
.series-line { fill: none; stroke-width: 1.8; stroke-linejoin: round; stroke-linecap: round; }
.series-line.series-dashed { stroke-dasharray: 6 4; }
.series-errorbar { stroke-width: 1.3; }
.series-zero { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 3 3; }
.pol-chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr)); gap: 0 14px; }
.pol-subheading { margin: 18px 0 8px; font-size: 15px; }
.pa-settings { margin: 6px 0 18px; }
.pa-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 10px; }
.pa-panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: 0 32px; padding: 2px 16px 10px; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; }
.pa-panel .tmf-heading { margin: 10px 0 2px; }
.pa-panel .tmf-settings { grid-template-columns: minmax(0, 1fr); }
.pa-panel .tmf-settings > div { grid-template-columns: min(35%, 140px) minmax(0, 1fr); }
.pa-panel .tmf-settings > div:last-child { border-bottom: none; }
.pa-sub { display: block; margin-top: 1px; color: var(--muted); font-size: 12px; }
.pa-meter { display: inline-block; width: 84px; height: 6px; margin-right: 8px; vertical-align: middle; overflow: hidden; background: var(--line-light); border-radius: 3px; }
.pa-meter > span { display: block; height: 100%; background: var(--teal); border-radius: 3px; }
.pa-ms { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 4px 6px; }
.tmf-card > summary code { font-size: 13px; }
.tmf-card > summary .tmf-solve { margin: 0 8px 0 6px; color: var(--ink); }
.tmf-card > summary .chip { margin-left: 4px; font-weight: 500; }
.tmf-heading { margin: 18px 14px 6px; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-secondary); }
.tmf-heading span { margin-left: 8px; color: var(--muted); font-weight: 500; text-transform: none; letter-spacing: 0; }
.tmf-settings { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 430px), 1fr)); gap: 0 28px; }
.tmf-settings > div { display: grid; grid-template-columns: 150px 1fr; gap: 10px; padding: 6px 0; border-bottom: 1px solid var(--line-light); font-size: 13px; }
.tmf-settings dt { color: var(--muted); font-weight: 600; }
.tmf-settings dd { margin: 0; overflow-wrap: anywhere; }
.tmf-table th, .tmf-table td { padding: 6px 10px; font-size: 13px; }
.tmf-table thead th { font-size: 11px; vertical-align: bottom; }
.tmf-table thead th.tmf-group { text-align: center; border-left: 1px solid var(--line); }
.tmf-table thead th.tmf-first, .tmf-table td.tmf-first { border-left: 1px solid var(--line); }
.tmf-table tbody th { width: auto; white-space: nowrap; color: var(--ink); font-size: 13px; }
.tmf-table tbody tr.tmf-latest th, .tmf-table tbody tr.tmf-latest td { background: var(--teal-light); font-weight: 600; }
.tmf-table .tmf-flag { color: var(--amber); font-weight: 700; }
.tmf-table .tmf-muted, .tmf-note { color: var(--muted); }
.tmf-note { font-size: 12px; }
.tmf-tabs { margin: 0 0 10px; }
.blink-controls label[hidden] { display: none; }
.tmf-viewer .blink-preview img { width: auto; max-width: 100%; height: auto; max-height: min(82vh, 900px); margin: 0 auto; }
.tmf-viewer .blink-preview a { background: #ffffff; }
.blink-single .blink-rate, .blink-single [data-blink-toggle], .blink-single .blink-frame { display: none; }
.pol-calibrator { margin: 18px 0; padding: 14px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface-alt); }
.pol-calibrator > h3 { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 0 0 8px; }
.pol-details { margin: 12px 0; }
.pol-details summary { color: var(--teal-dark); font-size: 13px; font-weight: 600; cursor: pointer; }
.pol-table-scroll { max-height: 520px; overflow-y: auto; }
.pol-table tbody th { width: auto; }
@media (max-width: 760px) { .overlay-layout { grid-template-columns: minmax(0, 1fr); } .overlay-panel { position: static; max-height: 320px; } }
"""


_JS = r"""
window.addEventListener("message", function (event) {
    var frame = Array.prototype.find.call(
        document.querySelectorAll(".resource-chart-live-frame"),
        function (candidate) { return event.source === candidate.contentWindow; }
    );
    if (!frame) return;
    var data = event.data;
    if (!data) return;
    if (data.type === "facetselfcal-resource-chart-window") {
        // the full-range frame does not describe the recent-sample window
        if (data.fullRange) return;
        var container = frame.closest("[data-resource-range-container]");
        if (!container) return;
        var countInput = container.querySelector("[data-resource-sample-count]");
        var recentButton = container.querySelector(
            '[data-resource-range-button="recent"]'
        );
        var requestedCount = Number(data.requestedCount);
        var displayedCount = Number(data.displayedCount);
        var availableCount = Number(data.availableCount);
        if (
            !countInput ||
            requestedCount !== Number(countInput.value) ||
            !Number.isSafeInteger(displayedCount) ||
            displayedCount < 1 ||
            !Number.isSafeInteger(availableCount) ||
            availableCount < 1
        ) {
            return;
        }
        if (recentButton) {
            recentButton.textContent = "Latest " + displayedCount + " samples";
        }
        var countStatus = container.querySelector(
            "[data-resource-sample-count-status]"
        );
        if (countStatus) {
            countStatus.textContent =
                requestedCount > availableCount
                    ? "The live chart currently has only " +
                      availableCount +
                      " samples; showing all " +
                      availableCount +
                      "."
                    : "";
        }
        return;
    }
    if (data.type !== "facetselfcal-resource-chart-size") return;
    if (typeof data.height !== "number" || !Number.isFinite(data.height)) return;
    frame.style.height = Math.ceil(data.height) + "px";
});

document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".resource-chart-live-frame").forEach(function (liveChartFrame) {
        var requestLiveChartSize = function () {
            liveChartFrame.contentWindow.postMessage(
                { type: "facetselfcal-resource-chart-size-request" },
                "*"
            );
        };
        liveChartFrame.addEventListener("load", requestLiveChartSize);
        requestLiveChartSize();
    });

    document.querySelectorAll("[data-resource-range-container]").forEach(function (container) {
        var buttons = container.querySelectorAll("[data-resource-range-button]");
        var views = container.querySelectorAll("[data-resource-range-view]");
        var countInput = container.querySelector("[data-resource-sample-count]");
        var countStatus = container.querySelector("[data-resource-sample-count-status]");
        var recentButton = container.querySelector(
            '[data-resource-range-button="recent"]'
        );
        var dataElement = container.querySelector("[data-resource-chart-data]");
        var chartData = null;
        if (dataElement) {
            try {
                chartData = window.facetselfcalDecodeResourceData(
                    JSON.parse(dataElement.textContent || "{}")
                );
            } catch (error) {
                if (countStatus) {
                    countStatus.textContent =
                        "Resource chart data could not be read.";
                }
                console.error("Could not parse report resource chart data.", error);
            }
        }
        var applySampleCount = function (updateLiveFrame) {
            if (!countInput || !recentButton) return;
            var requestedCount = Number(countInput.value);
            if (!Number.isSafeInteger(requestedCount) || requestedCount < 1) {
                countInput.setAttribute("aria-invalid", "true");
                countInput.setCustomValidity(
                    "Enter a positive whole number of samples."
                );
                if (countStatus) {
                    countStatus.textContent =
                        "Enter a positive whole number of samples.";
                }
                return;
            }
            if (!chartData || !Array.isArray(chartData.samples)) {
                countInput.setAttribute("aria-invalid", "true");
                if (countStatus) {
                    countStatus.textContent =
                        "Resource chart data is unavailable.";
                }
                return;
            }
            var availableCount = chartData.samples.length;
            if (!availableCount) {
                countInput.setAttribute("aria-invalid", "true");
                if (countStatus) {
                    countStatus.textContent =
                        "No resource samples are available.";
                }
                return;
            }
            countInput.removeAttribute("aria-invalid");
            countInput.setCustomValidity("");
            var effectiveCount = Math.min(requestedCount, availableCount);
            recentButton.textContent =
                "Latest " + effectiveCount + " samples";
            if (countStatus) {
                countStatus.textContent =
                    requestedCount > availableCount
                        ? "Only " +
                          availableCount +
                          " samples are available; showing all " +
                          availableCount +
                          "."
                        : "";
            }
            var recentTarget = container.querySelector(
                '[data-resource-range-view="recent"] [data-resource-chart-target]'
            );
            if (recentTarget) {
                if (typeof window.facetselfcalRenderResourceWindow !== "function") {
                    countInput.setAttribute("aria-invalid", "true");
                    if (countStatus) {
                        countStatus.textContent =
                            "The resource chart renderer is unavailable.";
                    }
                    return;
                }
                var renderedCount = window.facetselfcalRenderResourceWindow(
                    recentTarget,
                    chartData,
                    requestedCount
                );
                if (!renderedCount) {
                    countInput.setAttribute("aria-invalid", "true");
                    if (countStatus) {
                        countStatus.textContent =
                            "The recent resource chart could not be rendered.";
                    }
                    return;
                }
            }
            if (updateLiveFrame) {
                var liveFrame = container.querySelector(
                    '[data-resource-range-view="recent"] .resource-chart-live-frame'
                );
                if (liveFrame) {
                    var frameUrl = new URL(
                        liveFrame.getAttribute("src"),
                        document.baseURI
                    );
                    frameUrl.searchParams.set(
                        "sample_limit",
                        String(requestedCount)
                    );
                    if (liveFrame.src !== frameUrl.href) {
                        liveFrame.src = frameUrl.href;
                    }
                }
            }
        };
        if (countInput) {
            countInput.addEventListener("change", function () {
                applySampleCount(true);
            });
            applySampleCount(false);
        }
        buttons.forEach(function (button) {
            button.addEventListener("click", function () {
                var selectedRange = button.getAttribute("data-resource-range-button");
                var selectedView = null;
                buttons.forEach(function (candidate) {
                    var isSelected = candidate === button;
                    candidate.setAttribute("aria-pressed", isSelected ? "true" : "false");
                });
                views.forEach(function (view) {
                    var isSelected =
                        view.getAttribute("data-resource-range-view") === selectedRange;
                    view.hidden = !isSelected;
                    if (isSelected) selectedView = view;
                });
                // the status describes the recent-sample window only
                if (countStatus) countStatus.hidden = selectedRange !== "recent";
                var liveFrame = selectedView
                    ? selectedView.querySelector(".resource-chart-live-frame")
                    : null;
                if (liveFrame && liveFrame.contentWindow) {
                    liveFrame.contentWindow.postMessage(
                        { type: "facetselfcal-resource-chart-size-request" },
                        "*"
                    );
                }
            });
        });
    });

    // a link to a collapsed block opens it
    document.querySelectorAll("a[data-open-details]").forEach(function (anchor) {
        anchor.addEventListener("click", function () {
            var target = document.getElementById((anchor.getAttribute("href") || "").slice(1));
            if (target && target.tagName === "DETAILS") target.open = true;
        });
    });

    document.querySelectorAll("[data-blink-tool]").forEach(function (tool) {
        var frames = JSON.parse(tool.getAttribute("data-blink-images") || "[]");
        var interval = tool.querySelector("[data-blink-interval]");
        var intervalOutput = tool.querySelector("[data-blink-interval-output]");
        var toggle = tool.querySelector("[data-blink-toggle]");
        var image = tool.querySelector("[data-blink-image]");
        var caption = tool.querySelector("[data-blink-caption]");
        var overlayToggle = tool.querySelector("[data-overlay-toggle]");
        var scaleSelect = tool.querySelector("[data-blink-scale]");
        var viewport = tool.querySelector(".blink-viewport");
        var frameSlider = tool.querySelector("[data-blink-frame]");
        var frameOutput = tool.querySelector("[data-blink-frame-output]");
        var link = tool.querySelector("[data-blink-link]");
        // series tool (solution plots over the selfcal cycles): a select, or the tab buttons that
        // set it, chooses the frames; each frame is [label, src]. With data-blink-series-hash
        // "#series=<key>" in the URL preselects a series; data-blink-start="last" starts on the
        // last frame
        var seriesSelect = tool.querySelector("[data-blink-series-select]");
        var seriesTabs = Array.from(tool.querySelectorAll("[data-blink-series-tab]"));
        var seriesHash = tool.hasAttribute("data-blink-series-hash");
        var startLast = tool.getAttribute("data-blink-start") === "last";
        var series = null;
        if (seriesSelect) {
            series = JSON.parse(tool.getAttribute("data-blink-series") || "{}");
            var wanted = seriesHash ? new URLSearchParams(window.location.hash.slice(1)).get("series") : null;
            if (wanted && Object.prototype.hasOwnProperty.call(series, wanted)) seriesSelect.value = wanted;
            var toFrames = function (key) {
                return (series[key] || []).map(function (item) {
                    var name = item[1].split("/").pop();
                    try { name = decodeURIComponent(name); } catch (e) { /* keep the encoded name */ }
                    return {label: item[0] + ": " + name, src: item[1]};
                });
            };
            frames = toFrames(seriesSelect.value);
        }
        var scaled = false;
        var timer = null;
        var frameIndex = startLast ? Math.max(frames.length - 1, 0) : 0;
        // a series with one frame has nothing to blink or step through
        var markSeries = function () {
            if (frameSlider) frameSlider.max = String(Math.max(frames.length - 1, 0));
            tool.classList.toggle("blink-single", frames.length < 2);
            seriesTabs.forEach(function (tab) {
                var active = tab.getAttribute("data-blink-series-tab") === seriesSelect.value;
                tab.classList.toggle("active", active);
                tab.setAttribute("aria-pressed", active ? "true" : "false");
            });
        };
        // Zoomed view: show the image at a fixed pixel scale, centred in a scrollable viewport
        var applyScale = function () {
            if (!scaleSelect) return;
            var fit = scaleSelect.value === "fit";
            image.classList.toggle("blink-fit", fit);
            if (fit) {
                image.style.width = "";
            } else if (image.naturalWidth) {
                image.style.width = (image.naturalWidth * Number(scaleSelect.value)) + "px";
            } else {
                return;
            }
            scaled = true;
            if (viewport) {
                viewport.scrollLeft = (viewport.scrollWidth - viewport.clientWidth) / 2;
                viewport.scrollTop = (viewport.scrollHeight - viewport.clientHeight) / 2;
            }
        };
        if (scaleSelect) {
            scaleSelect.addEventListener("change", applyScale);
            image.addEventListener("load", function () { if (!scaled) applyScale(); });
            if (image.complete) applyScale();
        }
        var render = function () {
            var frame = frames[frameIndex];
            if (!frame) return;
            var showOverlays = !overlayToggle || overlayToggle.checked;
            image.src = !showOverlays && frame.plain ? frame.plain : frame.src;
            image.alt = frame.label;
            if (link) link.href = frame.src;
            caption.textContent = frame.label;
            if (frameSlider) frameSlider.value = String(frameIndex);
            if (frameOutput) frameOutput.textContent = (frameIndex + 1) + " / " + frames.length;
        };
        var tick = function () {
            frameIndex = (frameIndex + 1) % frames.length;
            render();
        };
        var stop = function () {
            if (timer !== null) {
                window.clearInterval(timer);
                timer = null;
            }
            toggle.textContent = "Start blinking";
            toggle.setAttribute("aria-pressed", "false");
        };
        var start = function () {
            // continue from the frame on screen (set by hand with the frame slider)
            render();
            timer = window.setInterval(tick, Number(interval.value));
            toggle.textContent = "Stop blinking";
            toggle.setAttribute("aria-pressed", "true");
        };

        if (frames.length < 2 && !seriesSelect) return;

        interval.addEventListener("input", function () {
            intervalOutput.value = interval.value + " ms";
            intervalOutput.textContent = intervalOutput.value;
            if (timer !== null) {
                window.clearInterval(timer);
                timer = window.setInterval(tick, Number(interval.value));
            }
        });
        toggle.addEventListener("click", function () {
            if (timer === null) start();
            else stop();
        });
        // manual stepping stops the blinking
        if (frameSlider) {
            frameSlider.addEventListener("input", function () {
                stop();
                frameIndex = Number(frameSlider.value);
                render();
            });
        }
        tool.querySelectorAll("[data-blink-step]").forEach(function (button) {
            button.addEventListener("click", function () {
                stop();
                var step = Number(button.getAttribute("data-blink-step"));
                frameIndex = (frameIndex + step + frames.length) % frames.length;
                render();
            });
        });
        if (overlayToggle) overlayToggle.addEventListener("change", render);
        if (seriesSelect) {
            seriesSelect.addEventListener("change", function () {
                // stay on the same cycle when the new series has it
                var current = frames[frameIndex] ? frames[frameIndex].label.split(":")[0] : null;
                stop();
                frames = toFrames(seriesSelect.value);
                frameIndex = startLast ? Math.max(frames.length - 1, 0) : 0;
                frames.forEach(function (frame, index) {
                    if (frame.label.split(":")[0] === current) frameIndex = index;
                });
                if (seriesHash) history.replaceState(null, "", "#series=" + encodeURIComponent(seriesSelect.value));
                markSeries();
                render();
            });
            seriesTabs.forEach(function (tab) {
                tab.addEventListener("click", function () {
                    seriesSelect.value = tab.getAttribute("data-blink-series-tab");
                    seriesSelect.dispatchEvent(new Event("change"));
                });
            });
            markSeries();
        }
        render();
    });

    document.querySelectorAll("[data-compare-tool]").forEach(function (tool) {
        var selectA = tool.querySelector("[data-compare-select-a]");
        var selectB = tool.querySelector("[data-compare-select-b]");
        var imgA = tool.querySelector("[data-compare-img-a]");
        var imgB = tool.querySelector("[data-compare-img-b]");
        var linkA = tool.querySelector("[data-compare-link-a]");
        var linkB = tool.querySelector("[data-compare-link-b]");
        var capA = tool.querySelector("[data-compare-caption-a]");
        var capB = tool.querySelector("[data-compare-caption-b]");
        var overlayToggle = tool.querySelector("[data-overlay-toggle]");
        var source = function (option) {
            var showOverlays = !overlayToggle || overlayToggle.checked;
            var plain = option.getAttribute("data-plain");
            return !showOverlays && plain ? plain : option.value;
        };
        var update = function () {
            if (selectA && imgA) {
                var optA = selectA.options[selectA.selectedIndex];
                if (optA) {
                    imgA.src = source(optA);
                    imgA.alt = optA.text;
                    if (linkA) linkA.href = source(optA);
                    if (capA) capA.textContent = optA.text;
                }
            }
            if (selectB && imgB) {
                var optB = selectB.options[selectB.selectedIndex];
                if (optB) {
                    imgB.src = source(optB);
                    imgB.alt = optB.text;
                    if (linkB) linkB.href = source(optB);
                    if (capB) capB.textContent = optB.text;
                }
            }
        };
        if (selectA) selectA.addEventListener("change", update);
        if (selectB) selectB.addEventListener("change", update);
        if (overlayToggle) overlayToggle.addEventListener("change", update);
        update();
    });

    document.querySelectorAll("[data-filter-target]").forEach(function (input) {
        var selector = input.getAttribute("data-filter-target");
        var container = input.closest("section") || input.closest("main");
        if (!container) return;
        var items = Array.from(container.querySelectorAll(selector));
        var groups = Array.from(container.querySelectorAll("details[data-filter-group]"));
        var buttons = Array.from(container.querySelectorAll(
            '[data-pill-target="' + selector + '"] .pill-btn'
        ));
        var selectedFilter = "";
        var update = function () {
            var query = input.value.trim().toLowerCase();
            items.forEach(function (item) {
                var text = item.getAttribute("data-search") || item.textContent || "";
                var tags = (item.getAttribute("data-filter-values") || "").split(/\s+/);
                item.hidden = (query.length > 0 && !text.toLowerCase().includes(query)) ||
                    (selectedFilter !== "" && !tags.includes(selectedFilter));
            });
            groups.forEach(function (group) {
                var members = Array.from(group.querySelectorAll(selector));
                if (!members.length) return;
                var visible = members.some(function (item) {
                    return !item.hidden;
                });
                group.hidden = !visible;
                if ((query || selectedFilter) && visible) group.open = true;
                if ((query || selectedFilter) && visible) {
                    members.forEach(function (item) {
                        if (item.hidden) return;
                        var parent = item.closest("details");
                        while (parent && container.contains(parent)) {
                            parent.open = true;
                            parent = parent.parentElement.closest("details");
                        }
                    });
                }
            });
        };
        buttons.forEach(function (button) {
            button.setAttribute("aria-pressed", button.classList.contains("active") ? "true" : "false");
            button.addEventListener("click", function () {
                var value = button.getAttribute("data-filter-value") || "";
                selectedFilter = value === "all" ? "" : value;
                buttons.forEach(function (candidate) {
                    candidate.classList.toggle("active", candidate === button);
                    candidate.setAttribute("aria-pressed", candidate === button ? "true" : "false");
                });
                update();
            });
        });
        input.addEventListener("input", update);
    });

    var bandpassDataNode = document.getElementById("bandpass-data");
    if (!bandpassDataNode) return;

    var bandpassData = JSON.parse(bandpassDataNode.textContent || "{}");
    var antennaSelect = document.getElementById("bandpass-antenna");
    var referenceAntennaSelect = document.getElementById("bandpass-reference-antenna");
    var polarizationSelect = document.getElementById("bandpass-polarization");
    var directionSelect = document.getElementById("bandpass-direction");
    var directionLabel = document.getElementById("bandpass-direction-label");
    var amplitudeChart = document.getElementById("bandpass-amplitude");
    var phaseChart = document.getElementById("bandpass-phase");
    var amplitudeRangeControls = {
        minimum: document.getElementById("bandpass-amplitude-y-min"),
        maximum: document.getElementById("bandpass-amplitude-y-max"),
        error: document.getElementById("bandpass-amplitude-range-error")
    };
    var phaseRangeControls = {
        minimum: document.getElementById("bandpass-phase-y-min"),
        maximum: document.getElementById("bandpass-phase-y-max"),
        error: document.getElementById("bandpass-phase-range-error")
    };
    var palette = ["#0f766e", "#2563eb", "#c2410c", "#7c3aed", "#be123c", "#4d7c0f"];
    var svgNamespace = "http://www.w3.org/2000/svg";

    var union = function (items) {
        var seen = new Set();
        return items.reduce(function (result, values) {
            values.forEach(function (value) {
                if (!seen.has(value)) {
                    seen.add(value);
                    result.push(value);
                }
            });
            return result;
        }, []);
    };
    var addOption = function (select, value, label) {
        var option = document.createElement("option");
        option.value = value;
        option.textContent = label;
        select.appendChild(option);
    };
    var appendSvg = function (svg, tag, attributes, text) {
        var element = document.createElementNS(svgNamespace, tag);
        Object.keys(attributes || {}).forEach(function (name) {
            element.setAttribute(name, attributes[name]);
        });
        if (text !== undefined) element.textContent = text;
        svg.appendChild(element);
        return element;
    };
    var formatTick = function (value) {
        return Number(value.toPrecision(4)).toString();
    };
    var setRangeError = function (controls, message) {
        controls.error.textContent = message;
        controls.error.hidden = !message;
        controls.minimum.setAttribute("aria-invalid", message ? "true" : "false");
        controls.maximum.setAttribute("aria-invalid", message ? "true" : "false");
    };
    var drawBandpassChart = function (
        svg, solution, metric, antenna, direction, polarizations, referenceAntenna,
        rangeControls
    ) {
        while (svg.firstChild) svg.removeChild(svg.firstChild);
        setRangeError(rangeControls, "");
        var width = 940;
        var height = 330;
        var margin = { left: 76, right: 22, top: 30, bottom: 58 };
        var plotWidth = width - margin.left - margin.right;
        var plotHeight = height - margin.top - margin.bottom;
        svg.setAttribute("viewBox", "0 0 " + width + " " + height);
        svg.setAttribute("role", "img");
        svg.setAttribute(
            "aria-label",
            (metric === "amplitude" ? "Amplitude" : "Phase") +
                " bandpass for antenna " + antenna + " in direction " + direction +
                (metric === "phase"
                    ? " relative to reference antenna " + referenceAntenna
                    : "")
        );

        if (!solution || !solution.series[direction]) {
            appendSvg(svg, "text", {
                x: width / 2,
                y: height / 2,
                "text-anchor": "middle",
                class: "bandpass-empty"
            }, "No " + metric + " solutions are available.");
            return;
        }

        var antennaData = solution.series[direction][antenna];
        var referenceData = referenceAntenna
            ? solution.series[direction][referenceAntenna]
            : null;
        var seriesList = polarizations.map(function (polarization) {
            var source = antennaData && antennaData[polarization];
            var values = source || [];
            var referenceValues = metric === "phase" && referenceData
                ? (referenceData[polarization] || [])
                : [];
            return {
                polarization: polarization,
                color: palette[Math.max(0, polarizationNames.indexOf(polarization)) % palette.length],
                points: solution.frequencies_mhz.map(function (frequency, channel) {
                    var value = values[channel];
                    if (value === null || value === undefined || !Number.isFinite(value)) {
                        return null;
                    }
                    if (metric === "phase") {
                        var referenceValue = referenceValues[channel];
                        if (
                            referenceValue === null ||
                            referenceValue === undefined ||
                            !Number.isFinite(referenceValue)
                        ) {
                            return null;
                        }
                        var phaseDifference = value - referenceValue;
                        value = Math.atan2(
                            Math.sin(phaseDifference),
                            Math.cos(phaseDifference)
                        );
                    }
                    return {
                        frequency: frequency,
                        value: metric === "phase" ? value * 180 / Math.PI : value
                    };
                })
            };
        }).filter(function (series) {
            return series.points.some(function (point) { return point !== null; });
        });

        if (!seriesList.length || !solution.frequencies_mhz.length) {
            appendSvg(svg, "text", {
                x: width / 2,
                y: height / 2,
                "text-anchor": "middle",
                class: "bandpass-empty"
            }, "No valid " + metric + " samples for this selection.");
            return;
        }

        var frequencies = solution.frequencies_mhz.filter(Number.isFinite);
        var xMin = frequencies.reduce(function (minimum, value) {
            return Math.min(minimum, value);
        }, Infinity);
        var xMax = frequencies.reduce(function (maximum, value) {
            return Math.max(maximum, value);
        }, -Infinity);
        if (xMin === xMax) {
            xMin -= 0.5;
            xMax += 0.5;
        }
        var finiteValues = [];
        seriesList.forEach(function (series) {
            series.points.forEach(function (point) {
                if (point) finiteValues.push(point.value);
            });
        });
        var yMin = metric === "phase" ? -180 : finiteValues.reduce(function (minimum, value) {
            return Math.min(minimum, value);
        }, Infinity);
        var yMax = metric === "phase" ? 180 : finiteValues.reduce(function (maximum, value) {
            return Math.max(maximum, value);
        }, -Infinity);
        if (metric === "amplitude") {
            var padding = (yMax - yMin) * 0.08 || Math.max(Math.abs(yMax) * 0.05, 0.05);
            yMin -= padding;
            yMax += padding;
            if (yMin === yMax) yMax = yMin + 1;
        }
        var minimumInput = rangeControls.minimum;
        var maximumInput = rangeControls.maximum;
        var minimumText = minimumInput.value.trim();
        var maximumText = maximumInput.value.trim();
        var requestedMinimum = minimumText === "" ? null : Number(minimumText);
        var requestedMaximum = maximumText === "" ? null : Number(maximumText);
        var rangeError = "";
        if (
            minimumInput.validity.badInput ||
            maximumInput.validity.badInput ||
            (requestedMinimum !== null && !Number.isFinite(requestedMinimum)) ||
            (requestedMaximum !== null && !Number.isFinite(requestedMaximum))
        ) {
            rangeError = "Enter valid numeric y-axis limits.";
        } else {
            var selectedMinimum = requestedMinimum === null ? yMin : requestedMinimum;
            var selectedMaximum = requestedMaximum === null ? yMax : requestedMaximum;
            if (
                !Number.isFinite(selectedMinimum) ||
                !Number.isFinite(selectedMaximum) ||
                selectedMinimum >= selectedMaximum
            ) {
                rangeError = "Minimum must be less than maximum for the current selection.";
            } else {
                yMin = selectedMinimum;
                yMax = selectedMaximum;
            }
        }
        if (rangeError) {
            setRangeError(rangeControls, rangeError);
            appendSvg(svg, "text", {
                x: width / 2,
                y: height / 2,
                "text-anchor": "middle",
                class: "bandpass-empty"
            }, "Invalid y-axis range. Check the minimum and maximum values.");
            return;
        }
        var x = function (frequency) {
            return margin.left + (frequency - xMin) / (xMax - xMin) * plotWidth;
        };
        var y = function (value) {
            return margin.top + (yMax - value) / (yMax - yMin) * plotHeight;
        };
        var plotClipId = svg.id + "-plot-clip";
        var clipPath = appendSvg(
            appendSvg(svg, "defs"),
            "clipPath",
            { id: plotClipId, clipPathUnits: "userSpaceOnUse" }
        );
        appendSvg(clipPath, "rect", {
            x: margin.left,
            y: margin.top,
            width: plotWidth,
            height: plotHeight
        });
        var plotClip = "url(#" + plotClipId + ")";

        for (var tickIndex = 0; tickIndex <= 4; tickIndex += 1) {
            var fraction = tickIndex / 4;
            var frequencyTick = xMin + fraction * (xMax - xMin);
            appendSvg(svg, "line", {
                x1: x(frequencyTick), y1: margin.top,
                x2: x(frequencyTick), y2: margin.top + plotHeight,
                class: "bandpass-grid"
            });
            appendSvg(svg, "text", {
                x: x(frequencyTick), y: margin.top + plotHeight + 22,
                "text-anchor": "middle", class: "bandpass-axis"
            }, formatTick(frequencyTick));

            var valueTick = yMax - fraction * (yMax - yMin);
            appendSvg(svg, "line", {
                x1: margin.left, y1: y(valueTick),
                x2: margin.left + plotWidth, y2: y(valueTick),
                class: "bandpass-grid"
            });
            appendSvg(svg, "text", {
                x: margin.left - 10, y: y(valueTick),
                "text-anchor": "end", "dominant-baseline": "middle",
                class: "bandpass-axis"
            }, formatTick(valueTick));
        }

        seriesList.forEach(function (series, seriesIndex) {
            var segment = [];
            var previousValue = null;
            var flushSegment = function () {
                if (segment.length === 1) {
                    appendSvg(svg, "circle", {
                        cx: segment[0][0], cy: segment[0][1], r: 2.5,
                        fill: series.color, "clip-path": plotClip
                    });
                } else if (segment.length > 1) {
                    var path = segment.map(function (point, pointIndex) {
                        return (pointIndex ? "L" : "M") + point[0].toFixed(2) + " " +
                            point[1].toFixed(2);
                    }).join(" ");
                    appendSvg(svg, "path", {
                        d: path,
                        stroke: series.color,
                        class: "bandpass-line",
                        "clip-path": plotClip
                    });
                }
                segment = [];
            };
            series.points.forEach(function (point) {
                if (!point) {
                    flushSegment();
                    previousValue = null;
                    return;
                }
                if (
                    metric === "phase" &&
                    previousValue !== null &&
                    Math.abs(point.value - previousValue) > 180
                ) {
                    flushSegment();
                }
                segment.push([x(point.frequency), y(point.value)]);
                previousValue = point.value;
            });
            flushSegment();

            var legendX = margin.left + seriesIndex * 112;
            appendSvg(svg, "line", {
                x1: legendX, y1: 14, x2: legendX + 20, y2: 14,
                stroke: series.color, class: "bandpass-line"
            });
            appendSvg(svg, "text", {
                x: legendX + 26, y: 18, class: "bandpass-axis"
            }, series.polarization);
        });

        appendSvg(svg, "text", {
            x: margin.left + plotWidth / 2,
            y: height - 8,
            "text-anchor": "middle",
            class: "bandpass-axis-title"
        }, "Frequency (MHz)");
        appendSvg(svg, "text", {
            x: 18,
            y: margin.top + plotHeight / 2,
            transform: "rotate(-90 18 " + (margin.top + plotHeight / 2) + ")",
            "text-anchor": "middle",
            class: "bandpass-axis-title"
        }, metric === "amplitude" ? "Gain amplitude" : "Relative phase (degrees)");
    };

    var antennaNames = union([
        bandpassData.amplitude ? bandpassData.amplitude.antennas : [],
        bandpassData.phase ? bandpassData.phase.antennas : []
    ]);
    var polarizationNames = union([
        bandpassData.amplitude ? bandpassData.amplitude.polarizations : [],
        bandpassData.phase ? bandpassData.phase.polarizations : []
    ]);
    var referenceAntennaNames = bandpassData.phase
        ? bandpassData.phase.antennas
        : [];
    var directionNames = union([
        bandpassData.amplitude ? bandpassData.amplitude.directions : [],
        bandpassData.phase ? bandpassData.phase.directions : []
    ]);
    antennaNames.forEach(function (name) { addOption(antennaSelect, name, name); });
    referenceAntennaNames.forEach(function (name) {
        addOption(referenceAntennaSelect, name, name);
    });
    if (!referenceAntennaNames.length) {
        referenceAntennaSelect.parentElement.hidden = true;
    }
    if (polarizationNames.length > 1) {
        addOption(polarizationSelect, "__all__", "All polarizations");
    }
    polarizationNames.forEach(function (name) { addOption(polarizationSelect, name, name); });
    directionNames.forEach(function (name) { addOption(directionSelect, name, name); });
    if (directionNames.length < 2) directionLabel.hidden = true;
    if (polarizationNames.length < 2) polarizationSelect.parentElement.hidden = true;

    var renderBandpass = function () {
        if (!antennaNames.length || !directionNames.length) return;
        var selectedPol = polarizationSelect.value;
        var selectedPolarizations = selectedPol === "__all__"
            ? polarizationNames
            : [selectedPol];
        drawBandpassChart(
            amplitudeChart, bandpassData.amplitude, "amplitude",
            antennaSelect.value, directionSelect.value, selectedPolarizations,
            null, amplitudeRangeControls
        );
        drawBandpassChart(
            phaseChart, bandpassData.phase, "phase",
            antennaSelect.value, directionSelect.value, selectedPolarizations,
            referenceAntennaSelect.value, phaseRangeControls
        );
    };
    antennaSelect.addEventListener("change", renderBandpass);
    referenceAntennaSelect.addEventListener("change", renderBandpass);
    polarizationSelect.addEventListener("change", renderBandpass);
    directionSelect.addEventListener("change", renderBandpass);
    amplitudeRangeControls.minimum.addEventListener("input", renderBandpass);
    amplitudeRangeControls.maximum.addEventListener("input", renderBandpass);
    phaseRangeControls.minimum.addEventListener("input", renderBandpass);
    phaseRangeControls.maximum.addEventListener("input", renderBandpass);
    renderBandpass();
});
document.addEventListener("DOMContentLoaded", function () {
    // Reorder solution plots by cycle, direction or solution type, with a
    // heading per group. "#sort=cycle&filter=dir-03" preselects both.
    var orders = {
        cycle: ["sortCycle", "sortDirection", "sortSoltype", "sortName"],
        direction: ["sortDirection", "sortCycle", "sortSoltype", "sortName"],
        soltype: ["sortSoltype", "sortCycle", "sortDirection", "sortName"]
    };
    var labels = {
        cycle: function (item) {
            var cycle = item.dataset.sortCycle;
            return cycle === "other" ? "Other plots" : "Cycle " + cycle;
        },
        direction: function (item) {
            return item.dataset.sortDirection ? "Dir" + item.dataset.sortDirection : "No direction";
        },
        soltype: function (item) { return item.dataset.sortSoltype; }
    };
    document.querySelectorAll("[data-sort-controls]").forEach(function (controls) {
        var gallery = document.querySelector(controls.getAttribute("data-sort-controls"));
        if (!gallery) return;
        var items = Array.from(gallery.querySelectorAll("[data-sort-name]"));
        var headings = [];
        var updateHeadings = function () {
            headings.forEach(function (heading) {
                var hidden = !heading.groupItems.some(function (item) { return !item.hidden; });
                if (heading.hidden !== hidden) heading.hidden = hidden;
            });
        };
        var apply = function (key) {
            if (!orders[key]) key = controls.getAttribute("data-sort-default");
            var fields = orders[key];
            headings.forEach(function (heading) { heading.remove(); });
            headings = [];
            items.sort(function (a, b) {
                for (var i = 0; i < fields.length; i++) {
                    var x = a.dataset[fields[i]] || "\uffff";
                    var y = b.dataset[fields[i]] || "\uffff";
                    if (x < y) return -1;
                    if (x > y) return 1;
                }
                return 0;
            });
            var currentLabel = null;
            var heading = null;
            items.forEach(function (item) {
                var label = labels[key](item);
                if (label !== currentLabel) {
                    heading = document.createElement("h3");
                    heading.className = "gallery-group-heading";
                    heading.textContent = label;
                    heading.groupItems = [];
                    gallery.appendChild(heading);
                    headings.push(heading);
                    currentLabel = label;
                }
                heading.groupItems.push(item);
                gallery.appendChild(item);
            });
            controls.querySelectorAll("[data-sort-key]").forEach(function (button) {
                var active = button.getAttribute("data-sort-key") === key;
                button.classList.toggle("active", active);
                button.setAttribute("aria-pressed", active ? "true" : "false");
            });
            updateHeadings();
        };
        new MutationObserver(updateHeadings).observe(gallery, {
            subtree: true, attributes: true, attributeFilter: ["hidden"]
        });
        controls.querySelectorAll("[data-sort-key]").forEach(function (button) {
            button.addEventListener("click", function () {
                apply(button.getAttribute("data-sort-key"));
            });
        });
        var params = new URLSearchParams(window.location.hash.slice(1));
        apply(params.get("sort"));
        var filter = params.get("filter");
        if (filter) {
            var section = gallery.closest("main") || document;
            var filterButton = Array.from(section.querySelectorAll(".pill-btn[data-filter-value]"))
                .find(function (button) { return button.getAttribute("data-filter-value") === filter; });
            if (filterButton) filterButton.click();
        }
    });
});
document.addEventListener("DOMContentLoaded", function () {
    // Direction map: cycle selector and a pop-up with the details of the
    // clicked direction.
    document.querySelectorAll("[data-dircut]").forEach(function (player) {
        var cycles = JSON.parse(player.getAttribute("data-dircut-cycles") || "[]");
        var grid = player.querySelector("[data-dircut-grid]");
        var slider = player.querySelector("[data-dircut-slider]");
        var cycleOutput = player.querySelector("[data-dircut-cycle]");
        var play = player.querySelector("[data-dircut-play]");
        var interval = player.querySelector("[data-dircut-interval]");
        var intervalOutput = player.querySelector("[data-dircut-interval-output]");
        var size = player.querySelector("[data-dircut-size]");
        var tiles = Array.from(player.querySelectorAll("[data-dircut-tile]")).map(function (tile) {
            return {
                element: tile,
                frames: JSON.parse(tile.getAttribute("data-frames") || "{}"),
                added: tile.getAttribute("data-added"),
                image: tile.querySelector("[data-dircut-image]"),
                link: tile.querySelector("[data-dircut-link]"),
                missing: tile.querySelector("[data-dircut-missing]"),
                badge: tile.querySelector("[data-dircut-badge]")
            };
        });
        var index = cycles.length - 1;
        var timer = null;
        var preloaded = false;
        if (!cycles.length || !tiles.length) return;

        var show = function (newIndex) {
            index = (newIndex + cycles.length) % cycles.length;
            var cycle = cycles[index];
            slider.value = String(index);
            cycleOutput.textContent = "Cycle " + cycle;
            tiles.forEach(function (tile) {
                var src = tile.frames[cycle];
                tile.element.classList.toggle("dircut-empty", !src);
                tile.missing.hidden = Boolean(src);
                if (src) {
                    tile.image.src = src;
                    tile.image.alt = tile.image.alt.replace(/cycle \S+$/, "cycle " + cycle);
                    tile.link.href = src;
                }
                tile.badge.hidden = !(tile.added && Number(cycle) < Number(tile.added));
            });
        };
        var preload = function () {
            if (preloaded) return;
            preloaded = true;
            tiles.forEach(function (tile) {
                Object.keys(tile.frames).forEach(function (cycle) {
                    var image = new Image();
                    image.src = tile.frames[cycle];
                });
            });
        };
        var schedule = function () {
            // hold the last cycle a little longer before starting over
            var delay = Number(interval.value) * (index === cycles.length - 1 ? 2 : 1);
            timer = window.setTimeout(function () {
                show(index + 1);
                schedule();
            }, delay);
        };
        var stop = function () {
            if (timer !== null) window.clearTimeout(timer);
            timer = null;
            play.textContent = "Play";
            play.setAttribute("aria-pressed", "false");
        };
        var start = function () {
            preload();
            play.textContent = "Pause";
            play.setAttribute("aria-pressed", "true");
            if (timer !== null) window.clearTimeout(timer);
            schedule();
        };
        play.addEventListener("click", function () {
            if (timer === null) start();
            else stop();
        });
        player.querySelectorAll("[data-dircut-step]").forEach(function (button) {
            button.addEventListener("click", function () {
                stop();
                show(index + Number(button.getAttribute("data-dircut-step")));
            });
        });
        slider.addEventListener("input", function () {
            stop();
            show(Number(slider.value));
        });
        interval.addEventListener("input", function () {
            intervalOutput.textContent = interval.value + " ms";
            if (timer !== null) start();
        });
        size.addEventListener("change", function () {
            var native = size.value === "native";
            grid.classList.toggle("dircut-native", native);
            grid.style.setProperty("--dircut-size", native ? "120px" : size.value + "px");
        });
        show(index);
        if (cycles.length > 1 && !(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches)) {
            show(0);
            start();
        }
    });

    // Cycle differences: choose the view (latest cycle, cycle step, first cycle), the order and the panel size
    document.querySelectorAll("[data-cycdiff]").forEach(function (block) {
        var grid = block.querySelector("[data-cycdiff-grid]");
        var buttons = Array.from(block.querySelectorAll("[data-cycdiff-lag]"));
        var tiles = Array.from(block.querySelectorAll("[data-cycdiff-tile]"));
        var groups = Array.from(block.querySelectorAll("[data-cycdiff-lag-group]"));
        var scaleButtons = Array.from(block.querySelectorAll("[data-cycdiff-scale]"));
        scaleButtons.forEach(function (button) {
            button.addEventListener("click", function () {
                var scale = button.getAttribute("data-cycdiff-scale");
                block.setAttribute("data-scale", scale);
                scaleButtons.forEach(function (other) {
                    var active = other === button;
                    other.classList.toggle("active", active);
                    other.setAttribute("aria-pressed", active ? "true" : "false");
                });
                block.querySelectorAll("[data-cycdiff-image]").forEach(function (image) {
                    var src = image.getAttribute(scale === "panel" ? "data-src-panel" : "data-src-shared");
                    image.src = src;
                    var link = image.closest("[data-cycdiff-link]");
                    if (link) link.href = src;
                });
            });
        });
        var order = block.querySelector("[data-cycdiff-order]");
        var size = block.querySelector("[data-cycdiff-size]");
        var showView = function (selected) {
            var view = selected.getAttribute("data-cycdiff-lag");
            var chart = selected.getAttribute("data-cycdiff-chart") || view;
            buttons.forEach(function (button) {
                var active = button === selected;
                button.classList.toggle("active", active);
                button.setAttribute("aria-pressed", active ? "true" : "false");
            });
            tiles.forEach(function (tile) { tile.hidden = tile.getAttribute("data-view") !== view; });
            groups.forEach(function (group) {
                if (group.getAttribute("data-cycdiff-lag-group") === chart) group.removeAttribute("hidden");
                else group.setAttribute("hidden", "");
            });
        };
        buttons.forEach(function (button) {
            button.addEventListener("click", function () { showView(button); });
        });
        if (order) order.addEventListener("change", function () {
            var sign = order.value === "asc" ? 1 : -1;
            tiles.sort(function (a, b) {
                return sign * ((Number(a.getAttribute("data-cycle")) - Number(b.getAttribute("data-cycle")))
                               || (Number(a.getAttribute("data-reference")) - Number(b.getAttribute("data-reference"))));
            }).forEach(function (tile) { grid.appendChild(tile); });
        });
        if (size) size.addEventListener("change", function () {
            grid.style.setProperty("--cycdiff-size", size.value + "px");
        });
    });

    document.querySelectorAll("[data-dirmap]").forEach(function (map) {
        var data = JSON.parse(map.getAttribute("data-dirmap-directions") || "{}");
        var select = map.querySelector("[data-dirmap-cycle]");
        var popup = map.querySelector("[data-dirmap-popup]");
        var figure = map.querySelector(".dirmap-figure");
        var selected = null;
        var currentCycle = function () {
            var visible = map.querySelector(".dirmap-cycle:not([hidden])");
            return visible ? visible.getAttribute("data-cycle") : null;
        };
        var close = function () {
            popup.hidden = true;
            if (selected) selected.classList.remove("dirmap-selected");
            selected = null;
        };
        var row = function (label, value) {
            var tr = document.createElement("tr");
            var th = document.createElement("th");
            var td = document.createElement("td");
            th.textContent = label;
            td.textContent = value;
            tr.appendChild(th);
            tr.appendChild(td);
            return tr;
        };
        var open = function (marker) {
            var records = data[currentCycle()] || [];
            var record = records[Number(marker.getAttribute("data-index"))];
            if (!record) return;
            if (selected) selected.classList.remove("dirmap-selected");
            selected = marker;
            marker.classList.add("dirmap-selected");
            popup.textContent = "";
            var closeButton = document.createElement("button");
            closeButton.type = "button";
            closeButton.className = "dirmap-popup-close";
            closeButton.setAttribute("aria-label", "Close");
            closeButton.textContent = "\u00d7";
            closeButton.addEventListener("click", close);
            popup.appendChild(closeButton);
            var heading = document.createElement("h3");
            heading.textContent = record.name;
            popup.appendChild(heading);
            var table = document.createElement("table");
            table.appendChild(row("RA", record.ra));
            table.appendChild(row("Dec", record.dec));
            table.appendChild(row("From phase centre", record.distance));
            if (record.added) table.appendChild(row("Added", record.added));
            if (record.aflux) table.appendChild(row("Apparent flux", record.aflux));
            if (record.tflux) table.appendChild(row("Total flux", record.tflux));
            record.settings.forEach(function (setting) {
                table.appendChild(row(setting[0], setting[1]));
            });
            popup.appendChild(table);
            if (record.links.length) {
                var linkHeading = document.createElement("p");
                linkHeading.className = "dirmap-popup-subhead";
                linkHeading.textContent = record.links.length > 1
                    ? "Solution plots per measurement set (" + record.links.length + ")"
                    : "Solution plots";
                popup.appendChild(linkHeading);
                var list = document.createElement("div");
                list.className = "dirmap-popup-links";
                record.links.forEach(function (link) {
                    var anchor = document.createElement("a");
                    anchor.href = link[1];
                    anchor.title = link[2] || link[0];
                    anchor.textContent = record.links.length > 1 ? link[0] : "Open solution plots of " + record.name;
                    list.appendChild(anchor);
                });
                popup.appendChild(list);
            }
            popup.hidden = false;
            var box = figure.getBoundingClientRect();
            var mark = marker.querySelector("circle").getBoundingClientRect();
            var left = mark.right - box.left + 8;
            if (left + popup.offsetWidth > box.width) {
                left = Math.max(0, mark.left - box.left - popup.offsetWidth - 8);
            }
            var top = Math.min(
                Math.max(0, mark.top - box.top - 10),
                Math.max(0, box.height - popup.offsetHeight)
            );
            popup.style.left = left + "px";
            popup.style.top = top + "px";
        };
        map.querySelectorAll(".dirmap-marker").forEach(function (marker) {
            marker.addEventListener("click", function (event) {
                event.stopPropagation();
                open(marker);
            });
            marker.addEventListener("keydown", function (event) {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    open(marker);
                }
            });
        });
        popup.addEventListener("click", function (event) { event.stopPropagation(); });
        document.addEventListener("click", close);
        document.addEventListener("keydown", function (event) {
            if (event.key === "Escape") close();
        });
        if (select) {
            select.addEventListener("change", function () {
                close();
                // SVG elements ignore the hidden property; toggle the attribute.
                map.querySelectorAll(".dirmap-cycle").forEach(function (group) {
                    group.toggleAttribute("hidden", group.getAttribute("data-cycle") !== select.value);
                });
            });
        }
    });
});
"""


# Reusable inline-SVG chart helpers (all-antenna overlays with an include /
# exclude checklist, and series charts with error bars), plus the scripts of
# the bandpass overlay view and the Polarisation page.
# Live styling of a running facetselfcal (see _live_body_attributes): html.run-live while the live
# pages of the resource monitor send heartbeats, and the elapsed time counting up.
_LIVE_RUN_JS = r"""
(function () {
    var body = document.body;
    if (!body || body.getAttribute("data-run-status") !== "running") return;
    var root = document.documentElement;
    var STALE_SECONDS = 300;
    var lastBeat = null;
    var started = Number(body.getAttribute("data-run-started"));

    function formatElapsed(seconds) {
        seconds = Math.max(0, Math.round(seconds));
        var hours = Math.floor(seconds / 3600);
        var minutes = Math.floor((seconds % 3600) / 60);
        var rest = seconds % 60;
        if (hours > 0) return hours + "h " + minutes + "m " + rest + "s";
        if (minutes > 0) return minutes + "m " + rest + "s";
        return rest + "s";
    }

    function update() {
        var live = lastBeat !== null && Date.now() / 1000 - lastBeat < STALE_SECONDS;
        root.classList.toggle("run-live", live);
        if (!live || !Number.isFinite(started)) return;
        var text = formatElapsed(Date.now() / 1000 - started);
        document.querySelectorAll("[data-elapsed-tick]").forEach(function (node) {
            node.textContent = text;
        });
        document.querySelectorAll(".header-subtitle").forEach(function (node) {
            node.textContent = node.textContent.replace(
                /Elapsed: (\d+h )?(\d+m )?\d+s/, "Elapsed: " + text
            );
        });
    }

    window.addEventListener("message", function (event) {
        var data = event.data;
        if (!data || data.type !== "facetselfcal-live") return;
        if (data.live === false) {
            lastBeat = null;
        } else if (Number.isFinite(Number(data.updated))) {
            lastBeat = Math.max(lastBeat || 0, Number(data.updated));
        }
        update();
    });

    // pages without a live frame load the small status page only for its heartbeat
    if (!document.querySelector('iframe[src$="status-live.html"]')) {
        var frame = document.createElement("iframe");
        frame.src = (body.getAttribute("data-report-root") || "") + "status-live.html";
        frame.hidden = true;
        frame.tabIndex = -1;
        frame.setAttribute("aria-hidden", "true");
        frame.setAttribute("title", "Run heartbeat");
        body.appendChild(frame);
    }
    window.setInterval(update, 1000);
    update();
})();
"""


_CHART_OVERLAY_JS = r"""
var FacetselfcalCharts = (function () {
    "use strict";
    var svgNamespace = "http://www.w3.org/2000/svg";
    var margin = { left: 76, right: 22, top: 30, bottom: 58 };

    var append = function (parent, tag, attributes, text) {
        var element = document.createElementNS(svgNamespace, tag);
        Object.keys(attributes || {}).forEach(function (name) {
            var value = attributes[name];
            if (value !== undefined && value !== null) element.setAttribute(name, value);
        });
        if (text !== undefined) element.textContent = text;
        parent.appendChild(element);
        return element;
    };
    var isNumber = function (value) {
        return typeof value === "number" && isFinite(value);
    };
    var formatTick = function (value, span) {
        if (Math.abs(value) < Math.abs(span) * 1e-9) value = 0;
        return Number(value.toPrecision(4)).toString();
    };
    // Distinct colours for many curves (golden-angle hue steps).
    var curveColor = function (index) {
        var hue = (index * 137.508) % 360;
        var lightness = index % 2 ? 36 : 46;
        return "hsl(" + hue.toFixed(1) + ", 68%, " + lightness + "%)";
    };
    // Average consecutive samples so that at most maxPoints remain. With a
    // period (degrees), values are averaged as angles.
    var decimate = function (xs, ys, maxPoints, period) {
        var count = Math.min(xs.length, ys.length);
        if (!maxPoints || count <= maxPoints) {
            return { x: xs.slice(0, count), y: ys.slice(0, count) };
        }
        var block = Math.ceil(count / maxPoints);
        var outX = [];
        var outY = [];
        for (var start = 0; start < count; start += block) {
            var stop = Math.min(count, start + block);
            var sumX = 0, sumY = 0, sumCos = 0, sumSin = 0, used = 0, allX = 0, allCount = 0;
            for (var index = start; index < stop; index += 1) {
                var xv = xs[index];
                var yv = ys[index];
                if (!isNumber(xv)) continue;
                allX += xv;
                allCount += 1;
                if (!isNumber(yv)) continue;
                used += 1;
                sumX += xv;
                if (period) {
                    var angle = yv / period * 2 * Math.PI;
                    sumCos += Math.cos(angle);
                    sumSin += Math.sin(angle);
                } else {
                    sumY += yv;
                }
            }
            if (!used) {
                outX.push(allCount ? allX / allCount : null);
                outY.push(null);
                continue;
            }
            outX.push(sumX / used);
            outY.push(period ? Math.atan2(sumSin, sumCos) / (2 * Math.PI) * period : sumY / used);
        }
        return { x: outX, y: outY };
    };
    var prepare = function (svg, width, height, label) {
        while (svg.firstChild) svg.removeChild(svg.firstChild);
        svg.setAttribute("viewBox", "0 0 " + width + " " + height);
        svg.setAttribute("role", "img");
        if (label) svg.setAttribute("aria-label", label);
        svg.classList.remove("overlay-highlighting");
        svg._overlay = null;
        return {
            width: width,
            height: height,
            plotWidth: width - margin.left - margin.right,
            plotHeight: height - margin.top - margin.bottom
        };
    };
    var emptyMessage = function (svg, frame, text) {
        append(svg, "text", {
            x: frame.width / 2, y: frame.height / 2,
            "text-anchor": "middle", class: "bandpass-empty"
        }, text);
    };
    var valueRange = function (values, padFraction, fixedMin, fixedMax, nonNegative) {
        var low = Infinity;
        var high = -Infinity;
        values.forEach(function (value) {
            if (value < low) low = value;
            if (value > high) high = value;
        });
        if (!isFinite(low)) {
            low = 0;
            high = 1;
        }
        var pad = (high - low) * padFraction;
        if (!(pad > 0)) pad = Math.max(Math.abs(high) * 0.05, 0.5);
        if (nonNegative && low >= 0) low = Math.max(0, low - pad); else low -= pad;
        high += pad;
        if (isNumber(fixedMin)) low = fixedMin;
        if (isNumber(fixedMax)) high = fixedMax;
        if (!(high > low)) high = low + 1;
        return [low, high];
    };
    var drawFrame = function (svg, frame, xRange, yRange, xLabel, yLabel) {
        var x = function (value) {
            return margin.left + (value - xRange[0]) / (xRange[1] - xRange[0]) * frame.plotWidth;
        };
        var y = function (value) {
            return margin.top + (yRange[1] - value) / (yRange[1] - yRange[0]) * frame.plotHeight;
        };
        var clipId = (svg.id || "chart") + "-clip";
        var clip = append(append(svg, "defs"), "clipPath", {
            id: clipId, clipPathUnits: "userSpaceOnUse"
        });
        append(clip, "rect", {
            x: margin.left, y: margin.top, width: frame.plotWidth, height: frame.plotHeight
        });
        for (var tick = 0; tick <= 4; tick += 1) {
            var fraction = tick / 4;
            var xTick = xRange[0] + fraction * (xRange[1] - xRange[0]);
            append(svg, "line", {
                x1: x(xTick), y1: margin.top, x2: x(xTick), y2: margin.top + frame.plotHeight,
                class: "bandpass-grid"
            });
            append(svg, "text", {
                x: x(xTick), y: margin.top + frame.plotHeight + 22,
                "text-anchor": "middle", class: "bandpass-axis"
            }, formatTick(xTick, xRange[1] - xRange[0]));
            var yTick = yRange[1] - fraction * (yRange[1] - yRange[0]);
            append(svg, "line", {
                x1: margin.left, y1: y(yTick), x2: margin.left + frame.plotWidth, y2: y(yTick),
                class: "bandpass-grid"
            });
            append(svg, "text", {
                x: margin.left - 10, y: y(yTick), "text-anchor": "end",
                "dominant-baseline": "middle", class: "bandpass-axis"
            }, formatTick(yTick, yRange[1] - yRange[0]));
        }
        append(svg, "text", {
            x: margin.left + frame.plotWidth / 2, y: frame.height - 8,
            "text-anchor": "middle", class: "bandpass-axis-title"
        }, xLabel || "");
        var middle = margin.top + frame.plotHeight / 2;
        append(svg, "text", {
            x: 18, y: middle, transform: "rotate(-90 18 " + middle + ")",
            "text-anchor": "middle", class: "bandpass-axis-title"
        }, yLabel || "");
        return { x: x, y: y, clip: "url(#" + clipId + ")" };
    };
    // SVG path data; breaks at missing samples and (with a period) at wraps.
    var pathData = function (xs, ys, scale, period) {
        var segments = [];
        var current = [];
        var previous = null;
        var flush = function () {
            if (current.length) segments.push(current);
            current = [];
        };
        for (var index = 0; index < xs.length; index += 1) {
            var xv = xs[index];
            var yv = ys[index];
            if (!isNumber(xv) || !isNumber(yv)) {
                flush();
                previous = null;
                continue;
            }
            if (period && previous !== null && Math.abs(yv - previous) > period / 2) flush();
            current.push(scale.x(xv).toFixed(1) + " " + scale.y(yv).toFixed(1));
            previous = yv;
        }
        flush();
        return segments.map(function (segment) {
            // a single sample is drawn as a dot (zero-length segment, round cap)
            return "M" + segment.join(" L") + (segment.length === 1 ? " l0 0" : "");
        }).join(" ");
    };

    // options: curves [{key, label, color, x: [], y: [], bold}], xLabel, yLabel,
    // yMin, yMax (fixed axis limits), nonNegative (no padding below zero),
    // period (wrap in degrees), maxPoints,
    // emptyText, onHover(key or null), highlight (key), ariaLabel.
    var drawOverlay = function (svg, options) {
        var frame = prepare(svg, options.width || 940, options.height || 330, options.ariaLabel);
        var maxPoints = options.maxPoints || 1000;
        var curves = (options.curves || []).map(function (curve) {
            var reduced = decimate(curve.x || [], curve.y || [], maxPoints, options.period);
            return {
                key: curve.key, label: curve.label || curve.key, color: curve.color,
                bold: Boolean(curve.bold), x: reduced.x, y: reduced.y
            };
        }).filter(function (curve) {
            return curve.y.some(isNumber);
        });
        if (!curves.length) {
            emptyMessage(svg, frame, options.emptyText || "No valid samples for this selection.");
            return;
        }
        var xs = [];
        var ys = [];
        curves.forEach(function (curve) {
            curve.x.forEach(function (xv, index) {
                if (isNumber(xv) && isNumber(curve.y[index])) {
                    xs.push(xv);
                    ys.push(curve.y[index]);
                }
            });
        });
        var xRange = [Infinity, -Infinity];
        xs.forEach(function (value) {
            if (value < xRange[0]) xRange[0] = value;
            if (value > xRange[1]) xRange[1] = value;
        });
        if (xRange[0] === xRange[1]) xRange = [xRange[0] - 0.5, xRange[1] + 0.5];
        var yRange = valueRange(ys, 0.06, options.yMin, options.yMax, options.nonNegative);
        var scale = drawFrame(svg, frame, xRange, yRange, options.xLabel, options.yLabel);
        var lineGroup = append(svg, "g", { "clip-path": scale.clip });
        var hitGroup = append(svg, "g", { "clip-path": scale.clip });
        var lines = {};
        var labels = {};
        curves.forEach(function (curve) {
            var d = pathData(curve.x, curve.y, scale, options.period);
            lines[curve.key] = append(lineGroup, "path", {
                d: d, stroke: curve.color, "data-curve": curve.key,
                class: "overlay-line" + (curve.bold ? " overlay-line-bold" : "")
            });
            labels[curve.key] = curve.label;
            var hit = append(hitGroup, "path", { d: d, class: "overlay-hit", "data-curve": curve.key });
            append(hit, "title", {}, curve.label);
            hit.addEventListener("mouseenter", function () {
                if (options.onHover) options.onHover(curve.key);
            });
            hit.addEventListener("mouseleave", function () {
                if (options.onHover) options.onHover(null);
            });
        });
        var hoverLabel = append(svg, "text", {
            x: margin.left + frame.plotWidth, y: 18, "text-anchor": "end",
            class: "overlay-hover-label"
        });
        svg._overlay = { lines: lines, labels: labels, lineGroup: lineGroup, hoverLabel: hoverLabel };
        if (options.highlight) highlight(svg, options.highlight);
    };
    var highlight = function (svg, key) {
        var state = svg && svg._overlay;
        if (!state) return;
        var active = Boolean(key && state.lines[key]);
        svg.classList.toggle("overlay-highlighting", active);
        Object.keys(state.lines).forEach(function (name) {
            state.lines[name].classList.toggle("is-highlighted", name === key);
        });
        if (active) state.lineGroup.appendChild(state.lines[key]);
        state.hoverLabel.textContent = active ? state.labels[key] : "";
    };
    // Include/exclude list. items: [{key, label, color, flagged, flagText,
    // checked}]; options: title, onChange(), onHover(key or null).
    var checklist = function (container, items, options) {
        options = options || {};
        while (container.firstChild) container.removeChild(container.firstChild);
        var head = document.createElement("div");
        head.className = "overlay-panel-head";
        var title = document.createElement("strong");
        title.textContent = options.title || "Antennas";
        var count = document.createElement("span");
        head.appendChild(title);
        head.appendChild(count);
        var buttons = document.createElement("div");
        buttons.className = "overlay-panel-buttons";
        var list = document.createElement("ul");
        list.className = "overlay-list";
        var boxes = {};
        var entries = {};
        var selected = function () {
            return items.filter(function (item) { return boxes[item.key].checked; })
                .map(function (item) { return item.key; });
        };
        var updateCount = function () {
            count.textContent = selected().length + " / " + items.length;
        };
        var changed = function () {
            updateCount();
            if (options.onChange) options.onChange();
        };
        items.forEach(function (item) {
            var entry = document.createElement("li");
            entry.setAttribute("data-curve", item.key);
            if (item.flagged) entry.classList.add("is-flagged");
            var label = document.createElement("label");
            var box = document.createElement("input");
            box.type = "checkbox";
            box.checked = item.checked !== false;
            box.addEventListener("change", changed);
            var swatch = document.createElement("span");
            swatch.className = "overlay-swatch";
            swatch.style.background = item.color;
            var name = document.createElement("span");
            name.className = "overlay-name";
            name.textContent = item.label || item.key;
            label.appendChild(box);
            label.appendChild(swatch);
            label.appendChild(name);
            if (item.flagged) {
                var flag = document.createElement("span");
                flag.className = "overlay-flag";
                flag.textContent = item.flagText || "flagged";
                label.appendChild(flag);
            }
            entry.appendChild(label);
            entry.addEventListener("mouseenter", function () {
                if (options.onHover) options.onHover(item.key);
            });
            entry.addEventListener("mouseleave", function () {
                if (options.onHover) options.onHover(null);
            });
            list.appendChild(entry);
            boxes[item.key] = box;
            entries[item.key] = entry;
        });
        [
            ["All", function () { return true; }],
            ["None", function () { return false; }],
            ["Invert", function (box) { return !box.checked; }]
        ].forEach(function (action) {
            var button = document.createElement("button");
            button.type = "button";
            button.textContent = action[0];
            button.addEventListener("click", function () {
                Object.keys(boxes).forEach(function (key) {
                    boxes[key].checked = action[1](boxes[key]);
                });
                changed();
            });
            buttons.appendChild(button);
        });
        container.appendChild(head);
        container.appendChild(buttons);
        container.appendChild(list);
        updateCount();
        return {
            selected: selected,
            highlight: function (key) {
                Object.keys(entries).forEach(function (name) {
                    entries[name].classList.toggle("is-highlighted", name === key);
                });
            }
        };
    };
    // options: series [{label, color, points: [{x, y, err}], line, markers,
    // hollow, dashed}], xLabel, yLabel, zeroLine, width, height, emptyText.
    var drawSeries = function (svg, options) {
        var frame = prepare(svg, options.width || 600, options.height || 280, options.ariaLabel);
        var series = (options.series || []).map(function (item) {
            return Object.assign({}, item, {
                points: (item.points || []).filter(function (point) {
                    return point && isNumber(point.x) && isNumber(point.y);
                })
            });
        }).filter(function (item) { return item.points.length; });
        if (!series.length) {
            emptyMessage(svg, frame, options.emptyText || "No valid samples.");
            return;
        }
        var xs = [];
        var ys = [];
        series.forEach(function (item) {
            item.points.forEach(function (point) {
                xs.push(point.x);
                ys.push(point.y);
                if (item.errors && isNumber(point.err)) {
                    ys.push(point.y - point.err);
                    ys.push(point.y + point.err);
                }
            });
        });
        if (options.zeroLine) ys.push(0);
        var xRange = valueRange(xs, 0.04, null, null);
        var yRange = valueRange(ys, 0.08, options.yMin, options.yMax);
        var scale = drawFrame(svg, frame, xRange, yRange, options.xLabel, options.yLabel);
        if (options.zeroLine && yRange[0] < 0 && yRange[1] > 0) {
            append(svg, "line", {
                x1: margin.left, x2: margin.left + frame.plotWidth,
                y1: scale.y(0), y2: scale.y(0), class: "series-zero"
            });
        }
        var group = append(svg, "g", { "clip-path": scale.clip });
        var legendX = margin.left;
        series.forEach(function (item) {
            if (item.line) {
                append(group, "path", {
                    d: pathData(
                        item.points.map(function (point) { return point.x; }),
                        item.points.map(function (point) { return point.y; }),
                        scale, null
                    ),
                    stroke: item.color,
                    class: "series-line" + (item.dashed ? " series-dashed" : "")
                });
            }
            item.points.forEach(function (point) {
                if (item.errors && isNumber(point.err) && point.err > 0) {
                    append(group, "line", {
                        x1: scale.x(point.x), x2: scale.x(point.x),
                        y1: scale.y(point.y - point.err), y2: scale.y(point.y + point.err),
                        stroke: item.color, class: "series-errorbar"
                    });
                }
                if (item.markers) {
                    var marker = append(group, "circle", {
                        cx: scale.x(point.x), cy: scale.y(point.y), r: 3.6,
                        fill: item.hollow ? "var(--surface)" : item.color,
                        stroke: item.color, "stroke-width": 1.6
                    });
                    append(marker, "title", {}, item.label + ": " +
                        Number(point.y.toPrecision(4)) +
                        (isNumber(point.err) ? " ± " + Number(point.err.toPrecision(3)) : "") +
                        " at " + Number(point.x.toPrecision(6)));
                }
            });
            if (item.line) {
                append(svg, "line", {
                    x1: legendX, y1: 14, x2: legendX + 20, y2: 14, stroke: item.color,
                    class: "series-line" + (item.dashed ? " series-dashed" : "")
                });
            }
            if (item.markers) {
                append(svg, "circle", {
                    cx: legendX + 10, cy: 14, r: 3.6,
                    fill: item.hollow ? "var(--surface)" : item.color,
                    stroke: item.color, "stroke-width": 1.6
                });
            }
            var legendText = append(svg, "text", { x: legendX + 26, y: 18, class: "bandpass-axis" }, item.label);
            // next entry after this label (its measured width, or an estimate while the chart is hidden)
            var labelWidth = legendText.getComputedTextLength ? legendText.getComputedTextLength() : 0;
            legendX += 26 + (labelWidth > 0 ? labelWidth : 6.2 * String(item.label).length) + 18;
        });
    };
    return {
        curveColor: curveColor,
        decimate: decimate,
        drawOverlay: drawOverlay,
        highlight: highlight,
        checklist: checklist,
        drawSeries: drawSeries
    };
})();

document.addEventListener("DOMContentLoaded", function () {
    // Bandpass detail page: all antennas overlaid.
    var amplitudeSvg = document.getElementById("bandpass-overlay-amplitude");
    var phaseSvg = document.getElementById("bandpass-overlay-phase");
    var panelNode = document.getElementById("bandpass-overlay-antennas");
    var dataNode = document.getElementById("bandpass-data");
    if (!amplitudeSvg || !phaseSvg || !panelNode || !dataNode) return;
    var charts = FacetselfcalCharts;
    var data = JSON.parse(dataNode.textContent || "{}");
    var amplitude = data.amplitude || null;
    var phase = data.phase || null;
    var polarizationSelect = document.getElementById("bandpass-overlay-polarization");
    var referenceSelect = document.getElementById("bandpass-reference-antenna");
    var directionSelect = document.getElementById("bandpass-direction");
    var union = function (lists) {
        var result = [];
        lists.forEach(function (values) {
            (values || []).forEach(function (value) {
                if (result.indexOf(value) < 0) result.push(value);
            });
        });
        return result;
    };
    var antennas = union([amplitude && amplitude.antennas, phase && phase.antennas]);
    var polarizations = union([amplitude && amplitude.polarizations, phase && phase.polarizations]);
    polarizations.forEach(function (name) {
        var option = document.createElement("option");
        option.value = name;
        option.textContent = name;
        polarizationSelect.appendChild(option);
    });
    if (polarizations.length < 2) polarizationSelect.parentElement.hidden = true;
    var hasData = function (solution, antenna) {
        if (!solution) return false;
        return solution.directions.some(function (direction) {
            var values = solution.series[direction] && solution.series[direction][antenna];
            return Boolean(values) && Object.keys(values).some(function (pol) {
                return values[pol].some(function (value) { return value !== null; });
            });
        });
    };
    var colors = {};
    var items = antennas.map(function (name, index) {
        colors[name] = charts.curveColor(index);
        return {
            key: name, label: name, color: colors[name],
            flagged: !hasData(amplitude, name) && !hasData(phase, name),
            flagText: "flagged"
        };
    });
    var panel = null;
    var hover = function (key) {
        charts.highlight(amplitudeSvg, key);
        charts.highlight(phaseSvg, key);
        if (panel) panel.highlight(key);
    };
    var curvesFor = function (solution, isPhase, selected) {
        if (!solution) return [];
        var polarization = polarizationSelect.value;
        var direction = directionSelect && solution.series[directionSelect.value]
            ? directionSelect.value
            : solution.directions[0];
        var block = solution.series[direction] || {};
        var reference = referenceSelect ? referenceSelect.value : "";
        var referenceValues = isPhase && reference && block[reference]
            ? (block[reference][polarization] || [])
            : null;
        return selected.map(function (name) {
            var values = block[name] && block[name][polarization] ? block[name][polarization] : [];
            return {
                key: name, label: name, color: colors[name], x: solution.frequencies_mhz,
                y: values.map(function (value, channel) {
                    if (value === null || value === undefined) return null;
                    if (!isPhase) return value;
                    if (referenceValues) {
                        var referenceValue = referenceValues[channel];
                        if (referenceValue === null || referenceValue === undefined) return null;
                        value -= referenceValue;
                    }
                    return Math.atan2(Math.sin(value), Math.cos(value)) * 180 / Math.PI;
                })
            };
        });
    };
    var render = function () {
        var selected = panel ? panel.selected() : antennas;
        charts.drawOverlay(amplitudeSvg, {
            curves: curvesFor(amplitude, false, selected),
            xLabel: "Frequency (MHz)", yLabel: "Gain amplitude", nonNegative: true,
            ariaLabel: "Bandpass amplitude of all selected antennas",
            emptyText: "No amplitude solutions for this selection.", onHover: hover
        });
        charts.drawOverlay(phaseSvg, {
            curves: curvesFor(phase, true, selected),
            xLabel: "Frequency (MHz)", yLabel: "Relative phase (degrees)",
            yMin: -180, yMax: 180, period: 360,
            ariaLabel: "Bandpass phase of all selected antennas",
            emptyText: "No phase solutions for this selection.", onHover: hover
        });
    };
    panel = charts.checklist(panelNode, items, { title: "Antennas", onChange: render, onHover: hover });
    [polarizationSelect, referenceSelect, directionSelect].forEach(function (select) {
        if (select) select.addEventListener("change", render);
    });
    render();
});

document.addEventListener("DOMContentLoaded", function () {
    // Polarisation page (--meerkatcal).
    var dataNode = document.getElementById("polarisation-data");
    if (!dataNode) return;
    var charts = FacetselfcalCharts;
    var data = JSON.parse(dataNode.textContent || "{}");

    var leakage = data.leakage;
    var leakageAmplitude = document.getElementById("leakage-amplitude");
    var leakagePhase = document.getElementById("leakage-phase");
    var leakagePanelNode = document.getElementById("leakage-antennas");
    var termSelect = document.getElementById("leakage-term");
    if (leakage && leakageAmplitude && leakagePhase && leakagePanelNode && termSelect) {
        var leakageColors = {};
        var leakageItems = leakage.antennas.map(function (name, index) {
            leakageColors[name] = charts.curveColor(index);
            return {
                key: name, label: name, color: leakageColors[name],
                flagged: leakage.flagged.indexOf(name) >= 0, flagText: "flagged"
            };
        });
        var leakagePanel = null;
        var leakageHover = function (key) {
            charts.highlight(leakageAmplitude, key);
            charts.highlight(leakagePhase, key);
            if (leakagePanel) leakagePanel.highlight(key);
        };
        var renderLeakage = function () {
            var term = termSelect.value;
            var series = leakage.series[term] || { amplitude: {}, phase: {} };
            var selected = leakagePanel ? leakagePanel.selected() : leakage.antennas;
            var curves = function (quantity) {
                return selected.map(function (name) {
                    return {
                        key: name, label: name, color: leakageColors[name],
                        x: leakage.frequencies_mhz, y: series[quantity][name] || []
                    };
                });
            };
            var termLabel = term === "dY" ? "d_Y" : "d_X";
            charts.drawOverlay(leakageAmplitude, {
                curves: curves("amplitude"), xLabel: "Frequency (MHz)",
                yLabel: "|" + termLabel + "| (%)", nonNegative: true, onHover: leakageHover,
                ariaLabel: "Leakage amplitude " + termLabel + " of all selected antennas",
                emptyText: "No leakage solutions for this selection."
            });
            charts.drawOverlay(leakagePhase, {
                curves: curves("phase"), xLabel: "Frequency (MHz)",
                yLabel: "arg " + termLabel + " (degrees)", yMin: -180, yMax: 180, period: 360,
                onHover: leakageHover,
                ariaLabel: "Leakage phase " + termLabel + " of all selected antennas",
                emptyText: "No leakage solutions for this selection."
            });
        };
        leakagePanel = charts.checklist(leakagePanelNode, leakageItems, {
            title: "Antennas", onChange: renderLeakage, onHover: leakageHover
        });
        termSelect.addEventListener("change", renderLeakage);
        renderLeakage();
    }

    var xf = data.xf;
    var xfSvg = document.getElementById("xf-theta");
    var xfPanelNode = document.getElementById("xf-curves");
    if (xf && xfSvg && xfPanelNode) {
        var xfColors = {};
        var scanIndex = 0;
        var xfItems = xf.curves.map(function (curve) {
            xfColors[curve.key] = curve.applied ? "#0f172a" : charts.curveColor(scanIndex++);
            return { key: curve.key, label: curve.label, color: xfColors[curve.key] };
        });
        var xfPanel = null;
        var xfHover = function (key) {
            charts.highlight(xfSvg, key);
            if (xfPanel) xfPanel.highlight(key);
        };
        var renderXf = function () {
            var selected = xfPanel ? xfPanel.selected() : [];
            charts.drawOverlay(xfSvg, {
                curves: xf.curves.filter(function (curve) {
                    return selected.indexOf(curve.key) >= 0;
                }).map(function (curve) {
                    return {
                        key: curve.key, label: curve.label, color: xfColors[curve.key],
                        bold: curve.applied, x: curve.frequencies_mhz, y: curve.theta_deg
                    };
                }),
                xLabel: "Frequency (MHz)", yLabel: "Cross-hand phase (degrees)",
                yMin: -180, yMax: 180, period: 360, onHover: xfHover,
                ariaLabel: "Cross-hand phase versus frequency",
                emptyText: "No cross-hand phase solutions selected."
            });
        };
        xfPanel = charts.checklist(xfPanelNode, xfItems, {
            title: "Solutions", onChange: renderXf, onHover: xfHover
        });
        renderXf();
    }

    var measuredColor = "#2563eb";
    var modelColor = "#c2410c";
    var uncorrColor = "#7c3aed";
    Array.prototype.forEach.call(document.querySelectorAll("[data-pol-chart]"), function (svg) {
        var kind = svg.getAttribute("data-pol-chart");
        var key = svg.getAttribute("data-key");
        if (kind === "rm") {
            var rm = data.rm && data.rm[key];
            if (!rm) return;
            charts.drawSeries(svg, {
                width: 600, height: 260,
                xLabel: "Time since " + rm.start + " (h)", yLabel: "RM (rad/m²)",
                ariaLabel: "Ionospheric rotation measure versus time for " + key,
                series: [{
                    label: "ionospheric RM", color: "#0f766e", line: true,
                    markers: rm.points.length <= 80, errors: true, points: rm.points
                }]
            });
            return;
        }
        var rows = data.polcheck && data.polcheck[key];
        if (!rows) return;
        var points = function (field, errorField, scale) {
            return rows.map(function (row) {
                var value = row[field];
                var error = errorField ? row[errorField] : null;
                return {
                    x: row.freq_mhz,
                    y: value === null || value === undefined ? null : value * scale,
                    err: error === null || error === undefined ? null : error * scale
                };
            });
        };
        if (kind === "pfrac") {
            charts.drawSeries(svg, {
                xLabel: "Frequency (MHz)", yLabel: "Polarisation fraction (%)",
                ariaLabel: "Polarisation fraction versus frequency",
                series: [
                    { label: "measured", color: measuredColor, markers: true, errors: true,
                      points: points("pfrac", "pfrac_err", 100) },
                    { label: "model", color: modelColor, line: true, dashed: true, markers: true,
                      hollow: true, points: points("pfrac_model", null, 100) }
                ]
            });
        } else if (kind === "evpa") {
            var uncorrLabel = svg.getAttribute("data-uncorr-label");
            var hasUncorr = uncorrLabel && rows.some(function (row) { return row.evpa_uncorr_plot !== null; });
            var evpaSeries = [
                { label: hasUncorr ? "measured, corrected" : "measured", color: measuredColor, markers: true,
                  errors: true, points: points("evpa_plot", "evpa_err", 1) }
            ];
            if (hasUncorr) {
                evpaSeries.push({ label: uncorrLabel, color: uncorrColor, markers: true, hollow: true,
                                  errors: true, points: points("evpa_uncorr_plot", "evpa_err", 1) });
            }
            evpaSeries.push({ label: "model", color: modelColor, line: true, dashed: true, markers: true,
                              hollow: true, points: points("evpa_model", null, 1) });
            charts.drawSeries(svg, {
                xLabel: "Frequency (MHz)", yLabel: "EVPA (degrees)",
                ariaLabel: "Polarisation angle versus frequency",
                series: evpaSeries
            });
        } else if (kind === "vfrac") {
            charts.drawSeries(svg, {
                xLabel: "Frequency (MHz)", yLabel: "V/I (%)", zeroLine: true,
                ariaLabel: "Circular polarisation fraction versus frequency",
                series: [
                    { label: "measured", color: measuredColor, markers: true,
                      points: points("vfrac", null, 100) }
                ]
            });
        }
    });
});
"""


def _escape(value):
    return html.escape(str(value), quote=True)


def _bandpass_enabled(config):
    value = config.get("bandpass")
    if isinstance(value, str):
        return value.strip().casefold() == "true"
    return value is True


def _extraction_enabled(config):
    value = config.get("remove_outside_center")
    if isinstance(value, str):
        return value.strip().casefold() == "true"
    return value is True


def _dde_enabled(config):
    return config.get("DDE") is True


def _meerkatcal_enabled(config):
    """--meerkatcal, --vlacal or --gmrtcal (they write the calibration report JSON the pages read)."""
    for key in ("meerkatcal", "vlacal", "gmrtcal"):
        value = config.get(key)
        if isinstance(value, str) and value.strip().casefold() == "true":
            return True
        if value is True:
            return True
    return False


class _RunConfig(dict):
    """Parsed full_config.txt plus report inputs found in the run directory.

    The extra attributes are not configuration keys, so they do not show up
    in the configuration tables.
    """

    meerkatcal_report = None
    meerkatcal_bandpass = None
    solution_settings = None


def _meerkatcal_report(config):
    report = getattr(config, "meerkatcal_report", None)
    return report if isinstance(report, dict) else None


def _polarisation_enabled(config):
    """The Polarisation page applies when --meerkatcal or --vlacal solved leakage or xfsolve."""
    report = _meerkatcal_report(config)
    if report is None:
        return False
    return isinstance(report.get("leakage"), dict) or _report_xfsolve(report) is not None


def _optional_pages(config):
    """Return the optional report pages that apply to this run."""
    pages = set()
    if _extraction_enabled(config):
        pages.add("extraction.html")
    if _dde_enabled(config):
        pages.add("directions.html")
    if _bandpass_enabled(config) or getattr(config, "meerkatcal_bandpass", None) is not None:
        pages.add("bandpass.html")
    if _polarisation_enabled(config):
        pages.add("polarisation.html")
    if isinstance(getattr(config, "solution_settings", None), dict):
        pages.add("solutions.html")
    return frozenset(pages)


def _stack_enabled(config):
    value = config.get("stack")
    if isinstance(value, str):
        return value.strip().casefold() == "true"
    return value is True


class _BandpassDataError(ValueError):
    pass


def _parse_config(path):
    config = {}
    if not path.is_file():
        return config
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        report_warning("Could not read configuration {}: {}".format(path, exc))
        return config
    for line in lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        try:
            config[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            config[key] = value
    return config


def _parse_first_list_literal(value):
    start = value.find("[")
    if start < 0:
        return None

    depth = 0
    quote = None
    escaped = False
    for end in range(start, len(value)):
        character = value[end]
        if quote is not None:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
        elif character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
            if depth == 0:
                try:
                    result = ast.literal_eval(value[start : end + 1])
                except (SyntaxError, ValueError):
                    return None
                return result if isinstance(result, (list, tuple)) else None
    return None


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if isinstance(value, str) and value.strip():
        return [value]
    return []


def _display_value(value):
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    if value is None:
        return "Not set"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return str(value)


def _format_size(size):
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return "{:.1f} {}".format(value, unit)
        value /= 1024
    return "{:.1f} TiB".format(value)


def _artifact_size(path):
    try:
        return _format_size(path.stat().st_size)
    except OSError as exc:
        report_warning("File size unavailable for {}: {}".format(path, exc))
        return "Unavailable"


def _format_duration(seconds):
    if seconds is None or seconds < 0:
        return "-"
    sec = int(round(seconds))
    mins, s = divmod(sec, 60)
    hours, m = divmod(mins, 60)
    if hours > 0:
        return "{:d}h {:d}m {:d}s".format(hours, m, s)
    elif m > 0:
        return "{:d}m {:d}s".format(m, s)
    return "{:d}s".format(s)


def _relative_url(path, base_dir):
    relative = os.path.relpath(str(path), str(base_dir))
    return quote(Path(relative).as_posix(), safe="/._-()")


# Header photos: crops of the source images of docs/assets/telescope-montage.jpg (credits in docs/assets/ATTRIBUTIONS.md).
_TELESCOPE_PHOTOS = {
    "lofar_hba": ("LOFAR HBA", "lofar_hba.jpg", "Toki3001", "CC BY-SA 4.0",
                  "https://creativecommons.org/licenses/by-sa/4.0/"),
    "lofar_lba": ("LOFAR LBA", "lofar_lba.jpg", "Toki3001", "CC BY-SA 4.0",
                  "https://creativecommons.org/licenses/by-sa/4.0/"),
    "atca": ("ATCA", "atca.jpg", "David Smyth, CSIRO", "CC BY 3.0",
             "https://creativecommons.org/licenses/by/3.0/"),
    "meerkat": ("MeerKAT", "meerkat.jpg", "SKAO / SARAO", "CC BY 3.0",
                "https://creativecommons.org/licenses/by/3.0/"),
    "askap": ("ASKAP", "askap.jpg", "Dave DeBoer, CSIRO", "CC BY 3.0",
              "https://creativecommons.org/licenses/by/3.0/"),
    "vla": ("VLA", "vla.jpg", "Mihaisiscanu", "CC BY-SA 4.0",
            "https://creativecommons.org/licenses/by-sa/4.0/"),
    "gmrt": ("GMRT", "gmrt.jpg", "Megan Argo", "CC BY 2.0",
             "https://creativecommons.org/licenses/by/2.0/"),
    "mwa": ("MWA", "mwa.jpg", "Natasha Hurley-Walker", "CC BY-SA 3.0",
            "https://creativecommons.org/licenses/by-sa/3.0/"),
}
_TELESCOPE_ALIASES = {
    "lofar": "lofar", "meerkat": "meerkat", "meerkat+": "meerkat", "askap": "askap",
    "vla": "vla", "evla": "vla", "jvla": "vla", "gmrt": "gmrt", "ugmrt": "gmrt", "mwa": "mwa",
    "atca": "atca",
}
# LOFAR data with a start frequency below this are LBA, otherwise HBA
_LOFAR_LBA_MAX_MHZ = 100.0
_TELESCOPE_PHOTO_DIR = Path(__file__).resolve().parent / "data" / "telescopes"
_MAX_HEADER_TELESCOPES = len(_TELESCOPE_PHOTOS)
_header_telescopes = ContextVar("report_header_telescopes", default=())
# {"status", "started_epoch"} of the run whose pages are written (live styling while running)
_page_run_state = ContextVar("report_page_run_state", default=None)


def _telescope_photo_key(name, start_freq_mhz=None):
    """Photo key of a telescope name; LOFAR is split in LBA and HBA by the start frequency (HBA if unknown)."""
    key = _TELESCOPE_ALIASES.get(str(name or "").strip().casefold())
    if key == "lofar":
        lba = start_freq_mhz is not None and start_freq_mhz < _LOFAR_LBA_MAX_MHZ
        return "lofar_lba" if lba else "lofar_hba"
    return key


def _start_freq_mhz(meta):
    try:
        value = float(meta.get("Start frequency (MHz)"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _run_telescope_keys(config, run_root):
    """Photo keys of the telescopes in this run (config first, then the MS metadata), deduplicated."""
    ms_keys = [_telescope_photo_key(meta.get("Telescope"), _start_freq_mhz(meta))
               for meta in _measurement_set_metadata(run_root).values()]
    lofar_ms_keys = [key for key in ms_keys if key in ("lofar_lba", "lofar_hba")]
    names = list(_as_list(config.get("telescope")))
    if _meerkatcal_report(config):
        names.append(_report_telescope(_meerkatcal_report(config)))
    candidates = []
    for name in names:
        key = _telescope_photo_key(name)
        if key == "lofar_hba" and lofar_ms_keys:
            # the config gives no band: use the LOFAR band(s) of the logged MSs
            candidates.extend(lofar_ms_keys)
        else:
            candidates.append(key)
    candidates.extend(ms_keys)
    keys = []
    for key in candidates:
        if key and key not in keys and (_TELESCOPE_PHOTO_DIR / _TELESCOPE_PHOTOS[key][1]).is_file():
            keys.append(key)
    return tuple(keys[:_MAX_HEADER_TELESCOPES])


def _copy_telescope_photos(keys, asset_dir):
    for key in keys:
        filename = _TELESCOPE_PHOTOS[key][1]
        try:
            asset_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_TELESCOPE_PHOTO_DIR / filename, asset_dir / filename)
        except OSError as exc:
            report_warning("Telescope header photo {} could not be copied: {}".format(filename, exc))


def _telescope_header_html(prefix):
    figures = []
    for key in _header_telescopes.get():
        label, filename, credit, license_name, license_url = _TELESCOPE_PHOTOS[key]
        figures.append(
            '<div class="telescope-photo"><img src="{prefix}assets/{file}" alt="{label}" '
            'title="{label} (photo: {credit}, {lic})" loading="lazy">'
            '<span class="telescope-credit">{label} &middot; {credit} &middot; <a href="{url}">{lic}</a></span>'
            "</div>".format(
                prefix=prefix, file=_escape(filename), label=_escape(label),
                credit=_escape(credit), lic=_escape(license_name), url=_escape(license_url),
            )
        )
    if not figures:
        return ""
    size_class = " compact" if len(figures) > 2 else ""
    return '\n  <div class="masthead-telescopes{}">{}</div>'.format(size_class, "".join(figures))


def _page_shell(
    title,
    active_page,
    body,
    nested=False,
    subtitle="Offline processing report",
    optional_pages=(),
):
    prefix = "../" if nested else ""
    nav = []
    page_names = [
        (page, label) for page, label in _PAGE_NAMES.items()
        if page not in _OPTIONAL_PAGES or page in optional_pages
    ]
    for page, label in page_names:
        current = ' aria-current="page"' if page == active_page else ""
        nav.append(
            '<a href="{}{}"{}>{}</a>'.format(
                prefix, _escape(page), current, _escape(label)
            )
        )
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>{title} | facetselfcal report</title>
  <link rel="stylesheet" href="{prefix}assets/report.css">
  <script src="{prefix}assets/report.js" defer></script>
</head>
<body{body_attributes}>
<header class="site-header">
  <div class="masthead">
    <div class="masthead-text">
      <p class="eyebrow">facetselfcal / processing report</p>
      <h1>{title}</h1>
      <p class="header-subtitle">{subtitle}</p>
    </div>{telescopes}
  </div>
  <nav aria-label="Report pages">{nav}</nav>
</header>
<main>{body}</main>
<footer>This report uses local HTML, CSS, JavaScript, and run products only. Keep it alongside the run directory to browse it offline.</footer>
</body>
</html>
""".format(
        title=_escape(title),
        prefix=prefix,
        subtitle=_escape(subtitle),
        telescopes=_telescope_header_html(prefix),
        nav="\n    ".join(nav),
        body=body,
        body_attributes=_live_body_attributes(prefix),
    )


def _live_body_attributes(prefix):
    """Attributes that let report.js show the live styling of a running facetselfcal.

    report.js turns the styling on only while a live page of the resource monitor
    (status-live.html) is rewritten, so a run that was killed does not look active.
    """
    state = _page_run_state.get()
    if not state or state.get("status") != "running":
        return ""
    attributes = ' data-run-status="running" data-report-root="{}"'.format(_escape(prefix))
    if state.get("started_epoch") is not None:
        attributes += ' data-run-started="{:.0f}"'.format(state["started_epoch"])
    return attributes


def _live_pill():
    """LIVE marker for a section heading with live content (visible while the run is live)."""
    return '<span class="live-pill" aria-hidden="true"><span class="live-pill-dot"></span>Live</span>'


def _section(title, content, note=None, section_id=None, live=False):
    note_html = "<p>{}</p>".format(_escape(note)) if note else ""
    id_attr = ' id="{}"'.format(_escape(section_id)) if section_id else ""
    return (
        '<section{}><div class="section-heading"><h2>{}{}</h2>{}</div>{}</section>'.format(
            id_attr, _escape(title), _live_pill() if live else "", note_html, content
        )
    )


def _page_title(config, run_root):
    """Image name of the run without the directory and separator facetselfcal adds to it; for --gmrtcal without
    an image name the targets."""
    name = os.path.basename(str(config.get("imagename") or "")).rstrip("_")
    if _config_flag(config, "gmrtcal") and name in ("", "image"):
        roles = _mapping((_meerkatcal_report(config) or {}).get("roles"))
        targets = _string_list(roles.get("targets")) or _string_list(_as_list(config.get("gmrtcal_targets")))
        name = ", ".join(targets[:3]) + (" and {} more".format(len(targets) - 3) if len(targets) > 3 else "")
    return name or run_root.name


def _filter_input(target, label="Filter"):
    control_id = "report-filter-" + re.sub(r"[^a-zA-Z0-9_-]", "-", target).strip("-")
    return (
        '<div class="search-row"><label for="{}">{}</label>'
        '<input id="{}" type="search" data-filter-target="{}" '
        'placeholder="Type to filter" autocomplete="off"></div>'
    ).format(_escape(control_id), _escape(label), _escape(control_id), _escape(target))


def _config_value_html(value, key=None):
    if str(key).casefold() == "ms":
        paths = _as_list(value)
        items = [
            '<code title="{}">{}</code>'.format(
                _escape(path), _escape(Path(path).name or path)
            )
            for path in paths
        ]
        if len(paths) > 8:
            list_items = "".join("<li>{}</li>".format(item) for item in items)
            return "{} entries <details><summary>Show basenames</summary><ol>{}</ol></details>".format(
                len(paths), list_items
            )
        if items:
            return ", ".join(items)
    if isinstance(value, (list, tuple)) and len(value) > 8:
        items = "".join("<li><code>{}</code></li>".format(_escape(item)) for item in value)
        return "{} entries <details><summary>Show values</summary><ol>{}</ol></details>".format(
            len(value), items
        )
    return "<code>{}</code>".format(_escape(_display_value(value)))


def _config_table(config, keys=None, filterable=False):
    if keys is None:
        keys = sorted(config)
    rows = []
    for key in keys:
        if key not in config:
            continue
        value = config[key]
        search_attr = ""
        row_class = ""
        if filterable:
            row_class = ' class="config-row"'
            search_attr = ' data-search="{}"'.format(_escape(key + " " + _display_value(value)))
        rows.append(
            "<tr{}{}><th scope=\"row\">{}</th><td>{}</td></tr>".format(
                row_class, search_attr, _escape(key), _config_value_html(value, key)
            )
        )
    if not rows:
        return '<p class="empty">No saved configuration was found.</p>'
    return '<table class="data-table"><tbody>{}</tbody></table>'.format("".join(rows))


def _option_defaults():
    """The default value of every facetselfcal option ({} when the parser is not available)."""
    try:
        try:
            from .arguments import build_parser
        except ImportError:
            from arguments import build_parser
        return {action.dest: action.default for action in build_parser()._actions
                if action.dest != "help"}
    except Exception as exc:  # the report must not fail on this
        report_warning("Option defaults unavailable for the saved configuration: {}".format(exc))
        return {}


def _is_default_value(value, default):
    if value == default:
        return True
    return _display_value(value) == _display_value(default)


def _config_list_html(key, values):
    """A list value as one item per line (MS paths as basenames, with the full path on hover)."""
    items = []
    for item in values:
        if str(key).casefold() == "ms":
            items.append('<code title="{}">{}</code>'.format(_escape(item), _escape(Path(str(item)).name or item)))
        else:
            items.append("<code>{}</code>".format(_escape(_display_value(item))))
    return '<ul class="config-list">{}</ul>'.format("".join("<li>{}</li>".format(item) for item in items))


def _config_grid(config, defaults):
    """
    The saved configuration as a compact, filterable grid: options whose value differs from the
    facetselfcal default first, the options at their default value in a collapsed section.
    """
    if not config:
        return '<p class="empty">No saved configuration was found.</p>'

    def grid(keys):
        cells = []
        for key in keys:
            value = config[key]
            text = _display_value(value)
            wide = len(key) + len(text) > 60  # a long value gets a row of its own
            if wide and isinstance(value, (list, tuple)) and 1 < len(value) <= 8:
                value_html = _config_list_html(key, value)  # one item per line
            else:
                value_html = _config_value_html(value, key)
            cells.append(
                '<div class="config-row{}" data-search="{}"><dt>{}</dt><dd>{}</dd></div>'.format(
                    " config-wide" if wide else "", _escape(key + " " + text), _escape(key), value_html))
        return '<dl class="config-grid">{}</dl>'.format("".join(cells))

    keys = sorted(config, key=str.casefold)
    at_default = [key for key in keys if key in defaults and _is_default_value(config[key], defaults[key])]
    changed = [key for key in keys if key not in at_default]
    if not defaults or not at_default:
        return grid(keys)
    parts = []
    if changed:
        parts.append('<p class="section-note">{} options differ from the facetselfcal default (set on the '
                     'command line, in the config file, or automatically).</p>'.format(len(changed)))
        parts.append(grid(changed))
    parts.append('<details class="config-defaults" data-filter-group><summary>{} options at their '
                 'default value</summary>{}</details>'.format(len(at_default), grid(at_default)))
    return "".join(parts)


def _artifact_is_current(path, run_started_at):
    if run_started_at is None:
        return True
    try:
        return path.stat().st_mtime >= run_started_at
    except OSError as exc:
        report_warning("Could not inspect artifact {}: {}".format(path, exc))
        return False


_STACK_IMAGE_IDENTITY_RE = re.compile(
    r"(?P<cycle>\d{3,})_stack(?P<stack>\d+)(?=[-_.]|$)",
    re.IGNORECASE,
)


def _stack_image_identity(value):
    text = str(value)
    name_match = re.search(
        r"(?:^|\s)-name(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|([^\s]+))",
        text,
    )
    if name_match:
        text = next(group for group in name_match.groups() if group is not None)
    else:
        text = Path(text).name

    matches = list(_STACK_IMAGE_IDENTITY_RE.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    return (
        str(int(match.group("cycle"))).zfill(3),
        str(int(match.group("stack"))).zfill(2),
    )


def _load_stack_imaging_groups(run_root):
    manifest_path = run_root / "misc" / "stack_imaging_groups.json"
    if not manifest_path.exists():
        return {}
    if not manifest_path.is_file():
        raise ValueError(
            "Stack imaging group manifest is not a file: {}".format(manifest_path)
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Could not read stack imaging group manifest {}: {}".format(
                manifest_path, exc
            )
        ) from exc

    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("groups"), list)
    ):
        raise ValueError(
            "Invalid stack imaging group manifest structure: {}".format(
                manifest_path
            )
        )

    groups = {}
    for group in manifest["groups"]:
        if not isinstance(group, dict):
            raise ValueError(
                "Invalid group entry in stack imaging group manifest: {}".format(
                    manifest_path
                )
            )
        stack_id = group.get("stack_id")
        members = group.get("measurement_sets")
        if (
            not isinstance(stack_id, str)
            or not stack_id.isdigit()
            or not isinstance(members, list)
            or not all(isinstance(member, str) for member in members)
        ):
            raise ValueError(
                "Invalid group entry in stack imaging group manifest: {}".format(
                    manifest_path
                )
            )
        normalized_stack_id = str(int(stack_id)).zfill(2)
        if normalized_stack_id in groups:
            raise ValueError(
                "Duplicate stack ID {} in {}".format(
                    normalized_stack_id, manifest_path
                )
            )
        groups[normalized_stack_id] = members
    return groups


def _stack_group_label(stack_id, groups):
    label = "Stack {}".format(stack_id)
    members = groups.get(str(stack_id).zfill(2), [])
    if not members:
        return label
    names = [Path(member).name for member in members]
    if len(names) > 2:
        member_text = "{}, {} +{} MS".format(names[0], names[1], len(names) - 2)
    else:
        member_text = ", ".join(names)
    return "{} · {}".format(label, member_text)


def _include_image_artifact(path, run_started_at, start_cycle, stack_mode=False):
    if stack_mode:
        stack_identity = _stack_image_identity(path.name)
        if stack_identity is not None:
            cycle = int(stack_identity[0])
            if cycle < start_cycle:
                return True
            return _artifact_is_current(path, run_started_at)
    # Use the last cycle-like number, as _image_cycle_identity does, so digits
    # in MS or target names earlier in the file name are not taken as the cycle.
    cycle_matches = re.findall(r"_(\d+)(?=-|\.|$)", path.name)
    if not cycle_matches or int(cycle_matches[-1]) < start_cycle:
        return True
    return _artifact_is_current(path, run_started_at)


def _filter_restart_cycle_timeline(records, run_started_at, start_cycle):
    if run_started_at is None:
        return records
    filtered = []
    for record in records:
        cycle = int(record["cycle"])
        if cycle < start_cycle:
            filtered.append(record)
            continue
        cycle_started_at = _log_timestamp_epoch(record.get("start_str", ""))
        if cycle_started_at is not None and cycle_started_at >= run_started_at:
            filtered.append(record)
    return filtered


def _filter_restart_image_metrics(
    records, run_started_at, start_cycle, current_image_names, stack_mode=False
):
    if run_started_at is None:
        return records
    filtered = []
    for record in records:
        cycle = record.get("cycle")
        try:
            cycle = int(cycle)
        except (TypeError, ValueError):
            cycle_identity = _image_cycle_identity(
                record.get("image", ""), stack_mode
            )
            cycle = int(cycle_identity) if cycle_identity is not None else None
        if cycle is None or cycle < start_cycle:
            filtered.append(record)
            continue
        metric_time = record.get("_timestamp")
        image_name = Path(record.get("image", "")).name.casefold()
        if (metric_time is not None and metric_time >= run_started_at) or image_name in current_image_names:
            filtered.append(record)
    return filtered


_DDE_DIAGNOSTIC_PATTERN = re.compile(
    r"(?:-errormap\d*(?:\.|-|$)|_artifact_errormap|-compactsource-flux)",
    re.IGNORECASE,
)
_ERRORMAP_INDEX_PATTERN = re.compile(r"-errormap(\d+)(?:\.|-|$)", re.IGNORECASE)


def _is_dde_diagnostic(value):
    """Return True for --DDE direction-finding products such as error maps.

    ``auto_direction`` in main.py writes calibration error maps
    (``<name>NNN-errormapK.fits``), their source catalogues and compact-source
    flux tables to ``errormaps_dd/``, with PNG previews in ``plots/``. They are
    used to find directions, not science images.
    """
    return _DDE_DIAGNOSTIC_PATTERN.search(Path(str(value)).name) is not None


_PLAIN_PLOT_SUFFIX = "-plain.png"
# "<plot>-zoom.png": the image centre at full resolution (see plotimage_zoom)
_ZOOM_PLOT_SUFFIX = "-zoom.png"
# Cutouts around the DDE directions per cycle (see plot_direction_cutouts)
_DIRECTION_CUTOUT_DIR = Path("plots") / "direction_cutouts"
# Differences between selfcal cycles (see plot_cycle_differences)
_CYCLE_DIFFERENCE_DIR = Path("plots") / "cycle_differences"


def _is_plain_plot(path):
    return path.name.lower().endswith(_PLAIN_PLOT_SUFFIX)


def _is_zoom_plot(path):
    return path.name.lower().endswith(_ZOOM_PLOT_SUFFIX)


def _is_plot_variant(path):
    """Plain and zoom PNGs are views of another plot, not plots of their own."""
    return _is_plain_plot(path) or _is_zoom_plot(path)


def _is_ateam_plot(path):
    return path.name.lower().startswith("ateam_")


def _is_ms_plot(path):
    name = path.name.lower()
    return (
        name.endswith(".time_coverage.png")
        or _is_ateam_plot(path)
        or (name.startswith("uvcoverage_") and name.endswith(".png"))
    )


def _scan_artifacts(
    run_root,
    run_started_at=None,
    current_run_cycles=None,
    start_cycle=0,
    stack_mode=False,
):
    overview_dir = run_root / "plots"
    all_raw_plots = sorted(
        (
            path for path in overview_dir.glob("*.png")
            if path.is_file()
        ),
        key=lambda path: path.name.lower(),
    ) if overview_dir.is_dir() else []

    raw_plots = [path for path in all_raw_plots if _artifact_is_current(path, run_started_at)]
    dde_plots = [
        p for p in all_raw_plots
        if _is_dde_diagnostic(p)
        and _include_image_artifact(
            p, run_started_at, start_cycle, stack_mode=stack_mode
        )
    ]
    # "<plot>-plain.png" is the same image as "<plot>.png" without overlays
    # (see plotimage_plain); it is offered as an alternative, not a plot of its own.
    plain_plots = {
        p.name[: -len(_PLAIN_PLOT_SUFFIX)].casefold(): p
        for p in all_raw_plots
        if _is_plain_plot(p)
        and _include_image_artifact(
            p, run_started_at, start_cycle, stack_mode=stack_mode
        )
    }
    zoom_plots = {
        p.name[: -len(_ZOOM_PLOT_SUFFIX)].casefold(): p
        for p in all_raw_plots
        if _is_zoom_plot(p)
        and _include_image_artifact(
            p, run_started_at, start_cycle, stack_mode=stack_mode
        )
    }
    all_overview_plots = [
        p for p in all_raw_plots
        if not _is_ms_plot(p)
        and not _is_dde_diagnostic(p)
        and not _is_plot_variant(p)
        and _include_image_artifact(
            p, run_started_at, start_cycle, stack_mode=stack_mode
        )
    ]
    overview_plots = [
        p for p in raw_plots
        if not _is_ms_plot(p) and not _is_dde_diagnostic(p) and not _is_plot_variant(p)
    ]
    all_ms_plot_files = [p for p in all_raw_plots if _is_ms_plot(p)]
    ms_plot_files = [
        p for p in all_raw_plots
        if _is_ms_plot(p)
        and (_is_ateam_plot(p) or _artifact_is_current(p, run_started_at))
    ]
    ms_json_files = sorted(
        (
            path for path in overview_dir.glob("*.json")
            if path.is_file()
            and not path.name.lower().endswith("-minmax-cache.json")
            and (_is_ateam_plot(path) or _artifact_is_current(path, run_started_at))
        ),
        key=lambda path: path.name.lower(),
    ) if overview_dir.is_dir() else []

    calibration_sets = []
    cycle_names = set(current_run_cycles or ())
    for directory in sorted(run_root.glob("solution_plots_*"), key=lambda path: path.name.lower()):
        if not directory.is_dir():
            continue
        cycles = defaultdict(list)
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix.lower() != ".png":
                continue
            match = re.search(r"selfcalcycle(\d+)", path.name, re.IGNORECASE)
            cycle = str(int(match.group(1))).zfill(3) if match else "other"
            if cycle == "other":
                if not _artifact_is_current(path, run_started_at):
                    continue
            elif int(cycle) >= start_cycle:
                if not _artifact_is_current(path, run_started_at):
                    continue
                if current_run_cycles is not None and cycle not in current_run_cycles:
                    continue
            cycles[cycle].append(path)
            if cycle != "other":
                cycle_names.add(cycle)
        for paths in cycles.values():
            paths.sort(key=lambda path: path.name.lower())
        if cycles:
            calibration_sets.append((directory, dict(cycles)))

    fits_dir = run_root / "fits_images"
    all_fits_files = sorted(
        (
            path for path in fits_dir.rglob("*")
            if path.is_file()
            and path.name.lower().endswith((".fits", ".fits.gz", ".fits.fz"))
            and _include_image_artifact(
                path, run_started_at, start_cycle, stack_mode=stack_mode
            )
        ),
        key=lambda path: path.name.lower(),
    ) if fits_dir.is_dir() else []
    fits_files = [path for path in all_fits_files if _artifact_is_current(path, run_started_at)]

    solutions_dir = run_root / "h5_solutions"
    solution_files = []
    bandpass_files = []
    if solutions_dir.is_dir():
        for path in solutions_dir.rglob("*.h5"):
            if not path.is_file() or not _artifact_is_current(path, run_started_at):
                continue
            if any(
                part.casefold().startswith("bandpass_")
                for part in path.relative_to(solutions_dir).parts
            ):
                bandpass_files.append(path)
            match = re.search(r"selfcalcycle(\d+)", path.name, re.IGNORECASE)
            if match:
                cycle = str(int(match.group(1))).zfill(3)
                if current_run_cycles is not None and cycle not in current_run_cycles:
                    continue
                cycle_names.add(cycle)
            solution_files.append(path)
    solution_files.sort(key=lambda path: path.name.lower())
    bandpass_files.sort(key=lambda path: path.as_posix().casefold())

    def current_files(directory, pattern):
        directory = run_root / directory
        if not directory.is_dir():
            return []
        return sorted(
            (
                path for path in directory.glob(pattern)
                if path.is_file()
                and _include_image_artifact(
                    path, run_started_at, start_cycle, stack_mode=stack_mode
                )
            ),
            key=lambda path: path.name.lower(),
        )

    # Recognise MeasurementSets by their table.dat, since working copies have
    # names such as "<obs>.ms.copy.avg.extracted.copy" without a .ms suffix.
    ms_directories = sorted(
        (
            path for path in run_root.iterdir()
            if path.is_dir()
            and not path.name.lower().startswith("solution_plots_")
            and (path / "table.dat").is_file()
        ),
        key=lambda path: path.name.lower(),
    )

    return {
        "overview_plots": overview_plots,
        "all_overview_plots": all_overview_plots,
        "all_ms_plot_files": all_ms_plot_files,
        "ms_plot_files": ms_plot_files,
        "ms_json_files": ms_json_files,
        "calibration_sets": calibration_sets,
        "fits_files": fits_files,
        "all_fits_files": all_fits_files,
        "solution_files": solution_files,
        "bandpass_files": bandpass_files,
        "ms_directories": ms_directories,
        "dde_plots": dde_plots,
        "plain_plots": plain_plots,
        "zoom_plots": zoom_plots,
        "direction_cutout_manifests": sorted(
            path for path in (run_root / _DIRECTION_CUTOUT_DIR).glob("cutouts*.json")
            if path.is_file()
        ) if (run_root / _DIRECTION_CUTOUT_DIR).is_dir() else [],
        "cycle_difference_manifests": sorted(
            path for path in (run_root / _CYCLE_DIFFERENCE_DIR).glob("differences*.json")
            if path.is_file()
        ) if (run_root / _CYCLE_DIFFERENCE_DIR).is_dir() else [],
        "dde_errormap_files": current_files("errormaps_dd", "*.fits"),
        "dde_direction_files": current_files("directions", "directions_*.txt"),
        "dde_region_files": current_files("facet_regions", "*.reg"),
        "cycles": sorted(cycle_names, key=lambda value: int(value) if value.isdigit() else 10**9),
    }


def _parse_log_line(line):
    match = re.match(
        r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL):"
        r"(?:(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2})\s+----\s*)?(.*)$",
        line,
    )
    if match:
        return match.group(1), match.group(2) or "", match.group(3)
    match = re.match(
        r"^(\d{4}-\d{2}-\d{2}[^ ]*(?: [^ ]+)?)\s+-\s+.*?\s+-\s+"
        r"(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+-\s+(.*)$",
        line,
    )
    if match:
        return match.group(2), match.group(1), match.group(3)
    return "", "", line


def _log_timestamp_epoch(timestamp):
    if not timestamp:
        return None
    try:
        parsed = datetime.strptime(timestamp, "%m/%d/%Y %H:%M:%S")
    except ValueError:
        try:
            parsed = datetime.fromisoformat(timestamp)
        except ValueError:
            return None
    return parsed.timestamp()


def _current_run_context(run_root):
    path = run_root / "logs" / "selfcal.log"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        if path.exists():
            report_warning("Could not read run context {}: {}".format(path, exc))
        return None, None

    version_markers = []
    invocation_markers = []
    timestamp_by_line = {}
    invocation_pattern = re.compile(
        r"facetselfcal(?:\.py)?\b.*(?:\s-i(?:\s|=)|--config(?:\s|=))",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        _, timestamp, message = _parse_log_line(line)
        timestamp_by_line[index] = _log_timestamp_epoch(timestamp)
        if message.startswith("VERSION:"):
            version_markers.append(index)
        if not message.startswith(COMMAND_MARKER) and invocation_pattern.search(message):
            invocation_markers.append(index)

    latest_version = version_markers[-1] if version_markers else None
    latest_invocation = invocation_markers[-1] if invocation_markers else None
    if latest_invocation is None:
        start_index = latest_version
    else:
        previous_invocation = invocation_markers[-2] if len(invocation_markers) > 1 else -1
        if (
            latest_version is not None
            and previous_invocation < latest_version <= latest_invocation
        ):
            start_index = latest_version
        else:
            start_index = latest_invocation
    if start_index is None:
        return None, None

    current_cycles = set()
    cycle_pattern = re.compile(r"selfcalcycle(\d+)", re.IGNORECASE)
    cycle_start_pattern = re.compile(
        r"Starting self-calibration cycle\s+(\d+)", re.IGNORECASE
    )
    for line in lines[start_index:]:
        cycle_ids = [match.group(1) for match in cycle_pattern.finditer(line)]
        cycle_ids.extend(
            match.group(1) for match in cycle_start_pattern.finditer(line)
        )
        current_cycles.update(str(int(cycle)).zfill(3) for cycle in cycle_ids)
    return timestamp_by_line.get(start_index), current_cycles


def _display_command(argv):
    """Join argv into a readable, copy-pasteable shell command (see readable_shell_join)."""
    from submods.run_control import readable_shell_join

    return readable_shell_join(argv)


def _command_marker_record(message, timestamp):
    """Decode a startup command marker logged by facetselfcal."""
    try:
        payload = json.loads(message[len(COMMAND_MARKER):])
        argv = [str(item) for item in payload["argv"]]
    except (ValueError, KeyError, TypeError):
        return None
    return {
        "command": _display_command(argv),
        "cwd": payload.get("cwd"),
        "timestamp": timestamp,
        "source": "marker",
    }


def _current_command(logs, run_root):
    """Return the command line of the current run and where it was found.

    The startup marker in ``logs/selfcal.log`` is preferred. For logs from
    older versions the command line printed by ``logbasicinfo`` is used, and
    as a last resort a user-written ``facetselfcal.txt``.
    """
    records = logs.get("command_records") or []
    for source in ("marker", "log"):
        matching = [record for record in records if record["source"] == source]
        if matching:
            return matching[-1]
    command_path = run_root / "facetselfcal.txt"
    if command_path.is_file():
        try:
            command = command_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError as exc:
            report_warning("Could not read command record {}: {}".format(command_path, exc))
        else:
            if command:
                return {"command": command, "timestamp": "", "source": "file", "path": command_path}
    return None


def _ms_path_from_command(message):
    match = re.search(
        r'''(?:^|\s)msin=(?:"([^"]+)"|'([^']+)'|([^\s]+))''',
        message,
        re.IGNORECASE,
    )
    if match is None:
        return None
    return next((value.rstrip(",") for value in match.groups() if value), None)


def _ms_group_key(ms_path, run_root):
    if not ms_path:
        return None
    return os.path.normcase(_ms_identity_path(ms_path, run_root))


def _dp3_execution_marker_payload(message, marker):
    if not message.startswith(marker):
        return None
    try:
        payload = json.loads(message[len(marker):])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _normalized_dp3_command(command):
    return re.sub(
        r"^DP3\s+(?:solve|applycal):\s*",
        "",
        str(command).strip(),
        flags=re.IGNORECASE,
    )


def _wsclean_step_record(kind, command, timestamp):
    record = {
        "kind": kind,
        "name": "WSClean {}".format(kind),
        "timestamp": timestamp,
        "ms_path": None,
        "ms_key": None,
        "ms_name": None,
        "command": command,
    }
    purpose = _wsclean_step_purpose(command)
    if purpose:
        record["solver"] = purpose
    return record


def _dp3_workflow_step_record(kind, command, timestamp, run_root):
    ms_path = _ms_path_from_command(command)
    ms_key = _ms_group_key(ms_path, run_root)
    if kind in RESOURCE_PHASE_STYLES:
        name = RESOURCE_PHASE_STYLES[kind][0]
    elif kind == "solve":
        name = "Calibration solve (DP3)"
    else:
        name = "Apply solutions (DP3)"
    record = {
        "kind": kind,
        "name": name,
        "timestamp": timestamp,
        "ms_path": ms_path,
        "ms_key": ms_key,
        "ms_name": Path(ms_key).name if ms_key else None,
        "command": command,
    }
    solver = _python_solver_name(command) if kind in ("solve", "apply") else None
    if solver:
        record["solver"] = solver
    return record


# PythonDPPP solver steps, named on their workflow step (a DDECal solve is not)
_PYTHON_SOLVER_NAMES = {"polalign": "polalign", "xfsolve": "xfsolve", "blcal": "blcal"}


def _python_solver_name(command):
    for step_class in re.findall(
        r"(?:^|\s)[A-Za-z0-9_]+\.python\.class=([^\s]+)", str(command), re.IGNORECASE
    ):
        if step_class.casefold() in _PYTHON_SOLVER_NAMES:
            return _PYTHON_SOLVER_NAMES[step_class.casefold()]
    return None


def _wsclean_step_purpose(command):
    """What a WSClean command is for, when it is not the image of the cycle or its predict."""
    return "polalign" if re.search(r"(?:^|[\s/])polalign/", str(command)) else None


def _step_runs(step):
    """Number of commands behind a workflow step (several for repeated WSClean runs)."""
    return step.get("runs") or 1


def _merge_working_copy_keys(steps, run_root):
    """Give the steps on an input MS elsewhere the group of its working copy in the run directory."""
    local, outside = {}, defaultdict(set)
    for step in steps:
        key = step.get("ms_key")
        if not key:
            continue
        if Path(key).parent == Path(os.path.normcase(str(run_root))):
            local[Path(key).name] = key
        else:
            outside[Path(key).name].add(key)
    for step in steps:
        key = step.get("ms_key")
        name = Path(key).name if key else None
        # two inputs with the same name in different directories stay apart
        if name in local and key != local[name] and len(outside[name]) == 1:
            step["ms_key"] = local[name]


def _workflow_steps_summary(step_details):
    if not step_details:
        return "-"

    shared_count = sum(
        _step_runs(step) for step in step_details if step["kind"] in ("imaging", "predict")
    )
    ms_count = len(
        {
            step.get("ms_key")
            for step in step_details
            if step["kind"] not in ("imaging", "predict")
        }
    )
    step_count = sum(_step_runs(step) for step in step_details)
    summary = "{} step{}".format(
        step_count, "" if step_count == 1 else "s"
    )
    details = []
    if ms_count:
        details.append("{} MS".format(ms_count))
    if shared_count:
        details.append("{} shared".format(shared_count))
    if details:
        summary += " ({})".format(", ".join(details))
    return summary


def _workflow_steps_html(step_details, id_prefix="segment", heading="Workflow steps"):
    if not step_details:
        return "-"

    shared_steps = []
    ms_groups = {}
    command_index = 0
    for step in step_details:
        if step["kind"] in ("imaging", "predict"):
            shared_steps.append(step)
            continue
        group = ms_groups.setdefault(
            step.get("ms_key"),
            {"name": step.get("ms_name") or "MS not identified", "path": step.get("ms_path"), "steps": []},
        )
        group["steps"].append(step)

    step_labels = {
        "imaging": "WSClean imaging",
        "predict": "WSClean predict",
        "solve": "Solve",
        "apply": "Apply",
    }
    badge_classes = {
        "imaging": "workflow-step-badge-imaging",
        "predict": "workflow-step-badge-predict",
        "solve": "workflow-step-badge-solve",
        "apply": "workflow-step-badge-apply",
        "average": "workflow-step-badge-average",
        "phaseup": "workflow-step-badge-phaseup",
        "phaseshift": "workflow-step-badge-phaseshift",
        "filter": "workflow-step-badge-filter",
        "aoflagger": "workflow-step-badge-aoflagger",
    }

    def step_label(step):
        label = step_labels.get(step["kind"], step["name"])
        if step.get("solver"):
            label = "{} · {}".format(label, step["solver"])
        stack_label = step.get("stack_label")
        if stack_label:
            return "{} · {}".format(label, stack_label)
        return label

    def step_badge_class(step):
        return badge_classes.get(step["kind"], "workflow-step-badge-other")

    aggregates = {}
    for step in step_details:
        label = step_label(step)
        key = (step["kind"], label)
        aggregate = aggregates.setdefault(
            key, {"step": step, "label": label, "count": 0}
        )
        aggregate["count"] += _step_runs(step)

    aggregate_badges = []
    for aggregate in aggregates.values():
        aggregate_badges.append(
            '<span role="listitem" class="workflow-step-badge workflow-step-aggregate {}">'
            '{} <span class="workflow-step-aggregate-count">({}x)</span></span>'.format(
                step_badge_class(aggregate["step"]),
                _escape(aggregate["label"]),
                aggregate["count"],
            )
        )

    def render_badges(steps):
        nonlocal command_index
        badges = []
        for index, step in enumerate(steps):
            label = step_label(step)
            badge_class = step_badge_class(step)
            arrow = '<span class="workflow-step-arrow" aria-hidden="true">&rarr;</span>' if index + 1 < len(steps) else ""
            command_id = "workflow-command-{}-{}".format(
                id_prefix, command_index
            )
            command_index += 1
            title = "Click to view full command"
            if step.get("shared_command_duration"):
                title += "; duration is shared by all steps in this DP3 command"
            runs = _step_runs(step)
            if runs > 1:
                label = "{} ({} runs)".format(label, runs)
                title += "; the command of the first run, the duration is the sum of all runs"
            outcome = step.get("outcome", "unknown")
            outcome_text = ""
            if outcome == "failed":
                badge_class += " workflow-step-failed"
                outcome_text = "Failed (exit {})".format(step["returncode"])
            elif outcome == "in-progress":
                outcome_text = "In progress"
            elif outcome == "completed":
                outcome_text = "Completed"
            else:
                outcome_text = "Outcome not recorded"
            title += "; " + outcome_text
            badges.append(
                '<div class="workflow-step-item">'
                '<button type="button" class="workflow-step-badge workflow-command-trigger {}" '
                'popovertarget="{}" title="{}">{} <span class="workflow-step-duration">{}</span>'
                '<span class="workflow-step-outcome">{}</span></button>'
                '<pre class="workflow-command-text" id="{}" popover="auto">{}</pre>'
                '{}'
                '</div>'.format(
                    badge_class,
                    command_id,
                    _escape(title),
                    _escape(label),
                    _escape(step.get("duration") or "-"),
                    _escape(outcome_text),
                    command_id,
                    _escape(step.get("command") or step["name"]),
                    arrow,
                )
            )
        return "".join(badges)

    rows = [
        '<div class="workflow-panel" role="group" aria-label="{}">'
        '<div class="workflow-panel-heading">{}</div>'
        '<div class="workflow-step-grid">'
        '<div class="workflow-step-aggregates" role="list" aria-label="Aggregate step counts">{}</div>'.format(
            _escape(heading),
            _escape(heading),
            "".join(aggregate_badges),
        )
    ]
    if shared_steps or ms_groups:
        detail_counts = []
        shared_runs = sum(_step_runs(step) for step in shared_steps)
        if shared_steps:
            detail_counts.append(
                "{} shared step{}".format(
                    shared_runs, "" if shared_runs == 1 else "s"
                )
            )
        if ms_groups:
            detail_counts.append(
                "{} measurement set{}".format(
                    len(ms_groups), "" if len(ms_groups) == 1 else "s"
                )
            )
        rows.append(
            '<details class="workflow-detail-disclosure">'
            '<summary class="workflow-detail-summary">'
            '<span class="workflow-detail-summary-label">Detailed steps</span>'
            '<span class="workflow-detail-summary-count">{}</span>'
            '<span class="workflow-detail-summary-hint">Click to expand</span>'
            '</summary><div class="workflow-detail-content">'.format(
                _escape(" · ".join(detail_counts))
            )
        )
    if shared_steps:
        rows.append(
            '<div class="workflow-shared-steps"><span class="workflow-shared-label">Shared</span>'
            '<div class="workflow-step-chain">{}</div></div>'.format(render_badges(shared_steps))
        )
    if ms_groups:
        rows.append(
            '<div class="workflow-ms-list-heading">Per measurement set</div>'
            '<div class="workflow-ms-list">'
        )
    for group_index, group in enumerate(ms_groups.values()):
        name_popover_id = "workflow-ms-name-{}-{}".format(
            id_prefix, group_index
        )
        group_name = group["name"]
        rows.append(
            '<div class="workflow-ms-row">'
            '<div class="workflow-ms-name-container">'
            '<button type="button" class="workflow-ms-name" popovertarget="{}" '
            'aria-controls="{}" aria-label="{}" title="{}">{}</button>'
            '<div class="workflow-ms-name-popover" id="{}" popover="auto">'
            '<dl><dt>Measurement set</dt><dd><code>{}</code></dd></dl>'
            '</div></div>'
            '<div class="workflow-ms-badges">{}</div></div>'.format(
                _escape(name_popover_id),
                _escape(name_popover_id),
                _escape(
                    "Show full measurement-set name for {}".format(group_name)
                ),
                "Click or tap to view the full measurement-set name",
                _escape(group_name),
                _escape(name_popover_id),
                _escape(group_name),
                render_badges(group["steps"]),
            )
        )
    if ms_groups:
        rows.append("</div>")
    if shared_steps or ms_groups:
        rows.append("</div></details>")
    rows.append("</div></div>")
    return "".join(rows)


def _scan_logs(run_root, stack_mode=False, stack_groups=None):
    candidates = [run_root / "logs" / "selfcal.log"]
    logs = []
    warnings = deque(maxlen=20)
    errors = deque(maxlen=20)
    warning_count = 0
    error_count = 0
    invocations = 0
    command_records = []
    timestamps = []

    host_info = {}
    cycles = {}
    current_cycle = None
    first_ts = None
    last_ts = None
    cycle_start_pattern = re.compile(
        r"Starting self-calibration cycle\s+(\d+)", re.IGNORECASE
    )
    setup_steps = []
    dp3_execution_steps = {}
    image_metric_pattern = re.compile(
        r"^(?P<image>.+?)\s+(?P<metric>Max image|Min image|RMS noise):\s*(?P<value>.+)$",
        re.IGNORECASE,
    )
    image_metric_fields = {
        label.casefold(): field for field, label in _IMAGE_METRIC_FIELDS
    }
    image_metric_records = {}
    image_commands = []
    flagging_stats = {}
    flagging_percentage_pattern = re.compile(
        r"^Flagging statistics for MS (?P<ms>.+): "
        r"(?P<percentage>\d+(?:\.\d+)?)% flagged "
        r"\((?P<flagged>\d+)/(?P<total>\d+) samples\)\."
    )
    fully_flagged_antennas_pattern = re.compile(
        r"^Fully flagged antennas for MS (?P<ms>.+): (?P<antennas>.*)$"
    )
    effective_config_names = {
        "soltype": "soltype_list",
        "soltypecycles": "soltypecycles_list",
        "solint": "solint_list",
        "smoothnessconstraint": "smoothnessconstraint_list",
        "nchan": "nchan_list",
    }
    effective_cycle_config = {}
    effective_cycle_config_errors = set()
    # the current invocation logged its solve settings (setinitial_solint), so
    # full_config.txt no longer holds the startup defaults
    solve_settings_logged = False
    # Settings printed by logbasicinfo after facetselfcal resolved its
    # automatic choices (pixel scale, niter, ...); full_config.txt from older
    # versions holds the values before that step.
    effective_setting_names = {
        "Imsize": "imsize",
        "Pixelscale [arcsec]": "pixelscale",
        "Niter": "niter",
        "Widefield": "forwidefield",
    }
    effective_settings = {}
    # suggested WSClean -dd-psf-grid size per cycle, logged by update_ddpsfgrid
    # (submods/imaging_params.py, DDPSFGRID_SUGGESTION_MARKER); the last line per cycle wins
    ddpsfgrid_suggestions = {}
    # how deep WSClean cleaned the image of each cycle (submods/auto_niter.py, NITER_CHECK_MARKER)
    niter_checks = {}
    stack_groups = stack_groups or {}

    def record_dp3_execution_start(payload, timestamp):
        execution_id = payload.get("id")
        command = payload.get("command")
        if (
            not isinstance(execution_id, str)
            or not execution_id
            or not isinstance(command, str)
        ):
            return

        wsclean_kind = wsclean_workflow_step_kind(command)
        if wsclean_kind is not None:
            record_wsclean_execution_start(execution_id, command, wsclean_kind, timestamp)
            return

        step_kinds = dp3_workflow_step_kinds(command)
        destination = (
            cycles[current_cycle]["steps"]
            if current_cycle is not None
            else setup_steps
        )
        normalized_command = _normalized_dp3_command(command)
        shared_command = len(step_kinds) > 1 or any(
            kind in dp3_command_phases(command) for kind in step_kinds
        )
        execution_steps = []

        for kind in step_kinds:
            step = next(
                (
                    candidate
                    for candidate in reversed(destination)
                    if candidate["kind"] == kind
                    and candidate.get("execution_id") is None
                    and _normalized_dp3_command(candidate.get("command", ""))
                    == normalized_command
                    and candidate.get("timestamp") is not None
                    and 0
                    <= (timestamp - candidate["timestamp"]).total_seconds()
                    <= 5
                ),
                None,
            )
            if step is None:
                step = _dp3_workflow_step_record(
                    kind, command, timestamp, run_root
                )
                destination.append(step)
            else:
                step["timestamp"] = timestamp
                step["command"] = command

            step["execution_id"] = execution_id
            step["outcome"] = "in-progress"
            if shared_command:
                step["shared_command_duration"] = True
            execution_steps.append(step)

        dp3_execution_steps[execution_id] = execution_steps

    def record_wsclean_execution_start(execution_id, command, kind, timestamp):
        # The WSClean step normally comes from the logged command line just before the marker
        # (compared up to whitespace: main.py logs the imaging command with one space less than it
        # runs). Outside stack mode a cycle shows one step per kind and purpose, which counts all
        # its WSClean runs and carries their outcome and summed duration.
        destination = cycles[current_cycle]["steps"] if current_cycle is not None else setup_steps
        purpose = _wsclean_step_purpose(command)
        candidates = [
            candidate
            for candidate in destination
            if candidate["kind"] == kind and candidate.get("solver") == purpose
        ]
        step = next(
            (
                candidate
                for candidate in reversed(candidates)
                if candidate.get("execution_id") is None
                and str(candidate.get("command", "")).split() == command.split()
            ),
            None,
        )
        if step is None and candidates and not stack_mode:
            step = candidates[0]
        if step is None:
            step = _wsclean_step_record(kind, command, timestamp)
            destination.append(step)
        if step.get("execution_id") is None:
            step["execution_id"] = execution_id
        step["runs"] = step.get("runs", 0) + 1
        step.setdefault("run_starts", []).append(timestamp)
        step.setdefault("open_runs", {})[execution_id] = timestamp
        if step.get("outcome") != "failed":
            step["outcome"] = "in-progress"
        dp3_execution_steps[execution_id] = [step]

    def record_dp3_execution_end(payload, timestamp):
        execution_id = payload.get("id")
        if not isinstance(execution_id, str) or timestamp is None:
            return
        for step in dp3_execution_steps.get(execution_id, ()):
            run_start = step.get("open_runs", {}).pop(execution_id, None)
            if run_start is not None:
                step["run_seconds"] = step.get("run_seconds", 0.0) + max(
                    0.0, (timestamp - run_start).total_seconds()
                )
            elif step.get("execution_id") == execution_id:
                step["end_time"] = timestamp
            if step.get("outcome") == "failed":
                continue
            returncode = payload.get("returncode")
            if isinstance(returncode, int) and not isinstance(returncode, bool):
                step["returncode"] = returncode
                step["outcome"] = "completed" if returncode == 0 else "failed"
            else:
                step["outcome"] = "unknown"

    for path in candidates:
        if not path.is_file():
            continue
        tail = deque(maxlen=80)
        line_count = 0
        try:
            with path.open("r", encoding="utf-8", errors="replace") as stream:
                for line_count, raw_line in enumerate(stream, start=1):
                    line = raw_line.rstrip("\r\n")
                    tail.append(line)
                    level, timestamp, message = _parse_log_line(line)
                    ts_obj = None
                    previous_ts = last_ts  # last selfcal.log time before this line
                    if timestamp:
                        timestamps.append(timestamp)
                        try:
                            ts_obj = datetime.strptime(timestamp, "%m/%d/%Y %H:%M:%S")
                        except ValueError:
                            pass
                        if ts_obj and path.name == "selfcal.log":
                            if first_ts is None:
                                first_ts = ts_obj
                            last_ts = ts_obj

                    if level == "WARNING":
                        warning_count += 1
                        warnings.append((path, line_count, timestamp, message))
                    elif level in ("ERROR", "CRITICAL"):
                        error_count += 1
                        errors.append((path, line_count, timestamp, message))
                    new_invocation = False
                    if message.startswith(COMMAND_MARKER):
                        if path.name == "selfcal.log":
                            new_invocation = True
                            command_record = _command_marker_record(message, timestamp)
                            if command_record is not None:
                                command_records.append(command_record)
                    elif re.search(r"facetselfcal(?:\.py)?\b.*(?:\s-i(?:\s|=)|--config(?:\s|=))", line, re.IGNORECASE):
                        invocations += 1
                        if path.name == "selfcal.log":
                            new_invocation = True
                            command_records.append(
                                {"command": message.strip(), "timestamp": timestamp, "source": "log"}
                            )
                    if new_invocation:
                        # A new run (restart) starts: the cycle of the previous run ends at its
                        # last log line, and the settings that the new run logs before its first
                        # cycle (setinitial_solint) must not be attributed to that cycle.
                        if current_cycle is not None and current_cycle in cycles and previous_ts is not None:
                            cycles[current_cycle]["invocation_end_time"] = previous_ts
                        current_cycle = None
                        solve_settings_logged = False

                    if path.name == "selfcal.log":
                        if message.startswith(DP3_EXECUTION_START_MARKER):
                            payload = _dp3_execution_marker_payload(
                                message, DP3_EXECUTION_START_MARKER
                            )
                            if payload is not None and ts_obj is not None:
                                record_dp3_execution_start(payload, ts_obj)
                            continue

                        if message.startswith(DP3_EXECUTION_END_MARKER):
                            payload = _dp3_execution_marker_payload(
                                message, DP3_EXECUTION_END_MARKER
                            )
                            if payload is not None:
                                record_dp3_execution_end(payload, ts_obj)
                            continue

                        if message.startswith(DDPSFGRID_SUGGESTION_MARKER):
                            match = _DDPSFGRID_SUGGESTION_RE.match(message)
                            if match:
                                ddpsfgrid_suggestions[int(match.group(1))] = {
                                    "used": int(match.group(2)),
                                    "suggested": int(match.group(3)),
                                    "detail": message[len(DDPSFGRID_SUGGESTION_MARKER):].strip(),
                                }
                            continue

                        if message.startswith(NITER_CHECK_MARKER):
                            match = _NITER_CHECK_RE.match(message)
                            if match:
                                def _int_or_none(text):
                                    return None if text in (None, "-") else int(text)
                                niter_checks[int(match.group(1))] = {
                                    "used": int(match.group(2)),
                                    "iterations": _int_or_none(match.group(3)),
                                    "reason": match.group(4).strip(),
                                    "ratio": None if match.group(5) == "-" else float(match.group(5)),
                                    "suggested": _int_or_none(match.group(6)),
                                    "next": _int_or_none(match.group(7)),
                                    "reset": bool(match.group(8)),
                                }
                            continue

                        setting_name, separator, setting_value = message.partition(":")
                        if separator and setting_name.strip() in effective_setting_names:
                            try:
                                resolved_value = ast.literal_eval(setting_value.strip())
                            except (ValueError, SyntaxError):
                                resolved_value = setting_value.strip()
                            effective_settings[effective_setting_names[setting_name.strip()]] = resolved_value
                        config_name = effective_config_names.get(setting_name.strip())
                        if separator and config_name:
                            parsed_value = _parse_first_list_literal(setting_value)
                            if parsed_value is None:
                                effective_cycle_config.pop(config_name, None)
                                effective_cycle_config_errors.add(config_name)
                            else:
                                effective_cycle_config[config_name] = parsed_value
                                effective_cycle_config_errors.discard(config_name)
                                if config_name == "soltype_list":
                                    solve_settings_logged = True
                            if current_cycle is not None and current_cycle in cycles:
                                # settings recomputed inside a cycle (e.g.
                                # auto_determinesolints) apply to that cycle
                                cycle_config = cycles[current_cycle].setdefault("config", {})
                                if parsed_value is None:
                                    cycle_config.pop(config_name, None)
                                else:
                                    cycle_config[config_name] = parsed_value

                        if message.startswith("Run host:"):
                            host_info["host"] = message.split(":", 1)[1].strip()
                        elif message.startswith("Operating system:"):
                            host_info["os"] = message.split(":", 1)[1].strip()
                        elif message.startswith("Container image:"):
                            host_info["container"] = message.split(":", 1)[1].strip()
                        elif message.startswith("CPU count:"):
                            host_info["cpu"] = message.split(":", 1)[1].strip()
                        elif message.startswith("RAM:"):
                            host_info["ram"] = message.split(":", 1)[1].strip()
                        elif message.startswith("Disk at run directory"):
                            host_info["disk"] = message.split(":", 1)[1].strip()
                        elif message.startswith("VERSION:"):
                            host_info["version"] = message.split(":", 1)[1].strip()

                        flagging_match = flagging_percentage_pattern.match(message)
                        if flagging_match:
                            ms_path = flagging_match.group("ms").strip()
                            flagging_record = flagging_stats.setdefault(
                                _resolved_ms_path(ms_path, run_root),
                                {"ms_path": ms_path},
                            )
                            flagging_record.update(
                                {
                                    "flagged_percentage": flagging_match.group(
                                        "percentage"
                                    ),
                                    "flagged_samples": flagging_match.group("flagged"),
                                    "total_samples": flagging_match.group("total"),
                                }
                            )

                        antennas_match = fully_flagged_antennas_pattern.match(message)
                        if antennas_match:
                            ms_path = antennas_match.group("ms").strip()
                            flagging_record = flagging_stats.setdefault(
                                _resolved_ms_path(ms_path, run_root),
                                {"ms_path": ms_path},
                            )
                            flagging_record["fully_flagged_antennas"] = (
                                antennas_match.group("antennas").strip() or "None"
                            )

                        cm = cycle_start_pattern.search(message)
                        if cm:
                            current_cycle = str(int(cm.group(1))).zfill(3)
                            cycles[current_cycle] = {
                                "cycle": current_cycle,
                                "start_time": ts_obj,
                                "start_str": timestamp or "",
                                "end_time": None,
                                "steps": [],
                                # solve settings of the invocation that ran this
                                # cycle (a restart logs its own settings again)
                                "config": dict(effective_cycle_config),
                            }
                            continue

                        if message.casefold().startswith("wsclean imaging:"):
                            command = message.partition(":")[2].strip()
                            output_name = _wsclean_output_name(command)
                            if output_name:
                                stack_identity = (
                                    _stack_image_identity(output_name)
                                    if stack_mode
                                    else None
                                )
                                command_cycle = _image_cycle_identity(
                                    output_name, stack_mode
                                ) or current_cycle
                                if (
                                    current_cycle in cycles and ts_obj is not None
                                    and str(command_cycle).isdigit()
                                    and int(command_cycle) == int(current_cycle) + 1
                                ):
                                    # after the last cycle: the image with its solutions gets an entry of its own
                                    cycles[current_cycle]["invocation_end_time"] = ts_obj
                                    current_cycle = str(int(command_cycle)).zfill(3)
                                    cycles[current_cycle] = {
                                        "cycle": current_cycle,
                                        "after_last_cycle": True,
                                        "start_time": ts_obj,
                                        "start_str": timestamp or "",
                                        "end_time": None,
                                        "steps": [],
                                        "config": {},
                                    }
                                command_record = {
                                    "cycle": command_cycle,
                                    "output_name": output_name,
                                    "command": command,
                                    "_timestamp": _log_timestamp_epoch(timestamp),
                                    "_order": line_count,
                                }
                                if stack_identity is not None:
                                    command_record["stack_id"] = stack_identity[1]
                                image_commands.append(command_record)

                        if ts_obj is not None:
                            dp3_phases = dp3_command_phases(message)
                            if dp3_phases:
                                ms_path = _ms_path_from_command(message)
                                ms_key = _ms_group_key(ms_path, run_root)
                                destination = (
                                    cycles[current_cycle]["steps"]
                                    if current_cycle is not None
                                    else setup_steps
                                )
                                for phase in dp3_phases:
                                    destination.append(
                                        {
                                            "kind": phase,
                                            "name": RESOURCE_PHASE_STYLES[phase][0],
                                            "timestamp": ts_obj,
                                            "ms_path": ms_path,
                                            "ms_key": ms_key,
                                            "ms_name": Path(ms_key).name if ms_key else None,
                                            "command": message,
                                            "shared_command_duration": True,
                                        }
                                    )

                        metric_match = image_metric_pattern.match(message)
                        if metric_match:
                            image_name = metric_match.group("image").strip()
                            stack_identity = (
                                _stack_image_identity(image_name)
                                if stack_mode
                                else None
                            )
                            metric_value = metric_match.group("value").strip()
                            try:
                                float(metric_value)
                            except ValueError:
                                pass
                            else:
                                metric_cycle = current_cycle
                                if metric_cycle is None:
                                    metric_cycle = _image_cycle_identity(
                                        image_name, stack_mode
                                    )
                                field = image_metric_fields[
                                    metric_match.group("metric").casefold()
                                ]
                                record_key = (metric_cycle or "", image_name)
                                # Error maps from --DDE direction finding are
                                # logged the same way but are not images to report.
                                if not _is_dde_diagnostic(image_name):
                                    record = image_metric_records.setdefault(
                                        record_key,
                                        {
                                            "cycle": metric_cycle,
                                            "image": image_name,
                                        },
                                    )
                                    if stack_identity is not None:
                                        record["stack_id"] = stack_identity[1]
                                        record["stack_label"] = _stack_group_label(
                                            stack_identity[1], stack_groups
                                        )
                                    record[field] = metric_value
                                    record["_timestamp"] = _log_timestamp_epoch(timestamp)
                                    record["_order"] = line_count

                        if current_cycle and ts_obj:
                            cdata = cycles[current_cycle]
                            step = None
                            folded_message = message.casefold()
                            if folded_message.startswith("wsclean imaging:"):
                                kind = "imaging"
                                command = message.partition(":")[2].strip()
                            elif folded_message.startswith(("predict step:", "dde predict step:")):
                                kind = "predict"
                                command = message.partition(":")[2].strip()
                            elif folded_message.startswith("wsclean "):
                                command = message
                                kind = (
                                    "predict"
                                    if re.search(r"(?:^|\s)-predict(?:\s|$)", message, re.IGNORECASE)
                                    else "imaging"
                                )
                            else:
                                kind = None
                                command = message

                            stack_identity = (
                                _stack_image_identity(command)
                                if stack_mode and kind is not None
                                else None
                            )
                            if kind is not None and (
                                stack_mode
                                or not any(
                                    existing["kind"] == kind
                                    and existing.get("solver") == _wsclean_step_purpose(command)
                                    for existing in cdata["steps"]
                                )
                            ):
                                step = _wsclean_step_record(kind, command, ts_obj)
                                if stack_identity is not None:
                                    step["stack_id"] = stack_identity[1]
                                    step["stack_label"] = _stack_group_label(
                                        stack_identity[1], stack_groups
                                    )
                            elif kind is None and "DP3 solve:" in message:
                                ms_path = _ms_path_from_command(message)
                                ms_key = _ms_group_key(ms_path, run_root)
                                step = {
                                    "kind": "solve",
                                    "name": "Calibration solve (DP3)",
                                    "timestamp": ts_obj,
                                    "ms_path": ms_path,
                                    "ms_key": ms_key,
                                    "ms_name": Path(ms_key).name if ms_key else None,
                                    "command": message,
                                }
                            elif (
                                kind is None
                                and _python_solver_name(message)
                                and "solve" in dp3_workflow_step_kinds(message)
                            ):
                                # logs of versions without an execution marker for these solvers
                                step = _dp3_workflow_step_record("solve", message, ts_obj, run_root)
                            elif kind is None and (
                                "DP3 applycal:" in message
                                or re.search(r"(?:^|\.)type=applycal\b", message, re.IGNORECASE)
                                or ("steps=[ac0]" in message and "applycal" in message)
                            ):
                                ms_path = _ms_path_from_command(message)
                                ms_key = _ms_group_key(ms_path, run_root)
                                step = {
                                    "kind": "apply",
                                    "name": "Apply solutions (DP3)",
                                    "timestamp": ts_obj,
                                    "ms_path": ms_path,
                                    "ms_key": ms_key,
                                    "ms_name": Path(ms_key).name if ms_key else None,
                                    "command": message,
                                }
                            if step is not None:
                                cdata["steps"].append(step)

        except OSError as exc:
            report_warning("Could not read run log {}: {}".format(path, exc))
            continue
        logs.append({"path": path, "lines": line_count, "tail": list(tail)})

    def build_step_details(steps, end_time):
        step_details = []
        # a later run of a repeated WSClean step also ends the step before it
        run_starts = sorted(start for step in steps for start in step.get("run_starts", ()))
        for s_idx, step in enumerate(steps):
            step_ts = step["timestamp"]
            next_ts = step.get("end_time")
            if next_ts is None:
                next_ts = next(
                    (
                        candidate["timestamp"]
                        for candidate in steps[s_idx + 1 :]
                        if candidate["timestamp"] is not None
                        and candidate["timestamp"] > step_ts
                    ),
                    None,
                )
                next_run = next((start for start in run_starts if start > step_ts), None)
                if next_run is not None and (next_ts is None or next_run < next_ts):
                    next_ts = next_run
            if next_ts is None and end_time is not None and end_time > step_ts:
                next_ts = end_time
            s_dur = (
                (next_ts - step_ts).total_seconds()
                if next_ts is not None and next_ts >= step_ts
                else None
            )
            if step.get("runs"):
                # WSClean runs with markers: the sum of the runs, an unfinished one up to the end
                s_dur = step.get("run_seconds", 0.0) + sum(
                    max(0.0, (end_time - start).total_seconds())
                    for start in step.get("open_runs", {}).values() if end_time is not None
                )
            step_details.append({**step, "duration": _format_duration(s_dur)})
        return step_details

    _merge_working_copy_keys(
        setup_steps + [step for cycle in cycles.values() for step in cycle["steps"]], run_root
    )

    cycle_keys = sorted(cycles.keys())
    for i, ck in enumerate(cycle_keys):
        cd = cycles[ck]
        if cd.get("invocation_end_time") is not None:
            # last cycle of a run that was restarted later: it ended with that run
            cd["end_time"] = cd["invocation_end_time"]
        elif i + 1 < len(cycle_keys):
            cd["end_time"] = cycles[cycle_keys[i + 1]]["start_time"]
        else:
            cd["end_time"] = last_ts

        if cd["start_time"] and cd["end_time"] and cd["end_time"] >= cd["start_time"]:
            cd["duration_str"] = _format_duration((cd["end_time"] - cd["start_time"]).total_seconds())
        else:
            cd["duration_str"] = "-"

        cd["step_details"] = build_step_details(cd["steps"], cd["end_time"])

    setup_end_time = (
        cycles[cycle_keys[0]]["start_time"] if cycle_keys else last_ts
    )
    setup_start_time = min(
        (
            step["timestamp"]
            for step in setup_steps
            if step.get("timestamp") is not None
        ),
        default=None,
    )
    setup_start_str = (
        setup_start_time.strftime("%m/%d/%Y %H:%M:%S")
        if setup_start_time is not None
        else ""
    )
    setup_duration_str = (
        _format_duration((setup_end_time - setup_start_time).total_seconds())
        if setup_start_time is not None
        and setup_end_time is not None
        and setup_end_time >= setup_start_time
        else "-"
    )
    setup_step_details = build_step_details(setup_steps, setup_end_time)

    total_elapsed = None
    if first_ts and last_ts and last_ts >= first_ts:
        total_elapsed = _format_duration((last_ts - first_ts).total_seconds())
    run_started_epoch = first_ts.timestamp() if first_ts else None

    return {
        "files": logs,
        "warnings": list(warnings),
        "errors": list(errors),
        "warning_count": warning_count,
        "error_count": error_count,
        "invocations": invocations,
        "command_records": command_records,
        "timestamps": timestamps,
        "host_info": host_info,
        "effective_cycle_config": effective_cycle_config,
        "effective_settings": effective_settings,
        "solve_settings_logged": solve_settings_logged,
        "ddpsfgrid_suggestions": ddpsfgrid_suggestions,
        "niter_checks": niter_checks,
        "effective_cycle_config_errors": sorted(effective_cycle_config_errors),
        "flagging_stats": flagging_stats,
        "cycle_timeline": [cycles[k] for k in cycle_keys],
        "stack_groups": stack_groups if stack_mode else {},
        "setup_step_details": setup_step_details,
        "setup_start_str": setup_start_str,
        "setup_duration_str": setup_duration_str,
        "image_metrics": sorted(
            image_metric_records.values(), key=lambda record: record["_order"]
        ),
        "image_commands": image_commands,
        "total_elapsed": total_elapsed,
        "run_started_epoch": run_started_epoch,
    }


def _clipped_image_rms(values, np):
    pixels = values[np.isfinite(values) & (np.abs(values) > 1e-7)]
    if not pixels.size:
        return float("nan")

    rms_old = np.std(pixels)
    median = np.median(pixels)
    rms = rms_old
    for _ in range(10):
        if rms_old == 0:
            return 0.0
        selected = pixels[np.abs(pixels - median) < rms_old * 3.0]
        if not selected.size:
            return float("nan")
        rms = np.std(selected)
        if rms_old != 0 and np.abs((rms - rms_old) / rms_old) < 1e-1:
            break
        rms_old = rms
    return rms


def _finite_metric(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _valid_image_metric(field, value):
    return _finite_metric(value) and (field != "rms_noise" or float(value) >= 0)


def _restoring_beam_from_header(header):
    beam = {}
    for keyword, field, positive_only in (
        ("BMAJ", "bmaj", True),
        ("BMIN", "bmin", True),
        ("BPA", "bpa", False),
    ):
        if keyword not in header:
            beam[field + "_deg"] = None
            beam[field + "_status"] = "missing"
            continue
        try:
            value = float(header[keyword])
        except (TypeError, ValueError, OverflowError):
            value = float("nan")
        if not math.isfinite(value) or (positive_only and value <= 0):
            beam[field + "_deg"] = None
            beam[field + "_status"] = "invalid"
        else:
            beam[field + "_deg"] = value
            beam[field + "_status"] = "valid"
    return beam


def _unavailable_restoring_beam(reason="FITS header unavailable"):
    return {
        "bmaj_deg": None,
        "bmaj_status": "unavailable",
        "bmin_deg": None,
        "bmin_status": "unavailable",
        "bpa_deg": None,
        "bpa_status": "unavailable",
        "unavailable_reason": reason,
    }


def _restoring_beam_components(beam):
    major = beam.get("bmaj_deg") if beam.get("bmaj_status") == "valid" else None
    minor = beam.get("bmin_deg") if beam.get("bmin_status") == "valid" else None
    unit_reference = major if major is not None else minor
    if unit_reference is None:
        multiplier, unit = 1, "°"
    elif unit_reference < 1 / 60:
        multiplier, unit = 3600, "″"
    elif unit_reference < 1:
        multiplier, unit = 60, "′"
    else:
        multiplier, unit = 1, "°"

    def unavailable_component(field, keyword):
        status = beam.get(field + "_status")
        if status == "missing":
            reason = "missing keyword"
        elif status == "invalid":
            reason = "invalid value"
        else:
            reason = beam.get("unavailable_reason", "FITS header unavailable")
        return "{} unavailable ({})".format(keyword, reason)

    def format_axis(field, keyword):
        if beam.get(field + "_status") != "valid":
            return unavailable_component(field, keyword)
        value = beam[field + "_deg"]
        decimals = 2 if value * 3600 < 1 else 1
        return "{:.{}f}{}".format(value * multiplier, decimals, unit)

    major_text = format_axis("bmaj", "BMAJ")
    minor_text = format_axis("bmin", "BMIN")
    if beam.get("bpa_status") == "valid":
        angle_text = "PA {:.0f}°".format(beam["bpa_deg"])
    else:
        angle_text = unavailable_component("bpa", "BPA")
    return major_text, minor_text, angle_text


def _format_restoring_beam(beam):
    major_text, minor_text, angle_text = _restoring_beam_components(beam)
    return "{} × {}, {}".format(major_text, minor_text, angle_text)


def _restoring_beam_html(beam):
    major_text, minor_text, angle_text = _restoring_beam_components(beam)
    return (
        '<span class="image-restoring-beam">'
        '<span>{}</span> × <span>{}</span>'
        '<span class="image-beam-angle">{}</span>'
        '</span>'
    ).format(
        _escape(major_text),
        _escape(minor_text),
        _escape(angle_text),
    )


def _image_metrics_from_fits(
    fits_files, records, stack_mode=False, stack_groups=None
):
    primary_images = []
    stack_groups = stack_groups or {}
    for path in fits_files:
        name = path.name.casefold()
        if re.search(r"-\d{4}-image\.fits(?:\.gz|\.fz)?$", name):
            continue
        if not name.endswith((
            "-mfs-image.fits",
            "-mfs-image.fits.gz",
            "-image.fits",
            "-image.fits.gz",
            ".app.restored.fits",
            ".app.restored.fits.gz",
        )):
            continue
        stack_identity = (
            _stack_image_identity(path.name) if stack_mode else None
        )
        if stack_identity is not None:
            primary_images.append((path, stack_identity[0], stack_identity[1]))
        else:
            cycle = _image_cycle_identity(path.name)
            if cycle is not None:
                primary_images.append((path, cycle, None))

    if not primary_images:
        return records

    try:
        import numpy as np
        from astropy.io import fits
    except ImportError as exc:
        report_warning("FITS image statistics are unavailable: {}.".format(exc))
        return records

    records_by_image = {
        Path(record.get("image", "")).name.casefold(): record
        for record in records
    }
    for path, cycle, stack_id in primary_images:
        record = records_by_image.get(path.name.casefold())
        fields = ("max_image", "min_image", "rms_noise")
        metrics_complete = record is not None and all(
            _valid_image_metric(field, record.get(field)) for field in fields
        )
        computed = None
        cache = None
        if not metrics_complete:
            cache = DerivedDataCache(path, "finite-fits-metrics-v1")
            computed = cache.load()
            if computed is not None and not all(
                _valid_image_metric(field, computed.get(field)) for field in fields
            ):
                report_warning("Ignoring invalid cached image statistics for {}.".format(path))
                computed = None

        needs_pixels = not metrics_complete and computed is None
        computed_from_fits = False
        beam = None
        fits_error = None
        try:
            with fits.open(path, memmap=False) as hdulist:
                beam = _restoring_beam_from_header(hdulist[0].header)
                if needs_pixels:
                    if hdulist[0].data is None:
                        raise ValueError("no primary image data")
                    values = np.asarray(hdulist[0].data).reshape(-1)
                    values = values[np.isfinite(values)]
                    if not values.size:
                        raise ValueError("no finite image pixels")
                    rms = _clipped_image_rms(values, np)
                    computed = {
                        "max_image": str(np.max(values)),
                        "min_image": str(np.min(values)),
                        "rms_noise": str(rms) if math.isfinite(rms) else None,
                    }
                    computed_from_fits = True
        except (OSError, ValueError, TypeError, IndexError) as exc:
            fits_error = exc
            if beam is None:
                beam = _unavailable_restoring_beam()
            report_warning("Restoring beam unavailable for {}: {}".format(path, exc))

        if record is not None:
            record["restoring_beam"] = beam
        if metrics_complete:
            if stack_id is not None:
                record["stack_id"] = stack_id
                record["stack_label"] = _stack_group_label(stack_id, stack_groups)
            continue

        if computed is None:
            if fits_error is not None:
                report_warning(
                    "Image statistics unavailable for {}: {}".format(path, fits_error)
                )
                continue
            report_warning(
                "Image statistics unavailable for {}: FITS statistics were not computed.".format(
                    path
                )
            )
            continue
        if computed["rms_noise"] is None:
            report_warning(
                "RMS noise unavailable for {}: no usable pixels after clipping.".format(
                    path
                )
            )
        elif computed_from_fits and cache is not None:
            cache.save(computed)

        if record is None:
            record = {
                "cycle": cycle,
                "image": str(path),
            }
            records.append(record)
            records_by_image[path.name.casefold()] = record
        record["restoring_beam"] = beam
        if stack_id is not None:
            record["stack_id"] = stack_id
            record["stack_label"] = _stack_group_label(stack_id, stack_groups)
        for field, value in computed.items():
            if not _valid_image_metric(field, record.get(field)):
                record[field] = value

    return records


def _wsclean_output_name(command):
    match = re.search(
        r"(?:^|\s)-name(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|([^\s]+))",
        str(command),
    )
    if match is None:
        return None
    return next(group for group in match.groups() if group is not None)


def _normalized_image_output_name(value):
    name = Path(str(value).strip()).name.casefold()
    for suffix in (
        "-mfs-image.fits.gz",
        "-mfs-image.fits",
        "-image.fits.gz",
        "-image.fits",
        ".app.restored.fits.gz",
        ".app.restored.fits",
    ):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _image_cycle_identity(value, stack_mode=False):
    if stack_mode:
        stack_identity = _stack_image_identity(value)
        if stack_identity is not None:
            return stack_identity[0]
    cycle_tokens = re.findall(
        r"(?<!\d)(\d{3,})(?=-|\.|$)", Path(str(value)).name
    )
    if cycle_tokens:
        return str(int(cycle_tokens[-1])).zfill(3)
    return None


def _normalized_cycle(value):
    try:
        return str(int(value)).zfill(3)
    except (TypeError, ValueError):
        return None


def _attach_wsclean_commands(records, commands, stack_mode=False):
    commands_by_image = defaultdict(list)
    for command in commands:
        output_name = command.get("output_name")
        image_key = _normalized_image_output_name(output_name) if output_name else ""
        if image_key:
            commands_by_image[image_key].append(command)

    for record in records:
        record.pop("wsclean_command", None)
        image_key = _normalized_image_output_name(record.get("image", ""))
        candidates = commands_by_image.get(image_key, [])
        if not candidates:
            continue

        record_cycle = _normalized_cycle(record.get("cycle"))
        if record_cycle is None:
            record_cycle = _image_cycle_identity(record.get("image", ""), stack_mode)
        record_stack = (
            str(record["stack_id"]).zfill(2)
            if record.get("stack_id") is not None
            else None
        )
        candidates = [
            command
            for command in candidates
            if not (
                record_cycle is not None
                and command.get("cycle") is not None
                and _normalized_cycle(command.get("cycle")) != record_cycle
            )
            and not (
                (record_stack is not None or command.get("stack_id") is not None)
                and record_stack != command.get("stack_id")
            )
        ]
        if not candidates:
            continue

        if record_cycle is None and len(
            {command.get("cycle") for command in candidates}
        ) > 1:
            continue
        if record_stack is None and len(
            {command.get("stack_id") for command in candidates}
        ) > 1:
            continue

        metric_timestamp = record.get("_timestamp")
        if metric_timestamp is not None:
            preceding = [
                command
                for command in candidates
                if command.get("_timestamp") is None
                or command["_timestamp"] <= metric_timestamp
            ]
            if preceding:
                candidates = preceding
            else:
                continue
        matched = max(
            candidates,
            key=lambda command: (
                command.get("_timestamp") is not None,
                command.get("_timestamp") or 0,
                command.get("_order", 0),
            ),
        )
        record["wsclean_command"] = matched["command"]
    return records


def _add_image_dynamic_range(records):
    records_with_dynamic_range = []
    for record in records:
        updated_record = dict(record)
        updated_record.pop("dynamic_range", None)
        try:
            maximum = float(updated_record["max_image"])
            minimum = float(updated_record["min_image"])
        except (KeyError, TypeError, ValueError):
            pass
        else:
            if math.isfinite(maximum) and math.isfinite(minimum) and minimum != 0:
                dynamic_range = maximum / abs(minimum)
                if math.isfinite(dynamic_range):
                    updated_record["dynamic_range"] = "{:.4g}".format(dynamic_range)
        records_with_dynamic_range.append(updated_record)
    return records_with_dynamic_range


def _scan_resource_phase_log(run_root, run_started_at=None, start_cycle=0):
    """Read explicit resource phase transitions from their CSV log."""
    csv_path = run_root / "logs" / "resource_phases.csv"
    if not csv_path.is_file():
        return None

    return read_phase_events(csv_path, run_started_at, start_cycle)


_LOG_LINE_PATTERN = re.compile(r"^\w+:(\d\d/\d\d/\d{4} \d\d:\d\d:\d\d) ---- (.*)$")


def _log_messages_before(run_root, epochs, slack=5.0):
    """Return the last selfcal.log message logged before each epoch (None where there is none)."""
    messages = [None] * len(epochs)
    try:
        lines = (run_root / "logs" / "selfcal.log").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return messages
    for line in lines:
        match = _LOG_LINE_PATTERN.match(line)
        if not match or match.group(2).startswith("FACETSELFCAL_"):  # markers for the report
            continue
        try:
            epoch = datetime.strptime(match.group(1), "%m/%d/%Y %H:%M:%S").timestamp()
        except ValueError:
            continue
        for index, target in enumerate(epochs):
            if epoch <= target + slack:
                messages[index] = match.group(2)
    return messages


def _phase_coverage_note(coverage):
    """One line under the resource chart: how much of the run has a phase bar."""
    if not coverage or coverage["run_seconds"] <= 0:
        return ""
    share = 100.0 * coverage["labelled_seconds"] / coverage["run_seconds"]
    parts = []
    messages = coverage.get("stretch_messages") or [None] * len(coverage["stretches"])
    for (start, end), message in zip(coverage["stretches"], messages):
        text = "{} ({})".format(
            datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M"), _format_duration(end - start)
        )
        if message:
            short = message if len(message) <= 90 else message[:87] + "..."
            text += ', after "{}"'.format(short)
        parts.append(_escape(text))
    note = "Phase bars cover {:.0f}% of the run time (pauses between runs excluded).".format(share)
    if parts:
        note += " Longest stretches without a bar: " + "; ".join(parts) + "."
    return '<p class="resource-phase-note">{}</p>'.format(note)


def _scan_resource_log(run_root, run_started_at=None, start_cycle=0):
    """Scan and aggregate process-tree resource records from logs/resource_usage.csv."""
    csv_path = run_root / "logs" / "resource_usage.csv"
    if not csv_path.is_file():
        return None

    valid_samples = read_resource_samples(csv_path, run_started_at, start_cycle)

    if not valid_samples:
        return None

    phase_events = _scan_resource_phase_log(run_root, run_started_at, start_cycle)
    phase_intervals = None
    if phase_events is not None:
        # Keep phase bars inside the sampled time range so they line up with
        # the CPU and RAM curves instead of stretching the time axis.
        phase_intervals = clip_phase_intervals_to_window(
            phase_intervals_from_events(
                phase_events, end_epoch=valid_samples[-1]["epoch"]
            ),
            valid_samples[0]["epoch"],
            valid_samples[-1]["epoch"],
        )

    coverage = None
    if phase_intervals is not None:
        coverage = phase_coverage(valid_samples, phase_intervals)
        if coverage is not None and coverage["stretches"]:
            coverage["stretch_messages"] = _log_messages_before(
                run_root, [start for start, _end in coverage["stretches"]]
            )

    peak_tree_rss_gib = max(s["tree_rss_gib"] for s in valid_samples)
    peak_tree_cpu_pct = max(s["tree_cpu_pct"] for s in valid_samples)
    avg_tree_cpu_pct = sum(s["tree_cpu_pct"] for s in valid_samples) / len(valid_samples)
    def system_peak(key):
        return max(
            (s[key] for s in valid_samples if s[key] is not None), default=None
        )
    peak_sys_ram_used_gib = system_peak("sys_ram_used_gib")
    sys_ram_total_gib = system_peak("sys_ram_total_gib")
    peak_sys_cpu_pct = system_peak("sys_cpu_pct")

    cycle_stats = {}
    for s in valid_samples:
        c = s["cycle"]
        keys = [c]
        if isinstance(c, int):
            keys.extend([str(c), str(c).zfill(3)])
        for k in dict.fromkeys(keys):
            if k not in cycle_stats:
                cycle_stats[k] = {
                    "cycle": c,
                    "peak_tree_rss_gib": s["tree_rss_gib"],
                    "peak_tree_cpu_pct": s["tree_cpu_pct"],
                    "cpu_sum": s["tree_cpu_pct"],
                    "count": 1,
                }
            else:
                cs = cycle_stats[k]
                cs["peak_tree_rss_gib"] = max(cs["peak_tree_rss_gib"], s["tree_rss_gib"])
                cs["peak_tree_cpu_pct"] = max(cs["peak_tree_cpu_pct"], s["tree_cpu_pct"])
                cs["cpu_sum"] += s["tree_cpu_pct"]
                cs["count"] += 1

    for cs in cycle_stats.values():
        cs["avg_tree_cpu_pct"] = cs["cpu_sum"] / cs["count"]

    chart_samples = downsample_resource_samples(
        valid_samples, _FULL_RESOURCE_CHART_POINT_LIMIT
    )

    return {
        "present": True,
        "samples": chart_samples,
        # breaks in the time axis, from the samples before downsampling
        "gaps": find_resource_gaps(valid_samples),
        "all_samples": valid_samples,
        "recent_samples": valid_samples[-DEFAULT_RESOURCE_SAMPLE_COUNT:],
        "phase_intervals": phase_intervals,
        "phase_coverage": coverage,
        "sample_count": len(valid_samples),
        "cycle_stats": cycle_stats,
        "peak_tree_rss_gib": peak_tree_rss_gib,
        "peak_tree_cpu_pct": peak_tree_cpu_pct,
        "avg_tree_cpu_pct": avg_tree_cpu_pct,
        "peak_sys_ram_used_gib": peak_sys_ram_used_gib,
        "sys_ram_total_gib": sys_ram_total_gib,
        "peak_sys_cpu_pct": peak_sys_cpu_pct,
    }


def _generate_resource_svg(samples, phase_intervals=None, gaps=None):
    return generate_resource_svg(samples, phase_intervals, gaps)


def _resource_chart_legend_html():
    return (
        '<div class="resource-chart-legend">'
        '<span class="legend-item"><span class="legend-swatch" style="background:#0d9488;"></span> Process Tree CPU (% of one core)</span>'
        f'<span class="legend-item"><span class="legend-swatch" style="background:{RESOURCE_RAM_COLOR};"></span> Process Tree RAM (GiB)</span>'
        '<span class="legend-item" style="color:var(--muted);"><span class="legend-swatch" style="border-top:2px dashed #94a3b8; background:transparent;"></span> Cycle transition</span>'
        '</div>'
    )


def _render_resource_section(resources, include_chart=True, live_chart_frame=None):
    """Render summary cards, interactive chart, and cycle table for resources."""
    if not resources or not resources.get("samples"):
        return '<p class="empty">No resource usage samples recorded.</p>'

    def system_value(value, suffix):
        return "Unavailable" if value is None else format(value, suffix)
    cards = [
        f'<div class="resource-card"><strong>Peak Process RAM</strong><span>{resources["peak_tree_rss_gib"]:.2f} GiB</span></div>',
        f'<div class="resource-card"><strong>Peak Process CPU</strong><span>{resources["peak_tree_cpu_pct"]:.0f}%</span></div>',
        f'<div class="resource-card"><strong>Average Process CPU</strong><span>{resources["avg_tree_cpu_pct"]:.0f}%</span></div>',
        '<div class="resource-card"><strong>Peak System RAM</strong><span>{} / {} GiB</span></div>'.format(
            system_value(resources["peak_sys_ram_used_gib"], ".1f"),
            system_value(resources["sys_ram_total_gib"], ".1f"),
        ),
        '<div class="resource-card"><strong>Peak System CPU</strong><span>{}</span></div>'.format(
            "Unavailable" if resources["peak_sys_cpu_pct"] is None
            else "{:.0f}%".format(resources["peak_sys_cpu_pct"])
        ),
    ]

    chart_box = ""
    if include_chart:
        phase_intervals = resources.get("phase_intervals")
        full_samples = resources["samples"]
        all_samples = resources.get("all_samples") or full_samples
        recent_samples = resources.get("recent_samples") or all_samples[
            -DEFAULT_RESOURCE_SAMPLE_COUNT:
        ]
        # While monitoring is active the live chart page also draws the full range, so it is
        # not limited to the samples of the last report update
        full_view = (
            _resource_chart_live_iframe(
                "resource-chart-live.html?sample_limit=all",
                "Live process tree CPU and RAM chart, full time range",
            )
            if live_chart_frame
            else _resource_chart_legend_html()
            + '<div class="chart-container">{}</div>'.format(
                _generate_resource_svg(full_samples, phase_intervals, resources.get("gaps"))
            )
        )

        if len(all_samples) <= 1:
            chart_box = (
                live_chart_frame
                if live_chart_frame
                else '<div class="resource-chart-box">{}</div>'.format(full_view)
            )
        else:
            recent_intervals = clip_phase_intervals_to_window(
                phase_intervals,
                recent_samples[0]["epoch"],
                recent_samples[-1]["epoch"],
            )
            recent_view = (
                live_chart_frame
                if live_chart_frame
                else _resource_chart_legend_html()
                + '<div class="chart-container" data-resource-chart-target>{}</div>'.format(
                    _generate_resource_svg(recent_samples, recent_intervals)
                )
            )
            chart_data = resource_chart_data_json(all_samples, phase_intervals)
            chart_box = (
                '<div class="resource-chart-box">'
                '<div class="resource-chart-range" data-resource-range-container>'
                '<div class="resource-range-switch" role="group" '
                'aria-label="Resource chart time range">'
                '<span class="resource-range-label">Time range</span>'
                '<button type="button" class="resource-range-button" '
                'data-resource-range-button="full" aria-pressed="true">'
                'Full time range</button>'
                '<label class="resource-range-count">Recent window '
                '<input type="number" min="1" step="1" value="{}" '
                'data-resource-sample-count '
                'aria-label="Number of latest resource samples" '
                'aria-describedby="resource-sample-count-status">'
                ' samples</label>'
                '<button type="button" class="resource-range-button" '
                'data-resource-range-button="recent" aria-pressed="false">'
                'Latest {} samples</button>'
                '<span id="resource-sample-count-status" '
                'class="resource-range-count-status" '
                'data-resource-sample-count-status role="status" '
                'aria-live="polite" hidden></span></div>'
                '<script type="application/json" '
                'data-resource-chart-data>{}</script>'
                '<div class="resource-chart-range-view" '
                'data-resource-range-view="full">{}</div>'
                '<div class="resource-chart-range-view" '
                'data-resource-range-view="recent" hidden>{}</div>'
                '</div></div>'.format(
                    DEFAULT_RESOURCE_SAMPLE_COUNT,
                    len(recent_samples),
                    chart_data,
                    full_view,
                    recent_view,
                )
            )

    cycle_stats = resources.get("cycle_stats", {})
    unique_cycles = []
    seen = set()
    for s in resources.get("all_samples", resources["samples"]):
        c = s["cycle"]
        if c not in seen:
            seen.add(c)
            unique_cycles.append(c)

    cycle_table = ""
    if len(unique_cycles) > 1 or (unique_cycles and unique_cycles[0] not in ("", "init")):
        rows = []
        for c in unique_cycles:
            cs = cycle_stats.get(c)
            if not cs:
                continue
            rows.append(
                f'<tr><th scope="row">Cycle {_escape(str(c))}</th>'
                f'<td class="numeric">{cs["peak_tree_rss_gib"]:.2f} GiB</td>'
                f'<td class="numeric">{cs["peak_tree_cpu_pct"]:.0f}%</td>'
                f'<td class="numeric">{cs["avg_tree_cpu_pct"]:.0f}%</td>'
                f'<td class="numeric">{cs["count"]}</td></tr>'
            )
        if rows:
            cycle_table = (
                '<div class="table-scroll"><table class="data-table"><thead><tr>'
                '<th scope="col">Cycle</th>'
                '<th scope="col" class="numeric">Peak RAM</th>'
                '<th scope="col" class="numeric">Peak CPU</th>'
                '<th scope="col" class="numeric">Avg CPU</th>'
                '<th scope="col" class="numeric">Samples</th>'
                f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            )

    dp3_phases = {"phaseup", "average", "phaseshift", "filter", "aoflagger"}
    phase_note = ""
    if any(
        interval.get("phase") in dp3_phases
        for interval in resources.get("phase_intervals") or []
    ):
        phase_note = (
            '<p class="resource-phase-note">DP3 step bars show the full parent-command '
            'interval; individual DP3 step timings are not available.</p>'
        )

    phase_note += _phase_coverage_note(resources.get("phase_coverage"))

    return (
        f'<div class="resource-summary-grid">{"".join(cards)}</div>\n'
        f'{chart_box}\n'
        f'{phase_note}\n'
        f'{cycle_table}'
    )


def _resource_live_frame(site_dir):
    page = site_dir / "resource-live.html"
    if not page.is_file():
        return ""
    try:
        compact = "resource-live-strip" in page.read_text(encoding="utf-8", errors="replace")
    except OSError:
        compact = False
    return (
        '<iframe class="resource-live-frame{}" src="resource-live.html" '
        'title="Live process and system CPU, RAM and disk usage"></iframe>'
    ).format(" compact" if compact else "")


def _status_live_frame(site_dir):
    """The current step of a running facetselfcal (status-live.html), while it is refreshing."""
    page = site_dir / "status-live.html"
    if not page.is_file():
        return ""
    try:
        with page.open(encoding="utf-8", errors="replace") as stream:
            page_head = stream.read(1024)
    except OSError as exc:
        report_warning("Live status availability could not be read from {}: {}".format(page, exc))
        return ""
    if '<meta http-equiv="refresh"' not in page_head:
        return ""
    return (
        '<iframe class="status-live-frame" src="status-live.html" scrolling="no" '
        'title="Current step of the run"></iframe>'
    )


def _resource_chart_live_frame(site_dir):
    chart_page = site_dir / "resource-chart-live.html"
    if not chart_page.is_file():
        return ""
    try:
        with chart_page.open(encoding="utf-8", errors="replace") as stream:
            page_head = stream.read(2048)
    except OSError as exc:
        report_warning("Live chart availability could not be read from {}: {}".format(chart_page, exc))
        return ""
    if '<meta http-equiv="refresh"' not in page_head:
        return ""
    return _resource_chart_live_iframe(
        "resource-chart-live.html", "Live process tree CPU and RAM chart"
    )


def _log_tail_live_frame(site_dir):
    """The resource monitor's live log excerpt, while it is refreshing (empty otherwise)."""
    page = site_dir / "log-tail-live.html"
    if not page.is_file():
        return ""
    try:
        with page.open(encoding="utf-8", errors="replace") as stream:
            page_head = stream.read(1024)
    except OSError as exc:
        report_warning("Live log availability could not be read from {}: {}".format(page, exc))
        return ""
    if '<meta http-equiv="refresh"' not in page_head:
        return ""
    return (
        '<iframe class="log-tail-live-frame" src="log-tail-live.html" '
        'title="Live excerpt of selfcal.log"></iframe>'
    )


def _resource_chart_live_iframe(src, title):
    return '<iframe class="resource-chart-live-frame" src="{}" title="{}"></iframe>'.format(
        _escape(src), _escape(title)
    )


class _PerMsSetting(str):
    """Display text of a solve setting with different values per MS; ``detail`` lists them all."""

    detail = ""


def _collapse_per_ms(value):
    """One value for a solve setting that is logged as a list with a value per MS.

    Automatic solution intervals turn every solve setting into such a list. Equal values give
    that value, different numbers their range, other values the list of distinct values.
    """
    if not isinstance(value, (list, tuple)):
        return value
    values = _flatten_config_list(value)
    distinct = list(dict.fromkeys(values))
    if len(distinct) < 2:
        return distinct[0] if distinct else None
    if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in distinct):
        text = "{}–{}".format(_summary_number(min(distinct)), _summary_number(max(distinct)))
    else:
        text = ", ".join(str(item) for item in distinct[:3])
        if len(distinct) > 3:
            text += ", +{} more".format(len(distinct) - 3)
    result = _PerMsSetting(text)
    result.detail = "per measurement set: " + ", ".join(str(item) for item in values)
    return result


def _solve_settings(value):
    """The entries (one per solve, each possibly a list per MS) of a solve setting."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [] if value is None or value == "" else [value]


def _first_solve_cycle(bound):
    """First cycle of a solve from its soltypecycles entry (the lowest of a per-MS list), or None."""
    starts = [_summary_float(value) for value in _flatten_config_list(bound)]
    starts = [value for value in starts if value is not None]
    return min(starts) if starts else None


def _get_cycle_config(config, cycle_idx):
    soltypes = _solve_settings(config.get("soltype_list"))
    soltypecycles = config.get("soltypecycles_list")
    solints = _solve_settings(config.get("solint_list"))
    smoothness = _solve_settings(config.get("smoothnessconstraint_list"))

    param_indices = []
    if isinstance(soltypecycles, (list, tuple)) and soltypecycles:
        for i, bound in enumerate(soltypecycles):
            start = _first_solve_cycle(bound)
            if start is not None and start <= cycle_idx:
                param_indices.append(i)

    if not param_indices:
        param_indices = [0]

    def values_for_active_types(values):
        if not values:
            return ["-"]
        return [
            _collapse_per_ms(values[i] if i < len(values) else values[0]) for i in param_indices
        ]

    return {
        "soltype": values_for_active_types(soltypes),
        "solint": values_for_active_types(solints),
        "smoothness": values_for_active_types(smoothness),
    }


def _cycle_config_values_html(values, formatter=None):
    texts = [(value, formatter(value) if formatter else value) for value in values]
    return "<br>".join(
        '<code title="{}">{}</code>'.format(
            _escape(getattr(value, "detail", "") or text), _escape(text)
        )
        for value, text in texts
    )


def _format_overview_interval(value):
    if value is None:
        return "-"
    # older full_config.txt files hold quoted solints ("'32sec'")
    return re.sub(r"(?<=\d)(?=[A-Za-z])", " ", str(value).strip().strip("'\""))


def _format_overview_smoothness(value):
    if value is None:
        return "-"
    text = str(value).strip()
    if not text or text == "-":
        return "-"
    if re.search(r"\sMHz$", text, re.IGNORECASE):
        return re.sub(r"\s*MHz$", " MHz", text, flags=re.IGNORECASE)
    return "{} MHz".format(text)


def _measurement_set_metadata(run_root):
    path = run_root / "logs" / "selfcal.log"
    if not path.is_file():
        return {}

    metadata = {}
    current_metadata = None
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line_index, raw_line in enumerate(stream):
                _, _, message = _parse_log_line(raw_line.rstrip("\r\n"))
                normalized_message = message.strip()
                if normalized_message == "================":
                    current_metadata = None
                    continue
                if normalized_message.startswith("===") and normalized_message.endswith("==="):
                    ms_path = normalized_message[3:-3].strip()
                    if ms_path:
                        # A later invocation (restart) logs the block again;
                        # keep the latest values and remember their position.
                        current_metadata = {"_source_path": ms_path, "_order": line_index}
                        metadata[_resolved_ms_path(ms_path, run_root)] = current_metadata
                    else:
                        current_metadata = None
                    continue
                if current_metadata is None:
                    continue

                label, separator, value = message.partition(":")
                if not separator:
                    continue
                for field, log_labels in _MS_METADATA_FIELDS:
                    if label.strip() in log_labels:
                        value = value.strip()
                        if field == "Number of channels":
                            try:
                                channel_count = float(value)
                            except ValueError:
                                report_warning(
                                    "Could not parse number of channels from "
                                    "{}: {}".format(path, value)
                                )
                            else:
                                if (
                                    math.isfinite(channel_count)
                                    and channel_count.is_integer()
                                ):
                                    value = str(int(channel_count))
                                else:
                                    report_warning(
                                        "Number of channels in {} is not an "
                                        "integer: {}".format(path, value)
                                    )
                        current_metadata[field] = value
                        break
    except OSError as exc:
        report_warning("Measurement-set metadata could not be read from {}: {}".format(path, exc))
        return metadata
    return metadata


def _measurement_set_metadata_for_path(path, metadata_by_ms, run_root):
    resolved_path = _resolved_ms_path(path, run_root)
    exact_match = metadata_by_ms.get(resolved_path)
    if exact_match is not None:
        return exact_match

    canonical_path = _canonical_ms_path(path, run_root)
    canonical_matches = [
        metadata
        for metadata_path, metadata in metadata_by_ms.items()
        if _canonical_ms_path(
            metadata.get("_source_path", metadata_path), run_root
        )
        == canonical_path
    ]
    if canonical_matches:
        return _latest_ms_metadata(canonical_matches)

    basename = _ms_identity_name(path)
    if not basename:
        return {}
    matches = [
        metadata
        for metadata_path, metadata in metadata_by_ms.items()
        if _ms_identity_name(
            Path(metadata.get("_source_path", metadata_path)).name
        )
        == basename
    ]
    return _latest_ms_metadata(matches) if matches else {}


def _latest_ms_metadata(matches):
    """Pick the most recently logged block among working copies of one MS.

    Invocations with different averaging log the same observation under
    different working-copy names (``.copy``, ``.copy.avg``); they all match the
    configured input, so the latest block describes the current run.
    """
    return max(matches, key=lambda metadata: metadata.get("_order", -1))


def _resolved_ms_path(path, run_root):
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = run_root / candidate
    return os.path.normpath(str(candidate))


def _canonical_ms_path(path, run_root):
    return _strip_ms_copy_avg_suffix(_resolved_ms_path(path, run_root))


def _strip_ms_copy_avg_suffix(path):
    return re.sub(r"(?:\.(?:copy|avg|regularised))+$", "", str(path), flags=re.IGNORECASE)


def _strip_ms_processing_suffixes(path):
    return re.sub(
        r"(?:\.(?:copy|avg|cut|phaseup|regularised))+$", "", str(path), flags=re.IGNORECASE
    )


def _ms_identity_path(path, run_root):
    return _strip_ms_processing_suffixes(_resolved_ms_path(path, run_root))


def _ms_identity_name(path):
    return Path(_strip_ms_processing_suffixes(path)).name.casefold()


def _ms_plot_name_candidates(ms_paths):
    names = []
    for ms_path in ms_paths:
        name = Path(ms_path).name
        while name:
            if name not in names:
                names.append(name)
            stripped_name = re.sub(
                r"\.(?:copy|avg|cut|phaseup|regularised)$", "", name, flags=re.IGNORECASE
            )
            if stripped_name == name:
                break
            name = stripped_name
    return tuple(names)


def _split_ms_parent_name(ms_path):
    name = _strip_ms_processing_suffixes(Path(ms_path).name)
    match = re.fullmatch(
        r"(?P<parent>.+)_chunk_\d+(?:\.ms)?", name, flags=re.IGNORECASE
    )
    return _strip_ms_processing_suffixes(match.group("parent")) if match else None


def _split_ms_parent_path(ms_path, run_root):
    resolved_path = _resolved_ms_path(ms_path, run_root)
    name = _strip_ms_processing_suffixes(Path(resolved_path).name)
    match = re.fullmatch(
        r"(?P<parent>.+)_chunk_\d+(?:\.ms)?", name, flags=re.IGNORECASE
    )
    if match is None:
        return None
    parent_path = Path(resolved_path).with_name(match.group("parent"))
    return _ms_identity_path(parent_path, run_root)


def _related_ms_plot_paths(path, ms_records, input_name_counts, run_root):
    identity_path = _ms_identity_path(path, run_root)
    identity_name = Path(identity_path).name.casefold()
    matching_records = []
    exact_matches = []
    for _, display_path in ms_records:
        family_path = _ms_identity_path(display_path, run_root)
        if Path(family_path).name.casefold() != identity_name:
            continue
        matching_records.append((family_path, display_path))
        if family_path == identity_path:
            exact_matches.append(display_path)

    if exact_matches:
        candidates = exact_matches
    elif input_name_counts.get(identity_name, 0) == 1:
        family_paths = {family_path for family_path, _ in matching_records}
        if len(family_paths) != 1:
            return ()
        candidates = [
            display_path
            for family_path, display_path in matching_records
            if family_path in family_paths
        ]
    else:
        return ()

    return tuple(dict.fromkeys(candidates))


def _match_ms_plots(
    ms_path, ms_plot_files, ms_json_files, related_ms_paths=()
):
    names = _ms_plot_name_candidates(
        (ms_path, *(related_ms_paths or ()))
    )
    plot_files_by_name = {path.name.casefold(): path for path in ms_plot_files}
    json_files_by_name = {path.name.casefold(): path for path in ms_json_files}

    def find_exact_match(files_by_name, prefix, suffix):
        for candidate in names:
            match = files_by_name.get(
                "{}{}{}".format(prefix, candidate, suffix).casefold()
            )
            if match is not None:
                return match
        return None

    return {
        "time_coverage": find_exact_match(
            plot_files_by_name, "", ".time_coverage.png"
        ),
        "uv_coverage": find_exact_match(
            plot_files_by_name, "UVcoverage_", ".png"
        ),
        "ateam_png": find_exact_match(plot_files_by_name, "Ateam_", ".png"),
        "ateam_json": find_exact_match(json_files_by_name, "Ateam_", ".json"),
    }


def _link(path, base_dir, label=None):
    href = _relative_url(path, base_dir)
    text = label if label is not None else path.name
    return '<a href="{}">{}</a>'.format(_escape(href), _escape(text))


def _figure(path, base_dir, caption, detail=None, extra_search="", item_class="image-entry"):
    href = _relative_url(path, base_dir)
    detail_html = (
        '<span class="caption-detail">{}</span>'.format(_escape(detail)) if detail else ""
    )
    search_text = "{} {} {}".format(caption, detail or "", extra_search)
    return (
        '<figure class="{}" data-search="{}" data-filter-values="{}">'
        '<a href="{}" title="Open full-size image">'
        '<img src="{}" alt="{}" loading="lazy" decoding="async"></a>'
        '<figcaption><code>{}</code>{}</figcaption></figure>'
    ).format(
        _escape(item_class),
        _escape(search_text),
        _escape(extra_search),
        _escape(href),
        _escape(href),
        _escape(caption),
        _escape(caption),
        detail_html,
    )


def _quality_plot_placeholder(
    title, message="Not generated for this measurement set."
):
    return (
        '<div class="ms-quality-placeholder" role="status">'
        '<strong>{}</strong><span>{}</span></div>'
    ).format(_escape(title), _escape(message))


def _plain_plot(path, plain_plots):
    return (plain_plots or {}).get(path.stem.casefold())


def _overlay_toggle_html(paths, plain_plots):
    """Checkbox to switch between plain images and images with overlays."""
    if not any(_plain_plot(path, plain_plots) for path in paths):
        return ""
    return (
        '<label class="overlay-toggle"><span><input type="checkbox" data-overlay-toggle> '
        'Show axes, grid, mask and facets</span></label>'
    )


def _blink_controls(paths, base_dir, plain_plots=None, zoom=False):
    """Blink between images; ``zoom`` shows them at a selectable pixel scale in a scrollable view."""
    if len(paths) < 2:
        return ""

    frames = []
    for path in paths:
        frame = {"src": _relative_url(path, base_dir), "label": path.stem}
        plain = _plain_plot(path, plain_plots)
        if plain is not None:
            frame["plain"] = _relative_url(plain, base_dir)
        frames.append(frame)
    first_href = frames[0].get("plain", frames[0]["src"])
    scale_control = (
        '<label>Display scale<select data-blink-scale>'
        '<option value="1" selected>1:1 (one image pixel per screen pixel)</option>'
        '<option value="2">2:1</option>'
        '<option value="fit">Fit to window</option>'
        '</select></label>'
    ) if zoom else ""
    return (
        '<div class="blink-tool{}" data-blink-tool data-blink-images="{}">'
        '<div class="blink-controls">'
        '<label class="blink-rate">Blink interval'
        '<span><input type="range" min="100" max="2000" step="100" value="500" '
        'data-blink-interval aria-label="Blink interval in milliseconds">'
        '<output data-blink-interval-output>500 ms</output></span></label>'
        '<button type="button" data-blink-toggle aria-pressed="false">Start blinking</button>'
        '<div class="blink-frame"><span>Frame (drag, or use the arrow keys)</span><span>'
        '<button type="button" class="blink-step" data-blink-step="-1" aria-label="Previous frame">&lsaquo;</button>'
        '<input type="range" min="0" max="{}" step="1" value="0" data-blink-frame aria-label="Frame">'
        '<button type="button" class="blink-step" data-blink-step="1" aria-label="Next frame">&rsaquo;</button>'
        '<output data-blink-frame-output>1 / {}</output></span></div>'
        '{}{}'
        '</div>'
        '<figure class="blink-preview"><div class="blink-viewport"><img data-blink-image src="{}" alt="{}"></div>'
        '<figcaption><code data-blink-caption>{}</code></figcaption></figure>'
        '</div>'
    ).format(
        " blink-zoom" if zoom else "",
        _escape(json.dumps(frames, separators=(",", ":"))),
        len(frames) - 1,
        len(frames),
        _overlay_toggle_html(paths, plain_plots),
        scale_control,
        _escape(first_href),
        _escape(paths[0].stem),
        _escape(paths[0].stem),
    )


def _compare_controls(paths, base_dir, plain_plots=None, zoom=False):
    if len(paths) < 2:
        return ""

    def option(path, selected=False):
        plain = _plain_plot(path, plain_plots)
        return '<option value="{}"{}{}>{}</option>'.format(
            _escape(_relative_url(path, base_dir)),
            ' data-plain="{}"'.format(_escape(_relative_url(plain, base_dir))) if plain else "",
            ' selected="selected"' if selected else "",
            _escape(path.stem),
        )

    options_a = "".join(option(p) for p in paths)
    options_b = "".join(
        option(p, selected=idx == len(paths) - 1) for idx, p in enumerate(paths)
    )
    first_plain = _plain_plot(paths[0], plain_plots)
    last_plain = _plain_plot(paths[-1], plain_plots)
    first_href = _relative_url(first_plain or paths[0], base_dir)
    last_href = _relative_url(last_plain or paths[-1], base_dir)
    return (
        '<div class="compare-tool{}" data-compare-tool>'
        '<div class="compare-controls">'
        '<label><span>Reference image</span><select data-compare-select-a>{}</select></label>'
        '<label><span>Comparison image</span><select data-compare-select-b>{}</select></label>'
        '{}'
        '</div>'
        '<div class="compare-views">'
        '<figure><a href="{}" title="Open full size" data-compare-link-a><img data-compare-img-a src="{}" alt="{}"></a>'
        '<figcaption><code data-compare-caption-a>{}</code></figcaption></figure>'
        '<figure><a href="{}" title="Open full size" data-compare-link-b><img data-compare-img-b src="{}" alt="{}"></a>'
        '<figcaption><code data-compare-caption-b>{}</code></figcaption></figure>'
        '</div>'
        '</div>'
    ).format(
        " compare-zoom" if zoom else "",
        options_a,
        options_b,
        _overlay_toggle_html(paths, plain_plots),
        _escape(first_href),
        _escape(first_href),
        _escape(paths[0].stem),
        _escape(paths[0].stem),
        _escape(last_href),
        _escape(last_href),
        _escape(paths[-1].stem),
        _escape(paths[-1].stem),
    )


def _zoom_sections(paths, base_dir, zoom_plots, open_blink=True):
    """Blink and side-by-side tools for the full-resolution image centres of ``paths``."""
    zoom_paths = [
        zoom_plots[path.stem.casefold()]
        for path in paths
        if path.stem.casefold() in (zoom_plots or {})
    ]
    if len(zoom_paths) < 2:
        return []
    return [
        '<details data-filter-group{}><summary>Image centre at full resolution: blinking</summary>'
        '<p class="section-note">The central part of each image without averaging, '
        "with the same display range as the full images. Scroll inside the view to pan.</p>{}</details>".format(
            " open" if open_blink else "", _blink_controls(zoom_paths, base_dir, zoom=True)
        ),
        '<details data-filter-group><summary>Image centre at full resolution: side-by-side</summary>{}</details>'.format(
            _compare_controls(zoom_paths, base_dir, zoom=True)
        ),
    ]


def _status(status):
    value = (status or "unknown").lower()
    if value == "running":
        return "Running", "running"
    if value == "completed":
        return "Completed", "completed"
    if value == "failed":
        return "Failed", "failed"
    if value == "interrupted":
        return "Interrupted", "interrupted"
    if value == "stopped":
        return "Stopped early", "stopped"
    if value == "diverged":
        return "Stopped: calibration diverged", "failed"
    if value == "stopped_on_request":
        return "Stopped on request", "completed"
    return "Status not recorded", "unknown"


def _error_notice(status, error):
    """Return the HTML notice for a run error or a diverged calibration."""
    title = "Calibration diverged" if (status or "").lower() == "diverged" else "Run error"
    return '<div class="notice error"><strong>{}</strong><p>{}</p></div>'.format(_escape(title), _escape(error))


def _render_log_events(events, total_count, is_error=False):
    if not events:
        return '<p class="empty">No {} records were found in the saved logs.</p>'.format(
            "error" if is_error else "warning"
        )
    entries = []
    for path, line_number, timestamp, message in reversed(events):
        meta = "{}:{}".format(path.name, line_number)
        if timestamp:
            meta = "{} | {}".format(meta, timestamp)
        entries.append(
            '<div class="log-event{}"><small>{}</small>{}</div>'.format(
                " error" if is_error else "", _escape(meta), _escape(message)
            )
        )
    omitted = max(0, total_count - len(events))
    note = '<p class="page-intro">Showing the latest {} of {} records.</p>'.format(
        len(events), total_count
    )
    if omitted:
        note = '<p class="page-intro">Showing the latest {} of {}; {} earlier records are omitted here but remain in the full log.</p>'.format(
            len(events), total_count, omitted
        )
    return note + '<div class="log-events">{}</div>'.format("".join(entries))


def _root_file_link(path, run_root, site_dir, label=None):
    return _link(path, site_dir, label or path.name)


def _write_page(
    path,
    title,
    active,
    body,
    nested=False,
    subtitle="Offline processing report",
    optional_pages=(),
):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage_page(
        path,
        _page_shell(
            title,
            active,
            body,
            nested=nested,
            subtitle=subtitle,
            optional_pages=optional_pages,
        ),
    )


def _jy_display_scale(values):
    magnitude = 0.0
    for value in values:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            magnitude = max(magnitude, abs(numeric))

    if magnitude >= 1.0:
        return 1.0, "Jy"
    if magnitude >= 1e-3:
        return 1e3, "mJy"
    return 1e6, "\u03bcJy"


def _format_jy_value(value, scale=None, unit=None):
    if value is None:
        return "-"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(numeric):
        return "{:.5g} Jy".format(numeric)
    if scale is None or unit is None:
        scale, unit = _jy_display_scale((numeric,))
    return "{:.5g} {}".format(numeric * scale, unit)


def _format_image_metric_value(field, value):
    if field in _JY_IMAGE_METRICS:
        return _format_jy_value(value)
    return str(value)


def _ddpsfgrid_cycle_cell(record):
    """Progression-table cell with the -dd-psf-grid size used and, if different, the suggested size."""
    if not record:
        return "&mdash;"
    used, suggested = record["used"], record["suggested"]
    if used == suggested:
        return '<span title="{}">{}</span>'.format(_escape(record["detail"]), _escape(used))
    return '<span class="ddpsf-mismatch" title="Suggested {}: {}">{} &rarr; {}</span>'.format(
        _escape(suggested), _escape(record["detail"]), _escape(used), _escape(suggested)
    )


def _short_count(value):
    """Iteration count for a table cell: 950, 15k, 1.2M."""
    if value is None:
        return "-"
    value = int(value)
    if value >= 1000000:
        return "{:.3g}M".format(value / 1e6)
    if value >= 10000:
        return "{:.0f}k".format(value / 1e3)
    if value >= 1000:
        return "{:.3g}k".format(value / 1e3)
    return str(value)


def _niter_cycle_cell(record):
    """Progression-table cell: iterations / niter, the limit that stopped CLEAN, the suggested niter."""
    if not record:
        return "&mdash;"
    text = "{} / {}".format(_short_count(record.get("iterations")), _short_count(record.get("used")))
    reason = record.get("reason")
    detail = "Iterations {} of niter {}; CLEAN stopped at {}".format(
        record.get("iterations") if record.get("iterations") is not None else "unknown",
        record.get("used"), reason)
    if record.get("ratio") is not None:
        detail += "; residual peak {:.2f}x the final threshold".format(record["ratio"])
    if record.get("suggested"):
        detail += "; about {} needed".format(record["suggested"])
    if record.get("reset"):
        detail += "; niter was reset to its starting value at the restart (CLEAN settings changed)"
    if record.get("next") is not None:
        detail += "; --auto-niter: next niter {}".format(record["next"])
    if reason not in ("niter", "nmiter", "auto-mask-nmiter"):
        if record.get("reset"):
            return '<span title="{0}">{1}<br><span class="niter-limit">reset</span></span>'.format(
                _escape(detail), _escape(text))
        return '<span title="{}">{}</span>'.format(_escape(detail), _escape(text))
    label = reason
    if record.get("next") is not None and record["next"] > (record.get("used") or 0):
        label += " \u2192 " + _short_count(record["next"])
    elif record.get("next") is not None:
        label += " (kept)"
    elif record.get("suggested"):
        label += " (\u2192 {})".format(_short_count(record["suggested"]))
    if record.get("reset"):
        label = "reset, " + label
    return '<span title="{0}">{1}<br><span class="niter-limit">{2}</span></span>'.format(
        _escape(detail), _escape(text), _escape(label))


def _image_metric_cycle_cell(records, field, stack_mode=False):
    if stack_mode:
        latest_by_stack = {}
        for record in records:
            stack_id = record.get("stack_id")
            key = (
                ("stack", str(stack_id))
                if stack_id is not None
                else ("image", record.get("image", ""))
            )
            latest_by_stack[key] = record
        records = list(latest_by_stack.values())

    values = [
        '<span title="{}">{}</span>'.format(
            _escape(record["image"]),
            _escape(
                "{}: {}".format(
                    record.get("stack_label")
                    or "Stack {}".format(record.get("stack_id")),
                    _format_image_metric_value(field, record[field]),
                )
                if stack_mode and record.get("stack_id") is not None
                else _format_image_metric_value(field, record[field])
            ),
        )
        for record in records
        if record.get(field) is not None
    ]
    if stack_mode and len(values) > 1:
        return (
            '<td class="numeric"><details class="stack-metric-details">'
            '<summary>{} groups</summary><div>{}</div></details></td>'
        ).format(len(values), "<br>".join(values))
    return '<td class="numeric">{}</td>'.format(
        "<br>".join(values) if values else "&mdash;"
    )


def _primary_image_rank(record):
    """Rank image records so the flat-noise MFS image represents its cycle."""
    name = Path(str(record.get("image", ""))).name.casefold()
    for suffix in (".gz", ".fz"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    if name.endswith("-mfs-image.fits"):
        return 2
    if name.endswith("-image.fits") and not re.search(r"-\d{4}-image\.fits$", name):
        return 1
    return 0


def _image_metrics_chart_by_cycle(records):
    # Prefer -MFS-image.fits, then -image.fits (one output channel), so extra
    # statistics lines logged later in a cycle do not replace the science image.
    latest_by_cycle = {}
    for record in records:
        cycle = record.get("cycle")
        if cycle is None:
            continue
        current = latest_by_cycle.get(cycle)
        if current is None or _primary_image_rank(record) >= _primary_image_rank(current):
            latest_by_cycle[cycle] = record

    cycles = sorted(
        latest_by_cycle,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value.casefold()),
    )
    if not cycles:
        return '<p class="empty">No cycle numbers were found for the logged image statistics.</p>'

    width = max(640, 125 + 82 * len(cycles))
    row_height = 112
    height = row_height * len(_IMAGE_METRIC_FIELDS) + 14
    plot_left = 108
    plot_right = width - 24
    if len(cycles) == 1:
        x_positions = {cycles[0]: (plot_left + plot_right) / 2}
    else:
        x_positions = {
            cycle: plot_left + index * (plot_right - plot_left) / (len(cycles) - 1)
            for index, cycle in enumerate(cycles)
        }

    parts = [
        '<div class="image-metrics-chart"><svg xmlns="http://www.w3.org/2000/svg" '
        'width="{}" height="{}" viewBox="0 0 {} {}" role="img" '
        'aria-label="Image statistics by self-calibration cycle">'.format(
            width, height, width, height
        )
    ]
    for row_index, (field, label) in enumerate(_IMAGE_METRIC_FIELDS):
        row_top = 8 + row_index * row_height
        plot_top = row_top + 36
        plot_bottom = row_top + 82
        metric_class = field.replace("_", "-")
        values = {}
        for cycle in cycles:
            try:
                value = float(latest_by_cycle[cycle].get(field))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values[cycle] = value

        display_scale = 1.0
        display_unit = "Jy"
        display_label = label
        if field in _JY_IMAGE_METRICS and values:
            display_scale, display_unit = _jy_display_scale(values.values())
            display_label = "{} ({})".format(label, display_unit)

        parts.append(
            '<text x="8" y="{}" class="metric-chart-title">{}</text>'.format(
                row_top + 16, _escape(display_label)
            )
        )
        if not values:
            parts.append(
                '<text x="{}" y="{}" class="metric-chart-axis">No finite values</text>'.format(
                    plot_left, plot_top + 30
                )
            )
            continue

        min_value = min(values.values())
        max_value = max(values.values())
        value_range = max_value - min_value
        padding = value_range * 0.08 if value_range else max(abs(min_value) * 0.05, 1e-12)
        scale_min = min_value - padding
        scale_max = max_value + padding
        for grid_index in range(3):
            fraction = grid_index / 2
            y = plot_top + fraction * (plot_bottom - plot_top)
            grid_value = scale_max - fraction * (scale_max - scale_min)
            axis_value = (
                grid_value * display_scale
                if field in _JY_IMAGE_METRICS
                else grid_value
            )
            parts.append(
                '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" class="metric-chart-grid"/>'.format(
                    plot_left, y, plot_right, y
                )
            )
            parts.append(
                '<text x="{}" y="{:.1f}" text-anchor="end" dominant-baseline="middle" '
                'class="metric-chart-axis">{}</text>'.format(
                    plot_left - 8, y, _escape("{:.3g}".format(axis_value))
                )
            )

        points = []
        for cycle in cycles:
            if cycle not in values:
                continue
            value = values[cycle]
            x = x_positions[cycle]
            y = plot_bottom - (value - scale_min) / (scale_max - scale_min) * (
                plot_bottom - plot_top
            )
            points.append((x, y, cycle))

        if len(points) > 1:
            point_values = " ".join(
                "{:.1f},{:.1f}".format(x, y) for x, y, _ in points
            )
            parts.append(
                '<polyline points="{}" class="metric-chart-line metric-chart-line-{}"/>'.format(
                    point_values, metric_class
                )
            )
        for x, y, cycle in points:
            raw_value = latest_by_cycle[cycle].get(field, "")
            if field in _JY_IMAGE_METRICS:
                raw_value = _format_jy_value(
                    raw_value, display_scale, display_unit
                )
            parts.append(
                '<circle cx="{:.1f}" cy="{:.1f}" r="3.5" '
                'class="metric-chart-point metric-chart-point-{}">'
                '<title>Cycle {} - {}: {}</title></circle>'.format(
                    x,
                    y,
                    metric_class,
                    _escape(cycle),
                    _escape(label),
                    _escape(raw_value),
                )
            )
        for cycle in cycles:
            parts.append(
                '<text x="{:.1f}" y="{:.1f}" text-anchor="middle" '
                'class="metric-chart-axis">{}</text>'.format(
                    x_positions[cycle], plot_bottom + 18, _escape(cycle)
                )
            )

    parts.append("</svg></div>")
    return "".join(parts)


def _image_metrics_chart(records):
    stack_ids = {
        str(record["stack_id"])
        for record in records
        if record.get("stack_id") is not None
    }
    if not stack_ids:
        return _image_metrics_chart_by_cycle(records)

    records_by_stack = defaultdict(list)
    ungrouped_records = []
    for record in records:
        stack_id = record.get("stack_id")
        if stack_id is None:
            ungrouped_records.append(record)
        else:
            records_by_stack[str(stack_id)].append(record)

    charts = []
    for stack_id in sorted(
        stack_ids,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    ):
        stack_records = records_by_stack[stack_id]
        label = next(
            (
                record["stack_label"]
                for record in stack_records
                if record.get("stack_label")
            ),
            "Stack {}".format(stack_id),
        )
        charts.append(
            '<div class="stack-metric-chart"><h4>{}</h4>{}</div>'.format(
                _escape(label),
                _image_metrics_chart_by_cycle(stack_records),
            )
        )
    if ungrouped_records:
        charts.append(
            '<div class="stack-metric-chart"><h4>Other images</h4>{}</div>'.format(
                _image_metrics_chart_by_cycle(ungrouped_records)
            )
        )
    return '<div class="stack-metric-charts">{}</div>'.format("".join(charts))


def _image_metrics_content(records):
    if not records:
        return '<p class="empty">No image extrema or RMS statistics were found in selfcal.log or the primary cycle FITS images.</p>'

    rows = []
    for row_index, record in enumerate(records):
        cycle = record.get("cycle")
        cycle_text = "Cycle {}".format(cycle) if cycle is not None else "Unknown"
        if record.get("stack_id") is not None:
            cycle_text = "{} · {}".format(
                cycle_text,
                record.get("stack_label")
                or "Stack {}".format(record["stack_id"]),
            )
        image_name = record.get("image", "")
        image_label = Path(image_name).name or image_name
        command = record.get("wsclean_command")
        if command:
            command_id = "image-wsclean-command-{}".format(row_index)
            image_cell = (
                '<button type="button" class="image-command-trigger" '
                'popovertarget="{}" aria-label="Show WSClean command for {}" '
                'title="Show WSClean command">{}</button>'
                '<pre class="workflow-command-text" id="{}" popover="auto">{}</pre>'
            ).format(
                command_id,
                _escape(image_label),
                _escape(image_label),
                command_id,
                _escape(command),
            )
        else:
            image_cell = (
                '<span class="image-command-name">{}</span>'
                '<span class="image-command-unavailable">'
                'WSClean command unavailable</span>'
            ).format(_escape(image_label))
        restoring_beam = record.get("restoring_beam")
        if not isinstance(restoring_beam, dict):
            restoring_beam = _unavailable_restoring_beam("FITS image unavailable")
        metric_cells = "".join(
            '<td class="numeric">{}</td>'.format(
                _escape(_format_image_metric_value(field, record.get(field, "-")))
            )
            for field, _ in _IMAGE_METRIC_FIELDS
        )
        rows.append(
            '<tr><th scope="row">{}</th><td>{}</td><td>{}</td>{}</tr>'.format(
                _escape(cycle_text),
                image_cell,
                _restoring_beam_html(restoring_beam),
                metric_cells,
            )
        )

    headers = "".join(
        '<th scope="col">{}</th>'.format(_escape(label))
        for _, label in _IMAGE_METRIC_FIELDS
    )
    metrics_note = (
        "Each chart uses the MFS image of each cycle within that imaging group; "
        "the table lists every image with metrics. Values come from selfcal.log "
        "when present, otherwise from the primary cycle FITS image."
        if any(record.get("stack_id") is not None for record in records)
        else "The chart uses the MFS image of each cycle; the table lists every "
        "image with metrics. Values come from selfcal.log when present, otherwise "
        "from the primary cycle FITS image."
    )
    return (
        _image_metrics_chart(records)
        + '<p class="image-metrics-note">{} Restoring-beam details are read from '
        "each image FITS header; unavailable values are identified explicitly.</p>".format(
            _escape(metrics_note)
        )
        + '<div class="table-scroll"><table class="data-table image-metrics-table"><thead><tr>'
        '<th scope="col">Cycle</th><th scope="col">Image</th>'
        '<th scope="col">Restoring beam</th>{}</tr></thead>'
        '<tbody>{}</tbody></table></div>'.format(headers, "".join(rows))
    )


# ------------------------------------------------------------------ run summary (overview)

# observing bands per telescope photo key: (low MHz, high MHz, name); the band whose range holds
# the centre frequency of the data is shown
_TELESCOPE_BANDS = {
    "meerkat": ((544, 1088, "UHF"), (856, 1712, "L-band"), (1750, 3500, "S-band")),
    "vla": (
        (50, 100, "4-band"), (200, 500, "P-band"), (1000, 2000, "L-band"), (2000, 4000, "S-band"),
        (4000, 8000, "C-band"), (8000, 12000, "X-band"), (12000, 18000, "Ku-band"),
        (18000, 26500, "K-band"), (26500, 40000, "Ka-band"), (40000, 50000, "Q-band"),
    ),
    "atca": ((1100, 3100, "16 cm"), (3900, 11000, "4 cm"), (16000, 25000, "15 mm"),
             (30000, 50000, "7 mm"), (83000, 105000, "3 mm")),
    "gmrt": ((120, 250, "band 2"), (250, 500, "band 3"), (550, 950, "band 4"), (1000, 1460, "band 5")),
}


def _config_flag(config, key):
    """True when a full_config.txt value is True (also the string 'True')."""
    value = config.get(key)
    if isinstance(value, str):
        return value.strip().casefold() == "true"
    return value is True


def _config_is_set(value):
    """A real setting: not None, 'None', '' or a list of those."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value.strip().strip("'\"") not in ("", "None")
    if isinstance(value, (list, tuple)):
        return any(_config_is_set(item) for item in value)
    return True


def _summary_float(value):
    try:
        number = float(str(value).strip().strip("'\""))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _summary_number(value):
    """Compact number text: 1.0 -> '1', 0.25 -> '0.25'; other values unchanged."""
    number = _summary_float(value)
    if number is None:
        return str(value).strip().strip("'\"")
    if number.is_integer():
        return str(int(number))
    return "{:g}".format(round(number, 3 if abs(number) < 10 else 1))


def _path_names(value, limit=2):
    """Basenames of a path or list of paths, at most `limit` and then a count."""
    names = [Path(str(item).strip("'\"")).name for item in _flatten_config_list(value)
             if _config_is_set(item)]
    if len(names) > limit:
        return "{} files".format(len(names))
    return ", ".join(names)


def _flatten_config_list(value):
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            items.extend(_flatten_config_list(item))
        return items
    return [value]


def _format_freq_mhz(value):
    return "{:.0f}".format(value) if value >= 100 else "{:.1f}".format(value)


def _telescope_band(name, start_mhz, end_mhz):
    key = _telescope_photo_key(name, start_mhz)
    if key == "lofar_lba":
        return "LBA"
    if key == "lofar_hba":
        return "HBA"
    if start_mhz is None or end_mhz is None:
        return ""
    centre = 0.5 * (start_mhz + end_mhz)
    for low, high, band in _TELESCOPE_BANDS.get(key, ()):
        if low <= centre <= high:
            return band
    return ""


def _telescope_band_text(name, records):
    """Band name(s) of the MSs of one telescope: one name when together they fit in one band
    (also when they are split in frequency), otherwise the bands of the MSs in frequency order."""
    spans = sorted(
        (start, end) for start, end in (
            (_start_freq_mhz(meta), _summary_float(meta.get("End frequency (MHz)"))) for meta in records
        ) if start is not None and end is not None
    )
    if not spans:
        return _telescope_band(name, None, None)
    low, high = spans[0][0], max(end for _, end in spans)
    bands = list(dict.fromkeys(filter(None, (_telescope_band(name, *span) for span in spans))))
    if len(bands) < 2:
        return bands[0] if bands else ""
    for band_low, band_high, band in _TELESCOPE_BANDS.get(_telescope_photo_key(name, low), ()):
        if low >= 0.98 * band_low and high <= 1.02 * band_high:
            return band
    return " / ".join(bands)


def _band_groups(records):
    """Group MS metadata records by band: MSs whose bands overlap by more than half of the
    narrower one observe the same band."""
    groups = []
    for meta in records:
        start = _start_freq_mhz(meta)
        end = _summary_float(meta.get("End frequency (MHz)"))
        for group in groups:
            low, high = group["band"]
            if None in (start, end, low, high):
                same = (start, end) == (low, high)
            else:
                overlap = min(end, high) - max(start, low)
                same = (start, end) == (low, high) or overlap > 0.5 * min(end - start, high - low)
            if same:
                group["records"].append(meta)
                break
        else:
            groups.append({"band": (start, end), "records": [meta]})
    return groups


def _telescope_names(config, ms_records):
    """Distinct telescope names of the run: config first, then the logged MS metadata."""
    names = []
    for name in _as_list(config.get("telescope")) + [meta.get("Telescope") for meta in ms_records]:
        name = str(name or "").strip()
        if name and name.casefold() not in {n.casefold() for n in names}:
            names.append(name)
    return names


def _summary_ms_records(config, run_root):
    """Logged MS metadata blocks of the configured MSs (all logged blocks if none match)."""
    metadata_by_ms = _measurement_set_metadata(run_root)
    records = []
    for path in _as_list(config.get("ms")):
        meta = _measurement_set_metadata_for_path(path, metadata_by_ms, run_root)
        if meta and all(meta is not seen for seen in records):
            records.append(meta)
    return records or list(metadata_by_ms.values())


def _range_text(values, unit, fmt=_summary_number):
    """'8 s' when all values agree, otherwise '2–8 s'."""
    if not values:
        return ""
    low, high = min(values), max(values)
    if high - low <= 0.02 * max(abs(high), 1e-9):
        return "{} {}".format(fmt(high), unit)
    return "{}–{} {}".format(fmt(low), fmt(high), unit)


def _uv_range_text(uvmin, uvmax):
    low = _summary_float(uvmin) if _config_is_set(uvmin) else None
    high = _summary_float(uvmax) if _config_is_set(uvmax) else None
    if low and high:
        return "uv {}–{} λ".format(_summary_number(low), _summary_number(high))
    if low:
        return "uv > {} λ".format(_summary_number(low))
    if high:
        return "uv < {} λ".format(_summary_number(high))
    return ""


def _summary_data_band(config, ms_records, telescope_names):
    facts, chips = [], []
    telescope_parts = []
    for name in telescope_names:
        records = [meta for meta in ms_records
                   if str(meta.get("Telescope") or "").casefold() == name.casefold()]
        band = _telescope_band_text(name, records)
        telescope_parts.append(" ".join(part for part in (name, band) if part))
    if telescope_parts:
        facts.append("<strong>{}</strong>".format(_escape(" + ".join(telescope_parts))))

    starts = [v for v in (_start_freq_mhz(meta) for meta in ms_records) if v is not None]
    ends = [v for v in (_summary_float(meta.get("End frequency (MHz)")) for meta in ms_records)
            if v is not None]
    if starts and ends:
        low, high = min(starts), max(ends)
        if low >= 2000:
            text = "{:.2f}–{:.2f} GHz".format(low / 1000, high / 1000)
        else:
            text = "{}–{} MHz".format(_format_freq_mhz(low), _format_freq_mhz(high))
        facts.append(_escape(text))

    durations = [v for v in (_summary_float(meta.get("Observation duration (hr)")) for meta in ms_records)
                 if v is not None]
    if durations:
        # short scans (calibrators, split chunks) read better in minutes
        scale, unit = (60.0, "min") if max(durations) < 1 else (1.0, "h")
        durations = [value * scale for value in durations]
        fmt = (lambda v: "{:.0f}".format(v)) if unit == "min" else (lambda v: "{:.1f}".format(v))
        duration = _range_text(durations, unit, fmt=fmt)
        if len(ms_records) > 1:
            each = " each" if "–" in duration else ""
            duration = "{} MS × {}{}".format(len(ms_records), duration, each)
            # MSs that cover the same band are separate stretches of time: their sum is the
            # time on source (MSs split in frequency are not summed)
            if len(_band_groups(ms_records)) == 1 and len(durations) == len(ms_records):
                total = sum(durations) / scale  # hours
                duration += " = {:.1f} h".format(total) if total >= 1 else " = {:.0f} min".format(total * 60)
        facts.append(_escape(duration))

    integrations = [v for v in (_summary_float(meta.get("Integration time (s)")) for meta in ms_records)
                    if v is not None]
    widths = [v for v in (_summary_float(meta.get("Channel width (kHz)")) for meta in ms_records)
              if v is not None]
    if integrations:
        facts.append('<span title="integration time">{}</span>'.format(
            _escape(_range_text(integrations, "s"))))
    # channels over the band: MSs covering the same band count once, MSs split in frequency add up
    channel_ranges = []
    for group in _band_groups(ms_records):
        counts = [int(nchan) for nchan in (
            _summary_float(meta.get("Number of channels")) for meta in group["records"]) if nchan]
        if counts:
            channel_ranges.append((min(counts), max(counts)))
    channel_text = ""
    if channel_ranges:
        low, high = (sum(counts) for counts in zip(*channel_ranges))
        channel_text = "{} channel{}".format(
            high if low == high else "{}–{}".format(low, high), "" if high == 1 else "s")
    if widths:
        channel_text = " × ".join(part for part in (channel_text, _range_text(widths, "kHz")) if part)
    if channel_text:
        facts.append('<span title="number of channels × channel width">{}</span>'.format(
            _escape(channel_text)))

    for key, label in (("avgfreqstep", "averaged in frequency: {}"),
                       ("avgtimestep", "averaged in time: {}")):
        value = config.get(key)
        if _config_is_set(value) and _summary_number(value) != "1":
            chips.append(label.format(_summary_number(value)))
    if _config_flag(config, "autofrequencyaverage"):
        chips.append("automatic frequency averaging")
    if _config_is_set(config.get("msinnchan")):
        chips.append("channel subset: {} from {}".format(
            _summary_number(config.get("msinnchan")), _summary_number(config.get("msinstartchan") or 0)))
    if _config_is_set(config.get("phaseupstations")):
        chips.append("phase-up: {}".format(_summary_number(config.get("phaseupstations"))))
    if _config_flag(config, "removeinternational"):
        chips.append("international stations removed")
    if _extraction_enabled(config):
        box = config.get("remove_outside_center_box")
        if not _config_is_set(box):
            chips.append("extracted (automatic box)")
        elif _summary_float(box) is not None:
            chips.append("extracted ({}° box)".format(_summary_number(box)))
        else:
            chips.append("extracted ({})".format(_path_names(box)))
    if _config_flag(config, "stack"):
        chips.append("stacked")
    return facts, [_escape(chip) for chip in chips]


def _latest_restoring_beam(image_metrics):
    """Restoring beam of the primary image of the latest cycle that has a valid one."""
    best = None
    for record in image_metrics:
        beam = record.get("restoring_beam") or {}
        if beam.get("bmaj_status") != "valid" or beam.get("bmin_status") != "valid":
            continue
        try:
            cycle = int(record.get("cycle"))
        except (TypeError, ValueError):
            continue
        key = (cycle, _primary_image_rank(record), record.get("_order", -1))
        if best is None or key > best[0]:
            best = (key, beam)
    return best[1] if best else None


def _summary_imaging_band(config, logs):
    facts, chips = [], []
    imager = str(config.get("imager") or "").strip()
    if imager and imager.casefold() != "wsclean":
        facts.append("imager {}".format(_escape(imager)))
    imsize = config.get("imsize")
    sizes = [_summary_float(v) for v in _flatten_config_list(imsize)] if _config_is_set(imsize) else []
    sizes = [v for v in sizes if v]
    pixelscale = _summary_float(config.get("pixelscale"))
    if sizes:
        size_text = " × ".join(_summary_number(v) for v in sizes[:2]) + " px"
        if pixelscale:
            fov = max(sizes) * pixelscale / 3600.0
            size_text += " × {}″ = {}".format(
                _summary_number(pixelscale),
                "{:.2f}°".format(fov) if fov < 10 else "{:.0f}°".format(fov))
        facts.append('<span title="image size × pixel scale = field of view">{}</span>'.format(
            _escape(size_text)))
    if _config_is_set(config.get("robust")):
        facts.append(_escape("robust {}".format(_summary_number(config.get("robust")))))
    beam = _latest_restoring_beam(logs.get("image_metrics", []))
    if beam is not None:
        major, minor, _ = _restoring_beam_components(beam)
        facts.append('<span title="restoring beam of the latest image">beam {} × {}</span>'.format(
            _escape(major), _escape(minor)))
    channelsout = _summary_float(config.get("channelsout"))
    if channelsout and channelsout > 1:
        text = "{} output channels".format(_summary_number(channelsout))
        fitspectralpol = _summary_float(config.get("fitspectralpol"))
        if fitspectralpol is not None:
            text += " (fitspectralpol {})".format(_summary_number(fitspectralpol))
        facts.append(_escape(text))
    uv_text = _uv_range_text(config.get("uvminim"), config.get("uvmaxim"))
    if uv_text:
        facts.append(_escape(uv_text))
    for key, label in (("tapergaussian", "Gaussian taper {}"),
                       ("tapertukey", "Tukey taper {} λ"),
                       ("taperinnertukey", "inner Tukey taper {} λ")):
        if _config_is_set(config.get(key)):
            facts.append(_escape(label.format(_summary_number(config.get(key)))))

    if _config_flag(config, "multiscale"):
        start = _summary_float(config.get("multiscale_start"))
        chips.append("multiscale" + (" from cycle {}".format(_summary_number(start)) if start else ""))
    if _config_flag(config, "auto_wrnnls"):
        region = config.get("wrnnls_region")
        chip = "WR-NNLS" + (": {}".format(_path_names(region)) if _config_is_set(region) else "")
        cycles = (logs.get("wrnnls") or {}).get("cycles") or []
        if cycles and _wrnnls_cycle_warnings(cycles[-1]):
            chip += " (fit warnings in cycle {}, see the Imaging page)".format(cycles[-1]["cycle"])
        chips.append(chip)
    if _config_is_set(config.get("fitsmask")):
        chips.append("mask: {}".format(_path_names(config.get("fitsmask"))))
    if _config_is_set(config.get("DS9cleanmaskregionfile")):
        chips.append("mask region: {}".format(_path_names(config.get("DS9cleanmaskregionfile"))))
    if _config_flag(config, "mask_extended"):
        start = _summary_float(config.get("mask_extended_start"))
        chips.append("extended-emission mask" + (
            " from cycle {}".format(_summary_number(start)) if start else ""))
    if _config_flag(config, "auto_tapertukey"):
        chips.append("automatic Tukey taper")
    if _config_flag(config, "auto_niter"):
        chips.append("automatic niter")
    if _config_flag(config, "solve_imaging_weights"):
        chips.append("solved imaging weights")
    if _dde_enabled(config):
        if _config_flag(config, "auto_ddpsfgrid"):
            chips.append("automatic dd-psf-grid")
        elif _config_is_set(config.get("ddpsfgrid")):
            chips.append("dd-psf-grid {}".format(_summary_number(config.get("ddpsfgrid"))))
    for key, label in (("idg", "IDG"), ("DP3_BDA_imaging", "BDA imaging"),
                       ("gapchanneldivision", "gap channel division"),
                       ("makeimage_fullpol", "full-Stokes image"),
                       ("makeimage_ILTlowres_HBA", "ILT low-resolution image")):
        if _config_flag(config, key):
            chips.append(label)
    return facts, [_escape(chip) for chip in chips]


def _starting_model_text(config):
    for key, label in (("skymodel", "sky model"), ("wscleanskymodel", "WSClean model")):
        if _config_is_set(config.get(key)):
            return "{} {}".format(label, _path_names(config.get(key)))
    for key, label in (("startfromtgss", "TGSS"), ("startfromvlass", "VLASS"),
                       ("startfromgsm", "GSM"), ("startfromsurveys", "LoTSS/RACS"),
                       ("startfromimage", "image")):
        if _config_flag(config, key):
            return label
    if _config_flag(config, "skymodelsetjy"):
        return "calibrator model (setjy)"
    if _config_is_set(config.get("skymodelpointsource")):
        return "point source of {} Jy".format(_summary_number(config.get("skymodelpointsource")))
    return "first image of the data"


def _summary_directions_html(run_root, config, artifacts):
    by_cycle, _ = _directions_by_cycle(run_root, config, artifacts)
    numbered = sorted(key for key in by_cycle if key.isdigit())
    if numbered:
        latest = numbered[-1]
        return '<a href="directions.html">{} directions</a> (cycle {})'.format(
            len(by_cycle[latest]), _escape(latest))
    if "all" in by_cycle:
        return '<a href="directions.html">{} directions</a>'.format(len(by_cycle["all"]))
    if _config_is_set(config.get("facetdirections")):
        return "directions from {}".format(_escape(_path_names(config.get("facetdirections"))))
    nfacets = _summary_float(config.get("Nfacets"))
    if nfacets:
        return "{} facets".format(_summary_number(nfacets))
    if _config_flag(config, "auto_directions"):
        return "directions not chosen yet (--auto-directions)"
    return "directions not chosen yet (target flux {} Jy)".format(
        _escape(_summary_number(config.get("targetFlux", 2.0))))


def _summary_calibration_band(run_root, config, artifacts, telescope_names):
    facts, chips = [], []
    if _dde_enabled(config):
        facts.append("<strong>Direction dependent</strong> · {}".format(
            _summary_directions_html(run_root, config, artifacts)))
        if _config_is_set(config.get("DDE_predict")):
            facts.append("predict {}".format(_escape(_summary_number(config.get("DDE_predict")))))
    else:
        facts.append("<strong>Direction independent</strong>")
    facts.append("start model: {}".format(_escape(_starting_model_text(config))))
    uv_text = _uv_range_text(config.get("uvmin"), config.get("uvmax"))
    if uv_text:
        facts.append('<span title="uv range of the solves">solve {}</span>'.format(_escape(uv_text)))
    if _config_is_set(config.get("refant")):
        facts.append(_escape("refant {}".format(_summary_number(config.get("refant")))))

    for key in ("meerkatcal", "vlacal", "gmrtcal"):
        if _config_flag(config, key):
            level = config.get(key + "_level")
            chips.append(key + (" ({})".format(level) if _config_is_set(level) else ""))
    if _config_flag(config, "delaycal"):
        chips.append("delay calibration")
    if _config_is_set(config.get("preapplyH5_list")):
        chips.append("preapply: {}".format(_path_names(config.get("preapplyH5_list"))))
    if _config_is_set(config.get("preapplybandpassH5_list")):
        chips.append("preapply bandpass: {}".format(_path_names(config.get("preapplybandpassH5_list"))))
    if _bandpass_enabled(config):
        chips.append("bandpass solve")
    if not _config_flag(config, "normamps") and "normamps" in config:
        chips.append("no normamps")
    elif _config_flag(config, "normamps_per_ms"):
        chips.append("normamps per MS")
    if _config_is_set(config.get("blcal_cycles")):
        chips.append("blcal (cycles {})".format(_summary_number(config.get("blcal_cycles"))))
    for key, label in (("closure_chi2", "closure χ²"), ("auto_flag_antennas", "auto flag antennas"),
                       ("QualityBasedWeights", "quality-based weights"),
                       ("aoflagger", "AOFlagger"), ("doflagging", "solution flagging"),
                       ("keepusingstartingskymodel", "keeps using the start model"),
                       ("disable_primary_beam", "no primary-beam correction"),
                       ("early_stopping", "early stopping")):
        if _config_flag(config, key):
            chips.append(label)
    noise_factor = _summary_float(config.get("stop_noise_increase_factor"))
    if noise_factor:
        chips.append("stops if noise rises {}×".format(_summary_number(noise_factor)))
    beamcor = str(config.get("beamcor") or "").strip()
    if (beamcor and beamcor.casefold() != "auto"
            and any(name.casefold() == "lofar" for name in telescope_names)):
        chips.append("beamcor {}".format(beamcor))
    return facts, [_escape(chip) for chip in chips]


def _setting_history(cycle_timeline, key, index, start):
    """
    Values of a solve setting that differ between cycles.

    Parameters
    ----------
    cycle_timeline : list of dict
        Cycles with the solve settings they used ("config").
    key : str
        Setting, for example "smoothnessconstraint_list".
    index : int
        Number of the solve.
    start : float or None
        First cycle of the solve.

    Returns
    -------
    list of (int, object)
        First cycle and value for each change, starting with the first value; empty if it did not change.
    """
    history = []
    for cycle in cycle_timeline or ():
        values = _mapping(cycle.get("config")).get(key)
        if not str(cycle.get("cycle")).isdigit() or not isinstance(values, (list, tuple)) or not values:
            continue
        number = int(cycle["cycle"])
        if start is not None and number < start:
            continue
        value = _collapse_per_ms(values[index] if index < len(values) else values[0])
        if not history or str(history[-1][1]) != str(value):
            history.append((number, value))
    return history if len(history) > 1 else []


def _solve_chain_html(config, resolved, last_cycle, cycle_timeline=None):
    """Solves of the run as linked step cards; solves that never start are left out."""
    if not resolved:
        return ('<p class="summary-pending">Set at the end of preparation, after facetselfcal '
                'has made its automatic and telescope-specific choices.</p>')
    soltypes = [str(v).strip("'\"") for v in _flatten_config_list(config.get("soltype_list"))
                if _config_is_set(v)]
    if not soltypes:
        return ""
    if last_cycle is not None and last_cycle < _summary_float(config.get("start") or 0):
        return '<p class="summary-pending">This run images{} only; it does no solves.</p>'.format(
            " and extracts" if _extraction_enabled(config) else "")

    def value_at(key, index):
        values = config.get(key)
        values = list(values) if isinstance(values, (list, tuple)) else [values]
        if not values:
            return None
        return _collapse_per_ms(values[index] if index < len(values) else values[0])

    def per_ms_title(*settings):
        details = ["{} {}".format(label, value.detail) for label, value in settings
                   if isinstance(value, _PerMsSetting)]
        return ' title="{}"'.format(_escape("; ".join(details))) if details else ""

    steps, unused = [], []
    for index, soltype in enumerate(soltypes):
        cycles = _solve_settings(config.get("soltypecycles_list"))
        start = _first_solve_cycle(cycles[index] if index < len(cycles) else (cycles or [None])[0])
        if start is not None and last_cycle is not None and start > last_cycle:
            unused.append(soltype)
            continue
        details = []

        def changes(key, value, text):
            # "16 s, 32 s from cycle 3" if the setting changed during the run
            history = _setting_history(cycle_timeline, key, index, start)
            if not history:
                return text(value)
            return ", ".join([text(history[0][1])] + ["{} from cycle {}".format(text(v), c) for c, v in history[1:]])
        solint = value_at("solint_list", index)
        if _config_is_set(solint):
            details.append("solint " + changes(
                "solint_list", solint, lambda v: _format_overview_interval(str(v).strip("'\""))))
        nchan = value_at("nchan_list", index)
        if _config_is_set(nchan):
            details.append("nchan " + changes("nchan_list", nchan, lambda v: str(_summary_number(v))))
        smoothness = value_at("smoothnessconstraint_list", index)
        if not isinstance(smoothness, _PerMsSetting):
            smoothness = _summary_float(smoothness)
        smooth_text = changes(
            "smoothnessconstraint_list", smoothness,
            lambda v: "smoothness {} MHz".format(_summary_number(v))
            if (v if isinstance(v, _PerMsSetting) else _summary_float(v)) else "no smoothness constraint")
        # per-solve options that change what the solve does
        options = []
        for key, label in (("antennaconstraint_list", "antennaconstraint {}"),
                           ("resetsols_list", "resetsols {}"),
                           ("normamps_list", "{}")):
            value = value_at(key, index)
            if _config_is_set(value) and not (key == "normamps_list" and value == "normamps"):
                options.append(label.format(_summary_number(value)))
        blsmooth = value_at("BLsmooth_list", index)
        if blsmooth is True or str(blsmooth) == "True":
            options.append("BLsmooth")
        options_html = "".join('<span class="chip">{}</span>'.format(_escape(option))
                               for option in options)
        steps.append(
            '<li class="solve-step"><span class="solve-index">{}</span>'
            '<code class="solve-type">{}</code>'
            '<span class="solve-detail"{}>{}</span><span class="solve-detail"{}>{}</span>'
            '{}<span class="solve-start">from cycle {}</span></li>'.format(
                len(steps) + 1, _escape(soltype),
                per_ms_title(("solint", solint), ("nchan", nchan)), _escape(" · ".join(details)),
                per_ms_title(("smoothness", smoothness)), _escape(smooth_text),
                '<span class="solve-options">{}</span>'.format(options_html) if options else "",
                _escape(_summary_number(start) if start is not None else "0"),
            )
        )
    html = '<ol class="solve-chain">{}</ol>'.format("".join(steps)) if steps else ""
    notes = []
    if unused:
        notes.append("{} configured solve{} ({}) start{} after the last cycle ({}) and {} not used.".format(
            len(unused), "s" if len(unused) > 1 else "", ", ".join(unused),
            "" if len(unused) > 1 else "s", _summary_number(last_cycle),
            "are" if len(unused) > 1 else "is"))
    if steps and _dde_enabled(config):
        notes.append("With --DDE, solint and smoothness can differ per direction (Directions page).")
    if notes:
        html += '<p class="summary-note">{}</p>'.format(_escape(" ".join(notes)))
    return html


def _summary_size(gib):
    if gib >= 1024:
        return "{:.1f} TiB".format(gib / 1024.0)
    return "{:.0f} GiB".format(gib) if gib >= 100 else "{:.1f} GiB".format(gib)


def _host_summary_facts(logs):
    host_info = logs.get("host_info") or {}
    facts = []
    if host_info.get("host"):
        facts.append(host_info["host"].split(".")[0])
    match = re.search(r"(\d+)\s+logical", host_info.get("cpu", ""))
    if match:
        facts.append("{} CPUs".format(match.group(1)))
    match = re.search(r"([\d.]+)\s*GiB total", host_info.get("ram", ""))
    if match:
        facts.append("{:.0f} GiB RAM".format(float(match.group(1))))
    res = logs.get("resources") or {}
    peaks = []
    if res.get("peak_tree_rss_gib") is not None:
        peaks.append("{:.1f} GiB".format(res["peak_tree_rss_gib"]))
    if res.get("peak_tree_cpu_pct") is not None:
        peaks.append("{:.0f}% CPU".format(res["peak_tree_cpu_pct"]))
    if peaks:
        facts.append("peak " + " / ".join(peaks))
    match = re.search(r"([\d.]+)\s*GiB free of\s*([\d.]+)\s*GiB total", host_info.get("disk", ""))
    if match:
        free, total = float(match.group(1)), float(match.group(2))
        facts.append("disk {} used / {} free at start".format(
            _summary_size(total - free), _summary_size(free)))
    if host_info.get("container"):
        facts.append(Path(host_info["container"]).name)
    return [_escape(fact) for fact in facts]


def _summary_band(label, facts, chips=(), extra=""):
    if not facts and not chips and not extra:
        return ""
    body = ""
    if facts:
        body += '<div class="summary-facts">{}</div>'.format(
            "".join('<span class="summary-fact">{}</span>'.format(fact) for fact in facts))
    if chips:
        body += '<div class="summary-chips">{}</div>'.format(
            "".join('<span class="chip">{}</span>'.format(chip) for chip in chips))
    return ('<div class="summary-band"><div class="summary-label">{}</div>'
            '<div class="summary-body">{}{}</div></div>').format(_escape(label), body, extra)


_CALIBRATION_ROLE_LABELS = (
    ("bpcal", "bandpass"), ("fluxcal", "flux / bandpass"), ("phasecal", "phase"),
    ("polcal", "polarisation angle"), ("leakcal", "leakage"), ("targets", "targets"),
)


def _calibration_mode(config):
    """Name of the calibration mode of a run for which _meerkatcal_enabled is true."""
    return next((key for key in ("meerkatcal", "gmrtcal") if _config_flag(config, key)), "vlacal")


def _calibration_steps_section(logs):
    """Section of the Overview page with the processing steps of a calibration run without self-calibration cycles."""
    steps = logs["setup_step_details"]
    duration = logs.get("setup_duration_str")
    facts = [_escape(text) for text in (
        "Started {}".format(logs["setup_start_str"]) if logs.get("setup_start_str") else "",
        "duration {}".format(duration) if duration and duration != "-" else "",
        _workflow_steps_summary(steps)) if text]
    note = "Processing steps of the calibration, from the first DP3 step."
    if any(step.get("shared_command_duration") for step in steps):
        note += " DP3 steps in a combined command share its full duration."
    return _section("Calibration steps", '<p>{}</p>{}'.format(
        " &middot; ".join(facts), _workflow_steps_html(steps, "setup", "Workflow steps")), note)


def _calibration_mode_bands(config, ms_records, telescope_names):
    """Data, Calibration and Fields bands of a --meerkatcal / --vlacal / --gmrtcal run (no selfcal imaging or
    solves; the settings come from the calibration report JSON, or full_config.txt while it runs)."""
    mode = _calibration_mode(config)
    report = _meerkatcal_report(config) or {}
    telescope = _report_telescope(report) if report else (
        " + ".join(telescope_names) or {"meerkatcal": "MeerKAT", "vlacal": "VLA", "gmrtcal": "GMRT"}[mode])
    band = str(report.get("band") or config.get(mode + "_band") or "").strip()
    if band in ("None",):
        band = ""
    if band and band.casefold() != "uhf" and "band" not in band.casefold():
        band += "-band"
    data_facts = ["<strong>{}</strong>".format(_escape(" ".join(p for p in (telescope, band) if p)))]
    n_ms = len(_as_list(config.get("ms")))
    if n_ms:
        data_facts.append(_escape("{} input MS".format(n_ms)))

    level = report.get("level") or config.get(mode + "_level")
    levels = _VLACAL_LEVELS if mode == "vlacal" else _MEERKATCAL_LEVELS
    cal_facts = ["<strong>--{}</strong>".format(mode)]
    if _config_is_set(level):
        cal_facts.append(_escape("level {}{}".format(
            level, " ({})".format(levels[level]) if level in levels else "")))
    xf = _report_xfsolve(report) if report else None
    if xf is not None and report.get("angle"):
        cal_facts.append(_escape("angle: {}".format(
            _MEERKATCAL_ANGLES.get(report["angle"], report["angle"]).split(":")[0])))
    refant = report.get("refant") or config.get("refant")
    if _config_is_set(refant):
        cal_facts.append(_escape("refant {}".format(refant)))
    chips = []
    if isinstance(report.get("leakage"), dict):
        chips.append("leakage solved")
    if xf is not None:
        chips.append("xfsolve solved")
    if _mapping(report.get("rm")):
        chips.append("ionospheric RM applied")
    if report.get("weightgain"):
        chips.append("weights from gains")

    roles = _mapping(report.get("roles"))
    field_facts = []
    for key, label in _CALIBRATION_ROLE_LABELS:
        names = _string_list(roles.get(key)) or _string_list(_as_list(config.get(
            "{}_{}".format(mode, key))))
        if key == "leakcal" and not names and isinstance(report.get("leakage"), dict):
            names = _string_list(report["leakage"].get("calibrators"))  # --meerkatcal
        if names:
            field_facts.append("{} {}".format(_escape(label), _escape(", ".join(names))))
    if not field_facts:
        field_facts.append("found from the observation once the run has discovered its fields")
    return [
        _summary_band("Data", data_facts),
        _summary_band("Calibration", cal_facts, [_escape(chip) for chip in chips]),
        _summary_band("Fields", field_facts),
    ]


def _linked_report_facts(run_root, site_dir):
    """Links to the reports of facetselfcal runs nested in this run directory (the phase
    calibrator selfcal runs of --meerkatcal/--vlacal in phasecal_selfcal/<field>, and any run in a
    subdirectory) and, for such a nested run, to the report of the run it is part of."""
    def link(index, label):
        return '<a href="{}">{}</a>'.format(_escape(_relative_url(index, site_dir)), _escape(label))

    facts = []
    if run_root.parent.name == "phasecal_selfcal":
        parent_index = run_root.parent.parent / "html_overview" / "index.html"
        if parent_index.is_file():
            facts.append("part of " + link(parent_index, "the calibration run"))
    phasecal_dir = run_root / "phasecal_selfcal"
    phasecal = sorted(phasecal_dir.glob("*/html_overview/index.html")) if phasecal_dir.is_dir() else []
    if phasecal:
        facts.append("phase calibrator selfcal: " + ", ".join(
            link(index, index.parent.parent.name) for index in phasecal))
    try:
        nested = sorted(index for index in run_root.glob("*/html_overview/index.html")
                        if index.parent.parent.name != "phasecal_selfcal")
    except OSError:
        nested = []
    if nested:
        facts.append("runs in subdirectories: " + ", ".join(
            link(index, index.parent.parent.name) for index in nested))
    return facts


def _settings_resolved(config, logs, status):
    """Whether full_config.txt holds the settings the run uses, not the startup defaults."""
    flag = config.get("settings_resolved")
    if isinstance(flag, bool):
        return flag
    # runs from before the flag: the current run has logged its solve settings
    if logs.get("solve_settings_logged"):
        return True
    has_log = any(log["path"].name == "selfcal.log" for log in logs.get("files", []))
    return not has_log and status != "running"


def _run_summary_html(run_root, site_dir, config, artifacts, logs, status):
    resolved = _settings_resolved(config, logs, status)
    ms_records = _summary_ms_records(config, run_root)
    telescope_names = _telescope_names(config, ms_records)
    if _meerkatcal_enabled(config):
        # calibration runs stop after calibration: no selfcal imaging or solves to summarise
        bands = _calibration_mode_bands(config, ms_records, telescope_names) + [
            _summary_band("Host", _host_summary_facts(logs)),
            _summary_band("Live", [], extra=_resource_live_frame(site_dir)),
            _summary_band("Reports", _linked_report_facts(run_root, site_dir)),
        ]
        return _run_summary_section(
            "Calibration settings and fields; full details on the {}.".format(
                "Calibration solutions page" if _calibration_mode(config) == "gmrtcal" else "Calibration and Polarisation pages"),
            bands, logs)

    last_cycle = None
    stop = _summary_float(config.get("stop"))
    if resolved and stop is not None:
        last_cycle = stop - 1
        logged = [int(c["cycle"]) for c in logs.get("cycle_timeline", [])
                  if str(c.get("cycle", "")).isdigit() and not c.get("after_last_cycle")]
        if status not in ("running", None, "unknown") and logged:
            last_cycle = min(last_cycle, max(logged))

    data_facts, data_chips = _summary_data_band(config, ms_records, telescope_names)
    imaging_facts, imaging_chips = _summary_imaging_band(config, logs)
    calibration_facts, calibration_chips = _summary_calibration_band(
        run_root, config, artifacts, telescope_names)
    if not resolved:
        # the startup full_config.txt holds defaults that basicsetup still changes (--auto,
        # telescope defaults): show only the MS metadata and DI/DD until the settings are set
        data_chips, imaging_facts, imaging_chips = [], [], []
        calibration_facts, calibration_chips = calibration_facts[:1], []
    bands = [
        _summary_band("Data", data_facts, data_chips),
        _summary_band("Imaging", imaging_facts, imaging_chips),
        _summary_band("Calibration", calibration_facts, calibration_chips),
        _summary_band("Solves", [], extra=_solve_chain_html(
            config, resolved, last_cycle, logs.get("cycle_timeline"))),
        _summary_band("Host", _host_summary_facts(logs)),
        _summary_band("Live", [], extra=_resource_live_frame(site_dir)),
        _run_control_band(run_root, status),
        _summary_band("Reports", _linked_report_facts(run_root, site_dir)),
    ]
    note = "Settings this run uses; features that are off are not listed."
    if not resolved:
        note = "Preparation is running: values chosen automatically are shown once they are set."
    return _run_summary_section(note, bands, logs)


def _stop_request_fact(path):
    """'cycle N: --stop M' for a handled misc/stop.cycleNNN.done (or .rejected) file."""
    match = re.match(r"stop\.cycle(\d+)(\.mirror)?\.(done|rejected)$", path.name)
    if not match:
        return None
    where = " (in the mirror directory)" if match.group(2) else ""
    try:
        lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    except OSError:
        return None
    values = [line for line in lines if line and not line.startswith("#")]
    if match.group(3) == "rejected":
        what = "request not readable, ignored"
    elif not values:
        what = "stop after this cycle"
    else:
        what = "--stop " + values[0].split("=", 1)[-1].strip()
    return "stop request{} at the end of cycle {}: {}".format(where, int(match.group(1)), what)


def _settings_update_fact(path):
    """'settings update at the end of cycle N: key = value, ...' for a handled
    misc/update_settings.cycleNNN.done (or .rejected) file."""
    match = re.match(r"update_settings\.cycle(\d+)(\.mirror)?\.(done|rejected)$", path.name)
    if not match:
        return None
    where = " (in the mirror directory)" if match.group(2) else ""
    if match.group(3) == "rejected":
        what = "not applied (see the log)"
    else:
        try:
            lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
        except OSError:
            return None
        settings = [" ".join(line.split()) for line in lines if line and not line.startswith(("#", ";"))]
        what = ", ".join(settings) + "; continued in a new process"
    return "settings update{} at the end of cycle {}: {}".format(where, int(match.group(1)), what)


def _handled_request_cycle(path):
    match = re.search(r"\.cycle(\d+)\.", path.name)
    return (int(match.group(1)) if match else -1, path.name)


def _run_control_band(run_root, status):
    """How to stop, change the number of cycles or change settings, the handled requests, and the
    restart command (misc/stop, misc/update_settings, misc/restart_command.txt; see
    submods/run_control.py)."""
    misc = run_root / "misc"
    facts = []
    if status == "running":
        facts.append(
            "To change the number of cycles, write a number N (as --stop N), or nothing to stop "
            "after the current cycle, to <code>misc/stop</code> in the run directory or the "
            "--html-mirror directory; it is read at the end of each cycle.")
        facts.append(
            "To change settings, write them as <code>key = value</code> lines (as in the config file) "
            "to <code>misc/update_settings</code>; at the end of the cycle the run continues in a new "
            "process with the changed settings.")
    handled = []
    if misc.is_dir():
        handled = sorted(list(misc.glob("stop.cycle*.*")) + list(misc.glob("update_settings.cycle*.*")),
                         key=_handled_request_cycle)
    for path in handled:
        fact = _stop_request_fact(path) or _settings_update_fact(path)
        if fact:
            facts.append(_escape(fact))
    extra = ""
    command_file = misc / "restart_command.txt"
    if command_file.is_file():
        try:
            text = command_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if text:
            extra = ('<details class="summary-command"><summary>Restart command '
                     '(misc/restart_command.txt)</summary><pre>{}</pre></details>').format(_escape(text))
    return _summary_band("Run control", facts, extra=extra)


def _run_summary_section(note, bands, logs):
    command_html = ""
    command_record = logs.get("command_record")
    if command_record:
        command_html = '<details class="summary-command"><summary>Command line</summary><pre>{}</pre></details>'.format(
            _escape(command_record["command"]))
    return (
        '<section id="run-summary"><div class="section-heading"><h2>Run summary</h2>'
        '<p>{} <a href="run-details.html">Full configuration and logs</a></p></div>'
        '<div class="run-summary">{}</div>{}</section>'
    ).format(_escape(note), "".join(bands), command_html)


# pipeline stages of --meerkatcal / --vlacal in run order (STAGES in submods/meerkat_cal/pipeline.py and
# submods/vla_cal/pipeline.py); a finished stage leaves misc/<mode>_<stage>.done
_CALIBRATION_STAGES = {
    "meerkatcal": ("discover", "prepare", "bandpass", "leakage", "phasecal", "polangle", "polcheck", "targets"),
    "vlacal": ("discover", "prepare", "fluxcal", "phasecal", "leakage", "polangle", "polcheck", "targets"),
    "gmrtcal": ("discover", "prepare", "fluxcal", "phasecal", "targets"),
}


def _calibration_stage_text(run_root, mode):
    """'complete' when the targets stage is done, otherwise the last finished stage."""
    stages = _CALIBRATION_STAGES[mode]
    done = [stage for stage in stages
            if (run_root / "misc" / "{}_{}.done".format(mode, stage)).is_file()]
    if stages[-1] in done:
        return "complete"
    return "{} done".format(done[-1]) if done else "starting"


def _overview_page(site_dir, run_root, config, artifacts, logs, status, error):
    title = _page_title(config, run_root)
    stack_mode = _stack_enabled(config)
    progression_config = dict(config)
    progression_config.update(logs.get("effective_cycle_config", {}))
    status_text, status_class = _status(status)
    ms_inputs = _as_list(config.get("ms"))
    # Combined runs can mix telescopes: list every distinct one.
    telescope_names = _telescope_names(config, list(_measurement_set_metadata(run_root).values()))
    telescope_val = ", ".join(telescope_names)
    if not telescope_val:
        telescope_val = "Unknown"

    try:
        start_cycle = max(0, int(config.get("start", 0)))
    except (TypeError, ValueError):
        start_cycle = 0
    observed_cycles = []
    for path in artifacts.get("solution_files", ()):
        if not path.name.lower().startswith("merged_"):
            continue
        match = re.search(r"selfcalcycle(\d+)", path.name, re.IGNORECASE)
        if match:
            observed_cycles.append(int(match.group(1)))
    cycle_count = max(
        [start_cycle] + [cycle + 1 for cycle in observed_cycles]
    )
    try:
        expected_cycles = int(config.get("stop"))
    except (TypeError, ValueError):
        expected_cycles = 0
    if expected_cycles > 0:
        cycle_count = min(cycle_count, expected_cycles)
        cycle_value = "{}/{}".format(cycle_count, expected_cycles)
    else:
        cycle_value = str(cycle_count)

    solve_type = (
        "Direction-dependent (DD)"
        if config.get("DDE") is True
        else "Direction independent (DI)"
    )
    facetselfcal_version = logs.get("host_info", {}).get("version") or "Not recorded"

    if _meerkatcal_enabled(config):
        # calibration runs stop after calibration: no selfcal cycles or DI/DD solve type
        mode = _calibration_mode(config)
        level = (_meerkatcal_report(config) or {}).get("level") or config.get(mode + "_level")
        metrics = [
            (facetselfcal_version, "facetselfcal Version"),
            (len(ms_inputs), "Input MS Datasets"),
            ("{} {}".format(mode, level if _config_is_set(level) else "").strip(),
             "Calibration Mode" if mode == "gmrtcal" else "Calibration Level"),
            (_calibration_stage_text(run_root, mode), "Pipeline Stage"),
            (logs["warning_count"] + logs["error_count"], "Warnings and Errors"),
        ]
    else:
        metrics = [
            (facetselfcal_version, "facetselfcal Version"),
            (len(ms_inputs), "Configured MS Datasets"),
            (cycle_value, "Solution Cycles"),
            (solve_type, "Solve Type"),
            (logs["warning_count"] + logs["error_count"], "Warnings and Errors"),
        ]
    if logs.get("total_elapsed"):
        metrics.append((logs["total_elapsed"], "Total Elapsed Time"))

    metric_html_parts = []
    for value, label in metrics:
        metric_content = (
            '<span class="metric-value"{}>{}</span><span class="metric-label">{}</span>'
        ).format(
            " data-elapsed-tick" if label == "Total Elapsed Time" else "",
            _escape(value), _escape(label),
        )
        if label == "Warnings and Errors":
            metric_html_parts.append(
                '<a class="metric metric-link" href="#warnings">{}</a>'.format(
                    metric_content
                )
            )
        else:
            metric_html_parts.append(
                '<div class="metric">{}</div>'.format(metric_content)
            )
    metric_html = "".join(metric_html_parts)
    status_detail = ""
    if status in (None, "unknown"):
        status_detail = "This report was generated from existing files; the original process exit status was not recorded."
    elif status == "running":
        status_detail = "facetselfcal is running. This report is refreshed after each completed self-calibration cycle."
    elif status == "completed":
        status_detail = "facetselfcal returned normally."
    elif status == "failed":
        status_detail = "facetselfcal exited with an error."
    elif status == "interrupted":
        status_detail = "The run was interrupted."
    elif status == "stopped":
        status_detail = "The workflow stopped early by request."
    elif status == "diverged":
        status_detail = ("The image noise rose above --stop-noise-increase-factor times the best cycle, "
                         "so self-calibration stopped before the next solve.")
    elif status == "stopped_on_request":
        status_detail = ("A stop request (misc/stop) ended self-calibration early; the steps after "
                         "self-calibration ran as usual.")

    # while the run is active: the current step next to the badge (refreshed by the resource monitor)
    status_live = _status_live_frame(site_dir) if status == "running" else ""
    body_parts = [
        '<p class="page-intro">Summary of the products and logs currently present in this run directory. The report uses local files and does not require a network connection.</p>',
        '<div class="statusline"><span class="status status-{}">{}{}</span>{}</div>'.format(
            status_class,
            '<span class="status-pulse" aria-hidden="true"></span>' if status_live else "",
            _escape(status_text),
            status_live or '<span class="status-detail">{}</span>'.format(_escape(status_detail)),
        ),
        '<div class="metrics">{}</div>'.format(metric_html),
    ]
    if error:
        body_parts.append(_error_notice(status, error))
    if logs["invocations"] > 1:
        body_parts.append(
            '<div class="notice info"><strong>Combined run history</strong><p>The saved self-calibration log contains {} command records. This report summarizes the current output directory; some products may come from different run segments.</p></div>'.format(
                logs["invocations"]
            )
        )

    # what the run is (data, imaging, calibration, solves, host) before how it is doing
    summary_config = _RunConfig(config)
    summary_config.__dict__.update(getattr(config, "__dict__", {}))  # calibration report JSON
    summary_config.update(logs.get("effective_settings", {}))
    summary_config.update(logs.get("effective_cycle_config", {}))
    body_parts.append(_run_summary_html(run_root, site_dir, summary_config, artifacts, logs, status))

    setup_step_details = logs.get("setup_step_details", [])
    cycle_timeline = logs.get("cycle_timeline", [])
    ddpsfgrid_suggestions = logs.get("ddpsfgrid_suggestions", {})
    niter_checks = logs.get("niter_checks", {})
    image_metrics_by_cycle = defaultdict(list)
    for image_metric in logs.get("image_metrics", []):
        cycle = image_metric.get("cycle")
        if cycle is not None:
            image_metrics_by_cycle[cycle].append(image_metric)
    if setup_step_details and not cycle_timeline and _meerkatcal_enabled(config):
        body_parts.append(_calibration_steps_section(logs))
    elif cycle_timeline or setup_step_details:
        row_groups = []
        if setup_step_details:
            preparation_steps_html = _workflow_steps_html(
                setup_step_details,
                "setup",
                "Workflow steps for Preparation",
            )
            preparation_start = logs.get("setup_start_str")
            preparation_duration = logs.get("setup_duration_str")
            preparation_metric_cells = "".join(
                _image_metric_cycle_cell([], field)
                for field, _ in _CYCLE_IMAGE_METRIC_FIELDS
            )
            preparation_rows = [
                '<tr class="progression-summary-row">'
                '<th scope="row"><span class="cycle-label">Preparation</span></th>'
                '<td>{}</td>'
                '<td class="numeric"><span class="cycle-duration">{}</span></td>'
                '{}'
                '<td class="numeric">&mdash;</td>'
                '<td class="numeric">&mdash;</td>'
                '<td class="nowrap">&mdash;</td>'
                '<td class="numeric">&mdash;</td>'
                '<td class="numeric">&mdash;</td>'
                '<td>{}</td>'
                '</tr>'.format(
                    _escape(preparation_start) if preparation_start else "&mdash;",
                    _escape(preparation_duration)
                    if preparation_duration and preparation_duration != "-"
                    else "&mdash;",
                    preparation_metric_cells,
                    _escape(_workflow_steps_summary(setup_step_details)),
                )
            ]
            preparation_rows.append(
                '<tr class="progression-workflow-row"><td colspan="11">{}</td></tr>'.format(
                    preparation_steps_html
                )
            )
            row_groups.append(
                '<tbody class="progression-cycle-group">{}</tbody>'.format(
                    "".join(preparation_rows)
                )
            )
        for cdata in cycle_timeline:
            c_int = int(cdata["cycle"])
            c_cfg = _get_cycle_config(
                {**progression_config, **(cdata.get("config") or {})}, c_int
            )
            cycle_step_details = cdata.get("step_details", [])
            entry_label = "Cycle {}".format(cdata["cycle"])
            solve_settings = [
                _cycle_config_values_html(c_cfg["soltype"]),
                _cycle_config_values_html(c_cfg["solint"], _format_overview_interval),
                _cycle_config_values_html(c_cfg["smoothness"], _format_overview_smoothness),
            ]
            if cdata.get("after_last_cycle"):
                entry_label = "{} {}".format(
                    "Extraction" if _extraction_enabled(config) else "Final image", cdata["cycle"])
                solve_settings = ["&mdash;"] * 3
            steps_html = _workflow_steps_html(
                cycle_step_details,
                "cycle-{}".format(cdata["cycle"]),
                "Workflow steps for {}".format(entry_label),
            )
            cycle_metric_records = image_metrics_by_cycle.get(cdata["cycle"], [])
            metric_cells = "".join(
                _image_metric_cycle_cell(
                    cycle_metric_records, field, stack_mode=stack_mode
                )
                for field, _ in _CYCLE_IMAGE_METRIC_FIELDS
            )
            cycle_rows = [
                '<tr class="progression-summary-row">'
                '<th scope="row"><span class="cycle-label">{}</span></th>'
                '<td>{}</td>'
                '<td class="numeric"><span class="cycle-duration">{}</span></td>'
                '{}'
                '<td class="numeric">{}</td>'
                '<td class="numeric">{}</td>'
                '<td class="cycle-config">{}</td>'
                '<td class="numeric cycle-config">{}</td>'
                '<td class="numeric cycle-config">{}</td>'
                '<td>{}</td>'
                '</tr>'.format(
                    _escape(entry_label),
                    _escape(cdata["start_str"]),
                    _escape(cdata["duration_str"]),
                    metric_cells,
                    _ddpsfgrid_cycle_cell(ddpsfgrid_suggestions.get(c_int)),
                    _niter_cycle_cell(niter_checks.get(c_int)),
                    *solve_settings,
                    _escape(_workflow_steps_summary(cycle_step_details)),
                )
            ]
            if cycle_step_details:
                cycle_rows.append(
                    '<tr class="progression-workflow-row"><td colspan="11">{}</td></tr>'.format(
                        steps_html
                    )
                )
            row_groups.append(
                '<tbody class="progression-cycle-group">{}</tbody>'.format(
                    "".join(cycle_rows)
                )
            )
        timeline_html = (
            '<div class="table-scroll"><table class="data-table progression-table"><thead><tr>'
            '<th scope="col">Cycle</th>'
            '<th scope="col">Start Time</th>'
            '<th scope="col">Duration</th>'
            '<th scope="col">RMS noise</th>'
            '<th scope="col" class="nowrap">Max / |Min|</th>'
            '<th scope="col">DD PSF grid</th>'
            '<th scope="col">Niter</th>'
            '<th scope="col">Solution Type</th>'
            '<th scope="col">Interval</th>'
            '<th scope="col">Smoothness</th>'
            '<th scope="col">Workflow Steps</th>'
            '</tr></thead>{}</table></div>'.format("".join(row_groups))
        )
        timeline_note = (
            "Timing, parameters, and logged image statistics per calibration cycle. "
            "Preparation lists DP3 work before the first self-calibration cycle when recorded. "
            "The image of a cycle is made before its solves."
        )
        if any(cdata.get("after_last_cycle") for cdata in cycle_timeline):
            timeline_note += " The last entry is the image made with the solutions of the last cycle{}.".format(
                ", and the extraction of the target from it" if _extraction_enabled(config) else "")
        if stack_mode:
            timeline_note += (
                " In stack mode, WSClean steps and image statistics are identified "
                "by their imaging group."
            )
        if ddpsfgrid_suggestions:
            timeline_note += (
                " DD PSF grid is the WSClean -dd-psf-grid size used for the image of the cycle; "
                "where it differs from the size --auto-ddpsfgrid would choose from that image "
                "(dynamic range, w coordinates and beam), the cell shows used \u2192 suggested "
                "and a warning is logged."
            )
        if niter_checks:
            timeline_note += (
                " Niter is the number of CLEAN iterations of the image of the cycle and the "
                "-niter limit, read from the WSClean log; a marked cell shows that niter, nmiter or WSClean's "
                "-auto-mask-nmiter stopped CLEAN before the final threshold, with the niter that would have been "
                "needed (with --auto-niter: \u2192 the niter of the next image, kept when it was not raised, "
                "reset when a restart changed the CLEAN settings). Details are on the Imaging page, under "
                "Deconvolution depth."
            )
        effective_settings = logs.get("effective_cycle_config", {})
        if effective_settings:
            timeline_note += (
                " Solver settings use effective values recorded in logs/selfcal.log "
                "when available; missing settings fall back to full_config.txt."
            )
        else:
            timeline_note += (
                " No effective solver settings were found in logs/selfcal.log; "
                "the table uses full_config.txt."
            )
        setting_errors = logs.get("effective_cycle_config_errors", [])
        if setting_errors:
            timeline_note += (
                " Could not parse runtime values for {}; those values fall back to "
                "full_config.txt.".format(", ".join(setting_errors))
            )
        all_step_details = setup_step_details + [
            step
            for cdata in cycle_timeline
            for step in cdata.get("step_details", [])
        ]
        if any(
            step.get("shared_command_duration")
            for step in all_step_details
        ):
            timeline_note += (
                " DP3 steps in a combined command share its full duration; "
                "individual DP3 step timings are not available."
            )
        body_parts.append(
            _section("Self-Calibration Progression", timeline_html, timeline_note)
        )

    overview_plots = artifacts.get("all_overview_plots", artifacts["overview_plots"])
    if _config_flag(config, "gmrtcal"):
        body_parts.append(_gmrtcal_overview_plots(run_root, site_dir))
    elif overview_plots:
        selected = [p for p in overview_plots if p.name.lower().startswith("im_")]
        if not selected:
            selected = overview_plots
        preview_html = '<div class="gallery">{}</div>'.format(
            "".join(
                _figure(
                    path,
                    site_dir,
                    path.stem,
                    detail="Overview plot",
                    item_class="image-entry",
                )
                for path in selected
            )
        )
        body_parts.append(
            _section(
                "Image progression",
                preview_html,
                "{} overview plots are shown here; browse all imaging previews and FITS products on the Imaging page.".format(
                    len(selected)
                ),
            )
        )

    issues_content = _render_log_events(
        logs["warnings"], logs["warning_count"], is_error=False
    )
    body_parts.append(_section("Warnings", issues_content, section_id="warnings"))
    errors_content = _render_log_events(logs["errors"], logs["error_count"], is_error=True)
    body_parts.append(_section("Recent errors", errors_content))
    body_parts.append(
        '<div class="page-links"><a href="calibration.html">{}</a><a href="datasets.html">Measurement-set details</a><a href="run-details.html">Full configuration and logs</a></div>'.format(
            "Calibration solutions" if _config_flag(config, "gmrtcal") else "Calibration plots: {} files".format(
                sum(len(paths) for _, cycles in artifacts["calibration_sets"] for paths in cycles.values()))
        )
    )

    subtitle_parts = ["Run overview", run_root.name]
    if telescope_val and telescope_val != "Unknown":
        subtitle_parts.append("{}: {}".format("Telescopes" if len(telescope_names) > 1 else "Telescope", telescope_val))
    if logs.get("total_elapsed"):
        subtitle_parts.append("Elapsed: {}".format(logs["total_elapsed"]))

    _write_page(
        site_dir / "index.html",
        title,
        "index.html",
        "\n".join(body_parts),
        subtitle=" / ".join(subtitle_parts),
        optional_pages=_optional_pages(config),
    )


def _read_auto_niter_state(run_root):
    """misc/auto_niter.json (submods/auto_niter.py) as {cycle: entry}, sorted by cycle; {} if absent."""
    path = run_root / AUTO_NITER_STATE
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        cycles = state.get("cycles", {})
        return {int(k): v for k, v in sorted(cycles.items(), key=lambda item: int(item[0]))
                if isinstance(v, dict)}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def _log_ticks(lo, hi):
    """Tick values 1, 2, 5 x 10^k inside [lo, hi] (decades only when the range is wide)."""
    if not (lo > 0 and hi > lo):
        return [lo] if lo > 0 else []
    ticks = []
    steps = (1,) if hi / lo > 1e3 else (1, 2, 5)
    for k in range(int(math.floor(math.log10(lo))), int(math.ceil(math.log10(hi))) + 1):
        for step in steps:
            value = step * 10 ** k
            if lo <= value <= hi:
                ticks.append(value)
    return ticks or [lo, hi]


def _niter_chart(cycles):
    """
    Log-log chart: cumulative CLEAN iterations against the major-cycle threshold, one line per
    image; the latest cycle highlighted, with the extrapolation to the final threshold when niter
    stopped CLEAN short of it.
    """
    series = []
    for cycle, entry in cycles.items():
        for image in entry.get("images", []):
            points = [(float(t), float(n)) for t, n in image.get("points") or [] if t > 0 and n > 0]
            if image.get("reason") == "niter" and image.get("t_last") and image.get("iterations"):
                points.append((float(image["t_last"]), float(image["iterations"])))
            if points:
                series.append((cycle, image, points))
    if not series:
        return ""
    latest = max(cycle for cycle, _, _ in series)
    target = None
    for cycle, image, points in series:
        if cycle == latest and image.get("n_needed") and image.get("t_end") and image.get("reason") == "niter":
            via = None
            if image.get("n_automask") and image.get("t_automask"):
                via = (float(image["t_automask"]), float(image["n_automask"]))
            target = (cycle, image, (float(image["t_end"]), float(image["n_needed"])), points[-1], via)
    xs = [t for _, _, pts in series for t, _ in pts]
    ys = [n for _, _, pts in series for _, n in pts]
    niter_latest = next((image.get("niter") for cycle, image, _ in series if cycle == latest and image.get("niter")), None)
    if target:
        xs.append(target[2][0])
        ys.append(target[2][1])
        if target[4]:
            xs.append(target[4][0])
            ys.append(target[4][1])
    if niter_latest:
        ys.append(float(niter_latest))
    x_lo, x_hi = min(xs) / 1.3, max(xs) * 1.3
    y_lo, y_hi = min(ys) / 1.5, max(ys) * 1.5
    width, height = 680, 330
    left, right, top, bottom = 70, width - 20, 44, height - 44
    lx_lo, lx_hi, ly_lo, ly_hi = (math.log10(x_lo), math.log10(x_hi), math.log10(y_lo), math.log10(y_hi))

    def px(t):  # threshold decreases to the right: CLEAN goes deeper from left to right
        return left + (lx_hi - math.log10(t)) / (lx_hi - lx_lo) * (right - left)

    def py(n):
        return bottom - (math.log10(n) - ly_lo) / (ly_hi - ly_lo) * (bottom - top)

    scale, unit = _jy_display_scale([x_hi])
    parts = ['<div class="image-metrics-chart"><svg xmlns="http://www.w3.org/2000/svg" width="{0}" height="{1}" '
             'viewBox="0 0 {0} {1}" role="img" aria-label="CLEAN iterations against major-cycle threshold">'
             .format(width, height)]
    for t in _log_ticks(x_lo, x_hi):
        x = px(t)
        parts.append('<line x1="{0:.1f}" y1="{1}" x2="{0:.1f}" y2="{2}" class="metric-chart-grid"/>'.format(x, top, bottom))
        parts.append('<text x="{:.1f}" y="{}" text-anchor="middle" class="metric-chart-axis">{}</text>'.format(
            x, bottom + 16, _escape("{:.3g}".format(t * scale))))
    for n in _log_ticks(y_lo, y_hi):
        y = py(n)
        parts.append('<line x1="{0}" y1="{1:.1f}" x2="{2}" y2="{1:.1f}" class="metric-chart-grid"/>'.format(left, y, right))
        parts.append('<text x="{}" y="{:.1f}" text-anchor="end" dominant-baseline="middle" class="metric-chart-axis">{}</text>'
                     .format(left - 8, y, _escape(_short_count(n))))
    parts.append('<text x="{:.1f}" y="{}" text-anchor="middle" class="metric-chart-axis">Major-cycle threshold ({}), deeper to the right</text>'
                 .format((left + right) / 2, height - 8, _escape(unit)))
    parts.append('<text x="14" y="{:.1f}" text-anchor="middle" transform="rotate(-90 14 {:.1f})" class="metric-chart-axis">'
                 'Cumulative iterations</text>'.format((top + bottom) / 2, (top + bottom) / 2))
    if niter_latest:
        y = py(float(niter_latest))
        parts.append('<line x1="{0}" y1="{1:.1f}" x2="{2}" y2="{1:.1f}" class="niter-chart-niter"/>'.format(left, y, right))
        parts.append('<text x="{}" y="{:.1f}" text-anchor="start" class="metric-chart-axis">niter {}</text>'.format(
            left + 6, y - 5, _escape(niter_latest)))
    # earlier cycles first, so the latest is drawn on top
    for cycle, image, points in sorted(series, key=lambda item: item[0] == latest):
        style = "latest" if cycle == latest else "earlier"
        coords = " ".join("{:.1f},{:.1f}".format(px(t), py(n)) for t, n in points)
        if len(points) > 1:
            parts.append('<polyline points="{}" class="niter-chart-{}"/>'.format(coords, style))
        for t, n in points:
            parts.append('<circle cx="{:.1f}" cy="{:.1f}" r="4" class="niter-chart-point-{}"><title>{}</title></circle>'.format(
                px(t), py(n), style, _escape("Cycle {} ({}): threshold {}, {} iterations".format(
                    cycle, image.get("image", ""), _format_jy_value(t), int(n)))))
    if target:
        cycle, image, (t_end, n_needed), (t_stop, n_stop), via = target
        path = [(t_stop, n_stop)] + ([via] if via else []) + [(t_end, n_needed)]
        parts.append('<polyline points="{}" class="niter-chart-extrapolation"/>'.format(
            " ".join("{:.1f},{:.1f}".format(px(t), py(n)) for t, n in path)))
        parts.append('<circle cx="{:.1f}" cy="{:.1f}" r="5" class="niter-chart-target"><title>{}</title></circle>'.format(
            px(t_end), py(n_needed), _escape("Cycle {}: about {:.0f} iterations to reach the final threshold {}".format(
                cycle, n_needed, _format_jy_value(t_end)))))
    # legend (identity is not color alone: solid/dashed/gray and labels)
    legend = [("niter-chart-latest", "Cycle {}".format(latest)), ("niter-chart-earlier", "Earlier cycles")]
    if target:
        legend.append(("niter-chart-extrapolation", "Extrapolation to the final threshold"))
    x = left
    for css, label in legend:
        parts.append('<line x1="{0}" y1="20" x2="{1}" y2="20" class="{2}"/>'.format(x, x + 22, css))
        parts.append('<text x="{}" y="24" class="niter-chart-legend">{}</text>'.format(x + 28, _escape(label)))
        x += 40 + 7 * len(label)
    parts.append("</svg></div>")
    return "".join(parts)


def _line_chart(label, x_label, y_label, series, x_log=False, y_log=False, categories=None, reference=None,
                width=560, height=290):
    """
    Small SVG line chart with the values as hover text.

    Parameters
    ----------
    label : str
        Title.
    x_label, y_label : str
        Axis labels.
    series : list of (str, str, list of (x, y, str))
        Name, CSS class suffix (run-chart-line-*, run-chart-point-*) and points with their hover text; y can be None,
        which breaks the line.
    x_log, y_log : bool
        Logarithmic axes.
    categories : list of str, optional
        Names along x at 0, 1, 2, ...; the points are not connected.
    reference : float, optional
        Value of a dotted horizontal line.
    """
    def finite(value, log):
        return value is not None and math.isfinite(value) and (value > 0 or not log)
    series = [(name, css, [(x, y if finite(y, y_log) else None, text) for x, y, text in points if finite(x, x_log)])
              for name, css, points in series]
    xs = [x for _, _, points in series for x, y, _ in points if y is not None]
    ys = [y for _, _, points in series for _, y, _ in points if y is not None]
    if not ys:
        return ""
    if reference is not None:
        ys.append(reference)
    if categories:
        xs = [-0.5, len(categories) - 0.5]
        width = max(width, 80 + 15 * len(categories))

    def limits(values, log, zero):
        low, high = min(values), max(values)
        if log:
            low, high = math.log10(low), math.log10(high)
        elif zero:
            low = min(low, 0.0)
        pad = 0.05 * (high - low) or 0.5
        return (low if zero and not log and low == 0 else low - pad), high + pad
    x_low, x_high = limits(xs, x_log, False) if not categories else xs
    y_low, y_high = limits(ys, y_log, True)
    left, right, top, bottom = 62, width - 14, 56, height - (72 if categories else 44)

    def px(x):
        return left + ((math.log10(x) if x_log else x) - x_low) / (x_high - x_low) * (right - left)

    def py(y):
        return bottom - ((math.log10(y) if y_log else y) - y_low) / (y_high - y_low) * (bottom - top)

    def ticks(low, high, log):
        if log:
            found = _log_ticks(10 ** low, 10 ** high)
            return [v for v in found if low <= math.log10(v) <= high]
        raw = (high - low) / 5.0
        step = 10 ** math.floor(math.log10(raw))
        step *= next(m for m in (1, 2, 5, 10) if m * step >= raw)
        return [round(k * step, 10) for k in range(math.ceil(low / step), math.floor(high / step) + 1)]
    parts = ['<div class="image-metrics-chart run-chart"><svg xmlns="http://www.w3.org/2000/svg" width="{0}" height="{1}" '
             'viewBox="0 0 {0} {1}" role="img" aria-label="{2}">'.format(width, height, _escape(label)),
             '<text x="10" y="18" class="metric-chart-title">{}</text>'.format(_escape(label))]
    for y in ticks(y_low, y_high, y_log):
        parts.append('<line x1="{0}" y1="{1:.1f}" x2="{2}" y2="{1:.1f}" class="metric-chart-grid"/>'.format(left, py(y), right))
        parts.append('<text x="{}" y="{:.1f}" text-anchor="end" dominant-baseline="middle" class="metric-chart-axis">{:g}</text>'
                     .format(left - 7, py(y), y))
    if categories:
        for k, name in enumerate(categories):
            parts.append('<text transform="translate({:.1f} {}) rotate(-60)" text-anchor="end" class="metric-chart-axis">{}</text>'
                         .format(px(k) + 4, bottom + 12, _escape(name)))
    else:
        for x in ticks(x_low, x_high, x_log):
            parts.append('<text x="{:.1f}" y="{}" text-anchor="middle" class="metric-chart-axis">{:g}</text>'.format(
                px(x), bottom + 16, x))
    parts.append('<text x="{:.1f}" y="{}" text-anchor="middle" class="metric-chart-axis">{}</text>'.format(
        (left + right) / 2, height - 8, _escape(x_label)))
    parts.append('<text x="14" y="{0:.1f}" text-anchor="middle" transform="rotate(-90 14 {0:.1f})" class="metric-chart-axis">'
                 '{1}</text>'.format((top + bottom) / 2, _escape(y_label)))
    if reference is not None:
        parts.append('<line x1="{0}" y1="{1:.1f}" x2="{2}" y2="{1:.1f}" class="niter-chart-niter"/>'.format(
            left, py(reference), right))
    # many points: a plain line, with invisible points for the hover text
    dense = max(len(points) for _, _, points in series) > 80 and not categories
    legend = left
    for name, css, points in series:
        if not any(y is not None for _, y, _ in points):
            continue
        runs = [[]]
        for x, y, _ in points:
            if y is None:
                runs.append([])
            else:
                runs[-1].append("{:.1f},{:.1f}".format(px(x), py(y)))
        if not categories:
            parts.extend('<polyline points="{}" class="run-chart-line run-chart-line-{}"/>'.format(" ".join(run), css)
                         for run in runs if len(run) > 1)
        parts.extend('<circle cx="{:.1f}" cy="{:.1f}" r="4" class="run-chart-point run-chart-point-{}"><title>{}</title></circle>'
                     .format(px(x), py(y), "dense" if dense else css, _escape(text)) for x, y, text in points if y is not None)
        if len(series) > 1:
            parts.append('<circle cx="{}" cy="36" r="4" class="run-chart-point run-chart-point-{}"/>'.format(legend + 4, css))
            parts.append('<text x="{}" y="40" class="niter-chart-legend">{}</text>'.format(legend + 14, _escape(name)))
            legend += 34 + 6.6 * len(name)
    parts.append("</svg></div>")
    return "".join(parts)


def _stripes_content(run_root):
    """Imaging-page section: stripes near u=0 in the residual image per cycle; None without data."""
    try:
        state = json.loads((run_root / "misc" / "image_stripes.json").read_text(encoding="utf-8"))
        scales = [(float(low), float(high)) for low, high in state["scales"]]
        cycles = {int(cycle): state["cycles"][cycle] for cycle in sorted(state["cycles"], key=int)}
        worse = [int(k) for k in state.get("stronger") or []]
        if not cycles or any(len(values) != len(scales) for values in cycles.values()) or max(worse, default=0) >= len(scales):
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    names = ["{:g}-{:g} wavelengths".format(*scale) for scale in scales]
    # distance between the stripes on the sky
    spacing = ["{:.0f}-{:.0f}\u2033".format(206265.0 / high, 206265.0 / low) for low, high in scales]
    series = [("{} ({})".format(name.replace("wavelengths", "\u03bb"), size), css, [
        (cycle, values[k], "Cycle {}, {}: {}".format(cycle, name, "-" if values[k] is None else "{:.2f}".format(values[k])))
        for cycle, values in cycles.items()]) for k, (name, size, css) in enumerate(zip(names, spacing, "abc"))]
    latest = max(cycles)
    notice = "" if not worse else (
        '<p class="notice">The stripes in the image of cycle {} are clearly stronger than in an earlier cycle ({}). '
        "Look for interference on baselines with u close to 0.</p>".format(
            latest, _escape(", ".join(names[k] for k in worse))))
    table = _simple_table(
        ["Cycle"] + ["#{}".format(name) for name in names],
        [[str(cycle)] + ["-" if v is None else "{:.2f}".format(v) for v in values] for cycle, values in cycles.items()])
    note = (
        '<p class="page-intro">Power of the residual image near u=0 (|u| below 200 wavelengths) divided by the power at '
        "larger u (above 600 wavelengths), for three ranges of the baseline length; the distance between the stripes is given "
        "in arcseconds. 1 means that there is no excess, and higher values mean horizontal stripes, for example from "
        "interference that is constant in time. The values also depend on the uv-coverage, so compare the cycles of one run "
        "and not different observations. Weights and flags that are set after the last image, at the end of the run, are "
        "not included.</p>")
    return note + notice + _line_chart("Horizontal stripes per cycle", "Self-calibration cycle",
                                       "Power near u=0 / larger u", series, reference=1.0, width=680) + table


def _read_data_quality(run_root):
    """misc/data_quality.json (submods/data_quality.py), or {}."""
    try:
        return _mapping(json.loads((run_root / "misc" / "data_quality.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def _data_quality_entry(state, path):
    """Entry of misc/data_quality.json for a measurement set, by path or else by a unique name."""
    if path in state:
        return _mapping(state[path])
    found = [entry for name, entry in state.items() if _ms_identity_name(Path(name).name) == _ms_identity_name(Path(path).name)]
    return _mapping(found[0]) if len(found) == 1 else {}


def _data_quality_charts(entry):
    """Charts of the flagged data and the weights at the start and the end of the run for one measurement set."""
    stages = [(name, css, _mapping(entry.get(name.lower()))) for name, css in (("Start", "start"), ("End", "end"))]
    stages = [(name, css, stage) for name, css, stage in stages if stage]
    if not stages:
        return ""

    def series(positions, key, describe, percent):
        result = []
        for name, css, stage in stages:
            values = stage.get(key) or []
            if percent:
                values = [None if v is None else 100.0 * v for v in values]
            else:
                known = sorted(v for v in values if v)
                median = known[len(known) // 2] if known else None
                values = [None if not v or not median else v / median for v in values]
            result.append((name, css, [
                (x, y, "{}, {}: {}".format(name, describe(k, stage),
                                           "-" if y is None else ("{:.1f}%" if percent else "{:.2f}").format(y)))
                for k, (x, y) in enumerate(zip(positions(stage), values))]))
        return result

    def lengths(stage):
        edges = stage.get("edges") or []
        return [math.sqrt(a * b) / 1e3 for a, b in zip(edges[:-1], edges[1:])]

    def length_text(k, stage):
        return "{:.3g}-{:.3g} k\u03bb".format(stage["edges"][k] / 1e3, stage["edges"][k + 1] / 1e3)

    def freqs(stage):
        return stage.get("freqs") or []

    def freq_text(k, stage):
        return "{:.2f} MHz".format(stage["freqs"][k])
    names = (stages[-1][2].get("antennas")) or []

    def antennas(stage):
        return [names.index(name) if name in names else None for name in stage.get("antennas") or []]

    def antenna_text(k, stage):
        return stage["antennas"][k]
    charts = [
        _line_chart("Flagged data by baseline length", "Projected baseline length (k\u03bb)", "Flagged (%)",
                    series(lengths, "flagged_length", length_text, True), x_log=True),
        _line_chart("Flagged data by frequency", "Frequency (MHz)", "Flagged (%)",
                    series(freqs, "flagged_freq", freq_text, True)),
        _line_chart("Average weight per antenna", "Antenna", "Weight / median",
                    series(antennas, "weight_antenna", antenna_text, False), categories=names, reference=1.0),
        _line_chart("Average weight by frequency", "Frequency (MHz)", "Weight / median",
                    series(freqs, "weight_freq", freq_text, False), reference=1.0),
    ]
    lost = " \u2192 ".join("{:.1f}%".format(100.0 * stage["flagged"]) for _, _, stage in stages)
    return ('<h4>Flagged data and weights{}</h4><p class="caption-detail">Flagged: {}. From a sample of the time slots, '
            "without autocorrelations. The weights are of the unflagged data, divided by their median.</p>"
            '<div class="run-chart-grid">{}</div>'.format(
                " at the start and the end of the run" if len(stages) > 1 else " at the {} of the run".format(
                    stages[0][0].lower()), lost, "".join(charts)))


def _format_seconds(value):
    if value is None:
        return "-"
    value = float(value)
    if value >= 3600:
        return "{:.1f} h".format(value / 3600)
    if value >= 60:
        return "{:.1f} min".format(value / 60)
    return "{:.0f} s".format(value)


def _deconvolution_depth_content(run_root, site_dir):
    """Imaging-page section: why CLEAN stopped per image, and the niter needed; None without data."""
    cycles = _read_auto_niter_state(run_root)
    if not cycles:
        return None
    rows = []
    auto = any("next" in entry for entry in cycles.values())
    for cycle, entry in cycles.items():
        for index, image in enumerate(entry.get("images", [])):
            reason = image.get("reason", "-")
            stopped = _escape(reason)
            if reason in ("niter", "nmiter", "auto-mask-nmiter"):
                stopped = '<span class="niter-limit">{}</span>'.format(stopped)
            niter, iterations = image.get("niter"), image.get("iterations")
            iter_text = "-" if iterations is None else "{} / {}".format(iterations, niter)
            if iterations is not None and niter:
                iter_text += " ({:.0f}%)".format(100.0 * iterations / niter)
            ratio = image.get("ratio")
            peak = "-" if image.get("t_last") is None else _format_jy_value(image["t_last"])
            if ratio is not None:
                peak += " ({:.2f}×)".format(ratio)
            def _beta_text(value, fit):
                if value is None:
                    return None
                return "{:.2f}{}".format(value, " (default)" if fit is None else "")
            stages = [text for text in (
                _beta_text(image.get("beta_unmasked"), image.get("beta_unmasked_fit")),
                _beta_text(image.get("beta_masked"), image.get("beta_masked_fit"))) if text]
            if stages and image.get("beta_masked") is not None:
                beta_text = "{} / {}".format(*stages)
            elif stages:
                beta_text = stages[0]
            else:
                beta_text = "-"
            times = image.get("times") or {}
            time_text = "-" if not times else "{} / {} / {}".format(
                _format_seconds(times.get("inversion")), _format_seconds(times.get("prediction")),
                _format_seconds(times.get("deconvolution")))
            needed = _escape(image["suggested"]) if image.get("suggested") else "-"
            if image.get("rule") and (image.get("suggested") or reason == "niter"):
                needed += '<span class="niter-rule">{}</span>'.format(_escape(image["rule"]))
            log_path = run_root / image["log"] if image.get("log") else None
            log_html = _link(log_path, site_dir, "log") if log_path and log_path.is_file() else "-"
            next_cell = ""
            if auto:
                # one value per cycle (the largest over its images), shown on the first image row
                next_html = "-"
                if index == 0 and entry.get("next") is not None:
                    next_html = _escape(entry["next"])
                    if entry.get("next_rule"):
                        next_html += '<span class="niter-rule">{}</span>'.format(_escape(entry["next_rule"]))
                if index == 0 and entry.get("reset"):
                    next_html += '<span class="niter-rule">{}</span>'.format(
                        _escape("niter reset at the restart: " + "; ".join(entry["reset"])))
                elif index > 0:
                    next_html = ""
                next_cell = '<td>{}</td>'.format(next_html)
            rows.append(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td class=\"numeric\">{}</td><td class=\"numeric\">{}</td>"
                "<td class=\"numeric\">{}</td><td class=\"numeric\">{}</td><td class=\"numeric\">{}</td>"
                "<td class=\"numeric\">{}</td><td>{}</td>{}<td class=\"numeric\">{}</td><td class=\"numeric\">{}</td>"
                "<td>{}</td></tr>".format(
                    _escape(cycle), _escape(image.get("image", "")), stopped, _escape(iter_text),
                    _escape("{} / {}".format(image.get("n_major", "-"), image.get("nmiter") or "-")),
                    _escape(_format_jy_value(image.get("sigma")) if image.get("sigma") else "-"),
                    _escape(_format_jy_value(image.get("t_end")) if image.get("t_end") else "-"),
                    _escape(peak), _escape(beta_text), needed, next_cell, _escape(time_text),
                    _escape(_format_seconds(image.get("extra_deconvolution_time"))
                            if image.get("extra_deconvolution_time") else "-"),
                    log_html))
    table = (
        '<div class="table-scroll"><table class="data-table"><thead><tr>'
        '<th scope="col">Cycle</th><th scope="col">Image</th><th scope="col">Stopped at</th>'
        '<th scope="col">Iterations / niter</th><th scope="col">Major cycles / nmiter</th>'
        '<th scope="col">Noise</th><th scope="col">Final threshold</th>'
        '<th scope="col">Residual peak at stop</th><th scope="col">Fit slope (above / below auto-mask)</th>'
        '<th scope="col">Needed niter (rule)</th>{}<th scope="col">Inversion / prediction / deconvolution</th>'
        '<th scope="col">Extra deconvolution time</th><th scope="col">WSClean log</th>'
        '</tr></thead><tbody>{}</tbody></table></div>'.format(
            '<th scope="col">Next niter (--auto-niter)</th>' if auto else "", "".join(rows))
    )
    note = (
        '<p>How deep WSClean cleaned the selfcal image of each cycle, read from its log. CLEAN stops at '
        'the final threshold (-auto-threshold &times; the noise WSClean estimated), at niter, at nmiter, or at '
        'auto-mask-nmiter (WSClean\'s limit on the major cycles after the auto-mask threshold, default 2). '
        'When niter stopped it more than 1.15&times; above the final threshold, the needed niter is '
        'extrapolated from the earlier major cycles with a power law, iterations &prop; '
        'threshold<sup>&minus;&beta;</sup>, with &beta; the slope of the line in the chart (Fit slope). '
        'It has two stages: down to the auto-mask threshold CLEAN works on the whole image, below it only '
        'inside the mask, where the iterations grow more slowly (a default &beta; of 0.7 when the run has '
        'too few major cycles there). The result plus 25% is kept between 1.5&times; '
        'and 4&times; the niter used. niter is only a cap: a higher value costs time only when CLEAN uses '
        'the iterations. With parallel deconvolution, niter limits each sub-image, and the largest '
        'sub-image count is shown. Extra deconvolution time is the deconvolution time scaled to the '
        'needed niter.' + (
            ' With --auto-niter, the next image uses the needed niter of the cycle (the largest over its '
            'images), never lowered, not raised when the noise rose by more than 5% since the previous '
            'cycle, and at most the --auto-niter-max limit; Next niter shows the value and what decided it.'
            if auto else '') + '</p>'
    )
    return note + _niter_chart(cycles) + table


# matplotlib RdBu_r (ColorBrewer RdBu reversed): the colormap of the cycle difference PNGs
_DIVERGING_COLORBAR = ("#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7",
                       "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f")


def _read_cycle_difference_manifest(path):
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report_warning("Could not read cycle difference manifest {}: {}".format(path, exc))
        return None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("differences"), dict):
        report_warning("Invalid cycle difference manifest: {}".format(path))
        return None
    return manifest


# Default view: the newest cycle N minus cycles N - lag for these lags, and minus the first cycle
_CYCLE_DIFFERENCE_LATEST_LAGS = (1, 5, 10)


def _lag_label(lag):
    return "previous cycle" if lag == 1 else "{} cycles back".format(lag)


def _cycle_difference_chart(groups, visible, noise):
    """
    Log-scale chart of the rms of the cycle differences against cycle, one group of lines per
    ``(key, entries)`` in ``groups`` (the page shows the group of the selected view, ``visible`` at
    first); the cycle-0 image noise as reference line.
    """
    entries = [entry for _, group in groups for entry in group]
    values = [entry[key] for entry in entries for key in ("rms", "rms_robust")
              if isinstance(entry.get(key), (int, float)) and entry[key] > 0]
    if noise:
        values.append(noise)
    cycles = [entry["cycle"] for entry in entries if entry.get("png")]
    if not values or not cycles:
        return ""
    y_lo, y_hi = min(values) / 1.5, max(values) * 1.5
    x_lo, x_hi = min(cycles) - 0.5, max(cycles) + 0.5
    width, height = 680, 300
    left, right, top, bottom = 70, width - 20, 44, height - 44
    ly_lo, ly_hi = math.log10(y_lo), math.log10(y_hi)

    def px(cycle):
        return left + (cycle - x_lo) / (x_hi - x_lo) * (right - left)

    def py(value):
        return bottom - (math.log10(value) - ly_lo) / (ly_hi - ly_lo) * (bottom - top)

    scale, unit = _jy_display_scale([y_hi])
    parts = ['<div class="image-metrics-chart cycdiff-chart"><svg xmlns="http://www.w3.org/2000/svg" width="{0}" '
             'height="{1}" viewBox="0 0 {0} {1}" role="img" aria-label="rms of the cycle differences per cycle">'
             .format(width, height)]
    for value in _log_ticks(y_lo, y_hi):
        y = py(value)
        parts.append('<line x1="{0}" y1="{1:.1f}" x2="{2}" y2="{1:.1f}" class="metric-chart-grid"/>'.format(left, y, right))
        parts.append('<text x="{}" y="{:.1f}" text-anchor="end" dominant-baseline="middle" class="metric-chart-axis">'
                     '{}</text>'.format(left - 8, y, _escape("{:.3g}".format(value * scale))))
    span = max(cycles) - min(cycles)
    tick_step = 1 if span <= 15 else (2 if span <= 30 else 5)
    for cycle in range(min(cycles), max(cycles) + 1):
        if (cycle - min(cycles)) % tick_step:
            continue
        parts.append('<text x="{:.1f}" y="{}" text-anchor="middle" class="metric-chart-axis">{}</text>'.format(
            px(cycle), bottom + 16, cycle))
    parts.append('<text x="{:.1f}" y="{}" text-anchor="middle" class="metric-chart-axis">Self-calibration cycle N</text>'
                 .format((left + right) / 2, height - 8))
    parts.append('<text x="14" y="{0:.1f}" text-anchor="middle" transform="rotate(-90 14 {0:.1f})" '
                 'class="metric-chart-axis">rms of image N − image N−k ({1})</text>'.format((top + bottom) / 2, _escape(unit)))
    if noise:
        y = py(noise)
        parts.append('<line x1="{0}" y1="{1:.1f}" x2="{2}" y2="{1:.1f}" class="cycdiff-chart-noise"/>'.format(left, y, right))
        parts.append('<text x="{}" y="{:.1f}" text-anchor="end" class="metric-chart-axis">image noise, cycle 0</text>'
                     .format(right - 4, y - 5))
    for view, group in groups:
        group = sorted((entry for entry in group if entry.get("png")), key=lambda entry: entry["cycle"])
        references = {entry["cycle"]: entry["reference"] for entry in group}
        parts.append('<g data-cycdiff-lag-group="{}"{}>'.format(view, "" if view == visible else " hidden"))
        for key, css, label in (("rms", "cycdiff-chart-rms", "rms"),
                                ("rms_robust", "cycdiff-chart-robust", "robust rms")):
            points = [(entry["cycle"], entry[key]) for entry in group
                      if isinstance(entry.get(key), (int, float)) and entry[key] > 0]
            if len(points) > 1:
                parts.append('<polyline points="{}" class="{}"/>'.format(
                    " ".join("{:.1f},{:.1f}".format(px(c), py(v)) for c, v in points), css))
            for cycle, value in points:
                parts.append('<circle cx="{:.1f}" cy="{:.1f}" r="3.5" class="{}-point"><title>{}</title></circle>'.format(
                    px(cycle), py(value), css, _escape("Cycle {} − {}: {} {}".format(
                        cycle, references[cycle], label, _format_jy_value(value)))))
        parts.append("</g>")
    legend = [("cycdiff-chart-rms", "rms (all pixels)"), ("cycdiff-chart-robust", "robust rms (MAD)")]
    if noise:
        legend.append(("cycdiff-chart-noise", "cycle 0 image noise"))
    x = left
    for css, label in legend:
        parts.append('<line x1="{0}" y1="20" x2="{1}" y2="20" class="{2}"/>'.format(x, x + 22, css))
        parts.append('<text x="{}" y="24" class="niter-chart-legend">{}</text>'.format(x + 28, _escape(label)))
        x += 44 + 7 * len(label)
    parts.append("</svg></div>")
    return "".join(parts)


def _cycle_difference_tile(site_dir, manifest_path, entry, view, visible):
    """One difference panel of the view ``view`` (hidden unless ``visible``)."""
    caption = "Cycle {:03d} − {:03d}".format(entry["cycle"], entry["reference"])
    if entry.get("png"):
        shared = _relative_url(manifest_path.parent / entry["png"], site_dir)
        panel = shared
        if entry.get("png_panel") and (manifest_path.parent / entry["png_panel"]).is_file():
            panel = _relative_url(manifest_path.parent / entry["png_panel"], site_dir)
        details = []
        if isinstance(entry.get("rms"), (int, float)):
            details.append("rms {}".format(_format_jy_short(entry["rms"])))
        if isinstance(entry.get("rms_robust"), (int, float)):
            details.append("robust {}".format(_format_jy_short(entry["rms_robust"])))
        panel_range = ""
        if isinstance(entry.get("panel_vmax"), (int, float)):
            panel_range = '<span class="cycdiff-panel-only"> · scale ±{}</span>'.format(
                _escape(_format_jy_short(entry["panel_vmax"])))
        body = ('<a href="{src}" target="_blank" rel="noopener" title="Open full size" data-cycdiff-link>'
                '<img src="{src}" alt="{alt}" loading="lazy" data-cycdiff-image data-src-shared="{src}" '
                'data-src-panel="{panel}"></a>').format(src=_escape(shared), panel=_escape(panel), alt=_escape(caption))
        badge = ('<span class="dircut-badge" title="The restoring beams of the two images differ, '
                 'which adds a difference around compact sources">beam differs</span>'
                 if entry.get("beam_changed") else "")
    else:
        details, panel_range = [], ""
        body = '<div class="cycdiff-skipped">No difference: {}</div>'.format(_escape(entry["skipped"]))
        badge = ""
    return (
        '<figure class="cycdiff-tile" data-cycdiff-tile data-view="{view}" data-cycle="{cycle}" '
        'data-reference="{reference}"{hidden}>{body}'
        '<figcaption><strong>{caption}</strong>{badge}<span class="caption-detail">{details}{panel_range}</span>'
        "</figcaption></figure>".format(
            view=view, cycle=entry["cycle"], reference=entry["reference"], hidden="" if visible else " hidden",
            body=body, caption=_escape(caption), badge=badge, details=_escape(" · ".join(details)),
            panel_range=panel_range,
        )
    )


def _cycle_differences_html(site_dir, manifest_path, heading=None):
    """Difference images between self-calibration cycles: the newest cycle against a few earlier ones
    (the default view), or every cycle against a chosen cycle step or the first cycle.

    ``plot_cycle_differences`` (submods/plotting.py) writes the PNGs and a manifest with the cycles,
    lag, display range and rms of each difference.
    """
    manifest = _read_cycle_difference_manifest(manifest_path)
    if manifest is None:
        return ""
    entries = []
    for entry in manifest["differences"].values():
        if not isinstance(entry, dict):
            continue
        try:
            entry = dict(entry, cycle=int(entry["cycle"]), reference=int(entry["reference"]), lag=int(entry["lag"]))
        except (KeyError, TypeError, ValueError):
            continue
        if entry.get("png") and not (manifest_path.parent / entry["png"]).is_file():
            continue
        if entry.get("png") or entry.get("skipped"):
            entries.append(entry)
    if not entries:
        return ""
    # views: the newest cycle against a few earlier ones (the default), every cycle against a fixed
    # cycle step, every cycle against the first cycle
    try:
        lags = sorted({int(lag) for lag in manifest["lags"]})
    except (KeyError, TypeError, ValueError):
        lags = sorted({entry["lag"] for entry in entries})
    first = manifest.get("first")
    latest = max(entry["cycle"] for entry in entries)
    latest_lags = [lag for lag in _CYCLE_DIFFERENCE_LATEST_LAGS if lag in lags]
    views = [("latest", "Cycle {:03d} (latest)".format(latest),
              [entry for entry in entries if entry["cycle"] == latest
               and (entry["lag"] in latest_lags or entry["reference"] == first)])]
    for lag in lags:
        group = [entry for entry in entries if entry["lag"] == lag]
        if group:
            views.append((str(lag), _lag_label(lag).capitalize(), group))
    if isinstance(first, int):
        group = [entry for entry in entries if entry["reference"] == first]
        if group:
            views.append(("first", "First cycle ({:03d})".format(first), group))
    chart_view = "1" if 1 in lags else views[min(1, len(views) - 1)][0]
    try:
        vmax = abs(float(manifest["vmax"]))
    except (KeyError, TypeError, ValueError):
        vmax = None
    try:
        panel_sigma = float(manifest.get("panel_sigma", 5.0))
    except (TypeError, ValueError):
        panel_sigma = 5.0
    tiles = []
    for view, _, group in views:
        for entry in sorted(group, key=lambda item: (-item["cycle"], -item["reference"])):
            tiles.append(_cycle_difference_tile(site_dir, manifest_path, entry, view, view == views[0][0]))
    buttons = "".join(
        '<button type="button" class="pill-btn{active}" data-cycdiff-lag="{view}"{chart} aria-pressed="{pressed}">'
        "{label} ({count})</button>".format(
            active=" active" if index == 0 else "", view=view, pressed="true" if index == 0 else "false",
            chart=' data-cycdiff-chart="{}"'.format(chart_view) if view == "latest" else "",
            label=_escape(label), count=len(group))
        for index, (view, label, group) in enumerate(views)
    )
    shared_text = "±{}".format(_format_jy_short(vmax)) if vmax else "shared"
    scale_buttons = (
        '<button type="button" class="pill-btn active" data-cycdiff-scale="shared" aria-pressed="true" '
        'title="All panels use the same range, so the differences of successive cycles can be compared">'
        "Shared ({shared})</button>"
        '<button type="button" class="pill-btn" data-cycdiff-scale="panel" aria-pressed="false" '
        'title="Each panel uses its own range, so the structure of small differences is visible">'
        "Per panel (±{sigma:g} × robust rms)</button>"
    ).format(shared=_escape(shared_text), sigma=panel_sigma)
    controls = (
        '<div class="dircut-controls cycdiff-controls">'
        '<div class="cycdiff-choice"><span>Compare with</span><div class="pill-group" role="group" '
        'aria-label="Cycle step">{buttons}</div></div>'
        '<div class="cycdiff-choice"><span>Colour scale</span><div class="pill-group" role="group" '
        'aria-label="Colour scale">{scale_buttons}</div></div>'
        '<label>Order<select data-cycdiff-order><option value="desc" selected>Newest first</option>'
        '<option value="asc">Oldest first</option></select></label>'
        '<label>Panel size<select data-cycdiff-size><option value="220" selected>Small</option>'
        '<option value="320">Medium</option><option value="480">Large</option></select></label>'
        "</div>"
    ).format(buttons=buttons, scale_buttons=scale_buttons)
    end_shared = "{}".format(_format_jy_short(vmax)) if vmax else ""
    colorbar = (
        '<div class="cycdiff-colorbar" aria-hidden="true">'
        '<span class="cycdiff-colorbar-end"><span class="cycdiff-shared-only">−{shared}</span>'
        '<span class="cycdiff-panel-only">−{sigma:g}σ<sub>d</sub></span></span>'
        '<span class="cycdiff-colorbar-scale"><span class="cycdiff-gradient" style="background: '
        'linear-gradient(to right, {stops})"></span>'
        '<span class="cycdiff-colorbar-labels"><span>fainter in cycle N</span><span>0</span>'
        '<span>brighter in cycle N</span></span></span>'
        '<span class="cycdiff-colorbar-end"><span class="cycdiff-shared-only">+{shared}</span>'
        '<span class="cycdiff-panel-only">+{sigma:g}σ<sub>d</sub></span></span></div>'
    ).format(shared=_escape(end_shared), sigma=panel_sigma, stops=", ".join(_DIVERGING_COLORBAR))
    noise = vmax / 3.0 if vmax else None
    note = (
        "Each panel is the image of cycle N minus the image of an earlier cycle, at the resolution of the "
        "plain image plots. The first view shows the newest cycle N minus cycles N−1, N−5, N−10 and the "
        "first cycle; the other views show every cycle minus a fixed number of cycles back or minus the first "
        "cycle. With the shared colour scale all panels run from −3σ to +3σ, with σ the noise "
        "of the cycle 000 image: where selfcal converges the differences fade. With the per-panel scale "
        "each panel runs from −{0:g}σd to +{0:g}σd, with σd the robust rms of that difference, so the "
        "structure of small differences shows where the calibration or the model still changes. The robust "
        "rms (1.4826 × median absolute deviation) follows field-wide changes; the rms of all pixels is "
        "dominated by changes around bright sources."
    ).format(panel_sigma)
    return (
        '<div class="cycdiff" data-cycdiff data-scale="shared">{heading}{controls}{colorbar}'
        '<p class="section-note">{note}</p>{chart}<div class="cycdiff-grid" data-cycdiff-grid>{tiles}</div></div>'
    ).format(
        heading="<h3>{}</h3>".format(_escape(heading)) if heading else "",
        controls=controls, colorbar=colorbar, note=_escape(note),
        chart=_cycle_difference_chart([(view, group) for view, _, group in views[1:]], chart_view, noise),
        tiles="".join(tiles),
    )


def _format_jy_short(value):
    """Flux density with three significant digits in Jy, mJy or μJy."""
    scale, unit = _jy_display_scale([value])
    return "{:.3g} {}".format(float(value) * scale, unit)


def _cycle_differences_content(site_dir, artifacts, stack_groups):
    blocks = []
    manifests = artifacts.get("cycle_difference_manifests", [])
    for path in manifests:
        match = re.fullmatch(r"differences_stack(\d+)\.json", path.name)
        heading = _stack_group_label(match.group(1).zfill(2), stack_groups) if match else None
        blocks.append(_cycle_differences_html(site_dir, path, heading if len(manifests) > 1 or match else None))
    return "".join(blocks)


# WR-NNLS-CLEAN (submods/wrnnls.py): the working directory of the run and why a channel was anchored
_WRNNLS_DIR = "wrnnls"
_WRNNLS_ANCHOR_REASONS = (
    ("low_psf", "little sensitivity on the scale of the region"),
    ("low_weight", "low weight"),
    ("spectral", "spectrum off from the neighbouring channels"),
)


def _read_json_file(path):
    """A JSON file, or None if it is missing or cannot be read."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_wrnnls_report(run_root, run_started_at=None, start_cycle=0):
    """
    WR-NNLS-CLEAN information of the run for the report, or None if the run did not use it.

    Returns a dict with ``state`` (wrnnls_state.json: the trigger), ``sources`` (wrnnls_sources.json)
    and ``cycles``: the entries of wrnnls_cycles.json (one per imaging cycle with WR-NNLS-CLEAN), sorted
    by cycle. Entries of cycles before WR-NNLS-CLEAN switched on, and entries of cycles at or after
    the --start of the current run that were written before it started, come from an earlier run in
    the same directory and are left out.
    """
    wdir = run_root / _WRNNLS_DIR
    state = _read_json_file(wdir / "wrnnls_state.json")
    summary = _read_json_file(wdir / "wrnnls_cycles.json")
    state = state if isinstance(state, dict) else None
    summary = summary if isinstance(summary, dict) else {}
    if state is None and not summary:
        return None
    sources = _read_json_file(wdir / "wrnnls_sources.json")
    sources = [src for src in sources if isinstance(src, dict)] if isinstance(sources, list) else []
    on_since = state.get("start_cycle") if state else None
    by_cycle = {}
    for tag, entry in summary.items():
        if not isinstance(entry, dict):
            continue
        cycle = entry.get("cycle")
        if not isinstance(cycle, int):
            match = re.search(r"(\d+)$", str(tag))
            if not match:
                continue
            cycle = int(match.group(1))
        if isinstance(on_since, int) and cycle < on_since:
            continue
        npz = wdir / "positive_{}.npz".format(tag)
        if cycle >= start_cycle and run_started_at is not None:
            if not npz.is_file() or not _artifact_is_current(npz, run_started_at):
                continue
        png = run_root / entry["png"] if entry.get("png") else None
        record = dict(entry, cycle=cycle, tag=str(tag),
                      png_path=png if png is not None and png.is_file() else None)
        mtime = npz.stat().st_mtime if npz.is_file() else 0.0
        if cycle not in by_cycle or mtime >= by_cycle[cycle][0]:
            by_cycle[cycle] = (mtime, record)
    cycles = [by_cycle[cycle][1] for cycle in sorted(by_cycle)]
    return {"state": state, "sources": sources, "cycles": cycles}


def _channel_ranges(channels):
    """Channel numbers as compact ranges: [1, 2, 3, 7] -> '1–3, 7'."""
    channels = sorted(set(int(c) for c in channels))
    ranges = []
    for c in channels:
        if ranges and c == ranges[-1][1] + 1:
            ranges[-1][1] = c
        else:
            ranges.append([c, c])
    return ", ".join(str(a) if a == b else "{}–{}".format(a, b) for a, b in ranges)


def _wrnnls_cycle_warnings(entry):
    """Plain-text warnings of one WR-NNLS cycle: anchored channels, fits at the iteration limit, facet crossings."""
    channels = [c for c in entry.get("channels") or [] if isinstance(c, dict)]
    warnings = []
    anchored = defaultdict(list)
    for index, channel in enumerate(channels):
        if channel.get("anchored"):
            anchored[channel["anchored"]].append(index)
    if anchored:
        reasons = "; ".join(
            "{}: {}".format(label, _channel_ranges(anchored[key]))
            for key, label in _WRNNLS_ANCHOR_REASONS if anchored.get(key))
        count = sum(len(value) for value in anchored.values())
        warnings.append(
            "{} of {} channels fitted as a correction to the model interpolated from the other channels "
            "({})".format(count, len(channels), reasons))
    maxiter = [index for index, channel in enumerate(channels) if channel.get("maxiter")]
    if maxiter:
        warnings.append(
            "{} of {} channels stopped at the iteration limit of the fit before reaching its convergence "
            "tolerance (channels {})".format(len(maxiter), len(channels), _channel_ranges(maxiter)))
    crossing = [int(k) + 1 for k in entry.get("facet_crossing") or []]
    if crossing:
        warnings.append(
            "region part{} {} cross{} a facet border: the fit uses one PSF per part, while each side of the "
            "border is imaged with the solutions of its own facet".format(
                "s" if len(crossing) > 1 else "", ", ".join(str(k) for k in crossing),
                "" if len(crossing) > 1 else "es"))
    return warnings


def _wrnnls_spectrum_chart(entry):
    """SVG chart of the positive model flux per output channel of one cycle; anchored channels as open markers."""
    points = []
    for index, channel in enumerate(entry.get("channels") or []):
        if not isinstance(channel, dict) or channel.get("empty"):
            continue
        freq, flux = channel.get("freq"), channel.get("flux")
        if isinstance(freq, (int, float)) and isinstance(flux, (int, float)) and freq > 0:
            points.append((index, freq / 1e6, flux, channel))
    if len(points) < 2:
        return ""
    width, height = 680, 300
    left, right, top, bottom = 76, width - 20, 44, height - 44
    f_lo, f_hi = min(p[1] for p in points), max(p[1] for p in points)
    pad = 0.03 * (f_hi - f_lo or 1.0)
    f_lo, f_hi = f_lo - pad, f_hi + pad
    fluxes = [p[2] for p in points]
    y_hi = max(fluxes) * 1.08 if max(fluxes) > 0 else 1.0
    y_lo = min(0.0, min(fluxes))
    scale, unit = _jy_display_scale([y_hi])

    def px(freq):
        return left + (freq - f_lo) / (f_hi - f_lo) * (right - left)

    def py(flux):
        return bottom - (flux - y_lo) / (y_hi - y_lo) * (bottom - top)

    parts = ['<div class="image-metrics-chart wrnnls-chart"><svg xmlns="http://www.w3.org/2000/svg" width="{0}" '
             'height="{1}" viewBox="0 0 {0} {1}" role="img" aria-label="positive model flux per output channel">'
             .format(width, height)]
    step = 10 ** math.floor(math.log10((y_hi - y_lo) / 4.0)) if y_hi > y_lo else 1.0
    for factor in (1, 2, 5, 10):
        if (y_hi - y_lo) / (step * factor) <= 6:
            step *= factor
            break
    value = math.ceil(y_lo / step) * step
    while value <= y_hi:
        y = py(value)
        parts.append('<line x1="{0}" y1="{1:.1f}" x2="{2}" y2="{1:.1f}" class="metric-chart-grid"/>'.format(left, y, right))
        parts.append('<text x="{}" y="{:.1f}" text-anchor="end" dominant-baseline="middle" class="metric-chart-axis">'
                     '{}</text>'.format(left - 8, y, _escape("{:.4g}".format(value * scale))))
        value += step
    f_step = 10 ** math.floor(math.log10((f_hi - f_lo) / 4.0))
    for factor in (1, 2, 5, 10):
        if (f_hi - f_lo) / (f_step * factor) <= 7:
            f_step *= factor
            break
    freq = math.ceil(f_lo / f_step) * f_step
    while freq <= f_hi:
        parts.append('<text x="{:.1f}" y="{}" text-anchor="middle" class="metric-chart-axis">{}</text>'.format(
            px(freq), bottom + 16, _escape("{:g}".format(round(freq, 6)))))
        freq += f_step
    parts.append('<text x="{:.1f}" y="{}" text-anchor="middle" class="metric-chart-axis">Frequency (MHz)</text>'
                 .format((left + right) / 2, height - 8))
    parts.append('<text x="14" y="{0:.1f}" text-anchor="middle" transform="rotate(-90 14 {0:.1f})" '
                 'class="metric-chart-axis">Positive model flux ({1})</text>'.format((top + bottom) / 2, _escape(unit)))
    parts.append('<polyline points="{}" class="wrnnls-chart-line"/>'.format(
        " ".join("{:.1f},{:.1f}".format(px(p[1]), py(p[2])) for p in points)))
    labels = dict(_WRNNLS_ANCHOR_REASONS)
    for index, freq, flux, channel in points:
        tip = "Channel {}: {:.4g} MHz, {}".format(index, freq, _format_jy_value(flux))
        if channel.get("anchored"):
            tip += "; anchored ({})".format(labels.get(channel["anchored"], channel["anchored"]))
        if channel.get("maxiter"):
            tip += "; stopped at the iteration limit"
        parts.append('<circle cx="{:.1f}" cy="{:.1f}" r="4" class="{}"><title>{}</title></circle>'.format(
            px(freq), py(flux), "wrnnls-chart-anchored" if channel.get("anchored") else "wrnnls-chart-point",
            _escape(tip)))
    x = left
    for css, label in (("wrnnls-chart-point", "free fit"),
                       ("wrnnls-chart-anchored", "anchored to the other channels")):
        parts.append('<circle cx="{}" cy="20" r="4" class="{}"/>'.format(x + 6, css))
        parts.append('<text x="{}" y="24" class="niter-chart-legend">{}</text>'.format(x + 16, _escape(label)))
        x += 40 + 7 * len(label)
    parts.append("</svg></div>")
    return "".join(parts)


def _wrnnls_content(site_dir, run_root, wr):
    """Imaging-page section on WR-NNLS-CLEAN (run facts, warnings, region plots, table, spectrum); None without data."""
    if not wr:
        return None
    state = wr.get("state") or {}
    cycles = wr.get("cycles") or []
    blocks = []

    facts = []
    if isinstance(state.get("start_cycle"), int):
        text = "On since cycle {}".format(state["start_cycle"])
        if isinstance(state.get("trigger_dr"), (int, float)):
            text += ": dynamic range {:,.0f} in the image of cycle {}".format(
                state["trigger_dr"], state["start_cycle"] - 1)
            if isinstance(state.get("min_dr"), (int, float)):
                text += " (threshold {:,.0f})".format(state["min_dr"])
        facts.append(_escape(text))
    sources = wr.get("sources") or []
    ds9region = next((src.get("ds9region") for src in sources if src.get("ds9region")), None)
    if ds9region:
        path = Path(ds9region)
        region_text = "Region from the DS9 file {}".format(
            _link(path, site_dir) if path.is_file() else _escape(path.name))
        region_text += _escape(", {} separate piece{}, limited each cycle to the emission above 5σ in the previous "
                               "image".format(len(sources), "" if len(sources) == 1 else "s"))
    elif sources:
        region_text = _escape(
            "Automatic region: the island{} of {} source{} (connected emission above 1% of the peak, plus 2 "
            "restoring beams, within the clean mask), limited each cycle to the emission above 5σ in the "
            "previous image".format("s" if len(sources) > 1 else "", len(sources),
                                    "" if len(sources) == 1 else "s"))
    else:
        region_text = ""
    if region_text:
        facts.append(region_text)
    region_fits = run_root / _WRNNLS_DIR / "wrnnls_region.fits"
    if region_fits.is_file():
        facts.append("Outer region of the latest cycle: {}".format(_link(region_fits, site_dir)))
    if facts:
        blocks.append('<ul class="wrnnls-facts">{}</ul>'.format("".join("<li>{}</li>".format(f) for f in facts)))
    if sources:
        rows = "".join(
            '<tr><td class="numeric">{}</td><td title="{:.6f}">{}</td><td title="{:.6f}">{}</td>'
            '<td class="numeric">{}</td></tr>'.format(
                index + 1, src["ra"], _escape(_format_sexagesimal(src["ra"], hours=True)),
                src["dec"], _escape(_format_sexagesimal(src["dec"])), _escape(_format_jy_value(src.get("peak"))))
            for index, src in enumerate(sources)
            if isinstance(src.get("ra"), (int, float)) and isinstance(src.get("dec"), (int, float)))
        if rows:
            blocks.append(
                '<details><summary>{} ({})</summary><div class="table-scroll"><table class="data-table"><thead><tr>'
                '<th scope="col" class="numeric">Part</th><th scope="col">RA</th><th scope="col">Dec</th>'
                '<th scope="col" class="numeric">Peak (Jy/beam)</th></tr></thead><tbody>{}</tbody></table></div></details>'.format(
                    "Pieces of the region" if ds9region else "Sources with their own part of the region",
                    len(sources), rows))

    if not cycles:
        blocks.append('<p class="empty">No per-cycle WR-NNLS information was found. It is written by newer '
                      'facetselfcal versions to wrnnls/wrnnls_cycles.json.</p>')
        return "".join(blocks)

    warning_items = []
    for entry in cycles:
        for text in _wrnnls_cycle_warnings(entry):
            warning_items.append("<li>Cycle {}: {}</li>".format(entry["cycle"], _escape(text)))
    if warning_items:
        blocks.append('<div class="notice" role="note"><strong>WR-NNLS fit warnings</strong>'
                      '<ul>{}</ul></div>'.format("".join(warning_items)))

    plotted = [entry for entry in cycles if entry.get("png_path") is not None]
    if plotted:
        newest = plotted[-1]
        blocks.append(
            '<figure class="wrnnls-figure"><a href="{0}" title="Open full-size image"><img src="{0}" alt="{1}" '
            'loading="lazy" decoding="async"></a><figcaption>Cycle {2}: the image, the positive model and the '
            'CLEAN of the data minus the positive model ({3}). Solid: region of this cycle; dashed: the outer '
            'region it was limited from.</figcaption></figure>'.format(
                _escape(_relative_url(newest["png_path"], site_dir)), _escape(newest["png_path"].stem),
                newest["cycle"], _escape("{:.0f}″ across".format(newest["crop_arcsec"]))
                if isinstance(newest.get("crop_arcsec"), (int, float)) else "cropped to the region"))
        if len(plotted) > 1:
            blocks.append('<details><summary>All cycles ({})</summary>{}</details>'.format(
                len(plotted), _blink_controls([entry["png_path"] for entry in plotted], site_dir)))

    rows = []
    for entry in reversed(cycles):
        def beams(key):
            value = entry.get(key)
            return "{:.0f}".format(value) if isinstance(value, (int, float)) else "-"
        region = "-"
        if isinstance(entry.get("region_pixels"), int):
            region = "{:,} / {:,}".format(entry["region_pixels"], entry.get("outer_pixels") or 0)
        flux = entry.get("positive_flux")
        share = "-"
        if isinstance(flux, (int, float)) and isinstance(entry.get("model_flux"), (int, float)) \
                and entry["model_flux"] > 0:
            share = "{:.1f}%".format(100.0 * flux / entry["model_flux"])
        dr = "-"
        if isinstance(entry.get("dr_wrnnls"), (int, float)):
            dr = "{:,.0f}".format(entry["dr_wrnnls"])
            if isinstance(entry.get("dr_coresub"), (int, float)):
                dr += " / {:,.0f}".format(entry["dr_coresub"])
        rows.append(
            '<tr><td>{}</td><td class="numeric">{}</td><td class="numeric">{} / {}</td><td class="numeric">{}</td>'
            '<td class="numeric">{}</td><td class="numeric">{}</td><td class="numeric">{}</td></tr>'.format(
                _escape(str(entry["cycle"]).zfill(3)), _escape(region), beams("region_beams"), beams("outer_beams"),
                _escape(str(entry.get("nparts", "-"))),
                _escape(_format_jy_value(flux) if isinstance(flux, (int, float)) else "-"),
                _escape(share), _escape(dr)))
    blocks.append(
        '<div class="table-scroll"><table class="data-table"><thead><tr>'
        '<th scope="col">Cycle</th><th scope="col" class="numeric">Region pixels (this cycle / outer)</th>'
        '<th scope="col" class="numeric">Region area in beams (this cycle / outer)</th><th scope="col" class="numeric">Parts</th>'
        '<th scope="col" class="numeric">Positive model flux (MFS)</th><th scope="col" class="numeric">Share of the model flux</th>'
        '<th scope="col" class="numeric">Dynamic range (image / CLEAN of data minus positive model)</th>'
        '</tr></thead><tbody>{}</tbody></table></div>'.format("".join(rows)))

    chart = _wrnnls_spectrum_chart(cycles[-1])
    if chart:
        blocks.append('<h3>Positive model spectrum, cycle {}</h3>{}'.format(cycles[-1]["cycle"], chart))
    note = (
        "WR-NNLS-CLEAN fits a non-negative model in a region around the brightest emission and CLEANs the data "
        "minus that model; the model is fitted per output channel. The share of the model flux is the positive "
        "model divided by the complete MFS model (positive model plus CLEAN components). The dynamic range is "
        "peak over rms of the final image and of the image of the CLEAN of the data minus the positive model. "
        "A channel with little sensitivity on the scale of the region, a low weight, or a spectrum that departs "
        "from the neighbouring channels is fitted as a correction to the model interpolated from the other channels."
    )
    return '<p class="section-note">{}</p>{}'.format(_escape(note), "".join(blocks))


def _imaging_page(site_dir, run_root, config, artifacts, logs):
    title = _page_title(config, run_root)
    stack_mode = _stack_enabled(config)
    stack_groups = logs.get("stack_groups", {})
    plots = artifacts.get("all_overview_plots", artifacts["overview_plots"])
    plain_plots = artifacts.get("plain_plots", {})
    zoom_plots = artifacts.get("zoom_plots", {})
    fits_files = artifacts.get("all_fits_files", artifacts["fits_files"])
    stacked_progression = defaultdict(list)
    if stack_mode:
        for path in plots:
            stack_identity = _stack_image_identity(path.name)
            if stack_identity is not None:
                cycle, stack_id = stack_identity
                stacked_progression[stack_id].append((cycle, path))

    stacked_paths = {
        path
        for frames in stacked_progression.values()
        for _, path in frames
    }
    numbered_series = defaultdict(list)
    for path in plots:
        match = re.fullmatch(r"(.+)_([0-9]+)", path.stem)
        if match:
            numbered_series[match.group(1).casefold()].append((int(match.group(2)), path))
    sequence_order = {}
    sequence_paths = set()
    for prefix, frames in numbered_series.items():
        if len(frames) < 2:
            continue
        for frame_number, path in sorted(frames, key=lambda frame: (frame[0], frame[1].name.casefold())):
            sequence_paths.add(path)
            sequence_order[path] = (prefix, frame_number)

    progression = [
        path for path in plots
        if (
            path.name.lower().startswith("im_") or path in sequence_paths
        )
        and path not in stacked_paths
    ]
    progression.sort(key=lambda path: sequence_order.get(path, (path.stem.casefold(), -1)))
    diagnostics = [
        path for path in plots
        if path not in progression and path not in stacked_paths
    ]
    sections = []
    if plots:
        sections.append(_filter_input(".image-entry", "Filter plot names"))
        for stack_id in sorted(
            stacked_progression,
            key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
        ):
            frames = sorted(
                stacked_progression[stack_id],
                key=lambda frame: (int(frame[0]), frame[1].name.casefold()),
            )
            group_paths = [path for _, path in frames]
            stack_label = _stack_group_label(stack_id, stack_groups)
            figures = "".join(
                _figure(
                    path,
                    site_dir,
                    path.stem,
                    detail="{} · Cycle {}".format(stack_label, cycle),
                )
                for cycle, path in frames
            )
            stack_sections = []
            if len(group_paths) > 1:
                stack_sections.append(
                    '<details data-filter-group open><summary>Side-by-side comparison</summary>{}</details>'.format(
                        _compare_controls(group_paths, site_dir, plain_plots)
                    )
                )
                stack_sections.append(
                    '<details data-filter-group open><summary>Multi-frame image blinking</summary>{}</details>'.format(
                        _blink_controls(group_paths, site_dir, plain_plots)
                    )
                )
                stack_sections.extend(_zoom_sections(group_paths, site_dir, zoom_plots, open_blink=False))
            stack_sections.append(
                '<div class="gallery">{}</div>'.format(figures)
            )
            sections.append(
                '<details class="stack-image-group" data-filter-group open>'
                '<summary>{} · Image progression ({})</summary>{}</details>'.format(
                    _escape(stack_label),
                    len(group_paths),
                    "".join(stack_sections),
                )
            )
        if progression:
            figures = "".join(
                _figure(path, site_dir, path.stem, detail="Imaging overview")
                for path in progression
            )
            blink_controls = _blink_controls(progression, site_dir, plain_plots)
            compare_controls = _compare_controls(progression, site_dir, plain_plots)
            sections.append(
                '<details data-filter-group open><summary>Side-by-side cycle comparison</summary>{}</details>'.format(
                    compare_controls
                )
            )
            sections.append(
                '<details data-filter-group open><summary>Multi-frame image blinking</summary>{}</details>'.format(
                    blink_controls
                )
            )
            sections.extend(_zoom_sections(progression, site_dir, zoom_plots))
            sections.append(
                '<details data-filter-group open><summary>Image progression gallery ({})</summary><div class="gallery">{}</div></details>'.format(
                    len(progression), figures
                )
            )
        if diagnostics:
            figures = "".join(
                _figure(path, site_dir, path.stem, detail="Diagnostic plot")
                for path in diagnostics
            )
            sections.append(
                '<details data-filter-group><summary>Other imaging diagnostics ({})</summary><div class="gallery">{}</div></details>'.format(
                    len(diagnostics), figures
                )
            )
    else:
        sections.append('<p class="empty">No PNG previews were found in plots/.</p>')

    product_categories = (
        ("Images", re.compile(r"-image(?:-|\.|$)", re.IGNORECASE)),
        ("Models", re.compile(r"-model(?:-|\.|$)", re.IGNORECASE)),
        ("Residuals", re.compile(r"-residual(?:-|\.|$)", re.IGNORECASE)),
        ("Dirty images", re.compile(r"-dirty(?:-|\.|$)", re.IGNORECASE)),
        ("PSFs", re.compile(r"-psf(?:-|\.|$)", re.IGNORECASE)),
        ("Beams", re.compile(r"-beam(?:-|\.|$)", re.IGNORECASE)),
        ("Mask products", re.compile(r"(?:^|[.-])mask(?:[.-]|$)", re.IGNORECASE)),
    )
    fits_groups = {category: [] for category, _ in product_categories}
    fits_groups["Other FITS products"] = []
    fits_cycles = set()

    for path in fits_files:
        stack_identity = (
            _stack_image_identity(path.name) if stack_mode else None
        )
        if stack_identity is not None:
            fits_cycles.add(stack_identity[0])
        else:
            cm = re.search(r"_(\d{3,})(?:-|\.|$)", path.name)
            if cm:
                fits_cycles.add(cm.group(1))
        for category, pattern in product_categories:
            if pattern.search(path.name):
                fits_groups[category].append(path)
                break
        else:
            fits_groups["Other FITS products"].append(path)

    fit_sections = []
    if fits_files:
        fit_sections.append(_filter_input(".fits-entry", "Filter FITS filenames"))

        # Cycle filter pills for FITS products
        if fits_cycles:
            pills = ['<div class="pill-group" data-pill-group data-pill-target=".fits-entry">']
            pills.append('<span class="pill-label">Filter by Cycle:</span>')
            pills.append('<button type="button" class="pill-btn active" data-filter-value="all">All cycles</button>')
            for cy in sorted(fits_cycles):
                pills.append('<button type="button" class="pill-btn" data-filter-value="cycle-{}">Cycle {}</button>'.format(cy, cy))
            pills.append('</div>')
            fit_sections.append("".join(pills))

        category_order = [category for category, _ in product_categories]
        category_order.append("Other FITS products")
        for category in category_order:
            paths = fits_groups.get(category, [])
            if not paths:
                continue
            if stack_mode:
                paths_by_stack = defaultdict(list)
                ungrouped_paths = []
                for path in paths:
                    stack_identity = _stack_image_identity(path.name)
                    if stack_identity is None:
                        ungrouped_paths.append(path)
                    else:
                        paths_by_stack[stack_identity[1]].append(path)

                stack_sections = []
                for stack_id in sorted(
                    paths_by_stack,
                    key=lambda value: (
                        (0, int(value)) if value.isdigit() else (1, value)
                    ),
                ):
                    stack_label = _stack_group_label(stack_id, stack_groups)
                    entries = []
                    for path in paths_by_stack[stack_id]:
                        cycle = _stack_image_identity(path.name)[0]
                        cy_tag = "cycle-{}".format(cycle)
                        search_val = "{} {} {}".format(
                            path.name, cy_tag, stack_label
                        )
                        entries.append(
                            '<li class="fits-entry" data-search="{}" data-filter-values="{}">{}'
                            '<span class="file-size">{}</span></li>'.format(
                                _escape(search_val),
                                _escape(cy_tag),
                                _link(path, site_dir),
                                _escape(_artifact_size(path)),
                            )
                        )
                    stack_sections.append(
                        '<details class="fits-stack-group">'
                        '<summary>{} ({})</summary>'
                        '<ul class="file-list">{}</ul></details>'.format(
                            _escape(stack_label),
                            len(entries),
                            "".join(entries),
                        )
                    )

                if ungrouped_paths:
                    entries = []
                    for path in ungrouped_paths:
                        cycle_match = re.search(
                            r"_(\d{3,})(?:-|\.|$)", path.name
                        )
                        cycle = cycle_match.group(1) if cycle_match else None
                        cy_tag = "cycle-{}".format(cycle) if cycle else ""
                        search_val = "{} {}".format(path.name, cy_tag).strip()
                        entries.append(
                            '<li class="fits-entry" data-search="{}" data-filter-values="{}">{}'
                            '<span class="file-size">{}</span></li>'.format(
                                _escape(search_val),
                                _escape(cy_tag),
                                _link(path, site_dir),
                                _escape(_artifact_size(path)),
                            )
                        )
                    stack_sections.append(
                        '<ul class="file-list">{}</ul>'.format("".join(entries))
                    )
                fit_sections.append(
                    '<details data-filter-group{}><summary>{} ({})</summary>{}</details>'.format(
                        " open" if not fit_sections else "",
                        _escape(category),
                        len(paths),
                        "".join(stack_sections),
                    )
                )
            else:
                entries = []
                for path in paths:
                    cm = re.search(r"_(\d{3,})(?:-|\.|$)", path.name)
                    cy_tag = "cycle-{}".format(cm.group(1)) if cm else ""
                    search_val = "{} {}".format(path.name, cy_tag).strip()
                    entries.append(
                        '<li class="fits-entry" data-search="{}" data-filter-values="{}">{}<span class="file-size">{}</span></li>'.format(
                            _escape(search_val),
                            _escape(cy_tag),
                            _link(path, site_dir),
                            _escape(_artifact_size(path)),
                        )
                    )
                fit_sections.append(
                    '<details data-filter-group{}><summary>{} ({})</summary><ul class="file-list">{}</ul></details>'.format(
                        " open" if not fit_sections else "",
                        _escape(category),
                        len(paths),
                        "".join(entries),
                    )
                )
    else:
        fit_sections.append('<p class="empty">No FITS products were found in fits_images/.</p>')

    page_intro = (
        "PNG previews open locally at full size. FITS files are linked as products; "
        "use an astronomy FITS viewer to inspect their pixel data."
    )
    if stack_mode:
        page_intro += (
            " Stacked-run previews and image-statistics charts are grouped by "
            "imaging group; comparisons stay within each group."
        )
    depth_content = _deconvolution_depth_content(run_root, site_dir)
    wrnnls_content = _wrnnls_content(site_dir, run_root, logs.get("wrnnls"))
    stripes_content = _stripes_content(run_root)
    difference_content = _cycle_differences_content(site_dir, artifacts, stack_groups)
    body = (
        '<p class="page-intro">{}</p>\n'.format(_escape(page_intro))
        + _section("Image Progression & Comparisons", "".join(sections)) + "\n"
        + (_section("Cycle differences", difference_content, section_id="cycle-differences") + "\n"
           if difference_content else "")
        + _section(
            "Image Statistics & Trends",
            _image_metrics_content(logs.get("image_metrics", [])),
            "Maximum/minimum image values and RMS noise parsed from selfcal.log.",
        ) + "\n"
        + (_section("Horizontal stripes", stripes_content, section_id="stripes") + "\n"
           if stripes_content else "")
        + (_section("WR-NNLS-CLEAN", wrnnls_content, section_id="wrnnls") + "\n"
           if wrnnls_content else "")
        + (_section("Deconvolution depth (niter)", depth_content, section_id="deconvolution-depth") + "\n"
           if depth_content else "")
        + _section("FITS products", "".join(fit_sections), "{} files found.".format(len(fits_files)))
    )
    _write_page(
        site_dir / "imaging.html",
        title,
        "imaging.html",
        body,
        subtitle="Imaging & FITS products / {}".format(run_root.name),
        optional_pages=_optional_pages(config),
    )


def _cycle_sort_key(value):
    if value.isdigit():
        return (0, int(value))
    return (1, value)


_POLARIZATION_PRODUCTS = {"XX", "YY", "XY", "YX", "RR", "LL", "RL", "LR", "Q", "U", "V"}


def _plot_direction_index(name):
    """Return the direction index encoded in a solution plot file name.

    Merged DDE plots use ``dirDirNN`` and per-solve plots use
    ``dir[MODEL_DATA_DDN]``; both refer to the same direction index.
    """
    match = re.search(r"MODEL_DATA_DD(\d+)", name, re.IGNORECASE)
    if match is None:
        match = re.search(r"(?:dir|dil)(\d+)", name, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _solution_series_key(name):
    """Name of a solution plot without its selfcal cycle: plots with the same key show the same solutions.

    The solve against a starting sky model (``skyselfcalcycleNNN``) belongs to the series of the solves
    against the selfcal models (``selfcalcycleNNN``).
    """
    return re.sub(r"(?:sky)?selfcalcycle\d+", "selfcalcycle*", name, flags=re.IGNORECASE)


def _is_sky_solve_plot(name):
    """True for a plot of a solve against a starting sky model (``skyselfcalcycleNNN``)."""
    return re.search(r"skyselfcalcycle\d+", name, re.IGNORECASE) is not None


def _solution_series(entries):
    """Group ``(path, cycle)`` solution plots that differ only in their selfcal cycle.

    Returns a dict ``key -> [(cycle, sky, path), ...]`` of the series with at least two plots, ordered
    by solution type, direction and name. ``sky`` marks the solve against a starting sky model, which
    comes before the solve against the selfcal model of the same cycle.
    """
    series = defaultdict(dict)
    for path, cycle in entries:
        if cycle == "other":
            continue
        series[_solution_series_key(path.name)][(cycle, not _is_sky_solve_plot(path.name))] = path
    result = {}
    for key in sorted(
        series,
        key=lambda k: (
            k.split("_selfcalcycle", 1)[0].lower(),
            _plot_direction_index(k) if _plot_direction_index(k) is not None else -1,
            k.lower(),
        ),
    ):
        if len(series[key]) >= 2:
            result[key] = [
                (cycle, not selfcal, path)
                for (cycle, selfcal), path in sorted(
                    series[key].items(), key=lambda item: (_cycle_sort_key(item[0][0]), item[0][1])
                )
            ]
    return result


def _series_count_label(items):
    """Number of solves of a solution series, e.g. ``sky model + 2 cycles``."""
    sky = sum(1 for _, is_sky, _ in items if is_sky)
    selfcal = len(items) - sky
    if not sky or not selfcal:
        return "{} cycles".format(len(items))
    return "{} + {} cycle{}".format(
        "sky model" if sky == 1 else "{} sky-model solves".format(sky), selfcal, "" if selfcal == 1 else "s"
    )


_SERIES_QUANTITIES = (("poldiff", "phase XX-YY"), ("phase", "phase"), ("amp", "amplitude"))
# treeMF parameter plots (plot_treemf.py): kind -> tab label and caption
_TREEMF_PLOT_KINDS = (("overview", "Overview"), ("tec", "TEC"), ("rm", "Rotation measure"),
                      ("offset", "Phase offset"), ("delay", "Delay"))
_TREEMF_PLOT_CAPTIONS = {"overview": "all stations", "tec": "TEC per station",
                         "rm": "rotation measure per station", "offset": "phase offset per station",
                         "delay": "delay per station"}


def _series_label(key):
    """Option label of a solution series: plot quantity, direction, polarisation and plot axis."""
    rest = re.sub(r"\.png$", "", key.partition("_selfcalcycle*")[2], flags=re.IGNORECASE)
    if not rest:
        return Path(key).stem.replace("_selfcalcycle*", "")
    treemf = re.match(r"(?:_dirDir(\d+))?_(overview|tec|rm|offset|delay)_nolosoto$", rest, re.IGNORECASE)
    if treemf and key.lower().startswith("treemf"):
        label = _TREEMF_PLOT_CAPTIONS[treemf.group(2).lower()]
        return label if treemf.group(1) is None else "{} \u00b7 Dir{:02d}".format(label, int(treemf.group(1)))
    parts = []
    for prefix, quantity in _SERIES_QUANTITIES:
        if rest.lower().startswith(prefix):
            parts.append(quantity)
            rest = rest[len(prefix):]
            break
    if rest.lower().startswith("fl"):
        parts.append("after flagging")
        rest = rest[2:]
    axis = re.match(r"(freq|time)([0-9.]+)_", rest, re.IGNORECASE)
    if axis:
        value = float(axis.group(2))
        parts.append(
            "at {:.4g} MHz".format(value / 1e6) if axis.group(1).lower() == "freq" else "at time {:.0f} s".format(value)
        )
        rest = rest[axis.end():]
    direction = _plot_direction_index(rest)
    if direction is not None:
        parts.append("Dir{:02d}".format(direction))
    polarization = re.search(r"_pol([A-Za-z0-9]+)$", rest)
    if polarization:
        label = polarization.group(1)
        parts.append("Stokes I" if label.upper() == "I" else "pol{}".format(label))
    return " \u00b7 ".join(parts) if parts else rest


def _series_blink_page(site_dir, title, dataset_name, dataset_slug, series, optional_pages=()):
    """Write a page to blink each solution plot series over the selfcal cycles; return its path."""
    calibration_dir = site_dir / "calibration"
    page_path = calibration_dir / "{}-blink.html".format(dataset_slug)
    series_frames = {}
    groups = defaultdict(list)
    for key, items in series.items():
        series_frames[key] = [
            [_series_cycle_label(cycle, sky), _relative_url(path, calibration_dir)] for cycle, sky, path in items
        ]
        groups[key.split("_selfcalcycle", 1)[0]].append(key)
    first_key = next(iter(series))
    first = series_frames[first_key]
    options = "".join(
        '<optgroup label="{}">{}</optgroup>'.format(
            _escape(soltype),
            "".join(
                '<option value="{}"{}>{} ({})</option>'.format(
                    _escape(key), " selected" if key == first_key else "",
                    _escape(_series_label(key)), _escape(_series_count_label(series[key])),
                )
                for key in keys
            ),
        )
        for soltype, keys in groups.items()
    )
    tool = (
        '<div class="blink-tool" data-blink-tool data-blink-images="[]" data-blink-series="{series}" '
        'data-blink-series-hash>'
        '<div class="blink-controls">'
        '<label class="blink-series">Solutions<select data-blink-series-select>{options}</select></label>'
        '<label class="blink-rate">Blink interval'
        '<span><input type="range" min="100" max="2000" step="100" value="700" '
        'data-blink-interval aria-label="Blink interval in milliseconds">'
        '<output data-blink-interval-output>700 ms</output></span></label>'
        '<button type="button" data-blink-toggle aria-pressed="false">Start blinking</button>'
        '<div class="blink-frame"><span>Cycle (drag, or use the arrow keys)</span><span>'
        '<button type="button" class="blink-step" data-blink-step="-1" aria-label="Previous cycle">&lsaquo;</button>'
        '<input type="range" min="0" max="{nmax}" step="1" value="0" data-blink-frame aria-label="Cycle">'
        '<button type="button" class="blink-step" data-blink-step="1" aria-label="Next cycle">&rsaquo;</button>'
        '<output data-blink-frame-output>1 / {n}</output></span></div>'
        '</div>'
        '<figure class="blink-preview"><div class="blink-viewport">'
        '<a href="{src}" title="Open full-size image" data-blink-link><img data-blink-image src="{src}" alt=""></a></div>'
        '<figcaption><code data-blink-caption></code></figcaption></figure>'
        '</div>'
    ).format(
        series=_escape(json.dumps(series_frames, separators=(",", ":"))),
        options=options,
        nmax=len(first) - 1,
        n=len(first),
        src=_escape(first[0][1]),
    )
    body = (
        '<p class="page-intro"><a href="../calibration.html">&larr; Back to Calibration solutions</a> / {} / '
        'Blink over cycles. {} solution plots appear in at least two solves with the same solution '
        'type, plot type and direction; choose one and blink it to see how the solutions change from cycle '
        'to cycle (the plot axes are set per plot, so check the colour or y scale). A solve against a '
        'starting sky model is the first frame of its series, before the solves against the selfcal '
        'models. A plot can be preselected '
        'with the &ldquo;blink cycles&rdquo; link under it in the cycle galleries.</p>'.format(
            _escape(dataset_name), len(series)
        )
        + tool
    )
    _write_page(
        page_path,
        title,
        "calibration.html",
        body,
        nested=True,
        subtitle="Calibration solutions / {} / Blink over cycles".format(dataset_name),
        optional_pages=optional_pages,
    )
    return page_path


def _series_cycle_label(cycle, sky=False):
    """Frame label of a solve in the series blink tool."""
    label = "Cycle {}".format(int(cycle)) if str(cycle).isdigit() else str(cycle)
    return label + " (sky model)" if sky else label


def _plot_page(
    site_dir,
    run_root,
    title,
    dataset_name,
    dataset_slug,
    heading,
    entries,
    optional_pages=(),
    default_sort="soltype",
    blink_page=None,
    blink_keys=frozenset(),
):
    """Write a page with solution plots that can be filtered and reordered.

    ``entries`` is a list of ``(path, cycle)`` pairs. The plots can be ordered
    by self-calibration cycle, by direction (for --DDE solves) or by solution
    type; the order and a filter can be preselected with a URL fragment such as
    ``#sort=cycle&filter=dir-03``. Plots in ``blink_keys`` (see _solution_series_key) get a
    link to the series on the blink page ``blink_page``.
    """
    calibration_dir = site_dir / "calibration"
    page_path = calibration_dir / "{}.html".format(dataset_slug)
    figures = []
    has_phase = False
    has_amp = False
    has_pol = False
    directions = set()
    cycles = set()
    soltypes = set()

    for path, cycle in entries:
        name = path.name
        tags = []
        lower = name.lower()
        filter_values = []
        cycle_title = "Cycle {}".format(cycle) if cycle != "other" else "Other plots"
        if "amp" in lower:
            tags.append("amplitude")
            filter_values.append("amplitude")
            has_amp = True
        if "phase" in lower:
            tags.append("phase")
            filter_values.append("phase")
            has_phase = True
        polarization = re.search(r"pol([a-z0-9]+)", name, re.IGNORECASE)
        # "_polI" marks Stokes I solutions (e.g. merged DDE plots); only
        # correlation-specific or polarization solution plots count here.
        if (
            "poldiff" in lower
            or re.search(r"fulljones|rotation|leakage", lower)
            or (
                polarization
                and polarization.group(1).upper() in _POLARIZATION_PRODUCTS
            )
        ):
            tags.append("polarization")
            filter_values.append("polarization")
            has_pol = True
        direction = _plot_direction_index(name)
        if direction is not None:
            tags.append("direction {:02d}".format(direction))
            filter_values.append("dir-{:02d}".format(direction))
            directions.add(direction)
        if polarization:
            label = polarization.group(1)
            tags.append("Stokes I" if label.upper() == "I" else "pol-{}".format(label))
        soltype_match = re.match(r"(.+?)_(?:sky)?selfcalcycle\d+", name, re.IGNORECASE)
        soltype = soltype_match.group(1) if soltype_match else path.stem
        cycles.add(cycle)
        soltypes.add(soltype)
        detail = " / ".join([cycle_title] + tags)
        figure = _figure(
            path,
            calibration_dir,
            name,
            detail=detail,
            extra_search="{} {} {}".format(dataset_name, cycle_title, " ".join(tags)),
            item_class="plot-item",
        )
        series_key = _solution_series_key(name)
        if blink_page is not None and series_key in blink_keys:
            figure = figure.replace(
                "</figcaption>",
                '<a class="blink-link" href="{}#series={}">blink cycles</a></figcaption>'.format(
                    _escape(blink_page), _escape(quote(series_key, safe=""))
                ),
                1,
            )
        figure = figure.replace(
            'data-filter-values="{}"'.format(
                _escape("{} {} {}".format(dataset_name, cycle_title, " ".join(tags)))
            ),
            'data-filter-values="{}" data-sort-cycle="{}" data-sort-direction="{}" '
            'data-sort-soltype="{}" data-sort-name="{}"'.format(
                _escape(" ".join(filter_values)),
                _escape(cycle),
                "" if direction is None else "{:02d}".format(direction),
                _escape(soltype),
                _escape(lower),
            ),
            1,
        )
        figures.append(figure)

    # Filter pills for plot types and directions
    pills = ['<div class="pill-group" data-pill-group data-pill-target=".plot-item">']
    pills.append('<span class="pill-label">Show:</span>')
    pills.append('<button type="button" class="pill-btn active" data-filter-value="all">All plots ({})</button>'.format(len(entries)))
    if has_phase:
        pills.append('<button type="button" class="pill-btn" data-filter-value="phase">Phase</button>')
    if has_amp:
        pills.append('<button type="button" class="pill-btn" data-filter-value="amplitude">Amplitude</button>')
    if has_pol:
        pills.append('<button type="button" class="pill-btn" data-filter-value="polarization">Polarization</button>')
    for direction in sorted(directions):
        pills.append(
            '<button type="button" class="pill-btn" data-filter-value="dir-{0:02d}">Dir{0:02d}</button>'.format(direction)
        )
    pills.append('</div>')

    sort_options = []
    if len(cycles) > 1:
        sort_options.append(("cycle", "Cycle"))
    if directions:
        sort_options.append(("direction", "Direction"))
    if len(soltypes) > 1 or not sort_options:
        sort_options.append(("soltype", "Solution type"))
    if default_sort not in {key for key, _ in sort_options}:
        default_sort = sort_options[0][0]
    sort_controls = (
        '<div class="pill-group" data-sort-controls="#solution-plot-gallery" data-sort-default="{}">'
        '<span class="pill-label">Order by:</span>{}</div>'
    ).format(
        default_sort,
        "".join(
            '<button type="button" class="pill-btn{}" data-sort-key="{}">{}</button>'.format(
                " active" if key == default_sort else "", key, label
            )
            for key, label in sort_options
        ),
    )

    body = (
        '<p class="page-intro"><a href="../calibration.html">&larr; Back to Calibration solutions</a> / {} / {}. '
        'This page contains {} plots and loads thumbnails lazily.</p>'.format(
            _escape(dataset_name), _escape(heading), len(entries)
        )
        + sort_controls
        + "".join(pills)
        + _filter_input(".plot-item", "Search plot filenames")
        + '<div class="gallery" id="solution-plot-gallery">{}</div>'.format("".join(figures))
    )
    _write_page(
        page_path,
        title,
        "calibration.html",
        body,
        nested=True,
        subtitle="Calibration plots / {} / {}".format(dataset_name, heading),
        optional_pages=optional_pages,
    )
    return page_path


def _closure_chi2_section(run_root, ms_inputs):
    """Closure-phase and closure-amplitude chi^2 per cycle and MS (closure_chi2/*.json), or '' when absent."""
    results = defaultdict(dict)
    for path in sorted((run_root / "closure_chi2").glob("closurechi2_selfcalcycle*_*.json")):
        match = re.match(r"closurechi2_selfcalcycle(\d+)_(.+)\.json$", path.name)
        if not match:
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        label = _configured_ms_label(match.group(2), ms_inputs)
        results[label][int(match.group(1))] = (
            (data.get("closure_phase") or {}).get("chi2_per_n"),
            (data.get("closure_amplitude") or {}).get("chi2_per_n"),
        )
    if not results:
        return ""
    cycles = sorted({cycle for per_ms in results.values() for cycle in per_ms})

    def fmt(value):
        return "-" if value is None else "{:.3g}".format(value)

    rows = []
    for label in sorted(results):
        per_ms = results[label]
        phase_values = [per_ms[c][0] for c in cycles if c in per_ms and per_ms[c][0] is not None]
        best = min(phase_values) if phase_values else None
        cells = []
        for cycle in cycles:
            if cycle not in per_ms:
                cells.append('<td class="muted">-</td>')
                continue
            phase, amplitude = per_ms[cycle]
            text = "{} / {}".format(fmt(phase), fmt(amplitude))
            if best is not None and phase == best and len(phase_values) > 1:
                text = "<strong>{}</strong>".format(text)
            cells.append('<td title="closure phase / closure amplitude chi^2/N">{}</td>'.format(text))
        change = "-"
        if len(phase_values) > 1 and phase_values[0]:
            change = "{:+.1f}%".format(100.0 * (phase_values[-1] / phase_values[0] - 1.0))
        rows.append(
            '<tr><th scope="row"><code>{}</code></th>{}<td>{}</td></tr>'.format(
                _escape(label), "".join(cells), _escape(change)
            )
        )
    header = "".join('<th scope="col">Cycle {}</th>'.format(_escape(c)) for c in cycles)
    explanation = (
        "<p>Each cell gives the closure-phase / closure-amplitude &chi;<sup>2</sup>/N of the sky model of that "
        "cycle against the data, from the first solve of the cycle; the lowest closure-phase value per "
        "measurement set is in bold, the last column is its change from the first to the last cycle.</p>"
        "<p><strong>Why this measure:</strong> the solve minimises &Sigma; w |d &minus; g<sub>p</sub> "
        "g<sub>q</sub><sup>*</sup> m|<sup>2</sup>. That &chi;<sup>2</sup> also goes down when the gains absorb "
        "errors of the model (missing emission, deconvolution artefacts), so it can improve without the model "
        "getting better. Antenna-based gains cancel in closure phases (triangles of baselines) and closure "
        "amplitudes (quadrangles), so the closure &chi;<sup>2</sup> does not depend on the gains: it only goes "
        "down when the model itself fits the data better, and gains that hide model errors do not lower it.</p>"
        "<p>About 1 means the model fits to within the noise (for correctly scaled weights). The values depend "
        "on the weights and the averaging, so compare cycles of the same run. Baseline-based errors, and for "
        "direction-dependent solves the differences between the direction-dependent gains, also raise it.</p>"
    )
    return _section(
        "Closure χ²",
        explanation
        + '<div class="table-scroll"><table class="data-table"><thead><tr><th scope="col">Measurement set</th>'
        + header + '<th scope="col">Change</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>",
        "A convergence measure of the model that the gains cannot change.",
        section_id="closure-chi2",
    )


def _polalign_angle_text(arcsec):
    """An angle given in arcsec, in the unit that keeps it readable."""
    if arcsec < 120.0:
        return "{:.1f}″".format(arcsec)
    if arcsec < 7200.0:
        return "{:.1f}′".format(arcsec / 60.0)
    return "{:.2f}°".format(arcsec / 3600.0)


def _short_labels(names):
    """The part of the names that differs (common start and end removed at '_' or '.'), or the names."""
    if len(names) < 2 or len(set(names)) < len(names):
        return list(names)
    prefix = os.path.commonprefix(names)
    suffix = os.path.commonprefix([name[::-1] for name in names])[::-1]
    cut = max(prefix.rfind("_"), prefix.rfind(".")) + 1
    end = min(i for i in (suffix.find("_"), suffix.find("."), len(suffix)) if i >= 0)
    labels = [name[cut:len(name) - (len(suffix) - end)] for name in names]
    return labels if all(labels) and len(set(labels)) == len(labels) else list(names)


def _polalign_settings_html(settings, cycle, ms_inputs, nintervals=None, track=None):
    """
    How the polalign step of a cycle ran (the 'settings' of polalign/polalign_selfcalcycleNNN.json, written
    by facetselfcal/main.py polalign_solve): a row of chips with the main choices, then two panels, the
    Q/U model (data, image, channels, deconvolution, model area) and the solve with the absolute frame.
    nintervals is {MS: number of RM solution intervals}; track is {MS: (number of bridged intervals,
    fallback to one RM)} for the MSs with a time-resolved fit. '' when the summary has no settings.
    """
    if not isinstance(settings, dict) or not settings:
        return ""

    def label(name):
        return _configured_ms_label(name, ms_inputs)

    # short names (what differs between the MSs), the full name on hover
    known = sorted(set(settings.get("imaged_ms") or []) | set(settings.get("solint") or {})
                   | set(settings.get("predict_channels") or {})
                   | ({settings["reference"]} if settings.get("reference") not in (None, "mean") else set()))
    short = dict(zip(known, _short_labels([label(name) for name in known])))

    def ms_code(name):
        return '<code title="{}">{}</code>'.format(_escape(label(name)), _escape(short.get(name, label(name))))

    def ms_list(names):
        return '<span class="pa-ms">{}</span>'.format("".join(ms_code(name) for name in names))

    def sub(text):
        return '<span class="pa-sub">{}</span>'.format(text)

    def mhz_range(pair):
        return "{:.1f}–{:.1f} MHz".format(pair[0], pair[1]) if pair and len(pair) == 2 else "-"

    def uv_text(value):
        if isinstance(value, list):
            return " / ".join(uv_text(v) for v in value)
        return "-" if value is None else "{:g}".format(value)

    reference = settings.get("reference") or "mean"
    ngroups = settings.get("n_groups")
    imsize = settings.get("imsize")
    pixel = settings.get("pixelscale_arcsec")
    nout = settings.get("channels_out")

    chips = []
    if ngroups is not None:
        chips.append("{} observation{}".format(ngroups, "" if ngroups == 1 else "s"))
    chips.append("frame: mean of the groups" if reference == "mean"
                 else "frame: " + short.get(reference, label(reference)))
    if imsize and pixel:
        chips.append("{0} × {0} px at {1:g}″".format(imsize, pixel))
    if nout:
        chips.append("{} model channel{}".format(nout, "" if nout == 1 else "s"))
    if settings.get("rmmax") is not None:
        chips.append("RM search ±{:g} rad/m²".format(settings["rmmax"]))

    # Q/U model
    model = []
    imaged = settings.get("imaged_ms") or []
    if settings.get("first_cycle"):
        source = ("the observation of the reference" if reference != "mean"
                  else "the first observation") + " (first polalign cycle)"
    else:
        source = "all measurement sets, with the alignment of the previous cycle applied"
    model.append(("Imaged from", ms_list(imaged) + sub(_escape(source + ", column " + str(settings.get("datacolumn") or "-")))))
    if imsize and pixel:
        model.append(("Image", "{0} × {0} pixels at {1:g}″".format(imsize, pixel) + sub(_escape(
            "{} across; {}".format(_polalign_angle_text(imsize * pixel),
                                   "--polalign-imsize" if settings.get("imsize_option")
                                   else "sized to the model area")))))
    if nout:
        width = settings.get("channel_width_mhz") or []
        how = ("--polalign-channelsout {}".format(settings["channelsout_option"])
               if settings.get("channelsout_option") else
               "equal steps in λ², set by --polalign-phimax {:g} rad/m²".format(settings.get("phimax") or 0))
        detail = "{} across {}".format(how, mhz_range(settings.get("band_mhz")))
        text = "{} channel{}".format(nout, "" if nout == 1 else "s")
        if len(width) == 2:
            text += ", {:.2f}–{:.2f} MHz wide".format(width[0], width[1])
        counts = []
        if settings.get("imaged_channels") is not None and settings["imaged_channels"] != nout:
            counts.append("imaged {} of them".format(settings["imaged_channels"]))
        per_ms = settings.get("predict_channels") or {}
        if per_ms:
            counts.append("predicted per MS: " + " · ".join(
                "{} {}".format(short.get(name, label(name)), count) for name, count in sorted(per_ms.items())))
        model.append(("Channels", _escape(text) + sub(_escape(detail))
                      + (sub(_escape("; ".join(counts))) if counts else "")))
    deconv = ["multi-scale" + (" (up to {} scales)".format(settings["multiscale_maxscales"])
                               if settings.get("multiscale_maxscales") else "")
              if settings.get("multiscale") else "single scale"]
    if settings.get("rm_deconvolution"):
        deconv.append("RM deconvolution")
    extra = []
    if settings.get("niter") is not None:
        extra.append("niter {}".format(settings["niter"]))
    if settings.get("robust") is not None:
        extra.append("robust {}".format(uv_text(settings["robust"])))
    if settings.get("uvmin_lambda") is not None or settings.get("uvmax_lambda") is not None:
        extra.append("uv {}–{} λ".format(uv_text(settings.get("uvmin_lambda")),
                                         uv_text(settings.get("uvmax_lambda")) if settings.get("uvmax_lambda")
                                         is not None else "∞"))
    model.append(("Deconvolution", _escape(", ".join(deconv)) + sub(_escape(", ".join(extra)))))
    area = []
    if settings.get("radius_deg") is not None:
        area.append("within {}".format(_polalign_angle_text(3600.0 * settings["radius_deg"])))
    if settings.get("region"):
        area.append("in " + os.path.basename(str(settings["region"])))
    area_detail = ""
    if settings.get("radius_deg") is not None and settings.get("hpbw_deg"):
        area_detail = "{:.2f} × the primary-beam HPBW ({}); sources further out are left out".format(
            settings["radius_deg"] / settings["hpbw_deg"], _polalign_angle_text(3600.0 * settings["hpbw_deg"]))
    kept = settings.get("kept_fraction")
    meter = ""
    if kept is not None:
        meter = '<span class="pa-meter" title="{0:.1f}% of the pixels"><span style="width:{1:.1f}%"></span></span>'.format(
            100.0 * kept, max(min(100.0 * kept, 100.0), 0.0))
        area_detail = ("{:.1f}% of the image pixels kept".format(100.0 * kept)
                       + ("; " + area_detail if area_detail else ""))
    model.append(("Model area", meter + _escape(" and ".join(area) or "the whole image") + sub(_escape(area_detail))))

    # solve and frame
    solve = []
    solints = settings.get("solint") or {}
    counts = nintervals or {}
    if solints:
        values = sorted(set(solints.values()))
        if len(values) == 1:
            text = values[0]
            n = sorted(set(counts.values()))
            if n:
                many = "{}–{}".format(n[0], n[-1]) if len(n) > 1 else str(n[0])
                text += ", {} interval{} per measurement set".format(many, "" if n == [1] else "s")
            solve.append(("RM interval", _escape(text)))
        else:
            solve.append(("RM interval", "<br>".join(
                "{} {}".format(ms_code(name), _escape(value)) for name, value in sorted(solints.items()))))
    nchans = sorted(set((settings.get("nchan") or {}).values()))
    if nchans:
        solve.append(("Channels per cell", _escape(" / ".join(nchans))
                      + sub("frequency averaging of the PolAlign solve (--nchan-list)")))
    solve_uvmin = settings.get("solve_uvmin_lambda")
    if solve_uvmin is not None or settings.get("solve_uvmax_lambda") is not None:
        mins = sorted(set(v for v in (solve_uvmin or {}).values() if v is not None)) \
            if isinstance(solve_uvmin, dict) else [solve_uvmin]
        uvmax = settings.get("solve_uvmax_lambda")
        solve.append(("uv range", _escape("{}–{} λ".format(
            " / ".join(uv_text(v) for v in mins) or "0", "∞" if uvmax is None else uv_text(uvmax)))
            + sub("the uv cut of the solves (--uvmin, --uvmax)")))
    if settings.get("fit_band_mhz"):
        solve.append(("Fitted band", _escape(mhz_range(settings["fit_band_mhz"]))
                      + sub("the band of the imaged data; outside it the model would be extrapolated")))
    if settings.get("rmmax") is not None:
        solve.append(("RM search", "±{:g} rad/m²".format(settings["rmmax"]) + sub("--polalign-rmmax")))
    if settings.get("rmrate") is not None:
        if not settings["rmrate"]:
            text, detail = "each interval on its own", "--polalign-rmrate 0"
        else:
            text = "random walk, {:g} rad/m² per hour".format(settings["rmrate"])
            detail = "--polalign-rmrate; only with more than one RM interval per observation"
            if track:
                bridged = sum(n for n, _ in track.values())
                fallback = sorted(name for name, (_, fb) in track.items() if fb)
                detail = "--polalign-rmrate; {} interval{} left out and bridged".format(
                    bridged, "" if bridged == 1 else "s")
                if fallback:
                    detail += "; one RM for " + ", ".join(short.get(n, label(n)) for n in fallback)
        solve.append(("RM track", _escape(text) + sub(_escape(detail))))
    psi0 = settings.get("psi0_solint")
    solve.append(("Δψ<sub>0</sub> interval", _escape(psi0 if psi0 else "one per observation")
                  + sub("--polalign-psi0-solint")))
    groups_option = settings.get("groups_option") or "auto"
    solve.append(("Observations", _escape("{} group{}".format(ngroups, "" if ngroups == 1 else "s")
                                          if ngroups is not None else "-")
                  + sub(_escape("--polalign-groups " + groups_option + (
                      ": same observation in the OBSERVATION table" if groups_option == "auto" else "")))))
    solve.append(("Absolute frame", (_escape("weighted mean of the groups set to zero") if reference == "mean"
                                     else ms_code(reference)
                                     + sub("its group set to zero"))
                  + ("" if reference != "mean" else sub("--polalign-reference mean"))))

    def panel(title, rows, note=""):
        return ('<section class="pa-panel"><h4 class="tmf-heading">{}<span>{}</span></h4><dl class="tmf-settings">{}'
                "</dl></section>").format(title, _escape(note), "".join(
                    "<div><dt>{}</dt><dd>{}</dd></div>".format(name, value) for name, value in rows))

    return ('<div class="pa-settings"><h4 class="pol-subheading">Settings of cycle {}</h4>'
            '<div class="pa-chips">{}</div><div class="pa-panels">{}{}</div></div>').format(
        cycle, "".join('<span class="chip">{}</span>'.format(_escape(c)) for c in chips),
        panel("Q/U model", model, "imaged, masked and predicted into every MS"),
        panel("Solve and frame", solve, "PolAlign step per MS, joint fit per group"))


def _polalign_section(run_root, site_dir, ms_inputs):
    """Polarisation-angle and Faraday-rotation alignment (soltype polalign): the solutions of the latest
    cycle per MS with their change from the previous cycle, the earlier cycles (collapsed) and the
    diagnostic plots of the latest cycle (polalign/polalign_selfcalcycleNNN.json), or '' when absent."""
    results = {}
    for path in sorted((run_root / "polalign").glob("polalign_selfcalcycle*.json")):
        match = re.match(r"polalign_selfcalcycle(\d+)\.json$", path.name)
        if not match:
            continue
        try:
            results[int(match.group(1))] = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
    if not results:
        return ""

    def num(value, fmt):
        return "-" if value is None else fmt.format(value)

    def excess(scale):
        """Error scale (sqrt of the reduced chi^2, at least 1) as the scatter above the noise in percent."""
        return "-" if scale is None else "{:.0f}%".format(100.0 * max(scale - 1.0, 0.0))

    def shifted(value, offset):
        return None if value is None else value - offset

    def values(data):
        """Per MS (sorted): label, fit and the psi0 and mean RM after the frame offset."""
        gauge_psi, gauge_rm = data.get("gauge_psi0_deg") or 0.0, data.get("gauge_rm") or 0.0
        out = []
        for ms_name, fit in sorted((data.get("ms") or {}).items()):
            out.append((ms_name, fit, shifted(fit.get("psi0_deg"), gauge_psi), shifted(fit.get("rm_mean"), gauge_rm)))
        return out

    def ms_cells(data, ms_name, fit, psi0, rm_mean):
        """Table cells of one MS: name, group, psi0, mean RM, RM(t) range, error scales, down-weighted."""
        gauge_psi, gauge_rm = data.get("gauge_psi0_deg") or 0.0, data.get("gauge_rm") or 0.0
        rms = [value for value in fit.get("rm") or [] if value is not None]
        rm_range = "{:+.2f} .. {:+.2f}".format(min(rms) - gauge_rm, max(rms) - gauge_rm) if rms else "-"
        scales = [value for value in fit.get("err_scale") or [] if value is not None]
        nowrap = '<span class="nowrap">{}</span>'
        psi0_cell = nowrap.format(_escape("{} ± {}".format(num(psi0, "{:+.2f}"), num(fit.get("psi0_err_deg"), "{:.2f}"))))
        # the range of psi0 only when this MS spans more than one psi0 interval
        psi_t = sorted({round(value, 6) for value, rm in zip(fit.get("psi0_t_deg") or [], fit.get("rm") or [])
                        if value is not None and rm is not None})
        if len(psi_t) > 1:
            psi0_cell += " " + nowrap.format(_escape("(range {:+.1f} .. {:+.1f})".format(
                psi_t[0] - gauge_psi, psi_t[-1] - gauge_psi)))
        # numbers, ranges and pairs stay on one line
        return "".join('<td{}>{}</td>'.format(' class="nowrap"' if keep else "", cell) for cell, keep in (
            ("<code>{}</code>".format(_escape(_configured_ms_label(ms_name, ms_inputs))), False),
            (num(fit.get("group"), "{}"), False),
            (psi0_cell, False),
            (_escape("{} ± {}".format(num(rm_mean, "{:+.3f}"), num(fit.get("rm_mean_err"), "{:.3f}"))), True),
            (_escape(rm_range), True),
            (_escape("{} / {}".format(excess(fit.get("err_scale_psi0")),
                                      excess(_median(scales) if scales else None))), True),
            (num(100.0 * fit["downweighted"] if fit.get("downweighted") is not None else None, "{:.0f}%"), True),
        ))

    def change(current, error, previous, fmt):
        """Change from the previous cycle, with its size in units of the error of this cycle."""
        if current is None or previous is None:
            return "-", False
        delta = current - previous
        if not error:
            return fmt.format(delta), False
        return "{} ({:.1f}σ)".format(fmt.format(delta), abs(delta) / error), abs(delta) > error

    def offset_text(data):
        return "ψ {:+.2f}°, RM {:+.3f} rad/m²".format(data.get("gauge_psi0_deg") or 0.0, data.get("gauge_rm") or 0.0)

    head = ('<th scope="col">Measurement set</th><th scope="col">Group</th><th scope="col">Δψ<sub>0</sub> (deg)</th>'
            '<th scope="col">Mean ΔRM (rad/m²)</th><th scope="col">ΔRM(t) range</th>'
            '<th scope="col">Scatter above noise Δψ<sub>0</sub> / ΔRM</th><th scope="col">Down-weighted</th>')
    cycles = sorted(results)
    latest = cycles[-1]
    previous = {name: (psi0, rm_mean) for name, _, psi0, rm_mean in values(results[cycles[-2]])} \
        if len(cycles) > 1 else {}
    rows = []
    for ms_name, fit, psi0, rm_mean in values(results[latest]):
        cells = ms_cells(results[latest], ms_name, fit, psi0, rm_mean)
        if previous:
            prev_psi0, prev_rm = previous.get(ms_name, (None, None))
            d_psi, big_psi = change(psi0, fit.get("psi0_err_deg"), prev_psi0, "{:+.2f}°")
            d_rm, big_rm = change(rm_mean, fit.get("rm_mean_err"), prev_rm, "{:+.3f}")
            text = "{} / {}".format(_escape(d_psi), _escape(d_rm))
            cells += '<td class="nowrap">{}</td>'.format("<strong>{}</strong>".format(text) if big_psi or big_rm else text)
        rows.append("<tr>{}</tr>".format(cells))
    change_head = ('<th scope="col">Change from cycle {}: Δψ<sub>0</sub> / mean ΔRM</th>'.format(cycles[-2])
                   if previous else "")
    table = (
        '<p>Cycle {}. Frame offset, subtracted from all measurement sets: {}.</p>'.format(
            latest, _escape(offset_text(results[latest])))
        + '<div class="table-scroll"><table class="data-table"><thead><tr>' + head + change_head
        + "</tr></thead><tbody>{}</tbody></table></div>".format("".join(rows))
    )
    if len(cycles) > 1:
        earlier_rows = []
        for cycle in reversed(cycles[:-1]):
            entries = values(results[cycle])
            for k, (ms_name, fit, psi0, rm_mean) in enumerate(entries):
                lead = ""
                if k == 0:
                    lead = '<td rowspan="{0}">{1}</td><td rowspan="{0}">{2}</td>'.format(
                        len(entries), cycle, _escape(offset_text(results[cycle])))
                earlier_rows.append("<tr>{}{}</tr>".format(lead, ms_cells(results[cycle], ms_name, fit, psi0, rm_mean)))
        table += (
            '<details><summary>Earlier cycles ({})</summary><div class="table-scroll"><table class="data-table">'
            '<thead><tr><th scope="col">Cycle</th><th scope="col">Frame offset</th>{}</tr></thead>'
            "<tbody>{}</tbody></table></div></details>".format(len(cycles) - 1, head, "".join(earlier_rows))
        )
    explanation = (
        "<p>Per measurement set the correction Δψ<sub>0</sub> + ΔRM(t) λ² that is applied, a rotation common "
        "to all antennas, solved against a Stokes Q/U model of the field. It removes the change of the Faraday "
        "rotation during each observation and aligns the observations with each other. The measurement sets of "
        "one group (one observation) share Δψ<sub>0</sub>; with a Δψ<sub>0</sub> solution interval the table gives "
        "its weighted mean, and its range when a measurement set spans more than one interval. Δψ<sub>0</sub> and "
        "the mean ΔRM are given after the frame offset, which is subtracted from all measurement sets so that the "
        "error-weighted mean over the groups, or the group of the reference measurement set, is zero.</p>"
    )
    reading = (
        "<details><summary>How to read the table</summary>"
        "<p><strong>Change from the previous cycle:</strong> the solutions have converged when they no longer "
        "change by more than their errors; the size of the change is given in units of the error of this cycle, "
        "and changes larger than the error are in bold.</p>"
        "<p><strong>Scatter above noise:</strong> how much more the measured polarisation angles scatter "
        "around the fitted Δψ<sub>0</sub> + ΔRM λ² than the visibility noise explains (for Δψ<sub>0</sub> over "
        "all intervals, for ΔRM the median over the RM intervals). 0% means the fit describes the data down to "
        "the noise. Above 0% the uncertainties in the table are raised by that percentage; a large value "
        "(say above 50%) points to structure the fit does not describe, such as RFI, calibration errors or "
        "differences between the model and the data. "
        "<strong>Down-weighted:</strong> fraction of the weight that the robust fit removed from outlying "
        "(interval, frequency group) cells; about 10% is expected from noise alone.</p>"
        "<p><strong>RM track:</strong> with more than one RM interval per observation the RM follows a random "
        "walk in time (--polalign-rmrate), so that no interval jumps to another maximum of its RM spectrum. "
        "Intervals in which a peak away from the track is stronger than the track (for example the image of "
        "instrumental leakage, which varies in time) are left out and bridged by their neighbours; they are open "
        "symbols in the RM plot, and the quality plot shows the leakage, that ratio and the interval weights "
        "over time.</p></details>"
    )
    figures = []
    # one solution interval per MS: the corrections of all MSs in one plot, in place of the time plots
    for path in sorted((run_root / "polalign").glob("polalign*_selfcalcycle{:03d}_per_ms_nolosoto.png".format(latest))):
        figures.append(_figure(path, site_dir, "Corrections per measurement set (one solution interval each)",
                               detail="cycle {}".format(latest)))
    for ms_name in sorted((results[latest].get("ms") or {})):
        plot_dir = run_root / ("solution_plots_" + ms_name)
        paths = sorted(plot_dir.glob("polalign*_selfcalcycle{:03d}*_nolosoto.png".format(latest)))
        order = {"": 0, "quality": 1, "lambda2": 2, "weights": 3}

        def kind(path):
            match = re.search(r"_selfcalcycle\d+_?(lambda2|weights|quality)?_nolosoto\.png$", path.name)
            return (match.group(1) or "") if match else ""
        for path in sorted(paths, key=lambda p: order.get(kind(p), 4)):
            caption = {"": "RM(t) and rotation at the band edges", "lambda2": "rotation vs λ² per interval",
                       "weights": "robust weights and mean residual",
                       "quality": "leakage, contamination and interval weights"}.get(kind(path), path.name)
            figures.append(_figure(path, site_dir, "{}: {}".format(
                _configured_ms_label(ms_name, ms_inputs), caption), detail="cycle {}".format(latest)))
    gallery = (
        '<h4 class="pol-subheading">Diagnostics of cycle {}</h4><div class="gallery">{}</div>'.format(
            latest, "".join(figures))
        if figures else ""
    )
    nintervals = {name: len(entry.get("rm") or [])
                  for name, entry in (results[latest].get("ms") or {}).items()}
    track = {name: (sum(1 for w, r in zip(entry.get("interval_weight") or [], entry.get("rm") or [])
                        if r is not None and w == 0), bool(entry.get("fallback")))
             for name, entry in (results[latest].get("ms") or {}).items() if entry.get("interval_weight") is not None}
    settings_html = _polalign_settings_html(results[latest].get("settings"), latest, ms_inputs, nintervals, track)
    return _section(
        "Polarisation-angle and Faraday-rotation alignment",
        explanation + settings_html + table + reading + gallery,
        "Soltype polalign: rotation of the polarisation angle per measurement set.",
        section_id="polalign",
    )


def _treemf_number(value):
    """A diagnostic value with about three significant digits ('-' for None)."""
    if value is None:
        return "-"
    size = abs(value)
    if size == 0:
        return "0"
    for limit, fmt in ((100, "{:.0f}"), (10, "{:.1f}"), (1, "{:.2f}"), (0.1, "{:.3f}"), (0.001, "{:.4f}")):
        if size >= limit:
            return fmt.format(value)
    return "{:.1e}".format(value)


def _treemf_pair(first, second):
    """Two values of the station groups (Dutch / international) in one table cell."""
    return "{} / {}".format(_treemf_number(first), _treemf_number(second))


def _treemf_setting_rows(data):
    """Key settings of a treeMF solve as (label, HTML) rows, from the summary written with its plots."""
    settings = data.get("settings") or {}

    def text(key):
        value = settings.get(key)
        return None if value is None or not str(value).strip() else str(value).strip()

    def number(key, unit=""):
        value = text(key)
        if value is None:
            return None
        try:
            value = "{:g}".format(float(value))
        except ValueError:
            pass
        return value + (" " + unit if unit else "")

    def enabled(key):
        return (text(key) or "").lower() == "true"

    model = text("treemf.model") or str(data.get("model") or "")
    has_delay = "delay" in model.split("+")
    rows = [("Model", "<code>{}</code>".format(_escape(model)))] if model else []

    parts = []
    if number("solint"):
        parts.append("{} time slots".format(number("solint")))
        subs = re.findall(r"\d+", text("solutions_per_direction") or "")
        if any(int(n) > 1 for n in subs):
            parts.append("{} sub-solutions".format(
                subs[0] if len(set(subs)) == 1 else " / ".join(subs) + " (per direction)"))
    if data.get("time_step"):
        parts.append("one solution per {} s".format(_treemf_number(data["time_step"])))
    if parts:
        rows.append(("Solution interval", _escape(", ".join(parts))))

    averaging = text("antenna_averaging_factors")
    if averaging:
        groups = re.findall(r"\[([^\[\]]*)\]:(\d+)", averaging)
        if groups:
            value = ", ".join(
                '<span title="{}">{}&times; for {} station{}</span>'.format(
                    _escape(names.replace(",", ", ")), factor, len(names.split(",")),
                    "" if len(names.split(",")) == 1 else "s")
                for names, factor in sorted(groups, key=lambda group: -int(group[1])))
        else:
            value = "<code>{}</code>".format(_escape(averaging))
        rows.append(("Station averaging", value))

    cuts = [fmt.format(number(key)) for key, fmt in (("uvlambdamin", "≥ {} λ"), ("uvlambdamax", "≤ {} λ"),
                                                    ("uvmmin", "≥ {} m"), ("uvmmax", "≤ {} m")) if number(key)]
    if cuts:
        rows.append(("uv-range", _escape(", ".join(cuts))))
    if text("msin.datacolumn"):
        rows.append(("Data column", "<code>{}</code>".format(_escape(text("msin.datacolumn")))))

    parts = ["{} stations".format(data["stations"])] if data.get("stations") else []
    if data.get("reference"):
        parts.append("reference {}".format(data["reference"]))
    if text("treemf.tiecore"):
        parts.append("core stations solved as one station" if enabled("treemf.tiecore")
                     else "core stations solved separately")
    if parts:
        rows.append(("Stations", _escape(", ".join(parts))))

    if number("treemf.tecmax"):
        value = "bound ±{}".format(number("treemf.tecmax", "TECU"))
        prior = (text("treemf.tecprior") or "").lower()
        if prior == "geometric":
            value += ", geometric prior ({} at 100 km)".format(number("treemf.tecsig100", "TECU") or "default width")
        elif prior:
            value += ", prior {}".format(prior)
        rows.append(("TEC", _escape(value)))
    if has_delay and number("treemf.delaymax"):
        parts = ["bound ±{}".format(number("treemf.delaymax", "ns"))]
        if number("treemf.delaysigma"):
            parts.append("Gaussian prior of {}".format(number("treemf.delaysigma", "ns")))
        if text("treemf.delaycentre") == "clock":
            centre = "clock model per station (rate at most {} per hour, knots {} apart".format(
                number("treemf.clock_ratemax", "ns") or "-", number("treemf.clock_minseg", "min") or "-")
            if number("treemf.delaytrack_search"):
                centre += ", search ±{}".format(number("treemf.delaytrack_search", "ns"))
            centre += ")"
            if number("treemf.clock_sigma") and number("treemf.clock_sigma") != "0":
                centre += ", solved twice, the second time with a Gaussian prior of {} around it".format(
                    number("treemf.clock_sigma", "ns"))
            parts.append(centre)
        elif text("treemf.delaycentre"):
            centre = "window centre {}".format(text("treemf.delaycentre"))
            if number("treemf.delaytrack_search"):
                centre += " (search ±{}, blocks of {})".format(number("treemf.delaytrack_search", "ns"),
                                                               number("treemf.delaytrack_block", "min") or "-")
            parts.append(centre)
        if number("treemf.delayadapt"):
            parts.append("{} rounds of the delay-bound check".format(number("treemf.delayadapt")))
        rows.append(("Delay", _escape(", ".join(parts))))
    if enabled("treemf.propagate"):
        value = "previous interval, TEC width {}".format(number("treemf.propagate_tecsigma", "TECU") or "-")
        if has_delay and number("treemf.propagate_delaysigma"):
            value += ", delay width {}".format(number("treemf.propagate_delaysigma", "ns"))
        rows.append(("Prior from", _escape(value)))
    if "treemf.delayshare" in settings or "treemf.offsetshare" in settings:
        rows.append(("Directions", _escape("delay {}, phase offset {}".format(
            "shared by all directions" if enabled("treemf.delayshare") else "per direction",
            "shared by all directions" if enabled("treemf.offsetshare") else "per direction"))))
    if text("treemf.tec3"):
        tec3 = text("treemf.tec3")
        value = "C3 fitted per {} block, up to {}".format(
            number("treemf.tec3_block", "min") or "-", number("treemf.tec3_max", "MHz²") or "-") \
            if tec3 == "auto" else "C3 fixed at {} MHz²".format(tec3)
        rows.append(("Third-order term", _escape(value)))
    if text("treemf.search") in ("auto", "always"):
        rows.append(("Start-up search", "faint intervals without a strong baseline" if text("treemf.search") == "auto"
                     else "all intervals"))
    if text("treemf.bandpass"):
        bandpass = text("treemf.bandpass")
        value = "measured from the data" if bandpass == "measure" else "template " + Path(bandpass).name
        if number("treemf.bandpass_intl"):
            value += ", international stations × {}".format(number("treemf.bandpass_intl"))
        rows.append(("Amplitude template", _escape(value)))

    rotation = (text("treemf.fr") or str(data.get("fr") or "none")).lower()
    if rotation == "free":
        value = "free rotation measure per station and solution"
        if number("treemf.fr_rmmax"):
            value += ", bound ±{}".format(number("treemf.fr_rmmax", "rad/m²"))
        rows.append(("Faraday rotation", _escape(value)))
    elif rotation == "tied":
        parts = ["tied to the TEC (RM = κ TEC + slow RM)"]
        kappa = text("treemf.fr_kappa")
        if kappa == "auto":
            parts.append("κ from spinifex times a fitted factor (prior width {})".format(
                number("treemf.fr_kappasigma") or "-"))
        elif kappa:
            parts.append("κ from {}".format(kappa) if kappa == "spinifex" else "κ {}".format(kappa))
        if number("treemf.fr_slowblock"):
            parts.append("slow RM per {}".format(number("treemf.fr_slowblock", "min")))
        if text("treemf.fr_term2"):
            parts.append("slow RM starts from {}".format(
                "the spinifex term 2" if text("treemf.fr_term2") == "spinifex" else "zero"))
        if number("treemf.fr_npass"):
            parts.append("{} tied passes".format(number("treemf.fr_npass")))
        if number("treemf.fr_rmmax"):
            parts.append("bound ±{}".format(number("treemf.fr_rmmax", "rad/m²")))
        applied = text("treemf.fr_applied")
        if applied:
            parts.append("rotation already corrected in the data: {}".format(
                applied if applied in ("none", "spinifex")
                else "{} h5parm(s)".format(len([name for name in applied.strip("[]").split(",") if name.strip()]))))
        rows.append(("Faraday rotation", _escape(", ".join(parts))))

    if enabled("treemf.timetrack"):
        parts = []
        if number("treemf.timetrack_iter"):
            parts.append("at least {} iterations".format(number("treemf.timetrack_iter")))
        if number("treemf.timetrack_slow"):
            slow = number("treemf.timetrack_slow")
            parts.append("phase offset per window" if slow == "0" else "phase offset on {} s".format(slow))
        if number("treemf.timetrack_maxwindow"):
            parts.append("windows up to {}".format(number("treemf.timetrack_maxwindow", "s")))
        delaymodel = (text("treemf.timetrack_delaymodel") or "auto").lower()
        if has_delay and (delaymodel == "clock" or (delaymodel == "auto" and text("treemf.delaycentre") == "clock")):
            parts.append("delay from a clock model of the solve's delays")
        elif has_delay and number("treemf.timetrack_delaywin"):
            parts.append("delay median over {}".format(number("treemf.timetrack_delaywin", "min")))
        if number("treemf.timetrack_flagtime"):
            parts.append("signal check per {}".format(number("treemf.timetrack_flagtime", "min")))
        rows.append(("Time-axis tracker", _escape(", ".join(parts) or "on")))
    return rows


def _treemf_tracker_medians(direction):
    """Median tracker signal-to-noise per slot and window (s) of the Dutch and international
    stations of one direction: ((snr Dutch, snr intl), (window Dutch, window intl))."""
    out = []
    for key in ("snr", "window"):
        pair = []
        for groups in (("core", "remote"), ("international",)):
            values = [station[key] for station in direction.get("stations") or []
                      if station.get("group") in groups and station.get(key) is not None]
            pair.append(_median(values))
        out.append(tuple(pair))
    return tuple(out)


def _treemf_solve_table(frames):
    """Diagnostics per solve (rows) of one measurement set and treeMF solve, the latest solve marked."""
    directions = [direction for _, _, data in frames for direction in data.get("directions") or []]
    multi = any(len(data.get("directions") or []) > 1 for _, _, data in frames)
    has = {
        "change": any(direction.get("tec_change") for direction in directions),
        "rm": any(direction.get("rm") for direction in directions),
        "rm_change": any(direction.get("rm_change") for direction in directions),
        "kappa": any(data.get("kappa") is not None for _, _, data in frames),
        "slow": any(direction.get("slow_rm_range") for direction in directions),
        "delay": any(direction.get("delay") for direction in directions),
        "c3": any(data.get("c3") is not None for _, _, data in frames),
        "tracker": any(station.get("snr") is not None for direction in directions
                       for station in direction.get("stations") or []),
    }

    def stat(direction, key, group, field):
        return ((direction.get(key) or {}).get(group) or {}).get(field)

    def pair(direction, key, field):
        return _treemf_pair(stat(direction, key, "dutch", field), stat(direction, key, "international", field))

    def change(direction, key):
        values = direction.get(key) or {}
        return _treemf_pair(values.get("dutch"), values.get("international")) if values else "-"

    tec_columns = ["Median |TEC|", "Step rms"] + (["Change"] if has["change"] else [])
    rm_columns = ((["Median |RM|"] + (["Change"] if has["rm_change"] else [])
                   + (["κ (per TECU)"] if has["kappa"] else []) + (["Slow RM range"] if has["slow"] else []))
                  if has["rm"] else [])
    tracker_columns = ["S/N per slot", "Window (s)"] if has["tracker"] else []
    top = '<th scope="col" rowspan="2">Solve</th>'
    if multi:
        top += '<th scope="col" rowspan="2">Direction</th>'
    top += '<th scope="col" rowspan="2">Solved</th>'
    top += '<th scope="colgroup" class="tmf-group" colspan="{}">TEC (TECU), Dutch / intl</th>'.format(len(tec_columns))
    if rm_columns:
        top += ('<th scope="colgroup" class="tmf-group" colspan="{}">Rotation measure (rad/m²), Dutch / intl</th>'
                .format(len(rm_columns)))
    if has["delay"]:
        top += '<th scope="col" rowspan="2" class="tmf-first">Median |delay| (ns), Dutch / intl</th>'
    if has["c3"]:
        top += '<th scope="col" rowspan="2" class="tmf-first">C3 (MHz²)</th>'
    if tracker_columns:
        top += '<th scope="colgroup" class="tmf-group" colspan="2">Time-axis tracker, Dutch / intl</th>'
    second = "".join(
        '<th scope="col"{}>{}</th>'.format(' class="tmf-first"' if k == 0 else "", _escape(label))
        for columns in (tec_columns, rm_columns, tracker_columns) for k, label in enumerate(columns))

    rows = []
    for index, (cycle, sky, data) in enumerate(frames):
        latest = index == len(frames) - 1
        solve_directions = data.get("directions") or []
        for k, direction in enumerate(solve_directions):
            cells = []
            if k == 0:
                cells.append('<th scope="row" rowspan="{}">{}{}</th>'.format(
                    len(solve_directions), _escape(_series_cycle_label(cycle, sky)),
                    ' <span class="chip">latest</span>' if latest and len(frames) > 1 else ""))
            if multi:
                cells.append("<td>{}</td>".format(_escape(direction.get("name") or "")))
            solved = direction.get("solved")
            values = [(None if solved is None else "{:.0f}%".format(100.0 * solved), False),
                      (pair(direction, "tec", "median_abs"), True), (pair(direction, "tec", "step_rms"), False)]
            if has["change"]:
                values.append((change(direction, "tec_change"), False))
            if has["rm"]:
                values.append((pair(direction, "rm", "median_abs") if direction.get("rm") else "-", True))
                if has["rm_change"]:
                    values.append((change(direction, "rm_change"), False))
                if has["kappa"]:
                    kappa = _treemf_number(data.get("kappa"))
                    if data.get("kappa_factor") is not None:
                        kappa += " × {:.2f}".format(data["kappa_factor"])
                    values.append((kappa, False))
                if has["slow"]:
                    slow = direction.get("slow_rm_range")
                    values.append(("{:+.3f} .. {:+.3f}".format(*slow) if slow else "-", False))
            if has["delay"]:
                values.append((pair(direction, "delay", "median_abs") if direction.get("delay") else "-", True))
            if has["c3"]:
                values.append((_treemf_number(data.get("c3")), True))
            if has["tracker"]:
                snr, window = _treemf_tracker_medians(direction)
                values.append((_treemf_pair(*snr), True))
                values.append(("{} / {}".format(*("-" if value is None else "{:.0f}".format(value)
                                                  for value in window)), False))
            cells.extend('<td class="numeric{}">{}</td>'.format(" tmf-first" if first else "", _escape(value or "-"))
                         for value, first in values)
            rows.append('<tr{}>{}</tr>'.format(' class="tmf-latest"' if latest and len(frames) > 1 else "",
                                               "".join(cells)))
    return ('<div class="table-scroll"><table class="data-table tmf-table"><thead><tr>{}</tr><tr>{}</tr></thead>'
            "<tbody>{}</tbody></table></div>".format(top, second, "".join(rows)))


def _treemf_station_table(direction, reference):
    """Diagnostics per station of one direction of a solve: (table HTML, number of marked stations)."""
    stations = direction.get("stations") or []
    has = {key: any(station.get(key) is not None for station in stations)
           for key in ("rm", "delay", "window", "snr", "amplitude", "detection")}
    head = ["Station", "Group", "Solved", "Median |TEC| (TECU)", "TEC step rms (TECU)"]
    head += ["Median |RM| (rad/m²)"] if has["rm"] else []
    head += ["Median |delay| (ns)"] if has["delay"] else []
    head += [label for key, label in (("window", "Tracker window (s)"), ("snr", "S/N per slot"),
                                      ("amplitude", "Coherent amplitude"), ("detection", "Detection"))
             if has[key]]
    rows, marked = [], 0
    for station in stations:
        is_reference = station.get("name") == reference
        tec = station.get("tec") or {}
        solved = station.get("solved")
        few = solved is not None and solved < 0.5
        noisy = (not is_reference and tec.get("step_rms") is not None and tec.get("median_abs")
                 and tec["step_rms"] >= tec["median_abs"])
        marked += 1 if few or noisy else 0
        group = _escape(station.get("group") or "")
        if is_reference:
            group += ' <span class="chip">reference</span>'
        elif station.get("tracked") is False:
            group += ' <span class="chip" title="The time-axis tracker kept the solutions of the solve">not tracked</span>'
        cells = ['<th scope="row">{}</th>'.format(_escape(station.get("name") or "")), "<td>{}</td>".format(group)]

        def numeric(value, flag=False, title=""):
            return '<td class="numeric{}"{}>{}</td>'.format(
                " tmf-flag" if flag else "", ' title="{}"'.format(_escape(title)) if flag and title else "",
                _escape(value))
        cells.append(numeric("-" if solved is None else "{:.0f}%".format(100.0 * solved), few,
                             "fewer than half of the solutions solved"))
        if is_reference:
            blank = '<td class="numeric tmf-muted">-</td>'
            cells.append(blank * (len(head) - 3))
        else:
            cells.append(numeric(_treemf_number(tec.get("median_abs"))))
            cells.append(numeric(_treemf_number(tec.get("step_rms")), noisy, "step rms as large as the TEC"))
            if has["rm"]:
                cells.append(numeric(_treemf_number((station.get("rm") or {}).get("median_abs"))))
            if has["delay"]:
                cells.append(numeric(_treemf_number((station.get("delay") or {}).get("median_abs"))))
            if has["window"]:
                cells.append(numeric("-" if station.get("window") is None else "{:.0f}".format(station["window"])))
            for key in ("snr", "amplitude", "detection"):
                if has[key]:
                    cells.append(numeric(_treemf_number(station.get(key))))
        rows.append("<tr>{}</tr>".format("".join(cells)))
    table = ('<div class="table-scroll"><table class="data-table tmf-table"><thead><tr>{}</tr></thead>'
             "<tbody>{}</tbody></table></div>".format(
                 "".join('<th scope="col">{}</th>'.format(_escape(label)) for label in head), "".join(rows)))
    return table, marked


def _treemf_viewer(frames, run_root, site_dir):
    """Viewer of the treeMF parameter plots of one measurement set and solve: a tab per plot (a
    select with many directions) and the solves as frames, starting on the latest; '' without plots."""
    kinds = [kind for kind, _ in _TREEMF_PLOT_KINDS]
    labels = dict(_TREEMF_PLOT_KINDS)
    series = defaultdict(list)
    for cycle, sky, data in frames:
        for plot in data.get("plots") or []:
            path = run_root / plot
            match = re.search(r"_(overview|tec|rm|offset|delay)_nolosoto\.png$", path.name)
            if not match or not path.is_file():
                continue
            direction = _plot_direction_index(path.name) if "_dirDir" in path.name else None
            series[(-1 if direction is None else direction, kinds.index(match.group(1)))].append(
                [_series_cycle_label(cycle, sky), _relative_url(path, site_dir)])
    if not series:
        return ""
    keys = sorted(series)
    names = {key: "{}{}".format(kinds[key[1]], "" if key[0] < 0 else " dir{:02d}".format(key[0])) for key in keys}
    series_frames = {names[key]: series[key] for key in keys}
    first = series_frames[names[keys[0]]]
    multi = len({key[0] for key in keys}) > 1

    def label(key):
        return labels[kinds[key[1]]] + (" · Dir{:02d}".format(key[0]) if multi else "")

    tabs, select_hidden = "", " hidden"
    if len(keys) <= 6:
        tabs = '<div class="pill-group tmf-tabs" role="group" aria-label="Plot">{}</div>'.format("".join(
            '<button type="button" class="pill-btn{}" data-blink-series-tab="{}" aria-pressed="{}">{}</button>'.format(
                " active" if k == 0 else "", _escape(names[key]), "true" if k == 0 else "false", _escape(label(key)))
            for k, key in enumerate(keys)))
        options = "".join('<option value="{}">{}</option>'.format(_escape(names[key]), _escape(label(key)))
                          for key in keys)
    else:
        select_hidden = ""
        options = "".join(
            '<optgroup label="{}">{}</optgroup>'.format(
                "Dir{:02d}".format(direction) if direction >= 0 else "All directions",
                "".join('<option value="{}">{}</option>'.format(_escape(names[key]), _escape(labels[kinds[key[1]]]))
                        for key in keys if key[0] == direction))
            for direction in sorted({key[0] for key in keys}))
    return (
        '<div class="blink-tool tmf-viewer" data-blink-tool data-blink-images="[]" data-blink-series="{series}" '
        'data-blink-start="last">{tabs}'
        '<div class="blink-controls">'
        '<label class="blink-series"{hidden}>Plot<select data-blink-series-select>{options}</select></label>'
        '<div class="blink-frame"><span>Solve (drag, or use the arrow keys)</span><span>'
        '<button type="button" class="blink-step" data-blink-step="-1" aria-label="Previous solve">&lsaquo;</button>'
        '<input type="range" min="0" max="{nmax}" step="1" value="{nmax}" data-blink-frame aria-label="Solve">'
        '<button type="button" class="blink-step" data-blink-step="1" aria-label="Next solve">&rsaquo;</button>'
        '<output data-blink-frame-output>{n} / {n}</output></span></div>'
        '<label class="blink-rate">Blink interval'
        '<span><input type="range" min="100" max="2000" step="100" value="700" '
        'data-blink-interval aria-label="Blink interval in milliseconds">'
        '<output data-blink-interval-output>700 ms</output></span></label>'
        '<button type="button" data-blink-toggle aria-pressed="false">Start blinking</button>'
        '</div>'
        '<figure class="blink-preview"><div class="blink-viewport">'
        '<a href="{src}" title="Open full-size image" data-blink-link>'
        '<img data-blink-image src="{src}" alt="" loading="lazy" decoding="async"></a></div>'
        '<figcaption><code data-blink-caption></code></figcaption></figure>'
        '</div>'
    ).format(
        series=_escape(json.dumps(series_frames, separators=(",", ":"))), tabs=tabs, hidden=select_hidden,
        options=options, nmax=len(first) - 1, n=len(first), src=_escape(first[-1][1]),
    )


def _treemf_card(card_id, ms_label, solve, frames, run_root, site_dir, is_open):
    """One measurement set and treeMF solve: key settings, diagnostics per solve and per station
    (latest solve) and the plot viewer. ``frames`` is [(cycle, sky, summary), ...] in solve order."""
    cycle, sky, data = frames[-1]
    latest_label = _series_cycle_label(cycle, sky)
    settings = data.get("settings") or {}
    chips = []
    if data.get("model"):
        chips.append(str(data["model"]))
    if (data.get("fr") or "none") != "none":
        chips.append("RM {}".format(data["fr"]))
    if str(settings.get("treemf.timetrack", "")).lower() == "true":
        chips.append("time-axis tracker")
    if len(data.get("directions") or []) > 1:
        chips.append("{} directions".format(len(data["directions"])))
    chips.append("{} solve{}".format(len(frames), "" if len(frames) == 1 else "s"))
    if data.get("start") is not None and data.get("end") is not None and data["end"] > data["start"]:
        chips.append("{:.1f} h".format((data["end"] - data["start"]) / 3600.0))
    parts = ['<summary><code>{}</code><span class="tmf-solve">{}</span>{}</summary>'.format(
        _escape(ms_label), _escape(solve), "".join('<span class="chip">{}</span>'.format(_escape(c)) for c in chips))]

    parts.append('<h4 class="tmf-heading">Key settings<span>{}</span></h4>'.format(_escape(latest_label)))
    rows = _treemf_setting_rows(data) if settings else []
    if rows:
        parts.append('<dl class="tmf-settings">{}</dl>'.format("".join(
            "<div><dt>{}</dt><dd>{}</dd></div>".format(_escape(label), value) for label, value in rows)))
        solver = sorted((key, value) for key, value in settings.items() if key.startswith("treemf."))
        if solver:
            parts.append(
                '<details><summary>All treeMF solver settings ({})</summary><dl class="config-grid">{}</dl></details>'
                .format(len(solver), "".join(
                    '<div class="config-row"><dt>{}</dt><dd><code>{}</code></dd></div>'.format(
                        _escape(key[len("treemf."):]), _escape(value)) for key, value in solver)))
    else:
        parts.append('<p class="tmf-note">The summary of this solve lists no settings; '
                     '<code>python facetselfcal/plotting/plot_treemf.py &lt;run directory&gt;</code> writes the '
                     'summaries of a run directory with the settings and the diagnostics per station.</p>')

    parts.append('<h4 class="tmf-heading">Key diagnostics<span>per solve</span></h4>')
    parts.append(_treemf_solve_table(frames))

    station_tables, marked_total, nstations = [], 0, 0
    directions = data.get("directions") or []
    for direction in directions:
        if not direction.get("stations"):
            continue
        table, marked = _treemf_station_table(direction, data.get("reference"))
        marked_total += marked
        nstations = max(nstations, len(direction["stations"]))
        heading = ('<h4 class="pol-subheading">{}</h4>'.format(_escape(direction.get("name") or ""))
                   if len(directions) > 1 else "")
        station_tables.append(heading + table)
    if station_tables:
        parts.append(
            '<details{}><summary>Diagnostics per station, {} ({} stations{})</summary>{}'
            '<p class="tmf-note">Marked in the table: fewer than half of the solutions solved, or a TEC step rms '
            'as large as the median |TEC| (noise-dominated solutions).</p></details>'.format(
                "", _escape(latest_label.lower()), nstations,
                ", {} marked".format(marked_total) if marked_total else "", "".join(station_tables)))

    viewer = _treemf_viewer(frames, run_root, site_dir)
    if viewer:
        parts.append('<h4 class="tmf-heading">Solutions<span>fitted parameters per station, relative to the '
                     'reference station</span></h4>')
        parts.append(viewer)
    return '<details class="tmf-card" id="{}"{}>{}</details>'.format(
        _escape(card_id), " open" if is_open else "", "".join(parts))


def _treemf_section(run_root, site_dir, ms_inputs):
    """treeMF solves in their own parameters (TEC, rotation measure, phase offset, delay per station): per
    measurement set and solve the key settings, the diagnostics per solve (the solve against a starting
    sky model and every selfcal cycle) and per station, and a viewer of the parameter plots
    (treemf/<solve>_<ms>.json, written with the plots), or '' when absent."""
    groups = defaultdict(list)
    for path in sorted((run_root / "treemf").glob("treemf*_*selfcalcycle*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        match = re.match(r"(treemf\d+)_(sky)?selfcalcycle(\d+)$", str(data.get("solve") or ""))
        if not match or not data.get("ms"):
            continue
        groups[(data["ms"], match.group(1))].append((int(match.group(3)), bool(match.group(2)), data))
    if not groups:
        return ""
    for frames in groups.values():
        frames.sort(key=lambda frame: (frame[0], not frame[1]))

    cards, overview = [], []
    for index, ((ms_name, solve), frames) in enumerate(sorted(groups.items()), start=1):
        card_id = "treemf-{:02d}".format(index)
        ms_label = _configured_ms_label(ms_name, ms_inputs)
        cards.append(_treemf_card(card_id, ms_label, solve, frames, run_root, site_dir,
                                  is_open=index == 1 or len(groups) <= 3))
        cycle, sky, data = frames[-1]
        solved = [direction["solved"] for direction in data.get("directions") or []
                  if direction.get("solved") is not None]
        rotation = data.get("fr") or "none"
        overview.append(
            '<tr><th scope="row"><code>{}</code></th><td>{}</td><td>{}</td><td class="numeric">{}</td><td>{}</td>'
            '<td class="numeric">{}</td><td><a href="#{}" data-open-details>settings, diagnostics and plots</a></td>'
            "</tr>".format(
                _escape(ms_label), _escape(solve),
                _escape("{}{}".format(data.get("model") or "-", "" if rotation == "none" else ", RM " + rotation)),
                len(frames), _escape(_series_cycle_label(cycle, sky)),
                "-" if not solved else "{:.0f}%".format(100.0 * min(solved)), _escape(card_id)))
    overview_table = ""
    if len(groups) > 1:
        overview_table = (
            '<div class="table-scroll"><table class="data-table tmf-table"><thead><tr>'
            '<th scope="col">Measurement set</th><th scope="col">Solve</th><th scope="col">Model</th>'
            '<th scope="col" class="numeric">Solves</th><th scope="col">Latest solve</th><th scope="col" class="numeric">Solved</th>'
            '<th scope="col">Details</th></tr></thead><tbody>{}</tbody></table></div>'.format("".join(overview)))
    intro = (
        '<p class="page-intro">The treeMF solves in the parameters that treeMF fits per station, relative to the '
        "reference station: TEC, phase offset, delay (when the model has one) and, with a rotation fit "
        "(--treemf-fr), the differential rotation measure. Per measurement set and solve: the key settings, the "
        "diagnostics of every solve (the solve against a starting sky model, then the selfcal cycles), the "
        "diagnostics per station of the latest solve and the plots of the fitted parameters.</p>"
    )
    explanation = (
        "<details><summary>How to read the diagnostics and the plots</summary>"
        "<p>Values are given for the Dutch stations (core and remote, without the reference) and the international "
        "stations, as Dutch / international. <strong>Solved:</strong> the fraction of the solutions (stations and "
        "times) with a solution. <strong>Median |TEC|:</strong> the size of the TEC relative to the reference "
        "station.</p>"
        "<p><strong>Step rms:</strong> the scatter of the TEC change between consecutive solutions (robust, "
        "divided by √2). When it is as large as the TEC itself the solutions are noise-dominated, and a longer "
        "solution interval for that station group helps. 0.01 TECU is 2 rad of phase at 42 MHz and 1.4 rad at "
        "60 MHz.</p>"
        "<p><strong>Change:</strong> the robust rms of the difference with the solutions of the solve before it "
        "(the previous selfcal cycle, or for cycle 0 the solve against the starting sky model). It falls from "
        "cycle to cycle when the self-calibration converges; it is absent when the two solves do not have the "
        "same solution times.</p>"
        "<p><strong>Rotation measure:</strong> κ is the median rotation measure per TECU of the tie "
        "(--treemf-fr tied), with the fitted factor on it when there is one; the slow RM range is the range of "
        "the slow rotation measure per block, the black line in the rotation-measure plots.</p>"
        "<p><strong>Time-axis tracker</strong> (--treemf-timetrack): the window is the time window the tracker "
        "chose for a station (short for a strong station, long for a weak one), S/N per slot the measured "
        "signal-to-noise of the station per time slot, and the coherent amplitude is 1 for a perfect model and "
        "track.</p>"
        "<p><strong>Plots:</strong> the overview shows all stations in one panel per parameter (Dutch stations "
        "grey), the other plots one panel per station. The treeMF plots use fixed axes across solves for "
        "blinking; the station plots keep separate y-ranges for Dutch and international stations. "
        "The solution plots of the cycle galleries show the same "
        "solutions as applied, in the correlation basis of the data, where a rotation appears as amplitudes below "
        "one and as cross-hand terms. The solves can be stepped through or blinked to see how the solutions "
        "change.</p></details>"
    )
    return _section(
        "treeMF solutions",
        intro + overview_table + "".join(cards) + explanation,
        "Soltype treemf: fitted TEC, phase offset, delay and rotation measure per station.",
        section_id="treemf",
    )


def _percent(value):
    value = _float_or_none(value)
    return "-" if value is None else "{:.1f}%".format(100.0 * value)


def _percent2(value):
    value = _float_or_none(value)
    return "-" if value is None else "{:.2f}%".format(100.0 * value)


def _simple_table(headers, rows):
    """HTML table; the first column of rows (plain text) is the row header, numeric columns start with '#'."""
    numeric = [h.startswith("#") for h in headers]
    head = "".join('<th scope="col"{}>{}</th>'.format(' class="numeric"' if n else "", _escape(h.lstrip("#")))
                   for h, n in zip(headers, numeric))
    body = "".join("<tr>{}</tr>".format("".join(
        '<th scope="row"><code>{}</code></th>'.format(_escape(cell)) if i == 0
        else '<td{}>{}</td>'.format(' class="numeric"' if numeric[i] else "", _escape(cell))
        for i, cell in enumerate(row))) for row in rows)
    return ('<div class="table-scroll"><table class="data-table"><thead><tr>{}</tr></thead>'
            "<tbody>{}</tbody></table></div>".format(head, body))


def _noisy_solutions_section(run_root, ms_inputs):
    """Solutions flagged by --flag-noisy-solutions per measurement set and cycle
    (solution_plots_<ms>/noisy_solutions_*.json), or '' when absent."""
    rows = []
    for path in sorted(run_root.glob("solution_plots_*/noisy_solutions_*.json")):
        try:
            data = _mapping(json.loads(path.read_text(encoding="utf-8", errors="replace")))
        except (OSError, ValueError):
            continue
        match = re.search(r"selfcalcycle(\d+)", path.name)
        if not data or not match:
            continue
        partly = _mapping(data.get("antennas_partly"))
        ranges = [v for v in data.get("freqs") or [] if isinstance(v, (list, tuple)) and len(v) == 2]
        rows.append((
            int(match.group(1)), path.parent.name.removeprefix("solution_plots_"),
            str(data.get("test") or ""), _percent(data.get("new")) if data.get("applied", True) else "nothing (too many)",
            ", ".join(_string_list(data.get("antennas"))) or "-",
            ", ".join("{} ({:.0f}%)".format(a, 100.0 * (_float_or_none(f) or 0.0)) for a, f in sorted(partly.items())) or "-",
            ", ".join("{:.1f}-{:.1f}".format(*v) for v in ranges) or "-",
        ))
    if not rows:
        return ""
    rows.sort()
    table = _simple_table(
        ("Measurement set", "#Cycle", "Test", "#Newly flagged", "Antennas flagged completely",
         "Antennas flagged part of the time", "Frequencies flagged for all antennas (MHz)"),
        [(_configured_ms_label(row[1], ms_inputs), str(row[0])) + row[2:] for row in rows])
    return _section(
        "Flagged solutions",
        table + '<p class="page-intro">The flags are applied to the data and stay there, so that later cycles only list '
        "what is new. The plots noisy_solutions_* on the pages per cycle show the noise and the flags per antenna and "
        "time.</p>",
        "Antennas, times and frequencies in which the phase solutions are noise (--flag-noisy-solutions).",
        section_id="flagged-solutions",
    )


def _constant_interference_section(run_root, site_dir, ms_inputs):
    """Data flagged by --flag-constant-interference per measurement set and cycle
    (solution_plots_<ms>/interference_*.json), or '' when absent."""
    rows, figures = [], []
    for path in sorted(run_root.glob("solution_plots_*/interference_selfcalcycle*.json")):
        try:
            data = _mapping(json.loads(path.read_text(encoding="utf-8", errors="replace")))
        except (OSError, ValueError):
            continue
        match = re.search(r"selfcalcycle(\d+)", path.name)
        if not data or not match:
            continue
        label = _configured_ms_label(path.parent.name.removeprefix("solution_plots_"), ms_inputs)
        pairs = [v for v in data.get("baselines") or [] if isinstance(v, (list, tuple)) and len(v) == 2]
        found = data.get("threshold") is not None
        final = bool(data.get("final"))
        leftover = _float_or_none(data.get("sparse"))
        rows.append((
            label, "end" if final else str(int(match.group(1))), _percent(data.get("strong_near")) if found else "none found",
            _percent(data.get("strong_away")) if found else "-",
            "nothing (too many)" if found and not data.get("applied") else _percent2(data.get("new")),
            "-" if leftover is None or not found else "{:.0f}".format(leftover),
            ", ".join("{} ({:.0f}%)".format(name, 100.0 * (_float_or_none(share) or 0.0)) for name, share in pairs) or "-",
        ))
        plot = path.with_suffix(".png")
        if plot.is_file():
            figures.append(_figure(plot, site_dir, "{}, {}: averaged residuals per baseline and block".format(
                label, "end of the run" if final else "cycle {}".format(int(match.group(1))))))
    if not rows:
        return ""
    table = _simple_table(
        ("Measurement set", "#Cycle", "#Strong near u=0", "#Strong at larger u", "#Newly flagged (all data)",
         "#Leftover blocks flagged", "Strongest baselines"), rows)
    return _section(
        "Constant interference",
        table + '<p class="page-intro">Leftover blocks: blocks near u=0 that are mostly flagged already, with too few data '
        'left to test. "end" is the search after the final weights are set.</p>' + "".join(figures),
        "Residuals averaged per baseline over blocks in time and frequency. Interference that is constant in time stays "
        "only near u=0, where it gives stripes in the image (--flag-constant-interference).",
        section_id="constant-interference",
    )


def _gmrtcal_stage(run_root, stage):
    """Result of a finished --gmrtcal stage, or {}."""
    try:
        return _mapping(json.loads((run_root / "misc" / "gmrtcal_{}.done".format(stage)).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def _gmrtcal_plots(run_root, site_dir, pattern, caption):
    """Figures of the plots that match the pattern; caption gets the text at the place of the *."""
    before, after = pattern.split("*")
    return "".join(
        _figure(path, site_dir, caption.format(path.name[len(before):len(path.name) - len(after)]))
        for path in sorted((run_root / "plots").glob(pattern)))


def _gmrtcal_overview_plots(run_root, site_dir):
    """Section of the Overview page with the main plots of a --gmrtcal run: combined bandpass and flags of the targets."""
    figures = _gmrtcal_plots(run_root, site_dir, "gmrtcal_bandpass*.png", "Combined bandpass")
    for ms in (_mapping(target).get("ms") for target in _mapping(_gmrtcal_stage(run_root, "targets").get("targets")).values()):
        figures += _gmrtcal_plots(run_root, site_dir, "gmrtcal_flags_{}*.png".format(Path(str(ms)).name.removesuffix(".ms")),
                                  "Flags, " + Path(str(ms)).name.removesuffix(".ms"))
    if not figures:
        return ""
    return _section("Calibration plots", '<div class="gallery">{}</div>'.format(figures),
                    "The plots per scan are on the Calibration solutions page.")


def _gmrtcal_scan_rows(scans, solves):
    """Table rows of calibrator scans: preparation and the residual of the last solve."""
    rows = []
    for ms, item in sorted(scans.items()):
        item, solve = _mapping(item), _mapping(solves.get(ms))
        passes = [_mapping(p) for p in solve.get("passes") or []]
        last = passes[-1] if passes else solve
        flagged = last.get("flagged_after", last.get("flagged", item.get("flagged")))
        ranges = [v for v in _mapping(item.get("noisy")).get("ranges") or [] if isinstance(v, (list, tuple)) and len(v) == 2]
        rows.append((
            Path(ms).name.removesuffix(".ms"), ", ".join(sorted(_mapping(item.get("antennas")))) or "-",
            ", ".join("{:.0f}-{:.0f}".format(*v) for v in ranges) or "-", _percent(flagged), _percent(last.get("residual"))))
    return rows


_GMRTCAL_SCAN_HEADERS = ("Scan", "Antennas without signal", "Strong interference (MHz)", "#Flagged", "#Residual / model")


def _gmrtcal_sections(run_root, site_dir, report):
    """Sections of the Calibration page for a --gmrtcal run, from the results of its finished stages."""
    prepare, fluxcal, phasecal, targets = (
        _gmrtcal_stage(run_root, stage) for stage in ("prepare", "fluxcal", "phasecal", "targets"))
    sections = []

    def gallery(html):
        return '<div class="gallery">{}</div>'.format(html) if html else ""

    def details(title, html):
        return "<details><summary>{}</summary>{}</details>".format(_escape(title), html) if html else ""

    if prepare:
        band = [_float_or_none(v) for v in prepare.get("freqrange") or []]
        text = "Scans of the flux calibrators, from which the bandpass and the flux scale are derived."
        if len(band) == 2 and None not in band:
            text += " Used band: {:.1f}-{:.1f} MHz ({} channels).".format(*band, prepare.get("nchan"))
        content = _simple_table(_GMRTCAL_SCAN_HEADERS, _gmrtcal_scan_rows(
            _mapping(prepare.get("scans")), _mapping(fluxcal.get("scans"))))
        changed = sorted({
            "{} ({}: {:.2f})".format(ant, Path(ms).name.removesuffix(".ms"), ratio)
            for ms, scan in _mapping(fluxcal.get("scans")).items()
            for ant, ratio in _mapping(_mapping(scan).get("amplitude_ratios")).items()
            if _float_or_none(ratio) is not None and abs(ratio - 1) > 0.15})
        if changed:
            content += _note_html("Gain amplitude more than 15% different from the first scan: {}.".format(", ".join(changed)))
        content += gallery(_gmrtcal_plots(run_root, site_dir, "gmrtcal_bandpass*.png", "Combined bandpass"))
        scans = [Path(ms).name.removesuffix(".ms") for ms in _mapping(prepare.get("scans"))]
        content += details("Solutions and flags per scan", gallery("".join(
            _gmrtcal_plots(run_root, site_dir, "gmrtcal_{}_{}*.png".format(kind, scan), label + scan + "{}")
            for scan in sorted(scans) for kind, label in (
                ("complexgain_c2", "Bandpass, "), ("phaseonly_c2", "Phases, "), ("flags", "Flags, ")))))
        sections.append(_section("Flux calibrators and bandpass", content, text, section_id="fluxcal"))

    transfer = str(report.get("transfer") or "none")
    for name, result in sorted(_mapping(phasecal.get("phasecals")).items()):
        result = _mapping(result)
        flux, freq = _float_or_none(result.get("flux_density")), _float_or_none(result.get("frequency"))
        facts = []
        if flux is not None and freq is not None:
            facts.append("Flux density {:.3f} Jy at {:.0f} MHz".format(flux, freq))
            coefficients = result.get("coefficients") or []
            if len(coefficients) > 1 and _float_or_none(coefficients[1]) is not None:
                facts[-1] += ", spectral index {:.2f}".format(coefficients[1])
        facts.append({"none": "The gains are not applied to the targets (--gmrtcal-transfer none)",
                      "amplitude": "The amplitudes are applied to the targets",
                      "full": "The amplitudes and phases are applied to the targets"}.get(transfer, transfer))
        content = "".join("<p>{}.</p>".format(_escape(fact)) for fact in facts)
        content += gallery("".join(
            _gmrtcal_plots(run_root, site_dir, os.path.basename(str(h5)).removesuffix(".h5") + "*.png",
                           {"amplitude": "Amplitude relative to the flux calibrators", "phase": "Phase"}.get(kind, kind) + "{}")
            for kind, h5 in sorted(_mapping(result.get("h5")).items())))
        content += details("Scans", _simple_table(_GMRTCAL_SCAN_HEADERS, _gmrtcal_scan_rows(
            _mapping(result.get("preparation")), _mapping(result.get("solves")))))
        sections.append(_section("Phase calibrator {}".format(name), content,
                                 "Gains against a point source, one set per scan, interpolated in time for the targets."))

    rows, figures = [], ""
    for name, result in sorted(_mapping(targets.get("targets")).items()):
        result = _mapping(result)
        ms = str(result.get("ms") or "")
        noisy = [v for v in map(_float_or_none, _mapping(result.get("noisy")).values()) if v is not None]
        rows.append((name, ms, str(len(noisy)), _percent(result.get("flagged")),
                     "{} to {}".format(_percent(min(noisy)), _percent(max(noisy))) if noisy else "-"))
        figures += _gmrtcal_plots(run_root, site_dir, "gmrtcal_flags_{}*.png".format(Path(ms).name.removesuffix(".ms")),
                                  "Flags, " + name + "{}")
    if rows:
        sections.append(_section(
            "Targets", _simple_table(("Target", "Measurement set", "#Scans", "#Flagged", "#Strong interference per scan"), rows)
            + gallery(figures),
            "Calibrated data, the input of the self-calibration. The flagged fraction includes antennas without data.",
            section_id="targets"))
    return sections


def _calibration_page(site_dir, run_root, config, artifacts):
    title = _page_title(config, run_root)
    optional_pages = _optional_pages(config)
    ms_inputs = _as_list(config.get("ms"))
    calibration_sets = artifacts["calibration_sets"]
    closure_section = _closure_chi2_section(run_root, ms_inputs)
    closure_section += _treemf_section(run_root, site_dir, ms_inputs)
    closure_section += _polalign_section(run_root, site_dir, ms_inputs)
    closure_section += _noisy_solutions_section(run_root, ms_inputs)
    closure_section += _constant_interference_section(run_root, site_dir, ms_inputs)
    if _config_flag(config, "gmrtcal"):
        sections = _gmrtcal_sections(run_root, site_dir, _meerkatcal_report(config) or {})
        body = "\n".join(sections) or '<p class="empty">No calibration stage has finished yet.</p>'
        _write_page(site_dir / "calibration.html", title, "calibration.html", body,
                    subtitle="Calibration solutions / {}".format(run_root.name), optional_pages=optional_pages)
        return
    all_cycles = sorted(
        {cycle for _, cycles in calibration_sets for cycle in cycles},
        key=_cycle_sort_key,
    )
    if not calibration_sets:
        body = (
            '<p class="empty">No calibration plots are available.</p>'
            '<p class="page-intro">For restart runs using <code>--start=N</code>, '
            'existing plots from cycles before N are included when present; '
            'plots from cycle N onward are shown only if produced during the current run.</p>'
        ) + closure_section
        _write_page(
            site_dir / "calibration.html",
            title,
            "calibration.html",
            body,
            optional_pages=optional_pages,
        )
        return

    rows = []
    direction_counts = []
    cycle_headers = "".join("<th scope=\"col\">Cycle {}</th>".format(_escape(cycle)) for cycle in all_cycles)
    for index, (directory, cycles) in enumerate(calibration_sets, start=1):
        dataset_slug = "ms-{:02d}".format(index)
        dataset_name = _configured_ms_label(
            directory.name.removeprefix("solution_plots_"), ms_inputs
        )
        cells = []
        all_entries = [(path, cycle) for cycle in all_cycles for path in cycles.get(cycle, [])]
        series = _solution_series(all_entries)
        blink_page = None
        if series:
            blink_page = _series_blink_page(
                site_dir, title, dataset_name, dataset_slug, series, optional_pages=optional_pages
            ).name
        for cycle in all_cycles:
            paths = cycles.get(cycle, [])
            if not paths:
                cells.append('<td class="muted">-</td>')
                continue
            cycle_slug = "cycle-{}".format(cycle)
            page_slug = "{}-{}.html".format(dataset_slug, cycle_slug)
            _plot_page(
                site_dir,
                run_root,
                title,
                dataset_name,
                page_slug[:-5],
                "Cycle {}".format(cycle) if cycle != "other" else "Other plots",
                [(path, cycle) for path in paths],
                optional_pages=optional_pages,
                blink_page=blink_page,
                blink_keys=frozenset(series),
            )
            cells.append(
                '<td><a href="calibration/{}">{} plots</a></td>'.format(
                    _escape(page_slug), len(paths)
                )
            )
        all_slug = "{}-all".format(dataset_slug)
        _plot_page(
            site_dir,
            run_root,
            title,
            dataset_name,
            all_slug,
            "All cycles",
            all_entries,
            optional_pages=optional_pages,
            default_sort="cycle",
            blink_page=blink_page,
            blink_keys=frozenset(series),
        )
        blink_cell = (
            '<td><a href="calibration/{}">{} series</a></td>'.format(_escape(blink_page), len(series))
            if blink_page else '<td class="muted">-</td>'
        )
        rows.append(
            '<tr class="dataset-row" data-search="{}"><th scope="row"><code>{}</code></th>{}'
            '<td><a href="calibration/{}.html">{} plots</a></td>{}</tr>'.format(
                _escape(dataset_name), _escape(dataset_name), "".join(cells),
                _escape(all_slug), len(all_entries), blink_cell,
            )
        )
        counts = defaultdict(lambda: [0, set()])
        for path, cycle in all_entries:
            direction = _plot_direction_index(path.name)
            if direction is not None:
                counts[direction][0] += 1
                counts[direction][1].add(cycle)
        if counts:
            direction_counts.append((dataset_name, all_slug, counts))

    sections = [
        _section(
            "Solutions by cycle",
            _filter_input(".dataset-row", "Filter measurement sets")
            + '<div class="table-scroll"><table class="data-table"><thead><tr><th scope="col">Measurement set</th>{}<th scope="col">All cycles</th><th scope="col">Blink over cycles</th></tr></thead><tbody>{}</tbody></table></div>'.format(
                cycle_headers, "".join(rows)
            ),
            "Open a cycle page, or all cycles of a measurement set on one page, to view, filter and reorder the "
            "solutions. Blink over cycles shows one solution plot (solution type, plot type, direction) from "
            "cycle to cycle, to see how the solutions change during the self-calibration.",
        )
    ]
    if closure_section:
        sections.append(closure_section)
    if direction_counts:
        directions = sorted({d for _, _, counts in direction_counts for d in counts})
        header = "".join(
            '<th scope="col"><code>{}</code></th>'.format(_escape(name))
            for name, _, _ in direction_counts
        )
        direction_rows = []
        for direction in directions:
            cells = []
            for _, all_slug, counts in direction_counts:
                if direction not in counts:
                    cells.append('<td class="muted">-</td>')
                    continue
                count, direction_cycles = counts[direction]
                cells.append(
                    '<td><a href="calibration/{}.html#sort=cycle&amp;filter=dir-{:02d}">{} in {}</a></td>'.format(
                        _escape(all_slug), direction,
                        "{} plot{}".format(count, "" if count == 1 else "s"),
                        "{} cycle{}".format(len(direction_cycles), "" if len(direction_cycles) == 1 else "s"),
                    )
                )
            direction_rows.append(
                '<tr><th scope="row">Dir{:02d}</th>{}</tr>'.format(direction, "".join(cells))
            )
        sections.append(_section(
            "Solutions by direction",
            '<div class="table-scroll"><table class="data-table"><thead><tr><th scope="col">Direction</th>{}</tr></thead><tbody>{}</tbody></table></div>'.format(
                header, "".join(direction_rows)
            ),
            "Each link opens all solutions of one direction, ordered by cycle. "
            "The direction positions are listed on the Directions page.",
        ))

    body = (
        '<p class="page-intro">Calibration plots are split into local pages per measurement set. Plots can be filtered by type or direction and ordered by cycle, direction or solution type, and the same plot can be blinked over the selfcal cycles.</p>\n'
        + "\n".join(sections)
    )
    _write_page(
        site_dir / "calibration.html",
        title,
        "calibration.html",
        body,
        subtitle="Calibration solutions / {}".format(run_root.name),
        optional_pages=optional_pages,
    )


def _read_bandpass_soltab(solset, solution_name, np):
    if solution_name not in solset._v_children:
        return None
    group = solset._v_children[solution_name]
    children = group._v_children
    required_axes = ("time", "freq", "ant", "pol")
    missing_axes = [axis for axis in required_axes if axis not in children]
    if "val" not in children:
        raise _BandpassDataError("{} has no value array.".format(solution_name))
    if missing_axes:
        raise _BandpassDataError(
            "{} is missing axis arrays: {}.".format(
                solution_name, ", ".join(missing_axes)
            )
        )

    frequencies = np.asarray(children["freq"][:], dtype=float)
    antennas = [_decode_bandpass_label(value) for value in children["ant"][:]]
    polarizations = [_decode_bandpass_label(value) for value in children["pol"][:]]
    times = children["time"][:]
    has_direction_axis = "dir" in children
    directions = (
        [_decode_bandpass_label(value) for value in children["dir"][:]]
        if has_direction_axis
        else ["Direction"]
    )
    if not frequencies.size or not antennas or not polarizations or not directions:
        raise _BandpassDataError(
            "{} has an empty frequency, antenna, direction, or polarization axis.".format(
                solution_name
            )
        )
    if len(set(antennas)) != len(antennas):
        raise _BandpassDataError("{} has duplicate antenna labels.".format(solution_name))
    if len(set(polarizations)) != len(polarizations):
        raise _BandpassDataError(
            "{} has duplicate polarization labels.".format(solution_name)
        )
    if len(set(directions)) != len(directions):
        raise _BandpassDataError(
            "{} has duplicate direction labels.".format(solution_name)
        )

    values = np.asarray(children["val"][:], dtype=float)
    # H5parms record their axis order in val.attrs['AXES']; put the axes in
    # the time, freq, ant, (dir,) pol order assumed below.
    axis_permutation = _standard_axis_permutation(_soltab_axes(children["val"]), values.ndim)
    if axis_permutation is not None:
        values = np.transpose(values, axis_permutation)
    expected_shape = (
        len(times),
        len(frequencies),
        len(antennas),
        len(directions),
        len(polarizations),
    )
    if values.ndim == 4 and not has_direction_axis:
        values = np.expand_dims(values, axis=3)
    if values.shape != expected_shape:
        raise _BandpassDataError(
            "{} has value shape {}, expected {}.".format(
                solution_name, values.shape, expected_shape
            )
        )
    if not len(times):
        raise _BandpassDataError("{} has no time samples.".format(solution_name))

    weights = None
    if "weight" in children:
        weights = np.asarray(children["weight"][:], dtype=float)
        if axis_permutation is not None and weights.ndim == len(axis_permutation):
            weights = np.transpose(weights, axis_permutation)
        if weights.ndim == 4 and not has_direction_axis:
            weights = np.expand_dims(weights, axis=3)
        if weights.shape != expected_shape:
            raise _BandpassDataError(
                "{} has weight shape {}, expected {}.".format(
                    solution_name, weights.shape, expected_shape
                )
            )

    finite_frequency_indices = np.flatnonzero(np.isfinite(frequencies))
    if not finite_frequency_indices.size:
        raise _BandpassDataError(
            "{} has no finite frequency values.".format(solution_name)
        )
    original_valid = np.isfinite(values) & np.isfinite(frequencies)[None, :, None, None, None]
    if weights is not None:
        original_valid &= np.isfinite(weights) & (weights > 0)
    valid_count = int(np.count_nonzero(original_valid))
    total_count = int(values.size)
    frequency_order = finite_frequency_indices[
        np.argsort(frequencies[finite_frequency_indices])
    ]
    frequencies_mhz = (frequencies[frequency_order] / 1e6).tolist()
    values = values[:, frequency_order, :, :, :]
    if weights is not None:
        weights = weights[:, frequency_order, :, :, :]

    series = {}
    for direction_index, direction in enumerate(directions):
        direction_values = values[:, :, :, direction_index, :]
        valid = np.isfinite(direction_values)
        if weights is not None:
            direction_weights = weights[:, :, :, direction_index, :]
            valid &= np.isfinite(direction_weights) & (direction_weights > 0)

        if solution_name == "amplitude000":
            masked_values = np.ma.array(direction_values, mask=~valid)
            reduced = np.ma.median(masked_values, axis=0).filled(np.nan)
        else:
            cosine_sum = np.sum(
                np.cos(np.where(valid, direction_values, 0.0)) * valid, axis=0
            )
            sine_sum = np.sum(
                np.sin(np.where(valid, direction_values, 0.0)) * valid, axis=0
            )
            valid_times = np.sum(valid, axis=0)
            coherence = np.hypot(cosine_sum, sine_sum) / np.maximum(valid_times, 1)
            reduced = np.arctan2(sine_sum, cosine_sum)
            reduced[(valid_times == 0) | (coherence < 1e-8)] = np.nan

        reduced = np.asarray(reduced, dtype=float)
        antenna_series = {}
        for antenna_index, antenna in enumerate(antennas):
            antenna_series[antenna] = {
                polarization: [
                    float(value) if math.isfinite(float(value)) else None
                    for value in reduced[:, antenna_index, polarization_index]
                ]
                for polarization_index, polarization in enumerate(polarizations)
            }
        series[direction] = antenna_series

    return {
        "frequencies_mhz": [float(value) for value in frequencies_mhz],
        "directions": directions,
        "antennas": antennas,
        "polarizations": polarizations,
        "series": series,
        "weights_available": weights is not None,
        "valid_count": valid_count,
        "total_count": total_count,
    }


_STANDARD_SOLTAB_AXES = ("time", "freq", "ant", "dir", "pol")


def _soltab_axes(value_node):
    """Axis names from an h5parm value array's AXES attribute, or None."""
    try:
        axes = value_node.attrs["AXES"]
    except (KeyError, AttributeError):
        return None
    if isinstance(axes, bytes):
        axes = axes.decode("utf-8", errors="replace")
    names = [name.strip() for name in str(axes).split(",") if name.strip()]
    return names or None


def _standard_axis_permutation(axes, ndim):
    """Transpose order that puts known axes in time, freq, ant, dir, pol order.

    Returns None when the order already matches or the axes are not usable.
    """
    if not axes or len(axes) != ndim or len(set(axes)) != len(axes):
        return None
    if not set(axes) <= set(_STANDARD_SOLTAB_AXES):
        return None
    target = [axis for axis in _STANDARD_SOLTAB_AXES if axis in axes]
    if target == list(axes):
        return None
    return [axes.index(axis) for axis in target]


def _decode_bandpass_label(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _read_bandpass_h5(path):
    cache = DerivedDataCache(path, "original-sample-bandpass-v1")
    saved = cache.load()
    if saved is not None:
        if _valid_bandpass_cache(saved):
            return saved
        report_warning("Ignoring invalid cached bandpass data for {}.".format(path))
    try:
        import numpy as np
        import tables
    except ImportError as exc:
        raise _BandpassDataError(
            "Reading bandpass H5 files requires NumPy and PyTables."
        ) from exc

    try:
        with tables.open_file(path, mode="r") as handle:
            if "sol000" not in handle.root._v_children:
                raise _BandpassDataError("H5Parm has no sol000 solution set.")
            solset = handle.root._v_children["sol000"]
            solutions = {}
            for solution_name, key in (
                ("amplitude000", "amplitude"),
                ("phase000", "phase"),
            ):
                solution = _read_bandpass_soltab(solset, solution_name, np)
                if solution is not None:
                    solutions[key] = solution
            if not solutions:
                raise _BandpassDataError(
                    "H5Parm contains neither amplitude000 nor phase000 solutions."
                )
            cache.save(solutions)
            return solutions
    except _BandpassDataError:
        raise
    except (
        tables.HDF5ExtError,
        tables.NoSuchNodeError,
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
    ) as exc:
        raise _BandpassDataError(
            "Could not read {}: {}".format(path.name, exc)
        ) from exc


def _valid_bandpass_cache(solutions):
    if not solutions or not set(solutions).issubset({"amplitude", "phase"}):
        return False
    try:
        for solution in solutions.values():
            if not isinstance(solution, dict):
                return False
            for field in ("valid_count", "total_count"):
                if not isinstance(solution[field], int) or solution[field] < 0:
                    return False
            if solution["valid_count"] > solution["total_count"]:
                return False
            if not isinstance(solution["weights_available"], bool):
                return False
            frequencies = solution["frequencies_mhz"]
            if not isinstance(frequencies, list) or not frequencies or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) for value in frequencies
            ):
                return False
            for key in ("directions", "antennas", "polarizations"):
                labels = solution[key]
                if not isinstance(labels, list) or not labels or not all(
                    isinstance(value, str) for value in labels
                ) or len(set(labels)) != len(labels):
                    return False
            for direction in solution["directions"]:
                for antenna in solution["antennas"]:
                    for polarization in solution["polarizations"]:
                        values = solution["series"][direction][antenna][polarization]
                        if not isinstance(values, list) or len(values) != len(frequencies) or not all(
                            value is None or (
                                isinstance(value, (int, float)) and not isinstance(value, bool)
                                and math.isfinite(value)
                            ) for value in values
                        ):
                            return False
    except (KeyError, TypeError):
        return False
    return True


def _configured_ms_label(path, ms_inputs):
    name = Path(path).name
    identity_name = _ms_identity_name(name)
    matches = [
        Path(measurement_set).name
        for measurement_set in ms_inputs
        if _ms_identity_name(Path(measurement_set).name) == identity_name
    ]
    return matches[0] if len(matches) == 1 else name


def _bandpass_label(path, ms_inputs):
    filename = path.name.casefold()
    direct_matches = [
        Path(measurement_set).name
        for measurement_set in ms_inputs
        if Path(measurement_set).name
        and filename.endswith(
            (Path(measurement_set).name + ".h5").casefold()
        )
    ]
    if len(direct_matches) == 1:
        return direct_matches[0]
    label = path.stem
    if label.casefold().startswith("bandpass_"):
        label = label[len("bandpass_"):]
    label = re.sub(r"^(?:sky)?selfcalcycle\d+_", "", label, flags=re.IGNORECASE)
    return _configured_ms_label(label or path.name, ms_inputs)


def _bandpass_summary(solutions):
    antennas = []
    polarizations = []
    directions = []
    frequencies = []
    total_count = 0
    valid_count = 0
    weights_available = True
    channels = []
    for name in ("amplitude", "phase"):
        solution = solutions.get(name)
        if solution is None:
            continue
        for key, target in (
            ("antennas", antennas),
            ("polarizations", polarizations),
            ("directions", directions),
        ):
            for value in solution[key]:
                if value not in target:
                    target.append(value)
        frequencies.extend(solution["frequencies_mhz"])
        channels.append((name, len(solution["frequencies_mhz"])))
        total_count += solution["total_count"]
        valid_count += solution["valid_count"]
        weights_available &= solution["weights_available"]

    flagged_percent = (
        100.0 * (total_count - valid_count) / total_count
        if weights_available and total_count
        else None
    )
    return {
        "antennas": antennas,
        "polarizations": polarizations,
        "directions": directions,
        "channels": channels,
        "frequency_min_mhz": min(frequencies) if frequencies else None,
        "frequency_max_mhz": max(frequencies) if frequencies else None,
        "flagged_percent": flagged_percent,
        "weights_available": weights_available,
    }


def _bandpass_frequency_range(summary):
    frequency_min = summary["frequency_min_mhz"]
    frequency_max = summary["frequency_max_mhz"]
    if frequency_min is None or frequency_max is None:
        return "Unknown"
    if frequency_min == frequency_max:
        return "{:.5f} MHz".format(frequency_min)
    return "{:.5f} to {:.5f} MHz".format(frequency_min, frequency_max)


def _bandpass_detail_page(
    site_dir,
    title,
    dataset_name,
    page_name,
    solutions,
    summary,
    optional_pages=(),
):
    bandpass_dir = site_dir / "bandpass"
    page_path = bandpass_dir / page_name
    channels_text = " / ".join(
        "{} {}".format(name, count) for name, count in summary["channels"]
    )
    flagged_text = (
        "{:.1f}%".format(summary["flagged_percent"])
        if summary["flagged_percent"] is not None
        else "Unavailable"
    )
    stats = (
        ("Frequency range", _bandpass_frequency_range(summary)),
        ("Channels", channels_text or "Unavailable"),
        ("Antennas", str(len(summary["antennas"]))),
        ("Polarizations", ", ".join(summary["polarizations"]) or "Unavailable"),
        ("Directions", str(len(summary["directions"]))),
        ("Flagged / invalid original samples", flagged_text),
    )
    summary_html = '<div class="bandpass-summary">{}</div>'.format(
        "".join(
            '<div class="bandpass-stat"><strong>{}</strong><span>{}</span></div>'.format(
                _escape(label), _escape(value)
            )
            for label, value in stats
        )
    )
    controls_html = (
        '<div class="bandpass-controls">'
        '<label for="bandpass-antenna">Antenna<select id="bandpass-antenna"></select></label>'
        '<label for="bandpass-reference-antenna">Phase reference antenna'
        '<select id="bandpass-reference-antenna"></select></label>'
        '<label for="bandpass-polarization">Polarization<select id="bandpass-polarization"></select></label>'
        '<label id="bandpass-direction-label" for="bandpass-direction">'
        'Direction<select id="bandpass-direction"></select></label>'
        '<div class="bandpass-range-group" role="group" aria-label="Plot y-axis ranges">'
        '<fieldset class="bandpass-range-controls">'
        '<legend>Amplitude Y range</legend>'
        '<label for="bandpass-amplitude-y-min">Min'
        '<input id="bandpass-amplitude-y-min" type="number" step="any" inputmode="decimal" '
        'placeholder="Auto" aria-describedby="bandpass-amplitude-range-hint '
        'bandpass-amplitude-range-error"></label>'
        '<label for="bandpass-amplitude-y-max">Max'
        '<input id="bandpass-amplitude-y-max" type="number" step="any" inputmode="decimal" '
        'placeholder="Auto" aria-describedby="bandpass-amplitude-range-hint '
        'bandpass-amplitude-range-error"></label>'
        '<p id="bandpass-amplitude-range-hint" class="bandpass-range-hint">'
        'Blank endpoints use automatic scaling.</p>'
        '<p id="bandpass-amplitude-range-error" class="bandpass-range-error" '
        'role="status" aria-live="polite" hidden></p>'
        '</fieldset>'
        '<fieldset class="bandpass-range-controls">'
        '<legend>Phase Y range (degrees)</legend>'
        '<label for="bandpass-phase-y-min">Min'
        '<input id="bandpass-phase-y-min" type="number" step="any" inputmode="decimal" '
        'placeholder="-180" aria-describedby="bandpass-phase-range-hint '
        'bandpass-phase-range-error"></label>'
        '<label for="bandpass-phase-y-max">Max'
        '<input id="bandpass-phase-y-max" type="number" step="any" inputmode="decimal" '
        'placeholder="180" aria-describedby="bandpass-phase-range-hint '
        'bandpass-phase-range-error"></label>'
        '<p id="bandpass-phase-range-hint" class="bandpass-range-hint">'
        'Blank endpoints keep the default -180 to 180 degree range.</p>'
        '<p id="bandpass-phase-range-error" class="bandpass-range-error" '
        'role="status" aria-live="polite" hidden></p>'
        '</fieldset>'
        '</div>'
        '</div>'
    )
    charts_html = (
        '<div class="bandpass-chart-card"><h2>Amplitude</h2>'
        '<p>Dimensionless gain amplitude versus frequency.</p>'
        '<svg id="bandpass-amplitude" class="bandpass-chart" viewBox="0 0 940 330"></svg></div>'
        '<div class="bandpass-chart-card"><h2>Phase</h2>'
        '<p>Phase relative to the selected reference antenna, wrapped to [-180, 180] degrees. The reference itself is zero.</p>'
        '<svg id="bandpass-phase" class="bandpass-chart" viewBox="0 0 940 330"></svg></div>'
    )
    overlay_html = (
        '<section class="overlay-view" aria-labelledby="bandpass-overlay-heading">'
        '<div class="section-heading"><h2 id="bandpass-overlay-heading">All antennas</h2></div>'
        '<p class="bandpass-note">Amplitude and phase of all antennas overlaid for one polarization. '
        'Phases are relative to the phase reference antenna selected above. '
        'Use the antenna list to include or exclude antennas; hover a curve or '
        'list entry to highlight that antenna.</p>'
        '<div class="bandpass-controls">'
        '<label for="bandpass-overlay-polarization">Polarization'
        '<select id="bandpass-overlay-polarization"></select></label>'
        '</div>'
        + _overlay_layout_html(
            (
                ("bandpass-overlay-amplitude", "Amplitude, all antennas",
                 "Dimensionless gain amplitude versus frequency."),
                ("bandpass-overlay-phase", "Phase, all antennas",
                 "Phase relative to the selected reference antenna, wrapped to [-180, 180] degrees."),
            ),
            "bandpass-overlay-antennas",
        )
        + '</section>'
    )
    note = (
        "Each curve is one antenna and polarization. Time samples are collapsed "
        "to a median amplitude and circular-mean phase. The phase plot subtracts "
        "the selected reference antenna at each frequency for the same direction "
        "and polarization; flagged or invalid target/reference samples are left as gaps. "
        "The flagged/invalid percentage counts original time-frequency-antenna-direction-polarization "
        "samples before collapse, not missing plot points or incoherent reduced phases."
    )
    if not summary["weights_available"]:
        note += " At least one solution table has no weight/flag axis, so only non-finite samples can be omitted."
    data_json = _script_json(solutions)
    body = (
        '<p class="page-intro"><a href="../bandpass.html">&larr; Back to Bandpass index</a> / {}.</p>'.format(
            _escape(dataset_name)
        )
        + summary_html
        + controls_html
        + charts_html
        + '<p class="bandpass-note">{}</p>'.format(_escape(note))
        + overlay_html
        + '<script type="application/json" id="bandpass-data">{}</script>'.format(
            data_json
        )
    )
    _write_page(
        page_path,
        title,
        "bandpass.html",
        body,
        nested=True,
        subtitle="Bandpass solutions / {}".format(dataset_name),
        optional_pages=optional_pages,
    )
    return page_path


def _bandpass_page(site_dir, run_root, config, artifacts):
    title = _page_title(config, run_root)
    optional_pages = _optional_pages(config)
    rows = []
    ms_inputs = _as_list(config.get("ms"))
    bandpass_entries = [
        (path, _bandpass_label(path, ms_inputs))
        for path in artifacts.get("bandpass_files", [])
    ]
    meerkatcal_bandpass = getattr(config, "meerkatcal_bandpass", None)
    if meerkatcal_bandpass is not None and meerkatcal_bandpass not in [
        path for path, _ in bandpass_entries
    ]:
        calibrators = _string_list(
            _mapping((_meerkatcal_report(config) or {}).get("roles")).get("bpcal")
        )
        bandpass_entries.append((
            meerkatcal_bandpass,
            "{} bandpass{}".format(
                _report_telescope(_meerkatcal_report(config)),
                " ({})".format(", ".join(calibrators)) if calibrators else ""
            ),
        ))
    for index, (path, dataset_name) in enumerate(bandpass_entries, start=1):
        try:
            solutions = _read_bandpass_h5(path)
        except _BandpassDataError as exc:
            report_warning("Bandpass data unavailable for {}: {}".format(path, exc))
            rows.append(
                '<tr><th scope="row"><code>{}</code></th>'
                '<td colspan="6" class="bandpass-error">Bandpass data unavailable: {}</td></tr>'.format(
                    _escape(dataset_name), _escape(exc)
                )
            )
            continue

        summary = _bandpass_summary(solutions)
        detail_page = _bandpass_detail_page(
            site_dir,
            title,
            dataset_name,
            "ms-{:02d}.html".format(index),
            solutions,
            summary,
            optional_pages=optional_pages,
        )
        channel_text = " / ".join(
            "{} {}".format(name, count) for name, count in summary["channels"]
        )
        flagged_text = (
            "{:.1f}%".format(summary["flagged_percent"])
            if summary["flagged_percent"] is not None
            else "Unavailable"
        )
        rows.append(
            '<tr><th scope="row"><code>{}</code></th>'
            '<td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>'
            '<td><a href="{}">View 1D plots</a></td></tr>'.format(
                _escape(dataset_name),
                len(summary["antennas"]),
                _escape(", ".join(summary["polarizations"]) or "Unavailable"),
                _escape(channel_text or "Unavailable"),
                _escape(_bandpass_frequency_range(summary)),
                _escape(flagged_text),
                _escape(_relative_url(detail_page, site_dir)),
            )
        )

    if rows:
        solutions_html = (
            '<div class="table-scroll"><table class="data-table"><thead><tr>'
            '<th scope="col">Measurement set</th><th scope="col">Antennas</th>'
            '<th scope="col">Polarizations</th><th scope="col">Channels</th>'
            '<th scope="col">Frequency coverage</th><th scope="col">Flagged / invalid original samples</th>'
            '<th scope="col">Plots</th></tr></thead><tbody>{}</tbody></table></div>'.format(
                "".join(rows)
            )
        )
    else:
        solutions_html = (
            '<p class="empty">Bandpass was enabled, but no per-measurement-set '
            'bandpass H5 files were found under h5_solutions/.</p>'
        )
    body = (
        '<p class="page-intro">Select a measurement set to inspect its bandpass. '
        'Each detail page shows one-dimensional amplitude and phase curves versus '
        'frequency for a selected antenna and polarization, and all antennas overlaid.</p>\n'
        + _section(
            "Bandpass solutions",
            solutions_html,
            "{} H5 product{} found.".format(
                len(bandpass_entries),
                "" if len(bandpass_entries) == 1 else "s",
            ),
        )
    )
    _write_page(
        site_dir / "bandpass.html",
        title,
        "bandpass.html",
        body,
        subtitle="Bandpass solutions / {}".format(run_root.name),
        optional_pages=optional_pages,
    )


# ---------------------------------------------------------------------------
# Calibration modes (--meerkatcal, --vlacal): Polarisation page
# ---------------------------------------------------------------------------

_MEERKATCAL_REPORT_JSON = Path("misc") / "meerkatcal_report.json"
# written by --vlacal (historical VLA), same keys plus VLA-specific ones
_VLACAL_REPORT_JSON = Path("misc") / "vlacal_report.json"
_GMRTCAL_REPORT_JSON = Path("misc") / "gmrtcal_report.json"
_OVERLAY_MAX_POINTS = 1000
_XF_PERSCAN_WARNING_DEG = 5.0
_MJD_UNIX_OFFSET_SECONDS = 40587 * 86400.0
_MEERKATCAL_LEVELS = {
    "standard": "delay, bandpass and gains",
    "leakage": "delay, bandpass, gains and leakage",
    "full": "delay, bandpass, gains, leakage and polarisation angle (xfsolve, cross-hand phase)",
}
# --vlacal levels (historical VLA: no delay solve, flux scale from the flux calibrator gains)
_VLACAL_LEVELS = {
    "none": "gain curve, flux scale (bandpass) and gains, no polarisation calibration",
    "leakage": "gain curve, flux scale (bandpass), gains and leakage (D+QU)",
    "full": "gain curve, flux scale (bandpass), gains, leakage (D+QU) and polarisation angle (R-L phase, xfsolve)",
}
_MEERKATCAL_ANGLES = {
    "celestial": "celestial: model of the polarisation calibrator (3C286 / 3C138)",
    "diode": "noise diode",
    "nullv": "Stokes V = 0 on a polarised source",
}
_MEERKATCAL_FLAG_STAGES = ("prepare", "bandpass", "leakage", "phasecal", "targets")


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _string_list(value):
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None and str(item)]
    return []


def _float_or_none(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _format_number(value, spec="{:.2f}", scale=1.0, suffix=""):
    number = _float_or_none(value)
    if number is None:
        return "n/a"
    return spec.format(number * scale) + suffix


def _script_json(data):
    """Strict JSON for a <script type="application/json"> block."""
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return (
        text.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _run_relative_file(run_root, value):
    """An existing file named in meerkatcal_report.json (relative to the run directory)."""
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value.strip())
    if not path.is_absolute():
        path = run_root / path
    try:
        return path if path.is_file() else None
    except OSError:
        return None


def _report_telescope(report):
    """Telescope of a calibration report JSON (meerkatcal_report.json has no telescope key)."""
    return str(_mapping(report).get("telescope") or "MeerKAT")


def _attach_meerkatcal_report(config, run_root):
    """Load misc/meerkatcal_report.json (--meerkatcal), misc/vlacal_report.json (--vlacal) or
    misc/gmrtcal_report.json (--gmrtcal), written at the end of every run."""
    path = next((run_root / name for name in (_MEERKATCAL_REPORT_JSON, _VLACAL_REPORT_JSON, _GMRTCAL_REPORT_JSON)
                 if (run_root / name).is_file()), None)
    if path is None:
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        report_warning("Could not read {}: {}".format(path, exc))
        return
    if not isinstance(report, dict):
        report_warning("Ignoring {}: expected a JSON object.".format(path))
        return
    config.meerkatcal_report = report
    config.meerkatcal_bandpass = _run_relative_file(run_root, report.get("bandpass_h5"))


_SOLUTION_SETTINGS_JSON = Path("misc") / "solution_settings.json"


def _attach_solution_settings(config, run_root):
    """Load misc/solution_settings.json (submods/h5_helpers/solution_settings.py), if present."""
    path = run_root / _SOLUTION_SETTINGS_JSON
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        report_warning("Could not read {}: {}".format(path, exc))
        return
    if not isinstance(data, dict) or not isinstance(data.get("solves"), list):
        report_warning("Ignoring {}: expected a JSON object with a 'solves' list.".format(path))
        return
    config.solution_settings = data


def _solint_quantity_format(quantity):
    """(scale, unit) for displaying errors of a quantity: phase in mrad, log amplitude in %."""
    return (1e3, " mrad") if quantity == "phase" else (100.0, " %")


def _solint_value(value, quantity, spec="{:.3g}"):
    scale, unit = _solint_quantity_format(quantity)
    number = _float_or_none(value)
    if number is not None and abs(number * scale) < 1e-4:
        return "0" + unit
    return _format_number(value, spec, scale, unit)


def _solint_seconds(value):
    number = _float_or_none(value)
    if number is None:
        return "n/a"
    if number >= 600:
        return "{:.3g} min".format(number / 60.0)
    return "{:.3g} s".format(number)


def _solint_triplet(values, formatter):
    values = values if isinstance(values, (list, tuple)) and len(values) == 3 else (None, None, None)
    if _float_or_none(values[1]) is None:
        return "n/a"
    return '{} <span class="muted">({} - {})</span>'.format(
        _escape(formatter(values[1])), _escape(formatter(values[0])), _escape(formatter(values[2]))
    )


def _solint_solve_label(rec):
    return "{}{}".format(rec.get("soltype", "?"), rec.get("slot", ""))


def _solint_settings_text(rec):
    settings = _mapping(rec.get("settings"))
    parts = []
    smooth = _float_or_none(settings.get("smoothness_hz"))
    if smooth:
        parts.append("smoothness {:g} MHz".format(smooth / 1e6))
    if settings.get("antennaconstraint"):
        parts.append("antennaconstraint {}".format(settings.get("antennaconstraint")))
    return ", ".join(parts) if parts else "n/a"


def _solint_noise_text(summ, quantity):
    noise = _float_or_none((summ.get("noise_rms") or [None, None, None])[1])
    n_valid = int(summ.get("n_valid") or 0)
    n_upper = int(summ.get("n_upper_limit") or 0) - int(summ.get("n_hidden_fast") or 0)
    if noise is not None and not (n_valid and n_upper > n_valid / 2):
        return _solint_value(noise, quantity)
    upper = _float_or_none((summ.get("noise_rms_upper") or [None, None, None])[1])
    if upper is not None:
        return "< " + _solint_value(upper, quantity)
    return "n/a"


def _solint_summary_rows(solves):
    rows = []
    for rec in solves:
        quantities = _mapping(rec.get("quantities"))
        for quantity in ("phase", "amplitude"):
            summ = _mapping(quantities.get(quantity))
            if not summ:
                continue
            n_valid = int(summ.get("n_valid") or 0)
            n_upper = int(summ.get("n_upper_limit") or 0)
            n_lower = int(summ.get("n_lower_limit") or 0)
            n_xxyy = sum(
                1 for e in summ.get("per_antenna", [])
                if isinstance(e, dict) and e.get("valid") and e.get("noise_source", "fit") not in ("fit", "frequency bound")
            )
            n_fbound = sum(
                1 for e in summ.get("per_antenna", [])
                if isinstance(e, dict) and e.get("valid") and e.get("noise_source") == "frequency bound"
            )
            n_capped = sum(
                1 for e in summ.get("per_antenna", [])
                if isinstance(e, dict) and e.get("valid")
                and any(str(f).startswith("polarisation-difference noise exceeds") for f in e.get("flags") or [])
            )
            n_fast = int(summ.get("n_hidden_fast") or 0)
            limit_bits = []
            if n_fast:
                limit_bits.append("{} change faster than the interval".format(n_fast))
            if n_upper - n_fast:
                limit_bits.append("{} upper limit".format(n_upper - n_fast))
            if n_lower:
                limit_bits.append("{} lower limit".format(n_lower))
            if n_xxyy:
                limit_bits.append("{} noise from the polarisation difference".format(n_xxyy))
            if n_capped:
                limit_bits.append("{} of those capped by the frequency bound (polarisation difference contains "
                                  "real XX/YY changes)".format(n_capped))
            if n_fbound:
                limit_bits.append("{} noise limit from the frequency direction".format(n_fbound))
            used = _float_or_none(rec.get("solint_s"))
            suggested = summ.get("m_opt_bounded")
            suggested_s = [None if _float_or_none(v) is None or used is None else v * used
                           for v in (suggested or [None, None, None])]
            err_now = (summ.get("err_rms_now") or [None, None, None])[1]
            err_opt = (summ.get("err_rms_opt") or [None, None, None])[1]
            qa = _mapping(rec.get("qa"))
            qa_text = _qa_text(qa) if qa and "error" not in qa else ("error: {}".format(qa.get("error")) if qa else "-")
            search = "cycle {} {} {}".format(rec.get("cycle"), _solint_solve_label(rec), quantity)
            rows.append(
                '<tr class="solint-row" data-search="{search}">'
                '<td class="numeric">{cycle}</td><td><code>{solve}</code></td><td>{quantity}</td>'
                '<td class="numeric">{used}</td><td>{settings}</td>'
                '<td class="numeric">{noise}</td><td class="numeric">{var}</td><td class="numeric">{beta}</td>'
                '<td>{suggested}</td><td class="numeric">{err}</td><td>{limits}</td><td>{qa}</td></tr>'.format(
                    search=_escape(search),
                    cycle=_escape(rec.get("cycle")),
                    solve=_escape(_solint_solve_label(rec)),
                    quantity=_escape(quantity),
                    used=_escape(_solint_seconds(used)),
                    settings=_escape(_solint_settings_text(rec)),
                    noise=_escape(_solint_noise_text(summ, quantity)),
                    var=_escape(_solint_value((summ.get("var_rms_now") or [None] * 3)[1], quantity)),
                    beta=_escape(_format_number((summ.get("beta") or [None] * 3)[1], "{:.2f}")),
                    suggested=("&ge; " if n_valid and n_lower > n_valid / 2 else
                               "&le; " if n_valid and n_upper > n_valid / 2 else "")
                    + _solint_triplet(suggested_s, _solint_seconds),
                    err="{} &rarr; {}".format(
                        _escape(_solint_value(err_now, quantity)), _escape(_solint_value(err_opt, quantity))
                    ),
                    limits=_escape("of {} antennas: {}".format(n_valid, ", ".join(limit_bits))
                                   if limit_bits else "none"),
                    qa=_escape(qa_text),
                )
            )
    return rows


def _solint_antenna_table(rec, quantity):
    summ = _mapping(_mapping(rec.get("quantities")).get(quantity))
    ants = rec.get("ants") or []
    dists = rec.get("ant_dist_m") or []
    used = _float_or_none(rec.get("solint_s"))
    rows = []
    for index, entry in enumerate(summ.get("per_antenna", [])):
        if not isinstance(entry, dict):
            continue
        name = ants[index] if index < len(ants) else str(index)
        dist = dists[index] if index < len(dists) else None
        if not entry.get("valid"):
            rows.append('<tr><td><code>{}</code></td><td colspan="7" class="muted">no valid fit</td></tr>'.format(
                _escape(name)))
            continue
        noise = entry.get("noise_rms")
        noise_text = (_solint_value(noise, quantity) if noise is not None
                      else "< " + _solint_value(entry.get("noise_rms_upper"), quantity))
        m = _float_or_none(entry.get("m_opt_bounded"))
        prefix = "&le; " if entry.get("limit") == "upper" else ("&ge; " if entry.get("limit") == "lower" else "")
        suggested = prefix + _escape(_solint_seconds(None if m is None or used is None else m * used))
        flags = entry.get("flags") or []
        rows.append(
            '<tr><td><code>{}</code></td><td class="numeric">{}</td><td class="numeric">{}</td><td>{}</td>'
            '<td class="numeric">{}</td><td class="numeric">{}</td><td>{}</td><td>{}</td></tr>'.format(
                _escape(name), _escape(_format_number(dist, "{:.2f}", 1e-3, " km")), _escape(noise_text),
                _escape(entry.get("noise_source", "fit")),
                _escape(_solint_value(entry.get("var_rms_now"), quantity)),
                _escape(_format_number(entry.get("beta"), "{:.2f}")), suggested,
                '<ul class="solint-flags">{}</ul>'.format("".join("<li>{}</li>".format(_escape(f)) for f in flags))
                if flags else "-",
            )
        )
    return (
        '<div class="table-scroll"><table class="data-table"><thead><tr><th scope="col">Antenna</th>'
        '<th scope="col" class="numeric">Distance from centre</th><th scope="col" class="numeric">Noise per solution</th><th scope="col">Noise from</th>'
        '<th scope="col" class="numeric">Variability within used interval</th><th scope="col" class="numeric">&beta;</th>'
        '<th scope="col">Suggested interval</th><th scope="col">Flags</th></tr></thead><tbody>{}</tbody></table></div>'
    ).format("".join(rows))


def _solint_mhz(value):
    number = _float_or_none(value)
    if number is None:
        return "n/a"
    if number <= 0:
        return "none"
    return "{:.3g} MHz".format(number / 1e6)


def _solint_freq_rows(solves):
    rows = []
    for rec in solves:
        fr = _mapping(rec.get("frequency"))
        for quantity in ("phase", "amplitude"):
            summ = _mapping(_mapping(fr.get("quantities")).get(quantity))
            if not summ:
                continue
            n_valid = int(summ.get("n_valid") or 0)
            n_upper = int(summ.get("n_upper_limit") or 0)
            n_lower = int(summ.get("n_lower_limit") or 0)
            counts = _mapping(summ.get("flag_counts"))
            n_capped = sum(v for k, v in counts.items() if str(k).startswith("re-smoothing check: a wider"))
            n_tested = sum(v for k, v in counts.items() if str(k).startswith("re-smoothing check passes"))
            n_pol = sum(v for k, v in counts.items() if str(k).startswith("noise from"))
            bits = []
            if n_upper:
                bits.append("{} upper limit".format(n_upper))
            if n_lower:
                bits.append("{} lower limit".format(n_lower))
            if n_capped:
                bits.append("{} limited by the re-smoothing check".format(n_capped))
            if n_tested:
                bits.append("{} at the widest kernel tested".format(n_tested))
            if n_pol:
                bits.append("{} noise from the polarisation difference".format(n_pol))
            prefix = ("&ge; " if n_valid and n_lower > n_valid / 2 else
                      "&le; " if n_valid and n_upper > n_valid / 2 else "")
            noise = (summ.get("noise_sol_rms") or [None] * 3)[1]
            rows.append(
                '<tr class="solint-freq-row" data-search="{search}">'
                '<td class="numeric">{cycle}</td><td><code>{solve}</code></td><td>{quantity}</td>'
                '<td class="numeric">{used}</td><td class="numeric">{noise}</td><td class="numeric">{var}</td>'
                '<td class="numeric">{beta}</td><td>{suggested}</td><td class="numeric">{check}</td>'
                '<td class="numeric">{err}</td><td>{limits}</td></tr>'.format(
                    search=_escape("cycle {} {} {}".format(rec.get("cycle"), _solint_solve_label(rec), quantity)),
                    cycle=_escape(rec.get("cycle")),
                    solve=_escape(_solint_solve_label(rec)),
                    quantity=_escape(quantity),
                    used=_escape(_solint_mhz(fr.get("kernel_hz_used"))),
                    noise=_escape(_solint_value(noise, quantity) if _float_or_none(noise) else "n/a"),
                    var=_escape(_solint_value((summ.get("var_rms_now") or [None] * 3)[1], quantity)),
                    beta=_escape(_format_number((summ.get("beta") or [None] * 3)[1], "{:.2f}")),
                    suggested=prefix + _solint_triplet(summ.get("kernel_opt_hz"), _solint_mhz),
                    check=_escape(_solint_mhz((summ.get("kernel_check_max_hz") or [None] * 3)[1])),
                    err="{} &rarr; {}".format(
                        _escape(_solint_value((summ.get("err_rms_now") or [None] * 3)[1], quantity)),
                        _escape(_solint_value((summ.get("err_rms_opt") or [None] * 3)[1], quantity))),
                    limits=_escape("of {} antennas: {}".format(n_valid, ", ".join(bits)) if bits else "none"),
                )
            )
    return rows


def _solint_freq_antenna_table(rec, quantity):
    fr = _mapping(rec.get("frequency"))
    summ = _mapping(_mapping(fr.get("quantities")).get(quantity))
    ants = rec.get("ants") or []
    rows = []
    for index, entry in enumerate(summ.get("per_antenna", [])):
        if not isinstance(entry, dict):
            continue
        name = ants[index] if index < len(ants) else str(index)
        if not entry.get("valid"):
            rows.append('<tr><td><code>{}</code></td><td colspan="6" class="muted">no valid fit</td></tr>'.format(
                _escape(name)))
            continue
        noise = entry.get("noise_ch_rms")
        noise_text = (_solint_value(noise, quantity) if noise is not None
                      else "< " + _solint_value(entry.get("noise_ch_rms_upper"), quantity))
        prefix = "&le; " if entry.get("limit") == "upper" else ("&ge; " if entry.get("limit") == "lower" else "")
        flags = entry.get("flags") or []
        rows.append(
            '<tr><td><code>{}</code></td><td class="numeric">{}</td><td class="numeric">{}</td>'
            '<td class="numeric">{}</td><td>{}</td><td class="numeric">{}</td><td>{}</td></tr>'.format(
                _escape(name), _escape(noise_text), _escape(_solint_value(entry.get("var_rms_now"), quantity)),
                _escape(_format_number(entry.get("beta"), "{:.2f}")),
                prefix + _escape(_solint_mhz(entry.get("kernel_opt_hz"))),
                _escape(_solint_mhz(entry.get("kernel_check_max_hz"))),
                '<ul class="solint-flags">{}</ul>'.format("".join("<li>{}</li>".format(_escape(f)) for f in flags))
                if flags else "-",
            )
        )
    return (
        '<div class="table-scroll"><table class="data-table"><thead><tr><th scope="col">Antenna</th>'
        '<th scope="col" class="numeric">Noise per channel (unsmoothed)</th><th scope="col" class="numeric">Structure smoothed away (used kernel)</th>'
        '<th scope="col" class="numeric">&beta;</th><th scope="col">Suggested kernel</th><th scope="col" class="numeric">Re-smoothing check allows up to</th>'
        '<th scope="col">Flags</th></tr></thead><tbody>{}</tbody></table></div>'
    ).format("".join(rows))


def _solutions_page(site_dir, run_root, config):
    """Solution intervals: data-driven diagnostics of the solution intervals per solve (read-only)."""
    data = getattr(config, "solution_settings", None) or {}
    title = _page_title(config, run_root)
    optional_pages = _optional_pages(config)
    solves = [rec for rec in data.get("solves", []) if isinstance(rec, dict)]
    solves.sort(key=lambda rec: (rec.get("cycle", 0), rec.get("slot", 0)))

    def fig(rel, caption, detail=None):
        if not rel:
            return ""
        path = run_root / rel
        if not path.is_file():
            return ""
        return _figure(path, site_dir, caption, detail=detail, item_class="image-entry")

    intro = (
        '<div class="notice info" role="note"><strong>Diagnostic only.</strong>'
        '<p>Nothing in this run was changed. The solutions of every solve were read from the h5parms and '
        'analysed per antenna (generated {generated} by <code>{tool}</code>, {nchan} channels used per solve, '
        'data integration time {tint}).</p>'
        '<p>For each solve the page shows how much the solutions change with time (structure function), '
        'the noise per solution, and the solution interval that would minimise the total error '
        '(noise, which averages down with a longer interval, plus the change of the corruption within the '
        'interval, which grows). Intervals are shown as the median over the antennas with the 16-84% range '
        'in brackets.</p></div>'
    ).format(
        generated=_escape(data.get("generated", "unknown")),
        tool=_escape(data.get("tool", "solution_settings.py")),
        nchan=_escape(data.get("nchan_used", "n/a")),
        tint=_escape(_solint_seconds(data.get("integration_time_s"))),
    )
    sections = []

    warnings = [str(w) for w in data.get("warnings", []) if w]
    if warnings:
        items = "".join("<li>{}</li>".format(_escape(w)) for w in warnings)
        sections.append(_section(
            "Warnings",
            '<div class="notice" role="note"><details{}><summary>{} warnings (applies to at least half of the '
            'antennas of a solve)</summary><ul>{}</ul></details></div>'.format(
                " open" if len(warnings) <= 12 else "", len(warnings), items),
            "Read these before using a suggested interval: limits and extrapolations are marked per antenna "
            "in the details below.",
        ))

    rows = _solint_summary_rows(solves)
    sections.append(_section(
        "Summary per cycle and solve",
        _filter_input(".solint-row", "Filter (cycle, solve, phase/amplitude)")
        + '<div class="table-scroll"><table class="data-table"><thead><tr>'
        '<th scope="col" class="numeric">Cycle</th><th scope="col">Solve</th><th scope="col">Quantity</th>'
        '<th scope="col" class="numeric">Used interval</th><th scope="col">Settings</th>'
        '<th scope="col" class="numeric">Noise per solution</th><th scope="col" class="numeric">Variability within used interval</th>'
        '<th scope="col" class="numeric">&beta;</th><th scope="col">Suggested interval</th>'
        '<th scope="col" class="numeric">Total error used &rarr; suggested</th><th scope="col">Limits</th>'
        '<th scope="col">Solution QA (dry run)</th></tr></thead><tbody>{}</tbody></table></div>'.format("".join(rows)),
        "Phase in mrad, amplitude as % (from the log amplitude). Values are medians over the antennas. "
        "'< x' is an upper limit on the noise: the solutions change by more than the noise already between "
        "neighbouring intervals, so the noise cannot be measured from them, and the suggested interval is then an "
        "upper limit.",
    ))

    history = _mapping(data.get("history_plots"))
    hist_figs = "".join(
        fig(rel, "Slot {} across cycles".format(slot),
            "Left: used and suggested interval. Middle: error budget. Right: power-law index.")
        for slot, rel in sorted(history.items(), key=lambda item: str(item[0]))
    )
    if hist_figs:
        sections.append(_section(
            "Across cycles",
            '<div class="solint-gallery">{}</div>'.format(hist_figs),
            "One row per solve slot (position in the soltype list); a slot can change soltype between restarts. "
            "A ratchet toward long intervals would show up as the suggested interval following the used one upward.",
        ))

    freq_rows = _solint_freq_rows(solves)
    if freq_rows:
        hist_freq = _mapping(data.get("history_freq_plots"))
        hist_freq_figs = "".join(
            fig(rel, "Slot {} across cycles: frequency".format(slot),
                "Left: used and suggested smoothness kernel. Middle: error budget. Right: power-law index.")
            for slot, rel in sorted(hist_freq.items(), key=lambda item: str(item[0]))
        )
        sections.append(_section(
            "Frequency direction (smoothness kernel)",
            _filter_input(".solint-freq-row", "Filter (cycle, solve, phase/amplitude)")
            + '<div class="table-scroll"><table class="data-table"><thead><tr>'
            '<th scope="col" class="numeric">Cycle</th><th scope="col">Solve</th><th scope="col">Quantity</th>'
            '<th scope="col" class="numeric">Used kernel</th><th scope="col" class="numeric">Noise per solution</th>'
            '<th scope="col" class="numeric">Structure smoothed away</th><th scope="col" class="numeric">&beta;</th>'
            '<th scope="col">Suggested kernel</th><th scope="col" class="numeric">Re-smoothing check allows up to</th>'
            '<th scope="col" class="numeric">Total error used &rarr; suggested</th><th scope="col">Limits</th>'
            '</tr></thead><tbody>{}</tbody></table></div>'.format("".join(freq_rows))
            + ('<div class="solint-gallery">{}</div>'.format(hist_freq_figs) if hist_freq_figs else ""),
            "The same analysis along frequency: how much the solutions differ between channels, fitted with "
            "per-channel noise plus frequency structure, both smoothed by the DP3 kernel that was used. The "
            "suggested kernel minimises the remaining noise plus the structure smoothed away. A wider kernel is "
            "only suggested as far as the re-smoothing check allows (see Method). 'none' = no smoothing.",
        ))

    pair_parts = []
    for rec in solves:
        sp = _mapping(rec.get("spatial"))
        if not sp:
            continue
        bins = sp.get("bins") or []
        bin_rows = "".join(
            '<tr><td>{}</td><td class="numeric">{}</td><td class="numeric">{}</td></tr>'.format(
                _escape("{:g}-{} m".format(b.get("min_m", 0), "{:g}".format(b["max_m"]) if b.get("max_m") else "")),
                _escape(b.get("n")), _escape(_solint_value(b.get("median_excess_rms"), "phase")))
            for b in bins if isinstance(b, dict)
        )
        pair_parts.append(
            '<h3>Cycle {} <code>{}</code> (running mean {} removed)</h3><div class="solint-gallery">{}'
            '<div class="table-scroll"><table class="data-table"><thead><tr><th scope="col">Baseline length</th>'
            '<th scope="col" class="numeric">Pairs</th><th scope="col" class="numeric">Median excess phase scatter</th></tr></thead><tbody>{}'
            '</tbody></table></div></div>'.format(
                _escape(rec.get("cycle")), _escape(_solint_solve_label(rec)),
                _escape(_solint_seconds(sp.get("window_s"))),
                fig(rec.get("spatial_plot"), "Antenna pairs, cycle {} {}".format(
                    rec.get("cycle"), _solint_solve_label(rec))),
                bin_rows,
            )
        )
    if pair_parts:
        sections.append(_section(
            "Antenna pairs (antenna constraints)",
            "".join(pair_parts),
            "Scatter of the phase difference between two antennas on time scales shorter than the slow solve "
            "(running mean removed), minus the noise of both. Near zero: the two antennas see the same fast "
            "corruption, so constraining them to one solution would cost little. Clearly above the noise: an antenna "
            "constraint would add that much error.",
        ))

    detail_parts = []
    for rec in solves:
        quantities = _mapping(rec.get("quantities"))
        tables_html = "".join(
            "<h4>{}</h4>{}".format(_escape(q), _solint_antenna_table(rec, q))
            for q in ("phase", "amplitude") if q in quantities
        )
        fq = _mapping(_mapping(rec.get("frequency")).get("quantities"))
        if fq:
            tables_html += fig(rec.get("freq_plot"), "Frequency direction, cycle {} {}".format(
                rec.get("cycle"), _solint_solve_label(rec)),
                "Left: rms difference between channels vs frequency separation per antenna, with the fit. "
                "Right: suggested smoothness kernel per antenna.")
            tables_html += "".join(
                "<h4>{} (frequency)</h4>{}".format(_escape(q), _solint_freq_antenna_table(rec, q))
                for q in ("phase", "amplitude") if q in fq
            )
        detail_parts.append(
            '<details><summary>Cycle {} <code>{}</code>: used {}, {}, {} time slots, h5parm <code>{}</code></summary>'
            '<div class="solint-gallery">{}</div>{}</details>'.format(
                _escape(rec.get("cycle")), _escape(_solint_solve_label(rec)),
                _escape(_solint_seconds(rec.get("solint_s"))), _escape(_solint_settings_text(rec)),
                _escape(rec.get("ntimes")), _escape(rec.get("h5")),
                fig(rec.get("plot"), "Structure functions, cycle {} {}".format(
                    rec.get("cycle"), _solint_solve_label(rec)),
                    "Left: rms difference between solutions vs lag per antenna, with the fit. "
                    "Right: suggested interval per antenna vs distance from the array centre."),
                tables_html or '<p class="empty">{}</p>'.format(_escape(rec.get("note") or "No quantities analysed.")),
            )
        )
    sections.append(_section(
        "Per solve and antenna",
        "".join(detail_parts) or '<p class="empty">No solves analysed.</p>',
        "Open a solve for its structure-function plot and the values per antenna. '&le;'/'&ge;' mark upper/lower "
        "limits.",
    ))

    sections.append(_section(
        "Method and caveats",
        "<ul>"
        "<li>Phases are referenced to the circular mean over the antennas; amplitudes are analysed as log "
        "amplitude (fractional changes).</li>"
        "<li>The structure function (robust mean squared difference between solutions k intervals apart, pooled "
        "over channels and polarisations) is fitted up to 16 intervals with a noise floor plus a power law "
        "(index &beta;). The averaging of the solutions over one interval is modelled in the fit, so the "
        "inferred variability does not depend on the interval that was used.</li>"
        "<li>Total error for an interval m times the used one: noise&sup2;/m + A m<sup>&beta;</sup>/((&beta;+1)"
        "(&beta;+2)); the suggested interval minimises it. It is bounded by the data integration time and by the "
        "largest measured lag (never longer than what the data show).</li>"
        "<li>Noise: for two-polarisation solves it comes from the XX-YY phase difference or the XX/YY amplitude "
        "ratio (lag 1), in which any change common to both polarisations cancels; the fit then uses it as a fixed "
        "noise floor. A real change of XX relative to YY (e.g. one not corrected by an earlier scalar solve in "
        "the chain) adds to it, so it is an upper limit on the noise; a 'no variability' result is then not "
        "reliable. Without it (scalar solves), noise and variability are each tested for significance: when the "
        "noise floor is not measurable (interval longer than optimal), the result is an upper limit; when no "
        "variability is measurable, it is a lower limit.</li>"
        "<li>Noise bound from the frequency direction: noise in different channels is independent and anything "
        "else adds to the differences between channels, so the frequency structure function gives an upper limit "
        "on the noise per solution for every solve, scalar ones included. It caps the polarisation-difference noise "
        "(where that is larger, the polarisation difference contains real XX/YY changes) and tightens the upper "
        "limits of the time direction.</li>"
        "<li>Changes faster than the interval: a change with a correlation time shorter than the interval "
        "decorrelates between neighbouring solutions and looks exactly like noise in the structure function. "
        "Where the solutions look more than 2x noisier than the polarisation-difference noise, they are flagged "
        "'change faster than the interval': the optimum is then shorter than the used interval, not longer. For "
        "scalar solves this check is not possible.</li>"
        "<li>Not covered yet: the expected noise from the visibilities and model, frequency-dependent kernels "
        "(smoothnessreffrequency), per-antenna kernel factors, and time-variable intervals. Chained solves (e.g. a slow gain after a fast phase "
        "solve) see data already corrected by the earlier solve, so each is analysed on its own.</li>"
        "<li>Frequency direction: the solutions on all channels of ~48 time slots, differences between channels "
        "as a function of their separation, fitted with per-channel white noise plus a power law, both smoothed "
        "by the DP3 smoothness kernel that was used (exp(-9 (&Delta;&nu;/B)&sup2;), truncated at &plusmn;B/2). "
        "Noise of two-polarisation solves comes from the polarisation difference (time direction), converted to "
        "per-channel noise with the kernel. Structure finer than the used kernel is smoothed away and cannot be "
        "seen, so a narrower suggestion is extrapolated.</li>"
        "<li>Re-smoothing check (model-free, for wider kernels): the solutions are smoothed once more (the used "
        "kernel followed by an extra Gaussian is a wider kernel), and the real structure this removes (after "
        "subtracting the known noise part) is compared with the noise reduction it gives. A wider kernel is "
        "suggested only as far as the removed structure stays below the noise reduction (noise: the lower of the "
        "polarisation-difference and the fitted value, 0 if not measurable). Smooth structure across the band "
        "(delays, ionosphere) is not a power law; this check covers it.</li>"
        "<li>Solution QA: <code>qa_gains</code> along time (running median window 9, 5&sigma;) in dry-run "
        "mode, on the last cycle of each solve type; no flags were written.</li>"
        "</ul>",
    ))

    body = intro + "\n".join(sections)
    _write_page(
        site_dir / "solutions.html",
        title,
        "solutions.html",
        body,
        subtitle="Solution intervals / {}".format(run_root.name),
        optional_pages=optional_pages,
    )


def _overlay_layout_html(charts, panel_id, heading="h2"):
    """Chart cards for the overlay helper in report.js, with an item checklist beside them."""
    cards = "".join(
        '<div class="bandpass-chart-card"><{h}>{}</{h}><p>{}</p>'
        '<svg id="{}" class="bandpass-chart" viewBox="0 0 940 330"></svg></div>'.format(
            _escape(title), _escape(caption), _escape(chart_id), h=heading
        )
        for chart_id, title, caption in charts
    )
    return (
        '<div class="overlay-layout"><div class="overlay-charts">{}</div>'
        '<div id="{}" class="overlay-panel" aria-label="Curves to show"></div></div>'
    ).format(cards, _escape(panel_id))


def _import_numpy_tables():
    try:
        import numpy as np
        import tables
    except ImportError as exc:
        raise _BandpassDataError("Reading H5parm files requires NumPy and PyTables.") from exc
    return np, tables


def _soltab_standard(solset, name, np):
    """Values and validity of a soltab with the axes in time, freq, ant, dir, pol order.

    Missing axes are added with length one. Samples are invalid when the value
    is not finite or the weight is zero or not finite. Returns None if the
    soltab does not exist.
    """
    if name not in solset._v_children:
        return None
    children = solset._v_children[name]._v_children
    if "val" not in children:
        raise _BandpassDataError("{} has no value array.".format(name))
    values = np.asarray(children["val"][:], dtype=float)
    axes = _soltab_axes(children["val"]) or [
        axis for axis in _STANDARD_SOLTAB_AXES if axis in children
    ]
    if (
        len(axes) != values.ndim
        or len(set(axes)) != len(axes)
        or not set(axes) <= set(_STANDARD_SOLTAB_AXES)
    ):
        raise _BandpassDataError(
            "{} has axes {} for a {}-dimensional value array.".format(
                name, ",".join(axes), values.ndim
            )
        )
    valid = np.isfinite(values)
    if "weight" in children:
        weights = np.asarray(children["weight"][:], dtype=float)
        if weights.shape != values.shape:
            raise _BandpassDataError(
                "{} has weight shape {}, expected {}.".format(name, weights.shape, values.shape)
            )
        valid &= np.isfinite(weights) & (weights > 0)
    present = [axis for axis in _STANDARD_SOLTAB_AXES if axis in axes]
    order = [axes.index(axis) for axis in present]
    values = np.transpose(values, order)
    valid = np.transpose(valid, order)
    for index, axis in enumerate(_STANDARD_SOLTAB_AXES):
        if axis not in axes:
            values = np.expand_dims(values, index)
            valid = np.expand_dims(valid, index)
    labels = {}
    for index, axis in enumerate(_STANDARD_SOLTAB_AXES):
        if axis in axes and axis in children:
            raw = children[axis][:]
            if len(raw) != values.shape[index]:
                raise _BandpassDataError(
                    "{} has {} {} labels for an axis of length {}.".format(
                        name, len(raw), axis, values.shape[index]
                    )
                )
            labels[axis] = raw
        else:
            labels[axis] = None
    if labels["freq"] is None:
        raise _BandpassDataError("{} has no frequency axis.".format(name))
    antennas = (
        [_decode_bandpass_label(value) for value in labels["ant"]]
        if labels["ant"] is not None
        else ["ant{}".format(index) for index in range(values.shape[2])]
    )
    polarizations = (
        [_decode_bandpass_label(value) for value in labels["pol"]]
        if labels["pol"] is not None
        else []
    )
    return {
        "values": values,
        "valid": valid,
        "freq": np.asarray(labels["freq"], dtype=float),
        "ant": antennas,
        "pol": polarizations,
    }


def _read_soltabs(path, names):
    """Read soltabs of sol000 (see _soltab_standard), raising _BandpassDataError on failure."""
    np, tables = _import_numpy_tables()
    try:
        with tables.open_file(str(path), mode="r") as handle:
            if "sol000" not in handle.root._v_children:
                raise _BandpassDataError("H5Parm has no sol000 solution set.")
            solset = handle.root._v_children["sol000"]
            return np, {name: _soltab_standard(solset, name, np) for name in names}
    except _BandpassDataError:
        raise
    except (
        tables.HDF5ExtError,
        tables.NoSuchNodeError,
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        KeyError,
    ) as exc:
        raise _BandpassDataError("Could not read {}: {}".format(Path(path).name, exc)) from exc


def _frequency_order(frequencies, np):
    finite = np.flatnonzero(np.isfinite(frequencies))
    if not finite.size:
        raise _BandpassDataError("The H5parm has no finite frequency values.")
    return finite[np.argsort(frequencies[finite])]


def _block_mean(frequencies, values, valid, max_points, np):
    """Average along axis 0 (frequency) in blocks so that at most max_points remain.

    Invalid samples are ignored; a block without valid samples is invalid.
    Returns the block frequencies, the block means and their validity.
    """
    count = len(frequencies)
    block = max(1, int(math.ceil(count / float(max_points))))
    blocks = int(math.ceil(count / float(block)))
    padding = blocks * block - count
    if padding:
        frequencies = np.concatenate([frequencies, np.full(padding, np.nan)])
        values = np.concatenate(
            [values, np.zeros((padding,) + values.shape[1:], dtype=values.dtype)]
        )
        valid = np.concatenate([valid, np.zeros((padding,) + valid.shape[1:], dtype=bool)])
    frequencies = frequencies.reshape(blocks, block)
    frequency_valid = np.isfinite(frequencies)
    block_frequencies = (
        np.where(frequency_valid, frequencies, 0.0).sum(axis=1)
        / np.maximum(frequency_valid.sum(axis=1), 1)
    )
    shape = (blocks, block) + values.shape[1:]
    values = values.reshape(shape)
    valid = valid.reshape(shape)
    counts = valid.sum(axis=1)
    means = np.where(valid, values, 0).sum(axis=1) / np.maximum(counts, 1)
    return block_frequencies, means, counts > 0


def _rounded(values, valid, digits):
    return [
        round(float(value), digits) if ok and math.isfinite(float(value)) else None
        for value, ok in zip(values, valid)
    ]


def _read_leakage_h5(path):
    """|d| (%) and arg d (deg) per antenna for d_X (XY) and d_Y (YX), plus per-antenna stats."""
    cache = DerivedDataCache(path, "meerkatcal-leakage-v1")
    saved = cache.load()
    if (
        saved is not None
        and isinstance(saved.get("antennas"), list)
        and isinstance(saved.get("series"), dict)
        and isinstance(saved.get("stats"), dict)
    ):
        return saved
    np, soltabs = _read_soltabs(path, ("amplitude000", "phase000"))
    amplitude, phase = soltabs["amplitude000"], soltabs["phase000"]
    if amplitude is None or phase is None:
        raise _BandpassDataError("A leakage H5parm needs amplitude000 and phase000.")
    if amplitude["values"].shape != phase["values"].shape:
        raise _BandpassDataError("amplitude000 and phase000 have different shapes.")
    polarizations = amplitude["pol"]
    if "XY" not in polarizations or "YX" not in polarizations:
        raise _BandpassDataError("The leakage H5parm has no XY and YX polarizations.")
    valid = amplitude["valid"] & phase["valid"]
    jones = np.where(
        valid, amplitude["values"] * np.exp(1j * np.where(valid, phase["values"], 0.0)), 0
    )
    # First direction; complex mean over the time slots (normally one).
    jones = jones[:, :, :, 0, :]
    valid = valid[:, :, :, 0, :]
    time_count = valid.sum(axis=0)
    jones = jones.sum(axis=0) / np.maximum(time_count, 1)
    valid = time_count > 0
    order = _frequency_order(amplitude["freq"], np)
    frequencies = amplitude["freq"][order]
    jones = jones[order]
    valid = valid[order]
    antennas = amplitude["ant"]
    terms = (("dX", polarizations.index("XY")), ("dY", polarizations.index("YX")))

    stats = {}
    flagged = []
    for antenna_index, antenna in enumerate(antennas):
        entry = {}
        maxima = []
        both = valid[:, antenna_index, terms[0][1]] & valid[:, antenna_index, terms[1][1]]
        for term, pol_index in terms:
            ok = valid[:, antenna_index, pol_index]
            magnitudes = np.abs(jones[ok, antenna_index, pol_index])
            entry["median_" + term] = float(np.median(magnitudes)) if magnitudes.size else None
            if magnitudes.size:
                maxima.append(float(np.max(magnitudes)))
        entry["max"] = max(maxima) if maxima else None
        entry["flagged_fraction"] = float(1.0 - np.mean(both)) if both.size else None
        stats[antenna] = entry
        if not np.any(both):
            flagged.append(antenna)

    series = {}
    block_frequencies = None
    for term, pol_index in terms:
        leakage = jones[:, :, pol_index]
        ok = valid[:, :, pol_index]
        magnitude = np.abs(leakage)
        nonzero = magnitude > 0
        phasor = np.where(nonzero, leakage / np.where(nonzero, magnitude, 1.0), 0)
        block_frequencies, magnitude_mean, magnitude_ok = _block_mean(
            frequencies, 100.0 * magnitude, ok, _OVERLAY_MAX_POINTS, np
        )
        _, phasor_mean, phasor_ok = _block_mean(
            frequencies, phasor, ok & nonzero, _OVERLAY_MAX_POINTS, np
        )
        phasor_ok &= np.abs(phasor_mean) > 1e-8
        phase_degrees = np.degrees(np.angle(phasor_mean))
        series[term] = {
            "amplitude": {
                antenna: _rounded(magnitude_mean[:, index], magnitude_ok[:, index], 4)
                for index, antenna in enumerate(antennas)
            },
            "phase": {
                antenna: _rounded(phase_degrees[:, index], phasor_ok[:, index], 2)
                for index, antenna in enumerate(antennas)
            },
        }
    result = {
        "frequencies_mhz": [round(float(value) / 1e6, 6) for value in block_frequencies],
        "channels": int(len(frequencies)),
        "antennas": antennas,
        "flagged": flagged,
        "stats": stats,
        "series": series,
    }
    cache.save(result)
    return result


def _read_xf_h5(path):
    """Cross-hand phase theta(nu) in degrees: XX phase of phase000, circular mean over antennas."""
    cache = DerivedDataCache(path, "meerkatcal-xf-v1")
    saved = cache.load()
    if (
        saved is not None
        and isinstance(saved.get("theta_deg"), list)
        and isinstance(saved.get("frequencies_mhz"), list)
    ):
        return saved
    np, soltabs = _read_soltabs(path, ("phase000",))
    phase = soltabs["phase000"]
    if phase is None:
        raise _BandpassDataError("An xfsolve H5parm needs phase000.")
    polarizations = phase["pol"]
    pol_index = polarizations.index("XX") if "XX" in polarizations else 0
    values = phase["values"][:, :, :, 0, pol_index]
    valid = phase["valid"][:, :, :, 0, pol_index]
    phasor = np.where(valid, np.exp(1j * np.where(valid, values, 0.0)), 0).sum(axis=(0, 2))
    count = valid.sum(axis=(0, 2))
    ok = (count > 0) & (np.abs(phasor) > 1e-8 * np.maximum(count, 1))
    phasor = np.where(ok, phasor / np.where(ok, np.abs(phasor), 1.0), 0)
    order = _frequency_order(phase["freq"], np)
    block_frequencies, phasor_mean, phasor_ok = _block_mean(
        phase["freq"][order], phasor[order], ok[order], _OVERLAY_MAX_POINTS, np
    )
    phasor_ok &= np.abs(phasor_mean) > 1e-8
    result = {
        "frequencies_mhz": [round(float(value) / 1e6, 6) for value in block_frequencies],
        "theta_deg": _rounded(np.degrees(np.angle(phasor_mean)), phasor_ok, 3),
        "channels": int(len(order)),
        "flagged_fraction": float(1.0 - np.mean(ok[order])) if len(order) else None,
    }
    cache.save(result)
    return result


def _rm_series(entry):
    """RM(t) points (hours since the first sample) from an RM_<field>.json entry."""
    entry = _mapping(entry)
    times, values = entry.get("times"), entry.get("rm")
    if not isinstance(times, list) or not isinstance(values, list):
        return None
    errors = entry.get("rm_error") if isinstance(entry.get("rm_error"), list) else []
    samples = []
    for index, (time_value, rm_value) in enumerate(zip(times, values)):
        time_value, rm_value = _float_or_none(time_value), _float_or_none(rm_value)
        if time_value is None or rm_value is None:
            continue
        error = _float_or_none(errors[index]) if index < len(errors) else None
        samples.append((time_value, rm_value, error))
    if not samples:
        return None
    samples.sort(key=lambda sample: sample[0])
    first = samples[0][0]
    # MJD in seconds (as written by the pipeline); accept MJD in days too.
    scale = 86400.0 if first < 1e7 else 1.0
    start = "the first sample"
    try:
        start = datetime.fromtimestamp(
            first * scale - _MJD_UNIX_OFFSET_SECONDS, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, OSError, ValueError):
        pass
    rm_values = [rm_value for _, rm_value, _ in samples]
    return {
        "source": str(entry.get("source") or "unknown"),
        "start": start,
        "minimum": min(rm_values),
        "maximum": max(rm_values),
        "points": [
            {"x": round((time_value - first) * scale / 3600.0, 5), "y": rm_value, "err": error}
            for time_value, rm_value, error in samples
        ],
    }


_POLCHECK_FIELDS = (
    "I", "I_rms", "Q", "U", "V", "pfrac", "pfrac_err", "pfrac_model", "evpa",
    "evpa_err", "evpa_model", "dev_evpa", "vfrac", "rm_correction", "evpa_uncorr", "dev_evpa_uncorr",
)


def _median(values):
    """Median of a list of numbers, None for an empty list."""
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else 0.5 * (values[middle - 1] + values[middle])


def _polcheck_rows(result):
    rows = []
    chunks = result.get("chunks")
    for chunk in chunks if isinstance(chunks, list) else []:
        if not isinstance(chunk, dict):
            continue
        frequency = _float_or_none(chunk.get("freq_mhz"))
        if frequency is None:
            continue
        row = {key: _float_or_none(chunk.get(key)) for key in _POLCHECK_FIELDS}
        row["freq_mhz"] = frequency
        # The EVPA is defined modulo 180 degrees: plot the measurement within
        # 90 degrees of the model.
        if row["evpa_model"] is not None and row["dev_evpa"] is not None:
            row["evpa_plot"] = row["evpa_model"] + row["dev_evpa"]
        else:
            row["evpa_plot"] = row["evpa"]
        # older reports stored the model with the ionospheric correction applied instead
        model_rmcorr = _float_or_none(chunk.get("evpa_model_rmcorr"))
        if row["rm_correction"] is None and model_rmcorr is not None and row["evpa_model"] is not None:
            row["rm_correction"] = model_rmcorr - row["evpa_model"]
        if row["rm_correction"] is not None and row["evpa_plot"] is not None:
            # the measurement with the ionospheric Faraday rotation correction undone
            row["evpa_uncorr_plot"] = row["evpa_plot"] - row["rm_correction"]
            if row["evpa_model"] is not None:
                row["dev_evpa_uncorr"] = (row["evpa_uncorr_plot"] - row["evpa_model"] + 90.0) % 180.0 - 90.0
                row["evpa_uncorr_plot"] = row["evpa_model"] + row["dev_evpa_uncorr"]
        else:
            row["evpa_uncorr_plot"] = None
        rows.append(row)
    rows.sort(key=lambda row: row["freq_mhz"])
    return rows


def _report_xfsolve(report):
    """The xfsolve (cross-hand phase) entry; older reports called it 'xf'."""
    for key in ("xfsolve", "xf"):
        if isinstance(report.get(key), dict):
            return report[key]
    return None


def _check_badge(passed, pass_text="Pass", warn_text="Warning"):
    if passed:
        return '<span class="status status-completed">{}</span>'.format(_escape(pass_text))
    return '<span class="status status-stopped">{}</span>'.format(_escape(warn_text))


def _note_html(text, kind="info"):
    return '<div class="notice {}" role="note"><p>{}</p></div>'.format(
        _escape(kind), _escape(text)
    )


def _qa_text(qa):
    qa = _mapping(qa)
    before = _float_or_none(qa.get("flagged_before"))
    after = _float_or_none(qa.get("flagged_after"))
    if before is None and after is None:
        return "n/a"
    text = "flagged {} → {} of the solutions".format(
        _format_number(before, "{:.1f}", 100.0, "%"),
        _format_number(after, "{:.1f}", 100.0, "%"),
    )
    interpolated = _float_or_none(qa.get("interpolated"))
    if interpolated:
        text += " ({} interpolated)".format(_format_number(interpolated, "{:.1f}", 100.0, "%"))
    antennas = _string_list(qa.get("flagged_antennas"))
    text += "; flagged antennas: {}".format(", ".join(antennas) if antennas else "none")
    return text


def _mhz_ranges_text(ranges):
    parts = []
    for item in ranges if isinstance(ranges, (list, tuple)) else []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            low, high = _float_or_none(item[0]), _float_or_none(item[1])
            if low is not None and high is not None:
                parts.append("{:.0f}".format(low) if high <= low else "{:.0f}–{:.0f}".format(low, high))
    return ", ".join(parts) if parts else "none"


def _names_text(values, empty="none"):
    names = _string_list(values)
    return ", ".join(names) if names else empty


def _polarisation_summary_html(report):
    roles = _mapping(report.get("roles"))
    leakage = report.get("leakage") if isinstance(report.get("leakage"), dict) else None
    xf = _report_xfsolve(report)
    rows = []

    def add(label, value_html):
        rows.append('<tr><th scope="row">{}</th><td>{}</td></tr>'.format(_escape(label), value_html))

    add("Band", _escape(report.get("band") or "n/a"))
    level = report.get("level")
    levels = _VLACAL_LEVELS if _report_telescope(report) == "VLA" else _MEERKATCAL_LEVELS
    add(
        "Calibration level",
        "<code>{}</code> {}".format(
            _escape(level or "n/a"),
            _escape("({})".format(levels[level]) if level in levels else ""),
        ),
    )
    angle = report.get("angle")
    if xf is None:
        angle_text = "not calibrated" + (
            " (requested: {})".format(_MEERKATCAL_ANGLES.get(angle, angle)) if angle else ""
        )
    else:
        angle_text = _MEERKATCAL_ANGLES.get(angle, str(angle or "n/a"))
    add("Polarisation angle source", _escape(angle_text))
    add("Reference antenna", "<code>{}</code>".format(_escape(report.get("refant") or "n/a")))
    add("Bandpass calibrator(s)", _escape(_names_text(roles.get("bpcal"))))
    add(
        "Leakage calibrator(s)",
        _escape(_names_text(leakage.get("calibrators")) if leakage else "leakage not solved"),
    )
    add(
        "Polarisation calibrator(s)",
        _escape(_names_text((xf or {}).get("calibrators") or roles.get("polcal"))),
    )
    add("Phase calibrator(s)", _escape(_names_text(roles.get("phasecal"))))
    add("Target(s)", _escape(_names_text(roles.get("targets"))))
    if leakage:
        add("Leakage QA", _escape(_qa_text(leakage.get("qa"))))
        add(
            "Leakage gauge term (median |c| removed)",
            _escape(_format_number(leakage.get("gauge_c"), "{:.2f}", 100.0, "%")),
        )
    if xf and isinstance(xf.get("diode"), dict):
        dio = xf["diode"]
        outliers = _string_list(dio.get("outliers"))
        add(
            "Noise diode",
            _escape("{} diode-on times, {} antennas{}, antenna spread {} (median), diode-to-sky spline {}{}".format(
                "user-given" if dio.get("source") == "user" else "detected",
                dio.get("n_antennas", "n/a"),
                " ({} left out: {})".format(len(outliers), ", ".join(outliers)) if outliers else "",
                _format_number(dio.get("spread_median_deg"), "{:.1f}", 1.0, "°"),
                "applied" if dio.get("skyspline") else "not applied",
                "" if dio.get("convention_verified") else "; convention not yet verified against a celestial calibrator",
            )),
        )
    if xf:
        add("xfsolve (cross-hand phase) QA", _escape(_qa_text(xf.get("qa"))))
        xf_warnings = _string_list(xf.get("warnings"))
        if xf_warnings:
            add(
                "xfsolve warnings",
                '{} <a href="#crosshand">{} warning{}</a>'.format(
                    _check_badge(False), len(xf_warnings), "" if len(xf_warnings) == 1 else "s"
                ),
            )
        differences = [
            value for value in (
                _float_or_none(item) for item in _mapping(xf.get("perscan_median_diff_deg")).values()
            ) if value is not None
        ]
        if differences:
            worst = max(differences)
            add(
                "xfsolve per-scan consistency",
                "{} {}".format(
                    _check_badge(worst <= _XF_PERSCAN_WARNING_DEG),
                    _escape("largest median difference {:.1f}° over {} scan{}".format(
                        worst, len(differences), "" if len(differences) == 1 else "s"
                    )),
                ),
            )
    rm = _mapping(report.get("rm"))
    for field in sorted(rm):
        series = _rm_series(rm[field])
        add(
            "Ionospheric RM, {}".format(field),
            _escape(
                "{}: {:.3f} to {:.3f} rad/m²".format(
                    series["source"], series["minimum"], series["maximum"]
                ) if series else "no valid samples"
            ),
        )
    if not rm:
        add("Ionospheric RM", _escape("not applied"))
    polcheck = report.get("polcheck")
    if isinstance(polcheck, dict) and polcheck:
        for name in sorted(polcheck):
            warnings = _string_list(_mapping(polcheck[name]).get("warnings"))
            add(
                "Polarisation check, {}".format(name),
                "{} {}".format(
                    _check_badge(not warnings),
                    _escape(
                        "{} warning{}".format(len(warnings), "" if len(warnings) == 1 else "s")
                        if warnings else "within tolerance"
                    ),
                ),
            )
    else:
        add("Polarisation check", _escape("not run"))
    return '<table class="data-table"><tbody>{}</tbody></table>'.format("".join(rows))


def _meerkatcal_flagging_html(flagging):
    flagging = _mapping(flagging)
    stages = [stage for stage in _MEERKATCAL_FLAG_STAGES if stage in flagging]
    stages += sorted(stage for stage in flagging if stage not in _MEERKATCAL_FLAG_STAGES)
    rows = []
    for stage in stages:
        values = flagging.get(stage)
        if not isinstance(values, dict):
            continue
        for ms in sorted(values):
            fraction = _float_or_none(values[ms])
            if fraction is None or isinstance(values[ms], bool):
                continue
            rows.append(
                '<tr><td>{}</td><td><code>{}</code></td><td class="numeric">{}</td></tr>'.format(
                    _escape(stage), _escape(Path(str(ms)).name), _escape("{:.1f}%".format(100 * fraction))
                )
            )
    if not rows:
        return ""
    return (
        '<details class="pol-details"><summary>Flagged data per stage and measurement set ({})</summary>'
        '<div class="table-scroll"><table class="data-table"><thead><tr><th scope="col">Stage</th>'
        '<th scope="col">Measurement set</th><th scope="col" class="numeric">Flagged</th></tr></thead>'
        '<tbody>{}</tbody></table></div></details>'
    ).format(len(rows), "".join(rows))


def _leakage_section(report, run_root, data):
    title = "Leakage"
    leakage = report.get("leakage")
    if not isinstance(leakage, dict):
        return _section(title, _note_html(
            "Leakage was not solved for this run (level {}).".format(report.get("level") or "unknown")
        ))
    path = _run_relative_file(run_root, leakage.get("h5"))
    if path is None:
        return _section(title, _note_html(
            "The leakage solutions ({}) were not found.".format(
                leakage.get("h5") or "no file recorded in meerkatcal_report.json"
            ), "error"
        ))
    try:
        leak = _read_leakage_h5(path)
    except _BandpassDataError as exc:
        report_warning("Leakage data unavailable for {}: {}".format(path, exc))
        return _section(title, _note_html("Leakage data unavailable: {}".format(exc), "error"))
    qa = _mapping(leakage.get("qa"))
    qa_flagged = set(_string_list(qa.get("flagged_antennas")))
    data["leakage"] = {
        "frequencies_mhz": leak["frequencies_mhz"],
        "antennas": leak["antennas"],
        "flagged": leak["flagged"],
        "series": leak["series"],
    }
    controls = (
        '<div class="bandpass-controls">'
        '<label for="leakage-term">Leakage term<select id="leakage-term">'
        '<option value="dX">d_X (XY element)</option>'
        '<option value="dY">d_Y (YX element)</option>'
        '</select></label></div>'
    )
    charts = _overlay_layout_html(
        (
            ("leakage-amplitude", "|d|", "Leakage amplitude in percent versus frequency."),
            ("leakage-phase", "arg d", "Leakage phase in degrees, wrapped to [-180, 180]."),
        ),
        "leakage-antennas",
        heading="h3",
    )
    gauge = _float_or_none(leakage.get("gauge_c"))
    gauge_note = (
        "Gauge fix: an unpolarised calibrator does not constrain a term common to all "
        "antennas (d_X → d_X + c, d_Y → d_Y − c* leaves the model "
        "visibilities unchanged). Per solution cell the common term "
        "c = −mean(d_X − d_Y*)/2 over the unflagged antennas was removed, so the "
        "solutions shown have zero mean d_X − d_Y*."
    )
    if gauge is not None:
        gauge_note += " Median |c| removed: {:.2f}%.".format(100.0 * gauge)
    rows = []
    for antenna in leak["antennas"]:
        stats = _mapping(leak["stats"].get(antenna))
        flagged_fraction = _float_or_none(stats.get("flagged_fraction"))
        status = (
            '<span class="overlay-flag">QA flagged</span>' if antenna in qa_flagged
            else ('<span class="overlay-flag">no data</span>' if antenna in leak["flagged"] else "")
        )
        rows.append(
            '<tr><th scope="row"><code>{}</code></th><td class="numeric">{}</td>'
            '<td class="numeric">{}</td><td class="numeric">{}</td><td class="numeric">{}</td>'
            '<td>{}</td></tr>'.format(
                _escape(antenna),
                _escape(_format_number(stats.get("median_dX"), "{:.2f}", 100.0)),
                _escape(_format_number(stats.get("median_dY"), "{:.2f}", 100.0)),
                _escape(_format_number(stats.get("max"), "{:.2f}", 100.0)),
                _escape(_format_number(flagged_fraction, "{:.1f}", 100.0)),
                status,
            )
        )
    table = (
        '<div class="table-scroll pol-table-scroll"><table class="data-table pol-table"><thead><tr>'
        '<th scope="col">Antenna</th><th scope="col" class="numeric">Median |d_X| (%)</th>'
        '<th scope="col" class="numeric">Median |d_Y| (%)</th><th scope="col" class="numeric">Max |d| (%)</th>'
        '<th scope="col" class="numeric">Flagged channels (%)</th><th scope="col">QA</th>'
        '</tr></thead><tbody>{}</tbody></table></div>'
    ).format("".join(rows))
    calibrators = _names_text(leakage.get("calibrators"), "unknown")
    nchan = leakage.get("nchan")
    intro = (
        "Leakage solved on {} ({} channels in the solutions{}). Curves with more than {} "
        "channels are averaged in blocks of adjacent channels for display; the table uses "
        "all channels."
    ).format(
        calibrators,
        leak["channels"],
        ", {} input channel{} per solution".format(nchan, "" if nchan == 1 else "s")
        if isinstance(nchan, int) and not isinstance(nchan, bool) else "",
        _OVERLAY_MAX_POINTS,
    )
    return _section(
        title,
        controls + charts + '<p class="bandpass-note">{}</p>'.format(_escape(gauge_note))
        + '<h3 class="pol-subheading">Per-antenna statistics</h3>' + table,
        intro,
        section_id="leakage",
    )


def _xf_section(report, run_root, data):
    title = "xfsolve (cross-hand phase)"
    xf = _report_xfsolve(report)
    level = report.get("level")
    if not isinstance(xf, dict):
        if report.get("angle") == "diode" and report.get("angle_skipped"):
            text = (
                "No noise diode firing was found in the autocorrelations of the calibrator scans, so the "
                "polarisation angle was not calibrated and the targets were calibrated at level leakage "
                "(the diode-on times can be given with --meerkatcal-diode-times)."
            )
        elif level in ("standard", "leakage"):
            text = "The polarisation angle (cross-hand phase) is not calibrated at level {}.".format(level)
        else:
            text = "No xfsolve (cross-hand phase) solution was recorded (the polarisation angle stage did not finish)."
        return _section(title, _note_html(text))
    curves = []
    errors = []
    applied = _run_relative_file(run_root, xf.get("h5"))
    entries = [("applied", "Applied (all scans combined)", applied, xf.get("h5"))]
    for index, name in enumerate(_string_list(xf.get("perscan_h5")), start=1):
        entries.append(
            ("scan-{}".format(index), Path(name).stem, _run_relative_file(run_root, name), name)
        )
    for key, label, path, name in entries:
        if path is None:
            if name:
                errors.append("{} was not found.".format(name))
            continue
        try:
            solution = _read_xf_h5(path)
        except _BandpassDataError as exc:
            report_warning("xfsolve data unavailable for {}: {}".format(path, exc))
            errors.append("{}: {}".format(path.name, exc))
            continue
        curves.append({
            "key": key,
            "label": label,
            "applied": key == "applied",
            "frequencies_mhz": solution["frequencies_mhz"],
            "theta_deg": solution["theta_deg"],
        })
    parts = []
    xf_warnings = _string_list(xf.get("warnings"))
    if xf_warnings:
        parts.append('<div class="notice" role="status"><strong>Warnings</strong><ul>{}</ul></div>'.format(
            "".join("<li>{}</li>".format(_escape(item)) for item in xf_warnings)
        ))
    if curves:
        data["xf"] = {"curves": curves}
        parts.append(_overlay_layout_html(
            (("xf-theta", "Cross-hand phase θ(ν)",
              "XX phase of the xfsolve solution (the same for all antennas), in degrees. "
              "The applied solution is drawn in black."),),
            "xf-curves",
            heading="h3",
        ))
    if errors:
        parts.append(_note_html(" ".join(errors), "error"))
    differences = _mapping(xf.get("perscan_median_diff_deg"))
    ordered = [name for name in _string_list(xf.get("perscan_h5")) if name in differences]
    ordered += sorted(name for name in differences if name not in ordered)
    unconstrained = _mapping(xf.get("perscan_unconstrained_mhz"))
    rows = []
    for name in ordered:
        value = _float_or_none(differences[name])
        rows.append(
            '<tr><th scope="row"><code>{}</code></th><td class="numeric">{}</td><td>{}</td><td>{}</td></tr>'.format(
                _escape(Path(name).name),
                _escape(_format_number(value, "{:.2f}")),
                _check_badge(value is not None and value <= _XF_PERSCAN_WARNING_DEG)
                if value is not None else "",
                _escape(_mhz_ranges_text(unconstrained.get(name)) if name in unconstrained else "n/a"),
            )
        )
    if rows:
        parts.append(
            '<h3 class="pol-subheading">Per-scan consistency</h3>'
            '<div class="table-scroll"><table class="data-table"><thead><tr>'
            '<th scope="col">Per-scan solution</th><th scope="col" class="numeric">Median |Δθ| (deg)</th>'
            '<th scope="col">Status</th><th scope="col">Not constrained by the model (MHz)</th>'
            '</tr></thead><tbody>{}</tbody></table></div>'
            '<p class="bandpass-note">{}</p>'.format(
                "".join(rows),
                _escape(
                    "Median absolute difference between each per-scan solution and the applied "
                    "solution, over the frequencies the scan constrains; differences above {:.0f} "
                    "degrees are flagged. Large differences point to errors in the ionospheric RM, "
                    "poor parallactic angle coverage or flagging. Where little of the model "
                    "polarisation is in the feed-frame cross-hands (Stokes U near zero) the scan "
                    "does not fix the sign of the cross-hand phase and can be off by 180 degrees; "
                    "those frequencies have little weight in the applied solution.".format(_XF_PERSCAN_WARNING_DEG)
                ),
            )
        )
    if not curves and not rows:
        parts.append(_note_html("No xfsolve (cross-hand phase) solutions were found.", "error"))
    nchan = xf.get("nchan")
    intro = "Solved on {}{}. QA: {}.".format(
        _names_text(xf.get("calibrators"), "unknown"),
        " with {} input channel{} per solution".format(nchan, "" if nchan == 1 else "s")
        if isinstance(nchan, int) and not isinstance(nchan, bool) else "",
        _qa_text(xf.get("qa")),
    )
    return _section(title, "".join(parts), intro, section_id="crosshand")


def _rm_section(report, data):
    title = "Ionospheric Faraday rotation"
    rm = _mapping(report.get("rm"))
    series = {}
    for field in sorted(rm):
        entry = _rm_series(rm[field])
        if entry is not None:
            series[field] = entry
    if not series:
        return _section(title, _note_html(
            "No ionospheric rotation measure was recorded (the correction is off, or not computed yet)."
        ))
    data["rm"] = {field: {"start": entry["start"], "points": entry["points"]} for field, entry in series.items()}
    cards = "".join(
        '<div class="bandpass-chart-card"><h3>{}</h3><p>{}</p>'
        '<svg id="rm-chart-{}" class="bandpass-chart" data-pol-chart="rm" data-key="{}" '
        'viewBox="0 0 600 260"></svg></div>'.format(
            _escape(field),
            _escape("Source: {}; {:.3f} to {:.3f} rad/m².".format(
                entry["source"], entry["minimum"], entry["maximum"]
            )),
            index,
            _escape(field),
        )
        for index, (field, entry) in enumerate(series.items())
    )
    return _section(
        title,
        '<div class="pol-chart-grid">{}</div>'.format(cards),
        "Ionospheric rotation measure versus time towards each field, applied to the "
        "calibrator models and the target data.",
        section_id="rm",
    )


def _polcheck_section(report, run_root, site_dir, data):
    title = "Polarisation calibrator check"
    polcheck = report.get("polcheck")
    if not isinstance(polcheck, dict) or not polcheck:
        if report.get("level") != "full":
            text = "The polarisation calibrator check needs level full."
        elif _report_xfsolve(report) is None:
            text = "The polarisation calibrator check needs the cross-hand phase solution."
        else:
            text = "The polarisation calibrator check did not run (or has not finished)."
        return _section(title, _note_html(text))
    independence = (
        "The cross-hand phase was solved on the same calibrator, so agreement of the EVPA "
        "with the model is not an independent test of the absolute polarisation angle; it "
        "checks the rest of the chain (leakage, Faraday rotation, parallactic angle and the "
        "frequency dependence)."
    )
    data["polcheck"] = {}
    blocks = []
    for index, name in enumerate(sorted(polcheck)):
        result = _mapping(polcheck[name])
        rows = _polcheck_rows(result)
        key = "pc{}".format(index)
        data["polcheck"][key] = rows
        warnings = _string_list(result.get("warnings"))
        stats = (
            ("Model", str(result.get("source") or "n/a")),
            ("Chunks measured", str(len(rows))),
            ("Median |ΔEVPA|", _format_number(result.get("median_abs_dev_evpa"), "{:.2f}", suffix="°")),
            ("Fitted RM", _format_number(result.get("rm"), "{:.2f}", suffix=" rad/m²")),
            ("Intrinsic EVPA", _format_number(result.get("evpa0_deg"), "{:.1f}", suffix="°")),
            ("Residual RM", _format_number(result.get("residual_rm"), "{:.2f}", suffix=" rad/m²")),
            ("Ionospheric RM (mean, corrected)", _format_number(result.get("rm_ion"), "{:.2f}", suffix=" rad/m²")),
            ("Median |V/I|", _format_number(result.get("median_abs_vfrac"), "{:.2f}", 100.0, "%")),
            ("Median |p/p_model − 1|", _format_number(result.get("median_rel_dev_pfrac"), "{:.1f}", 100.0, "%")),
        )
        stats_html = '<div class="bandpass-summary">{}</div>'.format("".join(
            '<div class="bandpass-stat"><strong>{}</strong><span>{}</span></div>'.format(
                _escape(label), _escape(value)
            )
            for label, value in stats
        ))
        if warnings:
            verdict = '<div class="notice" role="status"><strong>Warnings</strong><ul>{}</ul></div>'.format(
                "".join("<li>{}</li>".format(_escape(item)) for item in warnings)
            )
        else:
            verdict = '<div class="notice success" role="status"><p>All checks within tolerance.</p></div>'
        rm_source = str(result.get("rm_ion_source") or "ionospheric RM")
        uncorr_rows = [row for row in rows if row["evpa_uncorr_plot"] is not None]
        uncorr_label = "measured, uncorrected" if uncorr_rows else ""
        evpa_caption = "Measured and model, in degrees; the measurements are shown within 90 degrees of the model."
        if uncorr_rows:
            evpa_caption += (
                " Corrected: as calibrated, with the ionospheric Faraday rotation correction (−RM·λ², mean {} "
                "RM {}) applied. Uncorrected: the same measurement with that correction undone ({} at the "
                "lowest and {} at the highest frequency). If the correction is right, the corrected points "
                "are the closer ones to the model (median |ΔEVPA| {} corrected, {} uncorrected).".format(
                    rm_source.capitalize(), _format_number(result.get("rm_ion"), "{:.2f}", suffix=" rad/m²"),
                    _format_number(uncorr_rows[0]["rm_correction"], "{:+.1f}", suffix="°"),
                    _format_number(uncorr_rows[-1]["rm_correction"], "{:+.1f}", suffix="°"),
                    _format_number(_median([abs(row["dev_evpa"]) for row in uncorr_rows
                                            if row["dev_evpa"] is not None]), "{:.1f}", suffix="°"),
                    _format_number(_median([abs(row["dev_evpa_uncorr"]) for row in uncorr_rows]),
                                   "{:.1f}", suffix="°"),
                )
            )
        charts = '<div class="pol-chart-grid">{}</div>'.format("".join(
            '<div class="bandpass-chart-card"><h4>{}</h4><p>{}</p>'
            '<svg id="polcheck-{}-{}" class="bandpass-chart" data-pol-chart="{}" data-key="{}"{} '
            'viewBox="0 0 600 280"></svg></div>'.format(
                _escape(chart_title), _escape(caption), kind, index, kind, key,
                ' data-uncorr-label="{}"'.format(_escape(uncorr_label)) if kind == "evpa" and uncorr_label else ""
            )
            for kind, chart_title, caption in (
                ("pfrac", "Polarisation fraction", "Measured (with error bars) and model, in percent."),
                ("evpa", "EVPA", evpa_caption),
                ("vfrac", "V/I", "Circular polarisation fraction, in percent."),
            )
        ))
        table_rows = "".join(
            '<tr><td class="numeric">{}</td><td class="numeric">{}</td><td class="numeric">{}</td>'
            '<td class="numeric">{}</td><td class="numeric">{}</td><td class="numeric">{}</td>'
            '<td class="numeric">{}</td><td class="numeric">{}</td><td class="numeric">{}</td></tr>'.format(
                _escape(_format_number(row["freq_mhz"], "{:.1f}")),
                _escape("{} ± {}".format(
                    _format_number(row["I"], "{:.3f}"), _format_number(row["I_rms"], "{:.3f}")
                )),
                _escape("{} ± {}".format(
                    _format_number(row["pfrac"], "{:.2f}", 100.0),
                    _format_number(row["pfrac_err"], "{:.2f}", 100.0),
                )),
                _escape(_format_number(row["pfrac_model"], "{:.2f}", 100.0)),
                _escape("{} ± {}".format(
                    _format_number(row["evpa"], "{:.1f}"), _format_number(row["evpa_err"], "{:.1f}")
                )),
                _escape(_format_number(row["evpa_model"], "{:.1f}")),
                _escape(_format_number(row["dev_evpa"], "{:+.1f}")),
                _escape(_format_number(row["dev_evpa_uncorr"], "{:+.1f}")),
                _escape(_format_number(row["vfrac"], "{:+.2f}", 100.0)),
            )
            for row in rows
        )
        table = (
            '<div class="table-scroll"><table class="data-table pol-table"><thead><tr>'
            '<th scope="col" class="numeric">Frequency (MHz)</th><th scope="col" class="numeric">I (Jy)</th>'
            '<th scope="col" class="numeric">p measured (%)</th><th scope="col" class="numeric">p model (%)</th>'
            '<th scope="col" class="numeric">EVPA measured (deg)</th><th scope="col" class="numeric">EVPA model (deg)</th>'
            '<th scope="col" class="numeric">ΔEVPA corrected (deg)</th><th scope="col" class="numeric">ΔEVPA uncorrected (deg)</th>'
            '<th scope="col" class="numeric">V/I (%)</th>'
            '</tr></thead><tbody>{}</tbody></table></div>'
        ).format(table_rows) if rows else '<p class="empty">No chunk with a significant Stokes I detection.</p>'
        thumbnails = [
            path for path in (
                _run_relative_file(run_root, value) for value in _string_list(result.get("thumbnails"))
            ) if path is not None
        ]
        thumbnails_html = (
            '<h4 class="pol-subheading">Images per chunk (Stokes I and P)</h4>'
            '<div class="gallery">{}</div>'.format("".join(
                _figure(path, site_dir, path.name) for path in thumbnails
            ))
            if thumbnails else ""
        )
        images = [
            path for path in (
                _run_relative_file(run_root, value) for value in _string_list(result.get("images"))
            ) if path is not None
        ]
        images_html = (
            '<details class="pol-details"><summary>FITS images ({})</summary>'
            '<ul class="file-list">{}</ul></details>'.format(
                len(images),
                "".join(
                    '<li>{}<span class="file-size">{}</span></li>'.format(
                        _link(path, site_dir), _escape(_artifact_size(path))
                    )
                    for path in images
                ),
            )
            if images else ""
        )
        blocks.append(
            '<article class="pol-calibrator"><h3>{} {}</h3>{}{}{}{}{}{}</article>'.format(
                _escape(name),
                _check_badge(not warnings),
                verdict,
                stats_html,
                charts,
                table,
                thumbnails_html,
                images_html,
            )
        )
    return _section(
        title,
        '<p class="bandpass-note">{}</p>'.format(_escape(independence)) + "".join(blocks),
        "The calibrated polarisation calibrator imaged in Stokes I, Q, U and V per frequency "
        "chunk and compared with its model.",
        section_id="polcheck",
    )


def _polarisation_page(site_dir, run_root, config, artifacts):
    title = _page_title(config, run_root)
    optional_pages = _optional_pages(config)
    report = _meerkatcal_report(config) or {}
    data = {}
    summary = _section(
        "Summary",
        _polarisation_summary_html(report) + _meerkatcal_flagging_html(report.get("flagging")),
        "Settings and quality checks of the {} polarisation calibration.".format(_report_telescope(report)),
        section_id="summary",
    )
    sections = [
        summary,
        _leakage_section(report, run_root, data),
        _xf_section(report, run_root, data),
        _rm_section(report, data),
        _polcheck_section(report, run_root, site_dir, data),
    ]
    body = (
        ('<p class="page-intro">Polarisation calibration of the historical VLA data (--vlacal): '
         'instrumental leakage solved with the calibrator polarisation (D+QU), xfsolve (R-L phase, '
         'polarisation angle) and a check on the polarisation calibrator.</p>\n'
         if _report_telescope(report) == "VLA" else
         '<p class="page-intro">Polarisation calibration of the MeerKAT data (--meerkatcal): '
         'instrumental leakage, xfsolve (cross-hand phase, polarisation angle), ionospheric '
         'Faraday rotation and a check on the polarisation calibrator.</p>\n')
        + "\n".join(sections)
        + '<script type="application/json" id="polarisation-data">{}</script>'.format(
            _script_json(data)
        )
    )
    _write_page(
        site_dir / "polarisation.html",
        title,
        "polarisation.html",
        body,
        subtitle="Polarisation calibration / {}".format(run_root.name),
        optional_pages=optional_pages,
    )


def _ateam_source_text(source):
    if isinstance(source, dict) and source.get("source"):
        distance = source.get("distance")
        return "{} ({})".format(source["source"], distance) if distance else str(source["source"])
    return str(source)


def _datasets_page(site_dir, run_root, config, artifacts, logs=None):
    title = _page_title(config, run_root)
    inputs = _as_list(config.get("ms"))
    report_logs = logs or {}
    flagging_stats = report_logs.get("flagging_stats", {})
    flagging_stats_by_canonical = defaultdict(list)
    flagging_stats_by_basename = defaultdict(list)
    for logged_path, record in flagging_stats.items():
        source_path = record.get("ms_path", logged_path)
        resolved_path = _resolved_ms_path(source_path, run_root)
        logged_canonical_path = _canonical_ms_path(source_path, run_root)
        flagging_stats_by_canonical[logged_canonical_path].append(
            (resolved_path, record)
        )
        flagging_stats_by_basename[
            _ms_identity_name(source_path)
        ].append((resolved_path, record))

    metadata_by_ms = _measurement_set_metadata(run_root)
    cycle_steps = [
        step
        for cycle in report_logs.get("cycle_timeline") or ()
        for step in cycle.get("step_details") or ()
    ]
    setup_steps = list(report_logs.get("setup_step_details") or ())
    candidate_ms_records = [
        (
            _canonical_ms_path(
                metadata.get("_source_path", ms_path), run_root
            ),
            _resolved_ms_path(
                metadata.get("_source_path", ms_path), run_root
            ),
        )
        for ms_path, metadata in metadata_by_ms.items()
    ]
    candidate_ms_records.extend(
        (
            _canonical_ms_path(step["ms_path"], run_root),
            _resolved_ms_path(step["ms_path"], run_root),
        )
        for step in cycle_steps
        if step.get("ms_path")
    )
    candidate_ms_records.extend(
        (
            _canonical_ms_path(path, run_root),
            _resolved_ms_path(record.get("ms_path", path), run_root),
        )
        for path, record in flagging_stats.items()
    )
    candidate_ms_records.extend(
        (
            _canonical_ms_path(step["ms_path"], run_root),
            _resolved_ms_path(step["ms_path"], run_root),
        )
        for step in setup_steps
        if step.get("ms_path")
    )
    seen_ms_paths = set()
    selfcal_ms_records = []
    for canonical_path, display_path in candidate_ms_records:
        if canonical_path in seen_ms_paths:
            continue
        seen_ms_paths.add(canonical_path)
        selfcal_ms_records.append((canonical_path, display_path))

    input_name_counts = defaultdict(int)
    for input_path in inputs:
        input_name_counts[
            _ms_identity_name(_canonical_ms_path(input_path, run_root))
        ] += 1

    split_ms_by_input_name = defaultdict(dict)
    split_ms_by_input_path = defaultdict(dict)
    split_records = {}
    for canonical_path, display_path in selfcal_ms_records:
        parent_name = _split_ms_parent_name(canonical_path)
        if parent_name:
            split_record = (canonical_path, display_path)
            split_ms_by_input_name[parent_name.casefold()].setdefault(
                Path(canonical_path).name.casefold(),
                split_record,
            )
            parent_path = _split_ms_parent_path(display_path, run_root)
            if parent_path:
                split_ms_by_input_path[parent_path].setdefault(
                    canonical_path, split_record
                )
            split_record_name = Path(canonical_path).name.casefold()
            split_record_key = (
                (parent_name.casefold(), split_record_name)
                if input_name_counts[parent_name.casefold()] == 1
                else canonical_path
            )
            split_records.setdefault(
                split_record_key,
                (canonical_path, parent_name, display_path),
            )

    candidate_family_paths_by_name = defaultdict(set)
    for _, display_path in candidate_ms_records:
        family_path = _ms_identity_path(display_path, run_root)
        identity_name = Path(family_path).name.casefold()
        if identity_name:
            candidate_family_paths_by_name[identity_name].add(family_path)

    dataset_entries = []
    assigned_split_paths = set()
    for input_path in inputs:
        input_path = str(input_path)
        canonical_input_path = _canonical_ms_path(input_path, run_root)
        input_name = _ms_identity_name(canonical_input_path)
        exact_split_paths = split_ms_by_input_path.get(
            _ms_identity_path(input_path, run_root), {}
        )
        if exact_split_paths:
            split_paths = list(exact_split_paths.values())
        elif input_name_counts[input_name] == 1:
            split_paths = list(
                split_ms_by_input_name.get(input_name, {}).values()
            )
        else:
            split_paths = []
        split_paths = [
            paths for paths in split_paths if paths[0] not in assigned_split_paths
        ]
        split_paths.sort(key=lambda paths: Path(paths[1]).name.casefold())
        assigned_split_paths.update(paths[0] for paths in split_paths)
        dataset_entries.append(
            {
                "path": input_path,
                "canonical_path": canonical_input_path,
                "role": "Input MS" if split_paths else "Input / self-calibration MS",
                "is_input": True,
                "parent_name": None,
                "split_paths": split_paths,
            }
        )
        dataset_entries.extend(
            {
                "path": display_path,
                "canonical_path": canonical_path,
                "role": "Self-calibration MS",
                "is_input": False,
                "parent_name": Path(input_path).name,
                "split_paths": [],
            }
            for canonical_path, display_path in split_paths
        )

    dataset_entries.extend(
        {
            "path": display_path,
            "canonical_path": canonical_path,
            "role": "Unmatched self-calibration MS",
            "is_input": False,
            "parent_name": "Ambiguous input name: {}".format(parent_name),
            "split_paths": [],
        }
        for canonical_path, parent_name, display_path in split_records.values()
        if canonical_path not in assigned_split_paths
    )

    has_vla_dataset = any(
        _measurement_set_metadata_for_path(
            entry["path"], metadata_by_ms, run_root
        )
        .get("Telescope", "").strip().upper() in {"VLA", "EVLA"}
        for entry in dataset_entries
    )
    metadata_fields = tuple(
        (field, labels)
        for field, labels in _MS_METADATA_FIELDS
        if field != "VLA configuration" or has_vla_dataset
    )
    column_count = len(metadata_fields) + 2
    dataset_rows = []
    ms_cards = []

    ms_plot_files = artifacts.get("ms_plot_files", [])
    all_ms_plot_files = artifacts.get("all_ms_plot_files") or ms_plot_files
    ms_json_files = artifacts.get("ms_json_files", [])

    data_quality = _read_data_quality(run_root)
    for entry in dataset_entries:
        path = entry["path"]
        canonical = entry["canonical_path"]
        ms_display_name = Path(path).name or path
        metadata = dict(
            _measurement_set_metadata_for_path(path, metadata_by_ms, run_root)
        )
        metadata.pop("_order", None)
        resolved_path = _resolved_ms_path(path, run_root)
        flagging_record = flagging_stats.get(resolved_path)
        if flagging_record is None:
            canonical_matches = flagging_stats_by_canonical.get(
                canonical, []
            )
            if len(canonical_matches) == 1:
                flagging_record = canonical_matches[0][1]
        if flagging_record is None:
            basename_matches = flagging_stats_by_basename.get(
                _ms_identity_name(path), []
            )
            if len(basename_matches) == 1:
                flagging_record = basename_matches[0][1]
        # the config holds one telescope per input MS (a list); only fall back on it when it names
        # a single telescope, since a mixed run cannot tell which one belongs to this MS
        config_telescopes = {str(name).strip() for name in _as_list(config.get("telescope")) if name}
        telescope = (
            metadata.get("Telescope")
            or (next(iter(config_telescopes)) if len(config_telescopes) == 1 else "")
        ).strip().upper()
        search_text = " ".join([path, entry["role"]] + list(metadata.values()))
        metadata_cells = "".join(
            "<td>{}</td>".format(
                _escape(
                    metadata.get(
                        field,
                        "Not applicable"
                        if field == "VLA configuration"
                        and has_vla_dataset
                        and telescope
                        and telescope not in {"VLA", "EVLA"}
                        else "Not recorded",
                    )
                )
            )
            for field, _ in metadata_fields
        )
        dataset_rows.append(
            '<tr class="dataset-row" data-search="{}"><th scope="row"><code title="{}">{}</code></th>'
            '<td><span class="dataset-role">{}</span></td>{}</tr>'.format(
                _escape(search_text),
                _escape(path),
                _escape(ms_display_name),
                _escape(entry["role"]),
                metadata_cells,
            )
        )

        related_ms_paths = _related_ms_plot_paths(
            path, candidate_ms_records, input_name_counts, run_root
        )
        if metadata.get("_source_path"):
            related_ms_paths = (
                metadata["_source_path"],
                *related_ms_paths,
            )
        identity_name = _ms_identity_name(path)
        candidate_family_count = len(
            candidate_family_paths_by_name.get(identity_name, ())
        )
        split_parent_name = (
            _split_ms_parent_name(canonical)
            if not entry["is_input"]
            else None
        )
        split_parent_name = (
            _ms_identity_name(split_parent_name)
            if split_parent_name
            else ""
        )
        ambiguous_plot_identity = (
            (entry["is_input"] and input_name_counts[identity_name] > 1)
            or (
                candidate_family_count > 1
                and (
                    (entry["is_input"] and not related_ms_paths)
                    or (
                        not entry["is_input"]
                        and input_name_counts[split_parent_name] > 1
                    )
                )
            )
        )
        if ambiguous_plot_identity:
            matched_plots = {
                "time_coverage": None,
                "uv_coverage": None,
                "ateam_png": None,
                "ateam_json": None,
            }
        else:
            matched_plots = _match_ms_plots(
                path,
                all_ms_plot_files if entry["is_input"] else ms_plot_files,
                ms_json_files,
                related_ms_paths=related_ms_paths,
            )
        plot_placeholder_message = (
            "Multiple measurement sets share this basename; matching plots "
            "cannot be attributed safely."
            if ambiguous_plot_identity
            else "Not generated for this measurement set."
        )
        meta_items = []
        for field, _ in metadata_fields:
            if field in metadata:
                meta_items.append(
                    '<div class="dataset-meta-item"><strong>{}</strong><span>{}</span></div>'.format(
                        _escape(field), _escape(metadata[field])
                    )
                )
        if entry["split_paths"]:
            split_count = len(entry["split_paths"])
            split_label = "self-calibration measurement set"
            if split_count != 1:
                split_label += "s"
            meta_items.append(
                '<div class="dataset-meta-item"><strong>Self-calibration splits</strong><span>{} {}</span></div>'.format(
                    split_count, split_label
                )
            )
        elif not entry["is_input"]:
            meta_items.append(
                '<div class="dataset-meta-item"><strong>Input MS</strong><span>{}</span></div>'.format(
                    _escape(entry["parent_name"])
                )
            )
        if flagging_record is not None:
            percentage = flagging_record.get("flagged_percentage")
            if percentage is not None:
                percentage_value = "{}% ({} of {} samples)".format(
                    percentage,
                    flagging_record.get("flagged_samples", "?"),
                    flagging_record.get("total_samples", "?"),
                )
            else:
                percentage_value = "Not recorded"
            meta_items.extend(
                (
                    '<div class="dataset-meta-item"><strong>Flagged visibility at the start</strong><span>{}</span></div>'.format(
                        _escape(percentage_value)
                    ),
                    '<div class="dataset-meta-item"><strong>Fully flagged antennas</strong><span>{}</span></div>'.format(
                        _escape(
                            flagging_record.get(
                                "fully_flagged_antennas", "Not recorded"
                            )
                        )
                    ),
                )
            )

        plot_figures = []
        if matched_plots["time_coverage"]:
            plot_figures.append(
                _figure(
                    matched_plots["time_coverage"],
                    site_dir,
                    matched_plots["time_coverage"].stem,
                    detail="Time coverage & gaps",
                    item_class="ms-quality-plot",
                )
            )
        else:
            plot_figures.append(
                _quality_plot_placeholder(
                    "Time-coverage plot", plot_placeholder_message
                )
            )
        if matched_plots["uv_coverage"]:
            plot_figures.append(
                _figure(
                    matched_plots["uv_coverage"],
                    site_dir,
                    matched_plots["uv_coverage"].stem,
                    detail="UV coverage (u-v)",
                    item_class="ms-quality-plot",
                )
            )
        else:
            plot_figures.append(
                _quality_plot_placeholder(
                    "UV-coverage plot", plot_placeholder_message
                )
            )
        if matched_plots["ateam_png"]:
            plot_figures.append(
                _figure(
                    matched_plots["ateam_png"],
                    site_dir,
                    matched_plots["ateam_png"].stem,
                    detail="A-team source separation & elevation",
                    item_class="ms-quality-plot",
                )
            )
        else:
            plot_figures.append(
                _quality_plot_placeholder("A-team plot", plot_placeholder_message)
            )

        ateam_note = ""
        if matched_plots["ateam_json"]:
            try:
                ateam_data = json.loads(matched_plots["ateam_json"].read_text(encoding="utf-8", errors="replace"))
                if not isinstance(ateam_data, (dict, list)):
                    raise ValueError("expected an A-team source collection")
                if not ateam_data:
                    ateam_note = '<p class="caption-detail" style="margin-top:6px;">A-team check: No interfering A-team sources within separation threshold.</p>'
                else:
                    sources_str = ", ".join(_ateam_source_text(source) for source in ateam_data)
                    ateam_note = '<p class="caption-detail" style="margin-top:6px; color:var(--amber);">A-team check: Potentially interfering sources: {}</p>'.format(_escape(sources_str))
            except (OSError, ValueError, TypeError) as exc:
                report_warning("Could not read A-team data {}: {}".format(matched_plots["ateam_json"], exc))
                ateam_note = '<p class="notice">A-team check unavailable: saved data could not be read.</p>'

        plots_content = '<div class="dataset-plots-grid">{}</div>{}'.format(
            "".join(plot_figures), ateam_note
        )
        metadata_content = (
            '<div class="dataset-meta-grid">{}</div>'.format(
                "".join(meta_items)
            )
            if meta_items
            else ""
        )
        if not metadata and flagging_record is None:
            metadata_content += (
                '<p class="empty">No observational metadata parsed from log.</p>'
            )

        ms_cards.append(
            '<div class="dataset-card">'
            '<div class="dataset-header"><h3 class="dataset-title" title="{}">{}</h3>'
            '<span class="dataset-role">{}</span></div>'
            '{}'
            '<h4>Data Quality & Observation Coverage Plots</h4>'
            '{}{}'
            '</div>'.format(
                _escape(path),
                _escape(ms_display_name),
                _escape(entry["role"]),
                metadata_content,
                plots_content,
                _data_quality_charts(_data_quality_entry(data_quality, path)),
            )
        )

    if not dataset_rows:
        dataset_rows.append(
            '<tr><td colspan="{}">No input MS list was found in full_config.txt.</td></tr>'.format(
                column_count
            )
        )

    body = (
        '<p class="page-intro">Configured input paths come from full_config.txt. When an input is split for self-calibration, both the input and its self-calibration measurement sets are listed. Observation metadata is extracted from logs/selfcal.log; available input time-coverage and UV-coverage plots are shown even if generated before the current run.</p>\n'
        + _section(
            "Input and Self-Calibration Measurement Sets",
            _filter_input(".dataset-row", "Filter measurement sets")
            + '<div class="table-scroll"><table class="data-table"><thead><tr><th scope="col">Measurement Set</th><th scope="col">Role</th>{}</tr></thead><tbody>{}</tbody></table></div>'.format(
                "".join(
                    '<th scope="col">{}</th>'.format(_escape(field))
                    for field, _ in metadata_fields
                ),
                "".join(dataset_rows),
            ),
        ) + "\n"
        + _section("Measurement Set Data Quality & Coverage", "".join(ms_cards) if ms_cards else '<p class="empty">No measurement sets configured.</p>')
    )
    _write_page(
        site_dir / "datasets.html",
        title,
        "datasets.html",
        body,
        subtitle="Measurement sets & coverage / {}".format(run_root.name),
        optional_pages=_optional_pages(config),
    )


def _current_extraction_text(path, run_started_at):
    if not path.is_file() or not _artifact_is_current(path, run_started_at):
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        report_warning("Could not read extraction metadata {}: {}".format(path, exc))
        return None


def _extraction_image_size(run_root, run_started_at):
    text = _current_extraction_text(
        run_root / "misc" / "imsize_after_extract.txt", run_started_at
    )
    if text is None:
        return None
    try:
        image_size = int(text)
    except ValueError:
        report_warning(
            "Invalid post-extraction image size in misc/imsize_after_extract.txt."
        )
        return None
    if image_size <= 0:
        report_warning(
            "Post-extraction image size in misc/imsize_after_extract.txt must be positive."
        )
        return None
    return image_size


def _extracted_measurement_set_names(run_root, run_started_at):
    text = _current_extraction_text(
        run_root / "misc" / "extracted_ms.txt", run_started_at
    )
    if not text:
        return []
    return [line.strip() for line in text.splitlines() if line.strip()]


def _latest_pre_extraction_image(config, artifacts):
    image_prefix = Path(str(config.get("imagename") or "")).name.casefold()
    candidates = []
    for path in artifacts.get("fits_files", []):
        name = path.name.casefold()
        if image_prefix and not name.startswith(image_prefix):
            continue
        if re.search(r"-\d{4}-image\.fits(?:\.gz|\.fz)?$", name):
            continue
        if name.endswith(
            (
                "-mfs-image.fits",
                "-mfs-image.fits.gz",
                "-image.fits",
                "-image.fits.gz",
            )
        ):
            candidates.append(path)
    if not candidates:
        return None

    def image_order(path):
        match = re.search(r"(\d{3,})(?=-mfs-image|-image)", path.name, re.IGNORECASE)
        cycle = int(match.group(1)) if match else -1
        return cycle, path.name.casefold()

    return max(candidates, key=image_order)


def _plotimage_brightness_limits(run_root, image_path, image_metrics, np, fits):
    reference_name = image_path.name
    cycle_match = re.search(
        r"(\d{3,})(?=-mfs-image|-image)", image_path.name, re.IGNORECASE
    )
    reference_path = image_path
    if cycle_match is not None:
        reference_name = (
            image_path.name[: cycle_match.start(1)]
            + "000"
            + image_path.name[cycle_match.end(1) :]
        )
        candidate_names = (reference_name, reference_name + ".gz")
        reference_candidates = [
            image_path.parent / name for name in candidate_names
        ]
        if not any(path.is_file() for path in reference_candidates):
            fits_directory = run_root / "fits_images"
            reference_candidates.extend(
                path
                for name in candidate_names
                for path in fits_directory.rglob(name)
            )
        reference_path = next(
            (path for path in reference_candidates if path.is_file()),
            image_path,
        )

    noise = next(
        (
            float(record["rms_noise"])
            for record in reversed(image_metrics)
            if Path(str(record.get("image", ""))).name.casefold()
            == reference_name.casefold()
            and _valid_image_metric("rms_noise", record.get("rms_noise"))
            and float(record["rms_noise"]) > 0
        ),
        None,
    )
    if noise is not None:
        noise_source = "selfcal.log"
    else:
        try:
            with fits.open(reference_path, memmap=False) as hdulist:
                if hdulist[0].data is None:
                    raise ValueError("the primary FITS HDU has no image data")
                values = np.asarray(hdulist[0].data).reshape(-1)
            noise = _clipped_image_rms(values, np)
            noise_source = "FITS image"
        except (OSError, ValueError, TypeError, IndexError) as exc:
            report_warning(
                "Could not determine plotimage brightness scaling from {}: {}".format(
                    reference_path, exc
                )
            )
            return None, "Brightness scaling unavailable."

    if not math.isfinite(noise) or noise <= 0:
        report_warning(
            "Could not determine plotimage brightness scaling from {}: invalid RMS noise.".format(
                reference_path
            )
        )
        return None, "Brightness scaling unavailable."
    return (-3.0 * noise, 10.0 * noise), (
        "Brightness limits match plotimage (-3 to +10 × RMS from {} in {}).".format(
            reference_name if noise_source == "selfcal.log" else reference_path.name,
            noise_source,
        )
    )


def _measurement_set_extraction_reference(run_root, config):
    measurement_sets = _as_list(config.get("ms"))
    if not measurement_sets:
        return None
    try:
        import numpy as np
        from casacore.tables import table  # type: ignore
    except ImportError as exc:
        report_warning(
            "Measurement Set metadata is unavailable for the extraction field outline: {}".format(
                exc
            )
        )
        return None

    for measurement_set in measurement_sets:
        path = _resolved_ms_path(measurement_set, run_root)
        try:
            with table(str(path) + "::FIELD", readonly=True, ack=False) as field_table:
                phase_directions = np.asarray(field_table.getcol("PHASE_DIR"))
            phase_direction = phase_directions.reshape(-1, 2)[0]
            if not np.all(np.isfinite(phase_direction)):
                raise ValueError("non-finite phase center")
        except (OSError, RuntimeError, ValueError, TypeError, IndexError) as exc:
            report_warning(
                "Could not read the phase center from {}: {}".format(path, exc)
            )
            continue

        frequency = None
        try:
            with table(
                str(path) + "::SPECTRAL_WINDOW", readonly=True, ack=False
            ) as spectral_window:
                frequencies = np.asarray(
                    spectral_window.getcol("CHAN_FREQ"), dtype=float
                ).reshape(-1)
            finite_frequencies = frequencies[np.isfinite(frequencies)]
            if finite_frequencies.size:
                frequency = float(np.median(finite_frequencies))
        except (OSError, RuntimeError, ValueError, TypeError, IndexError) as exc:
            report_warning(
                "Could not read the observing frequency from {}: {}".format(
                    path, exc
                )
            )
        return (
            float(math.degrees(phase_direction[0]) % 360.0),
            float(math.degrees(phase_direction[1])),
            frequency,
        )
    return None


def _default_extraction_box_degrees(frequency):
    if frequency is None or not math.isfinite(frequency):
        return None
    if frequency < 500e6:
        return 1.5
    if frequency < 1.0e9:
        return 3.0
    if frequency < 1.7e9:
        return 2.0
    if frequency < 4.0e9:
        return 1.5
    return None


def _extraction_region_file(region_setting, run_root):
    if region_setting is None:
        return None, None
    value = str(region_setting).strip()
    if value.casefold() in ("auto", "keepall"):
        return None, None
    try:
        float(value)
    except ValueError:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = run_root / path
        if path.is_file():
            return path, None
        return None, "Configured extraction region file was not found: {}".format(path)
    return None, None


def _render_extraction_visualization(
    site_dir,
    run_root,
    config,
    artifacts,
    run_started_at,
    extracted_image_size,
    image_metrics,
    pixel_scale_setting=None,
):
    image_path = _latest_pre_extraction_image(config, artifacts)
    reference = None
    try:
        import numpy as np
        from astropy.io import fits
        from astropy.wcs import WCS
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle
    except ImportError as exc:
        report_warning("Extraction visualization is unavailable: {}".format(exc))
        return None, "Visualization unavailable because a plotting dependency is missing."

    image = None
    image_header = None
    if image_path is not None:
        try:
            with fits.open(image_path, memmap=False) as hdulist:
                if hdulist[0].data is None:
                    raise ValueError("the primary FITS HDU has no image data")
                image = np.asarray(hdulist[0].data)
                image_header = hdulist[0].header.copy()
            while image.ndim > 2:
                image = image[0]
            if image.ndim != 2:
                raise ValueError("the FITS image does not contain a 2D celestial plane")
            wcs = WCS(image_header).celestial
            if not wcs.has_celestial:
                raise ValueError("the FITS image has no celestial WCS")
            image_height, image_width = image.shape
            pixel_scale = pixel_scale_setting
            image_frequency = image_header.get("CRVAL3")
            background_note = "Background image: {}".format(image_path.name)
        except (OSError, ValueError, TypeError, IndexError) as exc:
            report_warning(
                "Could not use pre-extraction image {}: {}".format(image_path, exc)
            )
            image = None
            image_header = None
            image_path = None
            wcs = None

    if image_path is None:
        try:
            image_width = int(float(config["imsize"]))
            image_height = image_width
            pixel_scale = float(pixel_scale_setting)
        except (KeyError, TypeError, ValueError, OverflowError):
            report_warning(
                "Cannot draw the extraction field outline without valid imsize and pixelscale settings."
            )
            return None, "Field-outline visualization unavailable: image size or pixel size is not configured."
        if image_width <= 0 or pixel_scale <= 0 or not math.isfinite(pixel_scale):
            report_warning(
                "Cannot draw the extraction field outline from non-positive imsize or pixelscale settings."
            )
            return None, "Field-outline visualization unavailable: invalid image geometry."

        reference = _measurement_set_extraction_reference(run_root, config)
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [(image_width + 1) / 2.0, (image_height + 1) / 2.0]
        if reference is None:
            wcs.wcs.crval = [0.0, 0.0]
            wcs.wcs.cdelt = [-pixel_scale, pixel_scale]
            wcs.wcs.ctype = ["LINEAR", "LINEAR"]
            wcs.wcs.cunit = ["arcsec", "arcsec"]
            background_note = (
                "No suitable pre-extraction image is available; showing the "
                "field outline in relative coordinates."
            )
        else:
            wcs.wcs.crval = [reference[0], reference[1]]
            wcs.wcs.cdelt = [-pixel_scale / 3600.0, pixel_scale / 3600.0]
            wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
            background_note = (
                "No suitable pre-extraction image is available; showing the "
                "field outline at the Measurement Set phase center."
            )
        image_header = wcs.to_header()
        image_frequency = reference[2] if reference is not None else None

    if image is not None:
        try:
            from astropy.wcs.utils import proj_plane_pixel_scales

            scales = np.asarray(proj_plane_pixel_scales(wcs), dtype=float)
            if scales.size and np.all(np.isfinite(scales)):
                pixel_scale = float(np.mean(np.abs(scales)) * 3600.0)
        except (ImportError, ValueError, TypeError):
            pixel_scale = None

    region_setting = config.get("remove_outside_center_box")
    region_file, region_error = _extraction_region_file(region_setting, run_root)
    region_note = ""
    region_size_pixels = None
    region_file_overlay = False
    region_header = wcs.to_header(relax=True)
    region_header["NAXIS"] = 2
    region_header["NAXIS1"] = image_width
    region_header["NAXIS2"] = image_height
    if region_error:
        report_warning(region_error)
        region_note = region_error
        if extracted_image_size is not None:
            region_size_pixels = float(extracted_image_size)
            region_note += " Showing the post-extraction size footprint."
    elif region_file is not None:
        try:
            import pyregion

            shapes = pyregion.open(str(region_file)).as_imagecoord(region_header)
            patches, texts = shapes.get_mpl_patches_texts(origin=0)
            region_artists = (patches, texts)
            region_file_overlay = True
            region_note = "Extraction region: {}".format(region_file.name)
        except (ImportError, OSError, ValueError, TypeError, KeyError) as exc:
            report_warning(
                "Could not render extraction region {}: {}".format(region_file, exc)
            )
            region_artists = ([], [])
            region_note = "Extraction-region overlay unavailable."
            if extracted_image_size is not None:
                region_size_pixels = float(extracted_image_size)
                region_note += " Showing the post-extraction size footprint."
    else:
        region_artists = ([], [])
        setting_text = str(region_setting).strip().casefold() if region_setting is not None else ""
        if setting_text == "keepall":
            region_size_pixels = float(min(image_width, image_height))
            region_note = "Extraction region: entire field (keepall)."
        elif setting_text == "auto" and extracted_image_size is None:
            region_note = "Automatic extraction region is pending resolution by the workflow."
        elif extracted_image_size is not None:
            region_size_pixels = float(extracted_image_size)
            region_note = "Extraction region: {} × {} pixels.".format(
                extracted_image_size, extracted_image_size
            )
        else:
            try:
                box_degrees = (
                    float(region_setting)
                    if region_setting is not None
                    else _default_extraction_box_degrees(
                        float(image_frequency)
                        if image_frequency is not None
                        else None
                    )
                )
            except (TypeError, ValueError):
                box_degrees = None
            if box_degrees is not None and pixel_scale is not None and pixel_scale > 0:
                region_size_pixels = box_degrees * 3600.0 / pixel_scale
                region_note = "Extraction region: {:.4g}° square.".format(box_degrees)
            elif setting_text == "auto":
                region_note = "Automatic extraction region is pending resolution by the workflow."
            else:
                region_note = "Extraction region dimensions will be available after extraction."

    plot_path = site_dir / "assets" / "extraction-region.png"
    try:
        from matplotlib.patches import Rectangle

        figure = Figure(figsize=(7.5, 6.0), constrained_layout=True)
        FigureCanvasAgg(figure)
        axes = figure.add_subplot(111, projection=wcs)
        if image is not None:
            brightness_limits, brightness_note = _plotimage_brightness_limits(
                run_root, image_path, image_metrics, np, fits
            )
            if brightness_limits is None:
                axes.imshow(image, origin="lower", cmap="bone", interpolation="nearest")
            else:
                axes.imshow(
                    image,
                    origin="lower",
                    cmap="bone",
                    interpolation="nearest",
                    vmin=brightness_limits[0],
                    vmax=brightness_limits[1],
                )
            background_note += " " + brightness_note
        else:
            axes.set_facecolor("#f8fafc")
        axes.add_patch(
            Rectangle(
                (-0.5, -0.5),
                image_width,
                image_height,
                fill=False,
                edgecolor="#2563eb",
                linewidth=1.4,
                label="Field of view",
            )
        )
        if region_file_overlay:
            for artist in region_artists[0]:
                artist.set_edgecolor("#dc2626")
                artist.set_facecolor("none")
                artist.set_linewidth(1.6)
                axes.add_patch(artist)
            for artist in region_artists[1]:
                artist.set_color("#dc2626")
                axes.add_artist(artist)
        elif region_size_pixels is not None:
            center_x = float(wcs.wcs.crpix[0] - 1.0)
            center_y = float(wcs.wcs.crpix[1] - 1.0)
            axes.add_patch(
                Rectangle(
                    (
                        center_x - region_size_pixels / 2.0,
                        center_y - region_size_pixels / 2.0,
                    ),
                    region_size_pixels,
                    region_size_pixels,
                    fill=False,
                    edgecolor="#dc2626",
                    linewidth=1.6,
                    label="Extraction region",
                )
            )
        axes.set_xlim(-0.5, image_width - 0.5)
        axes.set_ylim(-0.5, image_height - 0.5)
        axes.set_aspect("equal", adjustable="box")
        axes.set_title("Field of view and extraction region")
        if reference is None and image_path is None:
            axes.set_xlabel("Offset from field center (arcsec)")
            axes.set_ylabel("Offset from field center (arcsec)")
        else:
            axes.set_xlabel("Right Ascension (J2000)")
            axes.set_ylabel("Declination (J2000)")
        axes.grid(color="#64748b", alpha=0.35, linestyle=":")
        if region_note:
            axes.text(
                0.02,
                0.02,
                region_note,
                transform=axes.transAxes,
                fontsize=8,
                color="#991b1b" if "pending" in region_note.casefold() else "#334155",
                verticalalignment="bottom",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(plot_path, dpi=140, format="png")
        figure.clear()
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        report_warning("Could not render extraction field visualization: {}".format(exc))
        return None, "Field-of-view visualization unavailable."

    detail = background_note
    if region_note:
        detail += " " + region_note
    return plot_path, detail


def _effective_pixel_scale(config, logs):
    """Pixel scale [arcsec] used by the run: full_config.txt, or else the value logbasicinfo logged
    after facetselfcal chose it automatically (full_config.txt then has pixelscale = None)."""
    logged = (logs or {}).get("effective_settings", {}).get("pixelscale")
    for value in (config.get("pixelscale"), logged):
        try:
            scale = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(scale) and scale > 0:
            return scale
    return None


def _extraction_page(
    site_dir, run_root, config, artifacts, run_started_at, logs
):
    title = _page_title(config, run_root)
    option_keys = (
        ("--remove-outside-center", "remove_outside_center"),
        ("--remove-outside-center-region", "remove_outside_center_box"),
        ("--remove-outside-center-auto-minboxsize", "remove_outside_center_auto_minboxsize"),
        ("--remove-outside-center-avgtimestep", "remove_outside_center_avgtimestep"),
        ("--remove-outside-center-noddcor", "remove_outside_center_noddcor"),
        ("--remove-outside-center-avgfreqstep", "remove_outside_center_avgfreqstep"),
        ("--remove-outside-center-predict-maxms", "remove_outside_center_predict_maxms"),
    )
    options = {
        label: config.get(key, "Unavailable") for label, key in option_keys
    }
    settings_html = _config_table(options, keys=[label for label, _ in option_keys])

    extracted_image_size = _extraction_image_size(run_root, run_started_at)
    pixel_scale = _effective_pixel_scale(config, logs)
    if extracted_image_size is None:
        image_size_text = "Pending"
    else:
        image_size_text = "{} × {} pixels".format(
            extracted_image_size, extracted_image_size
        )
    if pixel_scale is None:
        pixel_scale_text = "Unavailable"
    else:
        pixel_scale_text = "{} arcsec/pixel".format(_display_value(pixel_scale))
    output_names = _extracted_measurement_set_names(run_root, run_started_at)
    if output_names:
        output_names_html = "<ul>{}</ul>".format(
            "".join("<li><code>{}</code></li>".format(_escape(name)) for name in output_names)
        )
    else:
        output_names_html = (
            '<p class="empty">Output Measurement Set names will be listed after extraction completes.</p>'
        )
    summary_rows = (
        ("Post-extraction image size to use", image_size_text),
        ("Self-calibration pixel size", pixel_scale_text),
        ("Output Measurement Sets", output_names_html),
    )
    summary_html = '<table class="data-table"><tbody>{}</tbody></table>'.format(
        "".join(
            '<tr><th scope="row">{}</th><td>{}</td></tr>'.format(
                _escape(label),
                value if label == "Output Measurement Sets" else _escape(value),
            )
            for label, value in summary_rows
        )
    )

    plot_path, plot_detail = _render_extraction_visualization(
        site_dir,
        run_root,
        config,
        artifacts,
        run_started_at,
        extracted_image_size,
        logs.get("image_metrics", []),
        pixel_scale_setting=pixel_scale,
    )
    if plot_path is None:
        visualization_html = _quality_plot_placeholder(
            "Field-of-view visualization", plot_detail
        )
    else:
        visualization_html = _figure(
            plot_path,
            site_dir,
            "Extraction region within the field of view",
            detail=plot_detail,
        )
    body = (
        '<p class="page-intro">Extraction settings and products for this run. '
        'The visualization uses the latest available pre-extraction self-calibration image; '
        'when none is available, it shows the configured field outline.</p>\n'
        + _section("Extraction summary", summary_html)
        + _section("Extraction settings", settings_html)
        + _section("Field-of-view visualization", visualization_html)
    )
    _write_page(
        site_dir / "extraction.html",
        title,
        "extraction.html",
        body,
        subtitle="Extraction / {}".format(run_root.name),
        optional_pages=_optional_pages(config),
    )


_DIRECTION_FIELDS = ("start", "solints", "smoothness", "soltypes")
_DIRECTION_FIELD_LABELS = {
    "start": "Start cycle",
    "solints": "Solution intervals",
    "smoothness": "Smoothness constraints",
    "soltypes": "Solve per soltype",
}


def _parse_directions_file(path):
    """Parse a facet directions file.

    ``write_facet_directions`` in main.py writes one direction per line as
    ``RA DEC start solints smoothness soltypelist_includedir # direction DirNN``.
    Files supplied with ``--facetdirections`` may only contain RA and DEC.
    """
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        report_warning("Could not read directions file {}: {}".format(path, exc))
        return []
    directions = []
    for line in lines:
        text, _, comment = line.partition("#")
        tokens = re.findall(r"\[[^\]]*\]|\S+", text)
        if len(tokens) < 2:
            continue
        try:
            ra, dec = float(tokens[0]), float(tokens[1])
        except ValueError:
            continue
        name_match = re.search(r"direction\s+(\S+)", comment, re.IGNORECASE)
        record = {
            "name": name_match.group(1) if name_match else "Dir{:02d}".format(len(directions)),
            "ra": ra,
            "dec": dec,
        }
        for key, value in zip(_DIRECTION_FIELDS, tokens[2:]):
            record[key] = value
        directions.append(record)
    return directions


def _direction_value_text(value):
    if value is None:
        return "-"
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return str(value)
    if isinstance(parsed, (list, tuple)):
        return ", ".join(
            ("yes" if item else "no") if isinstance(item, bool) else str(item)
            for item in parsed
        )
    return str(parsed)


def _format_sexagesimal(value, hours=False):
    value = float(value)
    if hours:
        value = (value % 360.0) / 15.0
        sign = ""
    else:
        sign = "-" if value < 0 else "+"
        value = abs(value)
    whole = int(value)
    minutes = int((value - whole) * 60.0)
    seconds = ((value - whole) * 60.0 - minutes) * 60.0
    if round(seconds, 1) >= 60.0:
        seconds = 0.0
        minutes += 1
    if minutes >= 60:
        minutes -= 60
        whole += 1
    if hours:
        return "{:02d}h{:02d}m{:04.1f}s".format(whole % 24, minutes, seconds)
    return "{}{:02d}d{:02d}m{:04.1f}s".format(sign, whole, minutes, seconds)


def _same_position(a, b, tolerance_deg=1.0 / 3600.0):
    ra_difference = (a[0] - b[0] + 180.0) % 360.0 - 180.0
    return (
        abs(ra_difference * math.cos(math.radians(a[1]))) <= tolerance_deg
        and abs(a[1] - b[1]) <= tolerance_deg
    )


def _read_catalog_summary(path):
    """Return the row count and positions/fluxes of a PyBDSF-style catalogue."""
    cache = DerivedDataCache(path, "dde-catalog-summary-v1")
    cached = cache.load()
    if cached is not None:
        return cached
    try:
        from astropy.io import fits
    except ImportError as exc:
        report_warning("Catalogue summaries are unavailable: {}.".format(exc))
        return None
    try:
        with fits.open(path, memmap=False) as hdul:
            data = hdul[1].data
            columns = set(data.columns.names) if data is not None else set()
            rows = []
            if data is not None and {"RA", "DEC"} <= columns:
                for row in data[:50]:
                    rows.append({
                        "ra": float(row["RA"]),
                        "dec": float(row["DEC"]),
                        "aflux": float(row["AFLUX"]) if "AFLUX" in columns else None,
                        "tflux": float(row["TFLUX"]) if "TFLUX" in columns else None,
                    })
            summary = {"count": 0 if data is None else len(data), "rows": rows}
    except (OSError, IndexError, KeyError, TypeError, ValueError) as exc:
        report_warning("Could not read catalogue {}: {}".format(path, exc))
        return None
    cache.save(summary)
    return summary


def _directions_by_cycle(run_root, config, artifacts):
    """Return {cycle: [direction, ...]} and a description of the source."""
    by_cycle = {}
    for path in artifacts.get("dde_direction_files", []):
        cycle = _image_cycle_identity(path.name)
        if cycle is not None:
            directions = _parse_directions_file(path)
            if directions:
                by_cycle[str(int(cycle)).zfill(3)] = directions
    if by_cycle:
        return by_cycle, "directions/directions_NNN.txt"
    facetdirections = config.get("facetdirections")
    if isinstance(facetdirections, str) and facetdirections not in ("", "None"):
        path = Path(facetdirections).expanduser()
        if not path.is_absolute():
            path = run_root / path
        if path.is_file():
            directions = _parse_directions_file(path)
            if directions:
                return {"all": directions}, str(facetdirections)
    return {}, None


def _errormap_cycle_files(run_root, artifacts):
    """Group errormaps_dd/ products and error-map plots by cycle."""
    grouped = defaultdict(lambda: {"files": [], "plots": []})
    for path in artifacts.get("dde_errormap_files", []):
        cycle = _image_cycle_identity(path.name)
        if cycle is not None:
            grouped[str(int(cycle)).zfill(3)]["files"].append(path)
    for path in artifacts.get("dde_plots", []):
        cycle = _image_cycle_identity(path.name)
        if cycle is not None:
            grouped[str(int(cycle)).zfill(3)]["plots"].append(path)
    return dict(grouped)


def _directions_table_html(directions, previous_positions, catalog):
    varying = {
        key for key in _DIRECTION_FIELDS
        if len({direction.get(key) for direction in directions}) > 1
    }
    has_flux = bool(catalog and any(row.get("tflux") is not None for row in catalog["rows"]))
    headers = ["Direction", "RA", "Dec"]
    if previous_positions is not None:
        headers.append("Added")
    present_fields = [
        key for key in _DIRECTION_FIELDS
        if any(direction.get(key) is not None for direction in directions)
    ]
    headers.extend(_DIRECTION_FIELD_LABELS[key] for key in present_fields)
    if has_flux:
        headers.extend(["Apparent flux", "Total flux"])
    varying_labels = {_DIRECTION_FIELD_LABELS[key] for key in varying}
    header_html = "".join(
        '<th scope="col"{}>{}</th>'.format(
            ' class="direction-varies" title="Differs between directions"' if label in varying_labels
            else ' class="numeric"' if label in ("Apparent flux", "Total flux") else "",
            _escape(label),
        )
        for label in headers
    )
    rows = []
    for direction in directions:
        position = (direction["ra"], direction["dec"])
        cells = [
            '<th scope="row">{}</th>'.format(_escape(direction["name"])),
            '<td title="{:.6f}">{}</td>'.format(direction["ra"], _escape(_format_sexagesimal(direction["ra"], hours=True))),
            '<td title="{:.6f}">{}</td>'.format(direction["dec"], _escape(_format_sexagesimal(direction["dec"]))),
        ]
        if previous_positions is not None:
            cells.append('<td>{}</td>'.format(_escape(previous_positions.get(direction["name"], "-"))))
        for key in present_fields:
            cells.append('<td{}>{}</td>'.format(
                ' class="direction-varies"' if key in varying else "",
                _escape(_direction_value_text(direction.get(key))),
            ))
        if has_flux:
            match = next(
                (row for row in catalog["rows"] if _same_position(position, (row["ra"], row["dec"]))),
                None,
            )
            for field in ("aflux", "tflux"):
                value = match.get(field) if match else None
                cells.append('<td class="numeric">{}</td>'.format(
                    _escape(_format_jy_value(value)) if value is not None else "-"
                ))
        rows.append("<tr>{}</tr>".format("".join(cells)))
    return (
        '<div class="table-scroll"><table class="data-table direction-table">'
        "<thead><tr>{}</tr></thead><tbody>{}</tbody></table></div>"
    ).format(header_html, "".join(rows))


_DIRECTION_MAP_SIZE = 560
_DIRECTION_MAP_MARGIN = (16, 16, 44, 78)  # top, right, bottom, left


def _direction_map_wcs(artifacts):
    """Return (celestial WCS, nx, ny) of the latest primary image, or None."""
    candidates = []
    for path in artifacts.get("all_fits_files", artifacts.get("fits_files", [])):
        rank = _primary_image_rank({"image": path.name})
        cycle = _image_cycle_identity(path.name)
        if rank and cycle is not None and "-pb" not in path.name.lower():
            candidates.append((rank, int(cycle), path))
    if not candidates:
        return None
    try:
        import warnings
        from astropy.io import fits
        from astropy.wcs import WCS, FITSFixedWarning
    except ImportError as exc:
        report_warning("Direction map is unavailable: {}.".format(exc))
        return None
    path = max(candidates, key=lambda item: (item[1], item[0]))[2]
    try:
        header = fits.getheader(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header).celestial
        return wcs, int(header["NAXIS1"]), int(header["NAXIS2"])
    except Exception as exc:  # astropy raises several exception types for bad headers
        report_warning("Could not read the WCS of {}: {}".format(path, exc))
        return None


def _read_facet_polygons(path):
    polygons = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        report_warning("Could not read facet regions {}: {}".format(path, exc))
        return polygons
    for match in re.finditer(r"polygon\(([^)]*)\)", text, re.IGNORECASE):
        try:
            values = [float(value) for value in match.group(1).split(",")]
        except ValueError:
            continue
        if len(values) >= 6 and len(values) % 2 == 0:
            polygons.append(list(zip(values[0::2], values[1::2])))
    return polygons


def _nice_grid_step(span, candidates):
    for step in candidates:
        if span / step <= 6:
            return step
    return candidates[-1]


def _format_ra_label(ra_deg, step_seconds):
    seconds = round(((ra_deg % 360.0) / 15.0) * 3600.0) % 86400
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if step_seconds % 60 == 0:
        return "{:02d}h{:02d}m".format(hours, minutes)
    return "{:02d}h{:02d}m{:02d}s".format(hours, minutes, secs)


def _format_dec_label(dec_deg, step_arcsec):
    sign = "-" if dec_deg < 0 else "+"
    total = round(abs(dec_deg) * 3600.0)
    degrees, remainder = divmod(int(total), 3600)
    minutes, secs = divmod(remainder, 60)
    if step_arcsec % 60 == 0:
        return "{}{:02d}°{:02d}′".format(sign, degrees, minutes)
    return "{}{:02d}°{:02d}′{:02d}″".format(sign, degrees, minutes, secs)


def _angular_distance_deg(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = (math.radians(value) for value in (ra1, dec1, ra2, dec2))
    value = (
        math.sin(dec1) * math.sin(dec2)
        + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2)
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, value))))


def _distinct_name_parts(names):
    """Return the part of each name that differs between the names.

    The common prefix and suffix are cut at ``.``, ``_`` or ``-`` boundaries, so
    ``obs.ms.fieldA_chunk_001.ms.avg`` and ``obs.ms.fieldB_chunk_002.ms.avg`` become
    ``fieldA_chunk_001`` and ``fieldB_chunk_002``. A single name is returned unchanged.
    """
    if len(names) < 2:
        return list(names)
    separators = "._-"
    prefix = os.path.commonprefix(names)
    prefix_length = max(prefix.rfind(char) for char in separators) + 1
    reversed_suffix = os.path.commonprefix([name[::-1] for name in names])
    suffix = reversed_suffix[::-1]
    cut = min((suffix.find(char) for char in separators if char in suffix), default=len(suffix))
    suffix_length = len(suffix) - cut
    parts = []
    for name in names:
        part = name[prefix_length:len(name) - suffix_length] if len(name) > prefix_length + suffix_length else ""
        parts.append(part.strip(separators) or name)
    return parts if len(set(parts)) == len(parts) else list(names)


def _direction_map_html(site_dir, artifacts, directions_by_cycle, cycle_keys, first_seen, catalogs):
    """Interactive SVG map of the directions per cycle on an RA/Dec grid."""
    geometry = _direction_map_wcs(artifacts)
    if geometry is None or not directions_by_cycle:
        return ""
    wcs, nx, ny = geometry
    size = _DIRECTION_MAP_SIZE
    top, right, bottom, left = _DIRECTION_MAP_MARGIN
    scale = size / float(max(nx, ny))
    plot_w, plot_h = nx * scale, ny * scale

    def to_svg(ra_values, dec_values):
        pixels = wcs.all_world2pix(ra_values, dec_values, 0)
        return [
            (left + (x + 0.5) * scale, top + plot_h - (y + 0.5) * scale, x, y)
            for x, y in zip(pixels[0], pixels[1])
        ]

    def inside(x, y):
        return -0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5

    # World coordinates along the image edge give the grid ranges.
    edge = [(x, 0) for x in range(0, nx, max(1, nx // 40))] + [(x, ny - 1) for x in range(0, nx, max(1, nx // 40))]
    edge += [(0, y) for y in range(0, ny, max(1, ny // 40))] + [(nx - 1, y) for y in range(0, ny, max(1, ny // 40))]
    world = wcs.all_pix2world([point[0] for point in edge], [point[1] for point in edge], 0)
    centre = wcs.all_pix2world([(nx - 1) / 2.0], [(ny - 1) / 2.0], 0)
    centre_ra, centre_dec = float(centre[0][0]), float(centre[1][0])
    ra_offsets = [((float(ra) - centre_ra + 180.0) % 360.0) - 180.0 for ra in world[0]]
    dec_min, dec_max = float(min(world[1])), float(max(world[1]))
    ra_min, ra_max = centre_ra + min(ra_offsets), centre_ra + max(ra_offsets)

    ra_step_s = _nice_grid_step((ra_max - ra_min) * 240.0, [5, 10, 15, 20, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200])
    dec_step_as = _nice_grid_step((dec_max - dec_min) * 3600.0, [10, 15, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200, 18000, 36000])
    ra_step, dec_step = ra_step_s / 240.0, dec_step_as / 3600.0

    grid = []
    labels = []
    samples = 80

    def add_line(points, label, axis):
        segment = []
        segments = []
        for sx, sy, x, y in points:
            if inside(x, y):
                segment.append((sx, sy))
            elif segment:
                segments.append(segment)
                segment = []
        if segment:
            segments.append(segment)
        for segment in segments:
            if len(segment) > 1:
                grid.append('<polyline class="dirmap-grid" points="{}"/>'.format(
                    " ".join("{:.1f},{:.1f}".format(sx, sy) for sx, sy in segment)
                ))
        visible = [point for segment in segments for point in segment]
        if not visible:
            return
        if axis == "ra":
            sx, sy = max(visible, key=lambda point: point[1])
            if sy >= top + plot_h - 0.06 * plot_h:
                labels.append('<text class="dirmap-axis" x="{:.1f}" y="{:.1f}" text-anchor="middle">{}</text>'.format(
                    sx, top + plot_h + 16, _escape(label)))
        else:
            sx, sy = min(visible, key=lambda point: point[0])
            if sx <= left + 0.06 * plot_w:
                labels.append('<text class="dirmap-axis" x="{:.1f}" y="{:.1f}" text-anchor="end" dominant-baseline="middle">{}</text>'.format(
                    left - 6, sy, _escape(label)))

    ra_value = math.floor(ra_min / ra_step) * ra_step
    while ra_value <= ra_max + 1e-9:
        decs = [dec_min + (dec_max - dec_min) * index / samples for index in range(samples + 1)]
        add_line(to_svg([ra_value] * len(decs), decs), _format_ra_label(ra_value, ra_step_s), "ra")
        ra_value += ra_step
    dec_value = math.floor(dec_min / dec_step) * dec_step
    while dec_value <= dec_max + 1e-9:
        ras = [ra_min + (ra_max - ra_min) * index / samples for index in range(samples + 1)]
        add_line(to_svg(ras, [dec_value] * len(ras)), _format_dec_label(dec_value, dec_step_as), "dec")
        dec_value += dec_step

    # facet_regions/facets_NNN.reg holds the facet layout of cycle NNN;
    # older runs only have facets.reg, the layout of the latest cycle.
    region_files = {path.name.lower(): path for path in artifacts.get("dde_region_files", [])}

    def facet_svg_for(cycle, is_latest):
        path = region_files.get("facets_{}.reg".format(cycle))
        if path is None and is_latest:
            path = region_files.get("facets.reg")
        if path is None:
            return ""
        shapes = []
        for polygon in _read_facet_polygons(path):
            points = to_svg([point[0] for point in polygon], [point[1] for point in polygon])
            shapes.append('<polygon class="dirmap-facet" points="{}"/>'.format(
                " ".join("{:.1f},{:.1f}".format(sx, sy) for sx, sy, _, _ in points)
            ))
        return "".join(shapes)

    ms_names = [
        directory.name.removeprefix("solution_plots_")
        for directory, _ in artifacts.get("calibration_sets", [])
    ]
    calibration_links = [
        (short, "calibration/ms-{:02d}-all.html".format(index), name)
        for index, (name, short) in enumerate(
            zip(ms_names, _distinct_name_parts(ms_names)), start=1
        )
    ]

    keys = cycle_keys or ["all"]
    latest = keys[-1]
    facet_svgs = {cycle: facet_svg_for(cycle, cycle == latest) for cycle in keys}
    cycle_groups = []
    cycle_data = {}
    for cycle in keys:
        directions = directions_by_cycle[cycle]
        catalog = catalogs.get(cycle)
        fluxes = []
        records = []
        for direction in directions:
            match = None
            if catalog:
                match = next(
                    (row for row in catalog["rows"]
                     if _same_position((direction["ra"], direction["dec"]), (row["ra"], row["dec"]))),
                    None,
                )
            tflux = match.get("tflux") if match else None
            aflux = match.get("aflux") if match else None
            fluxes.append(tflux)
            index_match = re.search(r"(\d+)$", direction["name"])
            direction_index = int(index_match.group(1)) if index_match else None
            added = first_seen.get(direction["name"]) if cycle_keys else None
            record = {
                "name": direction["name"],
                "ra": _format_sexagesimal(direction["ra"], hours=True),
                "dec": _format_sexagesimal(direction["dec"]),
                "distance": "{:.1f} arcmin".format(
                    60.0 * _angular_distance_deg(direction["ra"], direction["dec"], centre_ra, centre_dec)
                ),
                "added": added,
                "settings": [
                    [_DIRECTION_FIELD_LABELS[key], _direction_value_text(direction.get(key))]
                    for key in _DIRECTION_FIELDS if direction.get(key) is not None
                ],
                "aflux": _format_jy_value(aflux) if aflux is not None else None,
                "tflux": _format_jy_value(tflux) if tflux is not None else None,
                "links": [
                    [short, "{}#sort=cycle&filter=dir-{:02d}".format(href, direction_index), name]
                    for short, href, name in calibration_links
                ] if direction_index is not None else [],
            }
            records.append(record)
        cycle_data[cycle] = records

        known = [flux for flux in fluxes if flux is not None and flux > 0]
        max_flux = max(known) if known else None
        markers = []
        for index, (direction, flux) in enumerate(zip(directions, fluxes)):
            sx, sy, x, y = to_svg([direction["ra"]], [direction["dec"]])[0]
            radius = 7.0
            if max_flux and flux:
                radius = 5.0 + 11.0 * math.sqrt(max(flux, 0.0) / max_flux)
            new = cycle_keys and first_seen.get(direction["name"]) == "Cycle {}".format(cycle)
            # Put the label on the left of markers near the right edge, and
            # below markers near the top edge, so it stays inside the plot.
            label_right = sx + radius + 48 < left + plot_w
            label_x = sx + radius + 3 if label_right else sx - radius - 3
            label_y = sy - radius + 2 if sy - radius - 12 > top else sy + radius + 12
            markers.append(
                '<g class="dirmap-marker{}" data-index="{}" tabindex="0" role="button" '
                'aria-label="{}"><circle cx="{:.1f}" cy="{:.1f}" r="{:.1f}"/>'
                '<text x="{:.1f}" y="{:.1f}" text-anchor="{}">{}</text></g>'.format(
                    " dirmap-new" if new else "", index, _escape(direction["name"]),
                    sx, sy, radius, label_x, label_y,
                    "start" if label_right else "end", _escape(direction["name"]),
                )
            )
        cycle_groups.append(
            '<g class="dirmap-cycle" data-cycle="{}"{}>{}{}</g>'.format(
                _escape(cycle),
                "" if cycle == latest else " hidden",
                '<g class="dirmap-facets">{}</g>'.format(facet_svgs[cycle]) if facet_svgs[cycle] else "",
                "".join(markers),
            )
        )

    width = left + plot_w + right
    height = top + plot_h + bottom
    svg = (
        '<svg class="dirmap-svg" viewBox="0 0 {w:.0f} {h:.0f}" role="img" '
        'aria-label="Direction positions on an RA/Dec grid">'
        '<defs><clipPath id="dirmap-clip"><rect x="{l}" y="{t}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath></defs>'
        '<rect class="dirmap-frame" x="{l}" y="{t}" width="{pw:.1f}" height="{ph:.1f}"/>'
        '<g clip-path="url(#dirmap-clip)">{grid}</g>{labels}'
        '<text class="dirmap-axis-title" x="{cx:.1f}" y="{by:.1f}" text-anchor="middle">Right Ascension (J2000)</text>'
        '<text class="dirmap-axis-title" transform="translate(14 {cy:.1f}) rotate(-90)" text-anchor="middle">Declination (J2000)</text>'
        '<g clip-path="url(#dirmap-clip)">{cycles}</g>'
        '</svg>'
    ).format(
        w=width, h=height, l=left, t=top, pw=plot_w, ph=plot_h,
        grid="".join(grid), labels="".join(labels), cycles="".join(cycle_groups),
        cx=left + plot_w / 2.0, by=height - 6, cy=top + plot_h / 2.0,
    )

    selector = ""
    if len(keys) > 1:
        selector = (
            '<label class="dirmap-cycle-select"><span>Self-calibration cycle</span>'
            '<select data-dirmap-cycle>{}</select></label>'
        ).format("".join(
            '<option value="{0}"{1}>Cycle {0} ({2} directions)</option>'.format(
                _escape(cycle), " selected" if cycle == latest else "", len(directions_by_cycle[cycle])
            )
            for cycle in reversed(keys)
        ))
    legend = (
        '<p class="dirmap-legend"><span class="dirmap-key dirmap-key-old"></span>Direction'
        '<span class="dirmap-key dirmap-key-new"></span>Added in the selected cycle'
        '{}<span>Marker size scales with total flux. Click a direction for details.</span></p>'
    ).format(
        ""
        if not any(facet_svgs.values())
        else '<span class="dirmap-key dirmap-key-facet"></span>Facet boundaries'
        if all(facet_svgs.values())
        else '<span class="dirmap-key dirmap-key-facet"></span>Facet boundaries '
        "(only for cycles with a saved facet layout)"
    )
    return (
        '<div class="dirmap" data-dirmap data-dirmap-directions="{}">'
        '<div class="dirmap-controls">{}</div>{}'
        '<div class="dirmap-figure">{}'
        '<div class="dirmap-popup" data-dirmap-popup hidden role="dialog" aria-live="polite"></div>'
        '</div></div>'
    ).format(
        _escape(json.dumps(cycle_data, separators=(",", ":"))),
        selector,
        legend,
        svg,
    )


def _read_cutout_manifest(path):
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report_warning("Could not read direction cutout manifest {}: {}".format(path, exc))
        return None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("directions"), list):
        report_warning("Invalid direction cutout manifest: {}".format(path))
        return None
    return manifest


def _direction_cutouts_html(site_dir, manifest_path, directions, first_seen):
    """Animated grid of the cutouts around each direction, one frame per cycle.

    ``plot_direction_cutouts`` (submods/plotting.py) writes the PNGs and a
    manifest with the position, size, display range and frames of each
    direction. ``directions`` gives the names for the positions.
    """
    manifest = _read_cutout_manifest(manifest_path)
    if manifest is None:
        return ""
    entries = [
        entry for entry in manifest["directions"]
        if isinstance(entry, dict) and entry.get("frames")
    ]
    if not entries:
        return ""
    cycles = sorted(
        {cycle for entry in entries for cycle in entry["frames"]}, key=_cycle_sort_key
    )
    tiles = []
    for entry in sorted(entries, key=lambda item: item.get("index", 0)):
        name = None
        try:
            position = (float(entry["ra"]), float(entry["dec"]))
        except (KeyError, TypeError, ValueError):
            continue
        for direction in directions:
            if _same_position(position, (direction["ra"], direction["dec"]), tolerance_deg=2.0 / 3600.0):
                name = direction["name"]
                break
        if name is None:
            name = "Dir{:02d}".format(int(entry.get("index", len(tiles))))
        frames = {
            cycle: _relative_url(manifest_path.parent / filename, site_dir)
            for cycle, filename in entry["frames"].items()
            if (manifest_path.parent / filename).is_file()
        }
        if not frames:
            continue
        added = first_seen.get(name)
        added_cycle = added.split()[-1] if added else None
        details = []
        try:
            details.append("{:.1f}′ box".format(
                float(entry["size"]) * float(entry["pixel_arcsec"]) / 60.0
            ))
        except (KeyError, TypeError, ValueError):
            pass
        if added_cycle:
            details.append("direction since cycle {}".format(added_cycle))
        latest = max(frames, key=_cycle_sort_key)
        tiles.append(
            '<figure class="dircut-tile" data-dircut-tile data-frames="{frames}"{added}>'
            '<a href="{src}" target="_blank" rel="noopener" title="Open this frame" data-dircut-link>'
            '<img src="{src}" alt="{name} cycle {latest}" data-dircut-image loading="lazy"></a>'
            '<span class="dircut-missing" data-dircut-missing hidden>No image for this cycle</span>'
            '<figcaption><strong>{name}</strong> <span class="dircut-badge" data-dircut-badge hidden>not yet a direction</span>'
            '<span class="caption-detail">{position} · {details}</span></figcaption>'
            "</figure>".format(
                frames=_escape(json.dumps(frames, separators=(",", ":"))),
                added=' data-added="{}"'.format(_escape(added_cycle)) if added_cycle else "",
                src=_escape(frames[latest]),
                name=_escape(name),
                latest=_escape(latest),
                position=_escape("{} {}".format(
                    _format_sexagesimal(position[0], hours=True), _format_sexagesimal(position[1])
                )),
                details=_escape(" · ".join(details)),
            )
        )
    if not tiles:
        return ""
    last = len(cycles) - 1
    controls = (
        '<div class="dircut-controls">'
        '<button type="button" class="dircut-play" data-dircut-play aria-pressed="false">Play</button>'
        '<button type="button" class="dircut-step" data-dircut-step="-1" aria-label="Previous cycle">&#9664;</button>'
        '<label class="dircut-slider">Self-calibration cycle'
        '<span><input type="range" min="0" max="{last}" step="1" value="{last}" data-dircut-slider '
        'aria-label="Self-calibration cycle"><output data-dircut-cycle>Cycle {latest}</output></span></label>'
        '<button type="button" class="dircut-step" data-dircut-step="1" aria-label="Next cycle">&#9654;</button>'
        '<label class="blink-rate">Frame interval'
        '<span><input type="range" min="200" max="2000" step="100" value="700" data-dircut-interval '
        'aria-label="Frame interval in milliseconds"><output data-dircut-interval-output>700 ms</output></span></label>'
        '<label>Tile size<select data-dircut-size>'
        '<option value="180">Small</option><option value="260" selected>Medium</option>'
        '<option value="380">Large</option><option value="native">Full resolution</option>'
        "</select></label>"
        "</div>"
    ).format(last=last, latest=_escape(cycles[-1]))
    try:
        display_range = " ({} to {}/beam)".format(
            _format_jy_value(float(manifest["vmin"])), _format_jy_value(float(manifest["vmax"]))
        )
    except (KeyError, TypeError, ValueError):
        display_range = ""
    note = (
        "Each frame is the image of that cycle around the direction, at full resolution with "
        "north up. All cutouts share the linear display range of the images on the Imaging "
        "page{}: -3σ to 10σ, with σ the noise of the cycle 000 image. Click a tile to open "
        "that frame."
    ).format(display_range)
    return (
        '<div class="dircut" data-dircut data-dircut-cycles="{}">{}<p class="section-note">{}</p>'
        '<div class="dircut-grid" data-dircut-grid>{}</div></div>'
    ).format(
        _escape(json.dumps(cycles, separators=(",", ":"))),
        controls,
        _escape(note),
        "".join(tiles),
    )


def _directions_page(site_dir, run_root, config, artifacts):
    title = _page_title(config, run_root)
    optional_pages = _optional_pages(config)
    sections = []

    directions_by_cycle, directions_source = _directions_by_cycle(run_root, config, artifacts)
    errormap_cycles = _errormap_cycle_files(run_root, artifacts)
    cycle_keys = sorted(
        (key for key in directions_by_cycle if key != "all"), key=_cycle_sort_key
    )

    # Directions of each cycle, latest cycle first.
    if directions_by_cycle:
        first_seen = {}
        for cycle in cycle_keys:
            for direction in directions_by_cycle[cycle]:
                first_seen.setdefault(direction["name"], "Cycle {}".format(cycle))
        catalogs = {}
        for cycle in cycle_keys or ["all"]:
            catalog_paths = [
                path for path in errormap_cycles.get(cycle, {}).get("files", [])
                if path.name.lower().endswith("-errormap.srl.filtered.fits")
            ]
            if catalog_paths:
                catalogs[cycle] = _read_catalog_summary(catalog_paths[0])

        direction_map = _direction_map_html(
            site_dir, artifacts, directions_by_cycle, cycle_keys, first_seen, catalogs
        )
        if direction_map:
            sections.append(_section(
                "Direction overview",
                direction_map,
                "Direction positions within the image area for the selected cycle.",
            ))

        latest_directions = directions_by_cycle[(cycle_keys or ["all"])[-1]]
        for manifest_path in artifacts.get("direction_cutout_manifests", []):
            cutouts = _direction_cutouts_html(
                site_dir, manifest_path, latest_directions, first_seen if cycle_keys else {}
            )
            if cutouts:
                stack_label = manifest_path.stem[len("cutouts"):].strip("_")
                sections.append(_section(
                    "Direction cutouts per cycle" + (" ({})".format(stack_label) if stack_label else ""),
                    cutouts,
                    "How the image around each direction changes over the self-calibration cycles.",
                ))

        tables = []
        for index, cycle in enumerate(reversed(cycle_keys or ["all"])):
            directions = directions_by_cycle[cycle]
            catalog = catalogs.get(cycle)
            table = _directions_table_html(
                directions, first_seen if cycle_keys else None, catalog
            )
            label = (
                "Cycle {} / {} directions".format(cycle, len(directions))
                if cycle != "all" else "{} directions".format(len(directions))
            )
            tables.append(
                '<details{}><summary>{}</summary>{}</details>'.format(
                    " open" if index == 0 else "", _escape(label), table
                )
            )
        sections.append(_section(
            "Directions",
            "".join(tables),
            "Read from {}. Highlighted columns differ between directions. Fluxes "
            "are the apparent and primary-beam corrected flux of the source in each "
            "direction, from the filtered error-map catalogue.".format(directions_source),
        ))
    else:
        sections.append(_section(
            "Directions",
            '<p class="empty">No facet directions file was found for this run.</p>',
        ))

    # How directions were selected (--auto): counts per cycle and error maps.
    if errormap_cycles:
        rows = []
        previous_names = set()
        for cycle in sorted(set(errormap_cycles) | set(cycle_keys), key=_cycle_sort_key):
            names = [direction["name"] for direction in directions_by_cycle.get(cycle, [])]
            added = [name for name in names if name not in previous_names]
            previous_names.update(names)
            detected = "-"
            for path in errormap_cycles.get(cycle, {}).get("files", []):
                if path.name.lower().endswith("-errormap.merged.srl.fits"):
                    summary = _read_catalog_summary(path)
                    if summary is not None:
                        detected = str(summary["count"])
            rows.append(
                "<tr><th scope=\"row\">Cycle {}</th><td class=\"numeric\">{}</td>"
                "<td class=\"numeric\">{}</td><td>{}</td></tr>".format(
                    _escape(cycle),
                    _escape(detected),
                    len(names) if names else "-",
                    _escape(", ".join(added) if added else "-"),
                )
            )
        selection_table = (
            '<div class="table-scroll"><table class="data-table"><thead><tr>'
            '<th scope="col">Cycle</th><th scope="col">Artefact sources detected</th>'
            '<th scope="col">Directions</th><th scope="col">Added</th>'
            "</tr></thead><tbody>{}</tbody></table></div>"
        ).format("".join(rows))

        figures = []
        cycles_with_plots = []
        for cycle in sorted(errormap_cycles, key=_cycle_sort_key):
            plots = errormap_cycles[cycle]["plots"]
            if plots:
                cycles_with_plots.append(cycle)
            for path in plots:
                index = _ERRORMAP_INDEX_PATTERN.search(path.name)
                figures.append(_figure(
                    path,
                    site_dir,
                    path.name,
                    detail="Cycle {} / error map {}".format(
                        cycle, index.group(1) if index else "?"
                    ),
                    extra_search="cycle-{}".format(cycle),
                    item_class="errormap-entry",
                ))
        gallery = ""
        if figures:
            pills = ['<div class="pill-group" data-pill-group data-pill-target=".errormap-entry">']
            pills.append('<span class="pill-label">Cycle:</span>')
            pills.append('<button type="button" class="pill-btn active" data-filter-value="all">All cycles</button>')
            for cycle in cycles_with_plots:
                pills.append(
                    '<button type="button" class="pill-btn" data-filter-value="cycle-{0}">Cycle {0}</button>'.format(
                        _escape(cycle)
                    )
                )
            pills.append("</div>")
            gallery = (
                "".join(pills)
                + _filter_input(".errormap-entry", "Search error-map plots")
                + '<div class="gallery">{}</div>'.format("".join(figures))
            )

        file_groups = []
        for cycle in sorted(errormap_cycles, key=_cycle_sort_key):
            files = errormap_cycles[cycle]["files"]
            if files:
                file_groups.append(
                    '<details><summary>Cycle {} / {} files</summary><ul class="file-list">{}</ul></details>'.format(
                        _escape(cycle),
                        len(files),
                        "".join(
                            '<li>{}<span class="file-size">{}</span></li>'.format(
                                _link(path, site_dir), _escape(_artifact_size(path))
                            )
                            for path in files
                        ),
                    )
                )
        sections.append(_section(
            "Direction selection",
            selection_table + gallery + "".join(file_groups),
            "Calibration error maps highlight residual artefacts in the image at three "
            "spatial scales. A strong artefact pattern marks a bright source with "
            "calibration errors; these sources become the directions for the next "
            "cycle (red circles in the plots). The errormaps_dd/ files are the error "
            "maps, their source catalogues and the compact-source flux catalogue.",
        ))

    # Facet layout: the latest image plot has the facet regions overlaid.
    layout_parts = []
    numbered_plots = []
    for path in artifacts.get("all_overview_plots", artifacts["overview_plots"]):
        match = re.fullmatch(r"(.+)_([0-9]+)", path.stem)
        if match:
            numbered_plots.append((int(match.group(2)), path))
    if numbered_plots:
        cycle, path = max(numbered_plots, key=lambda item: item[0])
        layout_parts.append('<div class="gallery direction-layout">{}</div>'.format(_figure(
            path, site_dir, path.name, detail="Cycle {:03d} image with facet regions".format(cycle)
        )))
    layout_links = list(artifacts.get("dde_region_files", []))
    facets_fits = run_root / "fits_images" / "facets.fits"
    if facets_fits.is_file():
        layout_links.append(facets_fits)
    if layout_links:
        layout_parts.append('<ul class="file-list">{}</ul>'.format("".join(
            '<li>{}<span class="file-size">{}</span></li>'.format(
                _link(path, site_dir, path.relative_to(run_root).as_posix()),
                _escape(_artifact_size(path)),
            )
            for path in layout_links
        )))
    if layout_parts:
        sections.append(_section(
            "Facet layout",
            "".join(layout_parts),
            "facets.reg defines the facet assigned to each direction for imaging; "
            "directions_NNN.reg marks the direction centres per cycle.",
        ))

    body = (
        '<p class="page-intro">Direction-dependent calibration: the directions solved for, '
        "how they were selected and the facet layout. Solution plots per direction "
        'are on the <a href="calibration.html">Calibration solutions</a> pages.</p>\n'
        + "\n".join(sections)
    )
    _write_page(
        site_dir / "directions.html",
        title,
        "directions.html",
        body,
        subtitle="Directions / {}".format(run_root.name),
        optional_pages=optional_pages,
    )


def _run_details_page(site_dir, run_root, config, artifacts, logs, command_record, status, error):
    title = _page_title(config, run_root)
    file_links = []
    relatives = ["full_config.txt", "logs/selfcal.log", "logs/resource_usage.csv", "logs/resource_phases.csv"]
    if command_record and command_record["source"] == "file":
        relatives.insert(1, "facetselfcal.txt")
    relatives.append(AUTO_NITER_STATE)
    log_dir = run_root / AUTO_NITER_LOG_DIR
    if log_dir.is_dir():  # WSClean output of the selfcal images (submods/auto_niter.py)
        relatives.extend(str(p.relative_to(run_root)) for p in sorted(log_dir.glob("*.log")))
    for relative in relatives:
        path = run_root / relative
        if path.is_file():
            file_links.append(
                '<li>{}<span class="file-size">{}</span></li>'.format(
                    _link(path, site_dir, relative if relative.startswith("misc/") else None),
                    _escape(_artifact_size(path))
                )
            )
    links_html = '<ul class="file-list file-list-scroll">{}</ul>'.format("".join(file_links)) if file_links else '<p class="empty">No configuration or log files were found.</p>'

    tail_sections = []
    for log in logs["files"]:
        tail = "\n".join(log["tail"])
        tail_sections.append(
            '<details><summary>{} / last {} of {} lines</summary><pre>{}</pre></details>'.format(
                _escape(log["path"].name), min(80, log["lines"]), log["lines"], _escape(tail)
            )
        )
    live_log_frame = _log_tail_live_frame(site_dir)
    log_tails = live_log_frame or (
        "".join(tail_sections) if tail_sections else '<p class="empty">No logs were found.</p>'
    )

    config_filter = _filter_input(".config-row", "Filter configuration options")
    config_table = _config_grid(config, _option_defaults())
    command_section = '<p class="empty">No command line was recorded for this run.</p>'
    source_note = None
    if command_record:
        source_note = {
            "marker": "Logged by facetselfcal at startup{}.",
            "log": "Taken from logs/selfcal.log{}.",
            "file": "Taken from the user-supplied facetselfcal.txt; this run did not log its command line.",
        }[command_record["source"]].format(
            " ({})".format(command_record["timestamp"]) if command_record.get("timestamp") else ""
        )
        if command_record.get("cwd"):
            source_note += " Working directory: {}.".format(command_record["cwd"])
        command_section = "<pre>{}</pre>".format(_escape(command_record["command"]))

    inventory_rows = [
        ("Calibration PNG plots", sum(len(paths) for _, cycles in artifacts["calibration_sets"] for paths in cycles.values())),
        ("FITS images", len(artifacts["fits_files"])),
        ("Solution H5 files", len(artifacts["solution_files"])),
        ("Top-level MS directories", len(artifacts["ms_directories"])),
    ]
    inventory = '<table class="data-table"><tbody>{}</tbody></table>'.format(
        "".join(
            '<tr><th scope="row">{}</th><td>{}</td></tr>'.format(_escape(label), count)
            for label, count in inventory_rows
        )
    )
    status_text, status_class = _status(status)
    status_live = _status_live_frame(site_dir) if status == "running" else ""
    status_block = '<div class="statusline"><span class="status status-{}">{}{}</span>{}</div>'.format(
        status_class,
        '<span class="status-pulse" aria-hidden="true"></span>' if status_live else "",
        _escape(status_text),
        status_live,
    )
    if error:
        status_block += _error_notice(status, error)
    if logs["invocations"] > 1:
        status_block += '<div class="notice info"><strong>Combined log</strong><p>{} command-line invocation records were found. The log may span multiple processing segments.</p></div>'.format(logs["invocations"])

    # Execution Environment card
    env_section = ""
    host_info = logs.get("host_info", {})
    if host_info:
        env_cards = []
        if "host" in host_info:
            env_cards.append('<div class="env-card"><strong>Run Host</strong><span>{}</span></div>'.format(_escape(host_info["host"])))
        if "cpu" in host_info:
            env_cards.append('<div class="env-card"><strong>Processors</strong><span>{}</span></div>'.format(_escape(host_info["cpu"])))
        if "ram" in host_info:
            env_cards.append('<div class="env-card"><strong>RAM (Total / Avail)</strong><span>{}</span></div>'.format(_escape(host_info["ram"])))
        if "disk" in host_info:
            env_cards.append('<div class="env-card"><strong>Disk at Start</strong><span>{}</span></div>'.format(_escape(host_info["disk"])))
        if "os" in host_info:
            env_cards.append('<div class="env-card"><strong>Operating System</strong><span>{}</span></div>'.format(_escape(host_info["os"])))
        if "container" in host_info:
            env_cards.append('<div class="env-card"><strong>Container</strong><span>{}</span></div>'.format(_escape(host_info["container"])))
        if "version" in host_info:
            env_cards.append('<div class="env-card"><strong>facetselfcal Version</strong><span>{}</span></div>'.format(_escape(host_info["version"])))
        res = logs.get("resources")
        if res and res.get("peak_tree_rss_gib") is not None:
            env_cards.append('<div class="env-card"><strong>Peak Process RAM</strong><span>{:.1f} GiB</span></div>'.format(res["peak_tree_rss_gib"]))
        if res and res.get("peak_tree_cpu_pct") is not None:
            env_cards.append('<div class="env-card"><strong>Peak Process CPU</strong><span>{:.0f}%</span></div>'.format(res["peak_tree_cpu_pct"]))
        if env_cards:
            env_section = _section("Execution Environment", '<div class="env-grid">{}</div>'.format("".join(env_cards)))

    resource_section = ""
    res = logs.get("resources")
    resource_content = _resource_live_frame(site_dir)
    live_chart_frame = _resource_chart_live_frame(site_dir)
    if res and res.get("samples"):
        resource_content += _render_resource_section(
            res,
            live_chart_frame=live_chart_frame or None,
        )
    else:
        resource_content += live_chart_frame
    if resource_content:
        resource_note = (
            "The latest-sample window defaults to 300 samples and can be adjusted in the chart controls. While monitoring is active both time ranges come from the live chart, which refreshes about every 15 seconds. Phase bars use explicit workflow boundaries; process-tree CPU is relative to one core and can exceed 100%."
            if live_chart_frame
            else "Full time range shows all recorded samples; the latest-sample window defaults to 300 samples and can be adjusted in the chart controls. Phase bars use explicit workflow boundaries; process-tree CPU is relative to one core and can exceed 100%."
        )
        resource_section = _section(
            "Resource Utilization (CPU & RAM)",
            resource_content,
            resource_note,
            live=bool(live_chart_frame),
        )

    body = (
        '<p class="page-intro">The report references the run configuration and logs in place. Values are shown as recorded, without interpreting instrument-specific settings.</p>\n'
        + status_block + "\n"
        + env_section + "\n"
        + (resource_section + "\n" if resource_section else "")
        + _section("Configuration files and logs", links_html) + "\n"
        + _section("Recorded command", command_section, source_note) + "\n"
        + _section("Saved configuration", config_filter + config_table) + "\n"
        + _section("Artifact inventory", inventory) + "\n"
        + _section("Warning log records", _render_log_events(logs["warnings"], logs["warning_count"])) + "\n"
        + _section("Error log records", _render_log_events(logs["errors"], logs["error_count"], is_error=True)) + "\n"
        + _section("Recent log excerpts", log_tails, "At most the last 80 lines of each log are included here; while monitoring is active they refresh about every 15 seconds. The full logs are linked above.", live=bool(live_log_frame))
    )
    _write_page(
        site_dir / "run-details.html",
        title,
        "run-details.html",
        body,
        subtitle="Run details & logs / {}".format(run_root.name),
        optional_pages=_optional_pages(config),
    )


def generate_html_overview(run_directory=".", status="unknown", error=None, output_directory=None):
    """Generate static HTML pages and return the overview index path.

    Parameters
    ----------
    run_directory : str or pathlib.Path
        Existing facetselfcal output directory.
    status : str
        Run status: running, completed, failed, interrupted, stopped, or unknown.
    error : str, optional
        Exception summary to include for failed runs.
    output_directory : str or pathlib.Path, optional
        Override the default ``<run_directory>/html_overview`` output location.
    """
    run_root = Path(run_directory).expanduser().resolve()
    if not run_root.is_dir():
        raise NotADirectoryError(str(run_root))
    site_dir = (
        Path(output_directory).expanduser().resolve()
        if output_directory is not None
        else run_root / "html_overview"
    )
    site_dir.mkdir(parents=True, exist_ok=True)
    asset_dir = site_dir / "assets"
    with report_context(site_dir / ".cache") as (diagnostics, pages):
        telescope_keys = _build_html_overview(run_root, site_dir, status, error)
        _copy_telescope_photos(telescope_keys, asset_dir)
        notice = ""
        if diagnostics:
            notice = (
                '<aside class="notice" role="status"><strong>Report input diagnostics</strong>'
                '<ul>{}</ul></aside>'
            ).format("".join("<li>{}</li>".format(_escape(item)) for item in diagnostics))
        atomic_write_text(asset_dir / "report.css", _report_css())
        atomic_write_text(
            asset_dir / "report.js",
            resource_chart_browser_js() + "\n" + _JS + "\n" + _CHART_OVERLAY_JS + "\n" + _LIVE_RUN_JS,
        )
        generation = datetime.now().isoformat()
        for path, content in sorted(
            pages.items(), key=lambda item: (item[0] == site_dir / "index.html", str(item[0]))
        ):
            content = content.replace(
                "<main>", '<main data-report-generated="{}">{}'.format(_escape(generation), notice), 1
            )
            atomic_write_text(path, content)
    return site_dir / "index.html"


def _build_html_overview(run_root, site_dir, status, error):
    config = _RunConfig(_parse_config(run_root / "full_config.txt"))
    if _meerkatcal_enabled(config):
        _attach_meerkatcal_report(config, run_root)
    _attach_solution_settings(config, run_root)
    telescope_keys = _run_telescope_keys(config, run_root)
    token = _header_telescopes.set(telescope_keys)
    try:
        _build_html_pages(run_root, site_dir, config, status, error)
    finally:
        _header_telescopes.reset(token)
    return telescope_keys


def _build_html_pages(run_root, site_dir, config, status, error):
    stack_mode = _stack_enabled(config)
    stack_groups = _load_stack_imaging_groups(run_root) if stack_mode else {}
    run_started_at, current_run_cycles = _current_run_context(run_root)
    try:
        start_cycle = int(config.get("start", 0))
    except (TypeError, ValueError):
        start_cycle = 0
    artifacts = _scan_artifacts(
        run_root,
        run_started_at,
        current_run_cycles,
        start_cycle=start_cycle,
        stack_mode=stack_mode,
    )
    logs = _scan_logs(
        run_root,
        stack_mode=stack_mode,
        stack_groups=stack_groups,
    )
    logs["resources"] = _scan_resource_log(run_root, run_started_at, start_cycle)
    logs["wrnnls"] = _read_wrnnls_report(run_root, run_started_at, start_cycle)
    command_record = _current_command(logs, run_root)
    logs["command_record"] = command_record
    current_image_names = {path.name.casefold() for path in artifacts["fits_files"]}
    logs["cycle_timeline"] = _filter_restart_cycle_timeline(
        logs["cycle_timeline"], run_started_at, start_cycle
    )
    logs["image_metrics"] = _filter_restart_image_metrics(
        logs["image_metrics"],
        run_started_at,
        start_cycle,
        current_image_names,
        stack_mode=stack_mode,
    )
    logs["image_metrics"] = _image_metrics_from_fits(
        artifacts.get("all_fits_files", artifacts["fits_files"]),
        logs.get("image_metrics", []),
        stack_mode=stack_mode,
        stack_groups=stack_groups,
    )
    logs["image_metrics"] = _attach_wsclean_commands(
        logs["image_metrics"],
        logs.get("image_commands", []),
        stack_mode=stack_mode,
    )
    logs["image_metrics"] = _add_image_dynamic_range(logs["image_metrics"])

    token = _page_run_state.set({"status": status, "started_epoch": logs.get("run_started_epoch")})
    try:
        _write_html_pages(site_dir, run_root, config, artifacts, logs, command_record,
                          run_started_at, status, error)
    finally:
        _page_run_state.reset(token)


def _write_html_pages(site_dir, run_root, config, artifacts, logs, command_record,
                      run_started_at, status, error):
    _overview_page(site_dir, run_root, config, artifacts, logs, status, error)
    _imaging_page(site_dir, run_root, config, artifacts, logs)
    if _extraction_enabled(config):
        _extraction_page(
            site_dir, run_root, config, artifacts, run_started_at, logs
        )
    if _dde_enabled(config):
        _directions_page(site_dir, run_root, config, artifacts)
    _calibration_page(site_dir, run_root, config, artifacts)
    if "bandpass.html" in _optional_pages(config):
        _bandpass_page(site_dir, run_root, config, artifacts)
    if _polarisation_enabled(config):
        _polarisation_page(site_dir, run_root, config, artifacts)
    if "solutions.html" in _optional_pages(config):
        _solutions_page(site_dir, run_root, config)
    _datasets_page(site_dir, run_root, config, artifacts, logs)
    _run_details_page(site_dir, run_root, config, artifacts, logs, command_record, status, error)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate an offline HTML overview for an existing facetselfcal run."
    )
    parser.add_argument(
        "run_directory",
        nargs="?",
        default=".",
        help="facetselfcal output directory (default: current directory)",
    )
    parser.add_argument(
        "--output",
        help="report destination (default: RUN_DIRECTORY/html_overview)",
    )
    parser.add_argument(
        "--status",
        choices=("unknown", "completed", "failed", "interrupted", "stopped", "diverged", "stopped_on_request"),
        default="unknown",
        help="optional known status for an existing run",
    )
    args = parser.parse_args(argv)
    index = generate_html_overview(
        args.run_directory,
        status=args.status,
        output_directory=args.output,
    )
    print("[facetselfcal] HTML report created:", index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
