"""Shared SVG rendering for resource-usage charts."""

import html
import json
import math
import os
import re


RESOURCE_PHASE_STYLES = {
    "prepare": ("Preparation", "#B45309"),
    "phaseup": ("Phaseup", "#E7B2B2"),
    "average": ("Average", "#DA6AC1"),
    "phaseshift": ("Phaseshift", "#7C3AED"),
    "filter": ("Filter", "#64748B"),
    "aoflagger": ("AOFlagger", "#BE123C"),
    "imaging": ("Imaging", "#2563EB"),
    "predict": ("Predict", "#A0AEF0"),
    "solve": ("Solve", "#0F766E"),
    "applycal": ("Applycal", "#9DDCCC"),
    "solutions": ("Solutions", "#65A30D"),
    "analysis": ("Analysis", "#0891B2"),
    "report": ("Report", "#94A3B8"),
}

RESOURCE_RAM_COLOR = RESOURCE_PHASE_STYLES["imaging"][1]
DEFAULT_RESOURCE_SAMPLE_COUNT = 300

# Logged around every DP3 and WSClean command that runtime_utils.run executes;
# the end marker carries the exit code. The names predate WSClean support and
# the strings stay unchanged so that older logs still parse.
DP3_EXECUTION_START_MARKER = "FACETSELFCAL_DP3_STEP_START "
DP3_EXECUTION_END_MARKER = "FACETSELFCAL_DP3_STEP_END "
# Logged once at startup with the JSON-encoded command line of the run.
COMMAND_MARKER = "FACETSELFCAL_COMMAND "


_DP3_PHASE_BY_TYPE = {
    "stationadder": "phaseup",
    "phaseup": "phaseup",
    "averager": "average",
    "phaseshifter": "phaseshift",
    "filter": "filter",
    "aoflag": "aoflagger",
    "aoflagger": "aoflagger",
}
# phases set by ResourceMonitor.set_phase: at most one of them is open at a time in a run
_SEQUENTIAL_PHASES = (
    "prepare", "imaging", "predict", "solve", "applycal", "solutions", "analysis", "report",
)
_PHASE_ROW_SPACING = 20
# A narrower bar is drawn at this width when its phase lasted MIN_WIDENED_PHASE_SECONDS or more:
# in a run of days a pixel is many minutes. Shorter ones (moments between two steps) are left out.
_MIN_PHASE_BAR_WIDTH = 2.0
MIN_WIDENED_PHASE_SECONDS = 60.0
# cycle labels closer together than this (pixels) overlap: the later one is left out
CYCLE_LABEL_SPACING_PX = 48.0
# A stretch without resource samples (a stopped run and its restart) longer than both of these
# is drawn as a break of GAP_WIDTH_PX pixels in the time axis
GAP_MIN_SECONDS = 600.0
GAP_MIN_FRACTION = 0.02
GAP_WIDTH_PX = 24.0
# the break is drawn in amber, the colour of a stopped run in the report: a hatched band with
# solid edges, break marks on the time axis and the duration below it
GAP_STYLE = {
    "fill": "#fef3c7",
    "hatch": "#f59e0b",
    "edge": "#d97706",
    "text": "#b45309",
}
GAP_HATCH_SPACING_PX = 6.0
# DP3, or the Python treeMF solver that takes DP3's arguments (soltype treemf)
_DP3_COMMAND = r"^\s*(?:DP3|python\s+\S*DP3_Python_treeMF\.py)(?:\s|$)"
_WSCLEAN_COMMAND = r"^\s*wsclean(?:\s|$)"


def _escape(value):
    return html.escape(str(value), quote=True)


def dp3_command_phases(command):
    """Return recognized DP3 steps in the order configured by ``steps=[...]``."""
    command_text = str(command)
    if not re.match(_DP3_COMMAND, command_text, re.IGNORECASE):
        return []

    steps_match = re.search(
        r"(?:^|\s)steps=\[([^\]]*)\]", command_text, re.IGNORECASE
    )
    if steps_match is None:
        return []

    step_types = {
        name.casefold(): step_type.casefold()
        for name, step_type in re.findall(
            r"(?:^|\s)([A-Za-z0-9_]+)\.type=([^\s]+)",
            command_text,
            re.IGNORECASE,
        )
    }
    step_names = [
        step_name.strip().casefold()
        for step_name in steps_match.group(1).split(",")
    ]
    has_phaseup = any(
        _DP3_PHASE_BY_TYPE.get(step_types.get(step_name)) == "phaseup"
        for step_name in step_names
    )
    phases = []
    for step_name in step_names:
        phase = _DP3_PHASE_BY_TYPE.get(step_types.get(step_name))
        if phase == "filter" and has_phaseup:
            continue
        if phase is not None and phase not in phases:
            phases.append(phase)
    return phases


def dp3_workflow_step_kinds(command):
    """Return workflow step kinds represented by a DP3 command."""
    command_text = str(command)
    if not re.match(_DP3_COMMAND, command_text, re.IGNORECASE):
        return []

    step_kinds = dp3_command_phases(command_text)
    if re.search(
        r"(?:^|\s)[A-Za-z0-9_]+\.type=ddecal(?:\s|$)",
        command_text,
        re.IGNORECASE,
    ):
        step_kinds.append("solve")
    step_kinds.extend(_python_step_kinds(command_text))
    if re.search(
        r"(?:^|\s)[A-Za-z0-9_]+\.type=applycal(?:\s|$)",
        command_text,
        re.IGNORECASE,
    ):
        step_kinds.append("apply")
    return list(dict.fromkeys(step_kinds))


# PythonDPPP steps that solve for calibration solutions: polalign.py, xfsolve.py and, with
# mode=solve, blcal.py (which applies its solutions with mode=apply)
_PYTHON_SOLVE_CLASSES = ("polalign", "xfsolve")
_PYTHON_SOLVE_OR_APPLY_CLASSES = ("blcal",)


def _python_step_kinds(command_text):
    """Return the workflow step kinds of the PythonDPPP steps in a DP3 command."""
    kinds = []
    for name in re.findall(
        r"(?:^|\s)([A-Za-z0-9_]+)\.type=pythondppp(?:\s|$)", command_text, re.IGNORECASE
    ):
        match = re.search(
            r"(?:^|\s)" + re.escape(name) + r"\.python\.class=([^\s]+)",
            command_text,
            re.IGNORECASE,
        )
        step_class = match.group(1).casefold() if match else ""
        if step_class in _PYTHON_SOLVE_CLASSES:
            kinds.append("solve")
        elif step_class in _PYTHON_SOLVE_OR_APPLY_CLASSES:
            mode = re.search(
                r"(?:^|\s)" + re.escape(name) + r"\.mode=([^\s]+)",
                command_text,
                re.IGNORECASE,
            )
            kinds.append(
                "apply" if mode and mode.group(1).casefold() == "apply" else "solve"
            )
    return kinds


def wsclean_workflow_step_kind(command):
    """Return ``"predict"`` or ``"imaging"`` for a WSClean command, else None."""
    command_text = str(command)
    if not re.match(_WSCLEAN_COMMAND, command_text, re.IGNORECASE):
        return None
    if re.search(r"(?:^|\s)-predict(?:\s|$)", command_text, re.IGNORECASE):
        return "predict"
    return "imaging"


_DESCRIBE_MAX_LENGTH = 60
# distinct sub-steps listed in the hover label of a phase bar
_MAX_INTERVAL_DETAILS = 4


def describe_command(command):
    """Return a short human-readable label for an external command, for the live step text.

    For example ``DP3 applybeam``, ``DP3 copy column``, ``WSClean predict``,
    ``LoSoTo losotobeam``, ``TaQL`` or ``python BLsmooth``.
    """
    text = str(command).strip()
    if not text:
        return ""
    if re.match(_DP3_COMMAND, text, re.IGNORECASE):
        steps_match = re.search(r"(?:^|\s)steps=\[([^\]]*)\]", text, re.IGNORECASE)
        step_types = {
            name.casefold(): step_type
            for name, step_type in re.findall(
                r"(?:^|\s)([A-Za-z0-9_]+)\.type=([^\s]+)", text, re.IGNORECASE
            )
        }
        names = [] if steps_match is None else [
            name.strip() for name in steps_match.group(1).split(",") if name.strip()
        ]
        if steps_match is not None and not names:
            label = "DP3 copy column"
        else:
            kinds = list(dict.fromkeys(
                step_types.get(name.casefold(), name) for name in names
            ))
            label = "DP3 " + " + ".join(kinds) if kinds else "DP3"
        if text.lower().startswith("python"):
            label = label.replace("DP3", "treeMF", 1)
        return label[:_DESCRIBE_MAX_LENGTH]
    kind = wsclean_workflow_step_kind(text)
    if kind is not None:
        return "WSClean " + kind
    tokens = text.split()
    program = os.path.basename(tokens[0])
    if program.lower() == "losoto":
        parsets = [token for token in tokens[1:] if token.endswith(".parset")]
        name = os.path.splitext(os.path.basename(parsets[-1]))[0] if parsets else ""
        return ("LoSoTo " + name).strip()[:_DESCRIBE_MAX_LENGTH]
    if program.lower() == "taql":
        return "TaQL"
    if re.fullmatch(r"python[0-9.]*", program, re.IGNORECASE) and len(tokens) > 1:
        for index, token in enumerate(tokens[1:], start=1):
            if token == "-c":
                return "python (inline code)"
            if token == "-m" and index + 1 < len(tokens):
                return ("python -m " + tokens[index + 1])[:_DESCRIBE_MAX_LENGTH]
            if not token.startswith("-"):
                return ("python " + os.path.splitext(os.path.basename(token))[0])[:_DESCRIBE_MAX_LENGTH]
        return "python"
    return program[:_DESCRIBE_MAX_LENGTH]


def phase_intervals_from_events(events, end_epoch=None):
    """Pair phase start/end events into intervals for chart rendering.

    The workflow phases set by ResourceMonitor.set_phase are sequential within
    a run, so a start of one while another is still open means that the open
    one belongs to a run that was killed (a restart appends to the same
    file). Such an interval is closed at the last event before the new start,
    instead of pairing with the end of a later run's interval and growing up
    to the end of the chart.
    """
    intervals = []
    active = {}
    last_epoch = None

    def close_interval(active_interval, end_epoch_value):
        end_epoch_value = max(active_interval["start_epoch"], end_epoch_value)
        record = {
            "phase": active_interval["phase"],
            "cycle": active_interval.get("cycle"),
            "start_epoch": active_interval["start_epoch"],
            "end_epoch": end_epoch_value,
        }
        details = active_interval.get("details") or []
        if details:
            shown = details[:_MAX_INTERVAL_DETAILS]
            record["detail"] = ", ".join(shown) + (
                ", +{} more".format(len(details) - len(shown)) if len(details) > len(shown) else ""
            )
        intervals.append(record)

    for event in sorted(events, key=lambda item: float(item["epoch"])):
        try:
            event_epoch = float(event["epoch"])
            phase = str(event["phase"]).lower()
            event_type = str(event["event"]).lower()
        except (KeyError, TypeError, ValueError):
            continue

        cycle = event.get("cycle")
        key = (phase, str(cycle))
        if event_type == "start" and phase in _SEQUENTIAL_PHASES:
            for open_key in [k for k in active if k[0] in _SEQUENTIAL_PHASES]:
                for active_interval in active.pop(open_key):
                    close_interval(active_interval, last_epoch)
        last_epoch = event_epoch
        if event_type == "start":
            detail = event.get("detail") or ""
            active.setdefault(key, []).append({
                "phase": phase,
                "cycle": cycle,
                "start_epoch": event_epoch,
                "details": [detail] if detail else [],
            })
        elif event_type == "step" and active.get(key):
            # a named sub-step of the open phase (ResourceMonitor.push_step)
            detail = event.get("detail") or ""
            details = active[key][-1]["details"]
            if detail and detail not in details:
                details.append(detail)
        elif event_type == "end" and active.get(key):
            active_interval = active[key].pop(0)
            close_interval(active_interval, event_epoch)
            if not active[key]:
                del active[key]

    if end_epoch is not None:
        for active_intervals in active.values():
            for active_interval in active_intervals:
                close_interval(active_interval, float(end_epoch))

    return intervals


def _normalized_phase_intervals(phase_intervals):
    normalized = []
    for interval in phase_intervals or []:
        try:
            phase = str(interval["phase"]).lower()
            start_epoch = float(interval["start_epoch"])
            end_epoch = float(interval["end_epoch"])
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            continue
        if (
            phase not in RESOURCE_PHASE_STYLES
            or not math.isfinite(start_epoch)
            or not math.isfinite(end_epoch)
            or end_epoch < start_epoch
        ):
            continue
        normalized.append((phase, start_epoch, end_epoch, interval))
    return normalized


def clip_phase_intervals_to_window(phase_intervals, start_epoch, end_epoch):
    """Clip valid phase intervals to a time window, dropping non-overlaps."""
    start_epoch = float(start_epoch)
    end_epoch = float(end_epoch)
    if end_epoch < start_epoch:
        raise ValueError("end_epoch must not precede start_epoch")

    clipped = []
    for _phase, interval_start, interval_end, interval in _normalized_phase_intervals(
        phase_intervals
    ):
        if interval_end < start_epoch or interval_start > end_epoch:
            continue
        clipped.append(
            {
                **interval,
                "start_epoch": max(start_epoch, interval_start),
                "end_epoch": min(end_epoch, interval_end),
            }
        )
    return clipped


def phase_coverage(samples, phase_intervals, max_gap=120.0, min_stretch=60.0, longest=3):
    """Share of the sampled run time that has a phase bar, and the longest stretches without one.

    Run time is the time between consecutive resource samples at most ``max_gap`` seconds
    apart, so the idle time between a stopped run and its restart does not count.

    Returns
    -------
    dict or None
        ``{"run_seconds", "labelled_seconds", "stretches": [(start, end), ...]}`` with the
        ``longest`` unlabelled stretches of at least ``min_stretch`` seconds, longest first;
        None without at least two samples.
    """
    epochs = sorted(float(sample["epoch"]) for sample in samples or [])
    if len(epochs) < 2:
        return None
    segments = []
    for start, end in zip(epochs, epochs[1:]):
        if end - start > max_gap:
            continue
        if segments and start <= segments[-1][1]:
            segments[-1][1] = end
        else:
            segments.append([start, end])
    covered = []
    for _phase, start, end, _interval in sorted(
        _normalized_phase_intervals(phase_intervals), key=lambda item: item[1]
    ):
        if covered and start <= covered[-1][1]:
            covered[-1][1] = max(covered[-1][1], end)
        else:
            covered.append([start, end])
    run_seconds = sum(end - start for start, end in segments)
    gaps = []
    for seg_start, seg_end in segments:
        cursor = seg_start
        for cov_start, cov_end in covered:
            if cov_end <= cursor or cov_start >= seg_end:
                continue
            if cov_start > cursor:
                gaps.append((cursor, cov_start))
            cursor = max(cursor, cov_end)
        if cursor < seg_end:
            gaps.append((cursor, seg_end))
    unlabelled = sum(end - start for start, end in gaps)
    stretches = sorted(
        (gap for gap in gaps if gap[1] - gap[0] >= min_stretch),
        key=lambda gap: gap[0] - gap[1],
    )[:longest]
    return {
        "run_seconds": run_seconds,
        "labelled_seconds": run_seconds - unlabelled,
        "stretches": stretches,
    }


def phase_names_from_intervals(phase_intervals):
    """Return recognized phases with intervals, in display order."""
    present_phases = {
        phase
        for phase, _start_epoch, _end_epoch, _interval in
        _normalized_phase_intervals(phase_intervals)
    }
    return [phase for phase in RESOURCE_PHASE_STYLES if phase in present_phases]


def find_resource_gaps(samples, min_seconds=GAP_MIN_SECONDS, min_fraction=GAP_MIN_FRACTION):
    """Stretches without resource samples (a stopped run and its restart) for a broken time axis.

    A gap is the time between two consecutive samples that are more than ``min_seconds`` and more
    than ``min_fraction`` of the sampled time span apart. Detect gaps on the samples before
    downsampling: downsampling leaves larger steps between the samples it keeps.

    Returns
    -------
    list of tuple
        ``(start_epoch, end_epoch)`` of each gap, in time order.
    """
    epochs = sorted(float(sample["epoch"]) for sample in samples or [])
    if len(epochs) < 2:
        return []
    threshold = max(float(min_seconds), float(min_fraction) * (epochs[-1] - epochs[0]))
    return [(start, end) for start, end in zip(epochs, epochs[1:]) if end - start > threshold]


def format_gap_duration(seconds):
    """Short duration label of a time-axis gap: minutes, hours up to two days, then days."""
    if seconds < 3600:
        return "{:.0f}m".format(seconds / 60.0)
    if seconds < 48 * 3600:
        return "{:.1f}h".format(seconds / 3600.0)
    return "{:.1f}d".format(seconds / 86400.0)


class _BrokenTimeAxis:
    """Time-to-pixel map of a chart in which each gap takes a fixed width of GAP_WIDTH_PX."""

    def __init__(self, t_min, t_max, gaps, x0, width):
        self.t_min = t_min
        self.t_max = t_max
        self.x0 = x0
        self.width = width
        gaps = sorted(
            (max(t_min, float(start)), min(t_max, float(end))) for start, end in gaps or []
        )
        self.gaps = []
        for start, end in gaps:
            if end <= start:
                continue
            if self.gaps and start <= self.gaps[-1][1]:
                self.gaps[-1] = (self.gaps[-1][0], max(self.gaps[-1][1], end))
            else:
                self.gaps.append((start, end))
        active = (t_max - t_min) - sum(end - start for start, end in self.gaps)
        # keep at least half of the width for the data; otherwise draw a continuous axis
        if not self.gaps or active <= 0 or len(self.gaps) * GAP_WIDTH_PX > 0.5 * width:
            self.gaps = []
            active = t_max - t_min
        self.gap_px = GAP_WIDTH_PX if self.gaps else 0.0
        self.scale = (width - len(self.gaps) * self.gap_px) / active

    def x(self, epoch):
        """Pixel position of a time; a time inside a gap is placed linearly across the gap."""
        epoch = min(self.t_max, max(self.t_min, float(epoch)))
        x = self.x0
        previous = self.t_min
        for start, end in self.gaps:
            if epoch <= start:
                break
            x += (start - previous) * self.scale
            if epoch < end:
                return x + (epoch - start) / (end - start) * self.gap_px
            x += self.gap_px
            previous = end
        return x + (epoch - previous) * self.scale

    def epoch(self, x):
        """Time at a pixel position, or None inside a gap."""
        position = self.x0
        previous = self.t_min
        for start, end in self.gaps:
            gap_x = position + (start - previous) * self.scale
            if x <= gap_x:
                break
            if x < gap_x + self.gap_px:
                return None
            position = gap_x + self.gap_px
            previous = end
        return previous + (x - position) / self.scale

    def segments(self):
        """The time ranges between the gaps."""
        bounds = [self.t_min] + [edge for gap in self.gaps for edge in gap] + [self.t_max]
        return list(zip(bounds[0::2], bounds[1::2]))


def gap_hatch_segments(x0, y0, x1, y1, spacing=GAP_HATCH_SPACING_PX):
    """
    Diagonal hatch lines (x + y = constant) clipped to the rectangle (x0, y0)-(x1, y1), as
    (xa, ya, xb, yb). Drawn as lines rather than an SVG pattern, which would need a document-wide id.
    """
    segments = []
    c = x0 + y0 + spacing
    while c < x1 + y1:
        xa, xb = max(x0, c - y1), min(x1, c - y0)
        if xb > xa:
            segments.append((xa, c - xa, xb, c - xb))
        c += spacing
    return segments


def _split_at_gaps(samples, gaps):
    """Split time-ordered samples into the runs between gaps."""
    runs = [[]]
    gap_index = 0
    for sample in samples:
        epoch = float(sample["epoch"])
        while gap_index < len(gaps) and epoch >= gaps[gap_index][1]:
            gap_index += 1
            if runs[-1]:
                runs.append([])
        runs[-1].append(sample)
    return [run for run in runs if run]


def downsample_resource_samples(samples, point_limit=300):
    """Reduce rendering work while retaining extrema and cycle boundaries."""
    if len(samples) <= point_limit:
        return samples
    indices = {0, len(samples) - 1}
    bucket_size = math.ceil(len(samples) / max(1, (point_limit - 2) // 4))
    for start in range(0, len(samples), bucket_size):
        bucket = range(start, min(start + bucket_size, len(samples)))
        for field in ("tree_cpu_pct", "tree_rss_gib"):
            indices.add(min(bucket, key=lambda index: samples[index][field]))
            indices.add(max(bucket, key=lambda index: samples[index][field]))
    gap_edges = {edge for gap in find_resource_gaps(samples) for edge in gap}
    for index in range(1, len(samples)):
        if samples[index].get("cycle") != samples[index - 1].get("cycle") or (
            float(samples[index]["epoch"]) in gap_edges
            and float(samples[index - 1]["epoch"]) in gap_edges
        ):
            indices.update((index - 1, index))
    return [samples[index] for index in sorted(indices)]


def _phase_bar_pieces(axis, start_epoch, end_epoch):
    """The (x, width) of a phase bar between the gaps of the time axis; empty when it is too short."""
    pieces = []
    for segment_start, segment_end in axis.segments():
        start, end = max(segment_start, start_epoch), min(segment_end, end_epoch)
        bar_x, bar_right = axis.x(start), axis.x(end)
        width = bar_right - bar_x
        if end <= start or (
            width < _MIN_PHASE_BAR_WIDTH and end_epoch - start_epoch < MIN_WIDENED_PHASE_SECONDS
        ):
            continue
        width = max(width, _MIN_PHASE_BAR_WIDTH)
        pieces.append((min(bar_x, axis.x0 + axis.width - width), width))
    return pieces


def generate_resource_svg(samples, phase_intervals=None, gaps=None):
    """Render an inline SVG graph of process CPU and RAM usage over time.

    ``gaps`` are the stretches without samples, drawn as breaks in the time axis (see
    :func:`find_resource_gaps`); None detects them in ``samples``. Pass the gaps of the full
    sample list when ``samples`` is downsampled.
    """
    if not samples:
        return ""
    if gaps is None:
        gaps = find_resource_gaps(samples)
    width = 960
    phase_intervals = _normalized_phase_intervals(phase_intervals)
    pad_l = 100 if phase_intervals else 65
    pad_r = 110
    plot_w = width - pad_l - pad_r

    plot_epochs = [float(sample["epoch"]) for sample in samples]
    for _phase, start_epoch, end_epoch, _interval in phase_intervals:
        plot_epochs.extend([start_epoch, end_epoch])

    t_min = min(plot_epochs)
    t_max = max(plot_epochs)
    if t_max <= t_min:
        t_max = t_min + 1.0

    axis = _BrokenTimeAxis(t_min, t_max, gaps, pad_l, plot_w)
    mx = axis.x
    # rows only for phases with a bar to draw
    phase_bars = [
        (phase, start_epoch, end_epoch, interval, _phase_bar_pieces(axis, start_epoch, end_epoch))
        for phase, start_epoch, end_epoch, interval in phase_intervals
    ]
    phase_bars = [bar for bar in phase_bars if bar[-1]]
    present_phases = {bar[0] for bar in phase_bars}
    visible_phases = [
        phase for phase in RESOURCE_PHASE_STYLES if phase in present_phases
    ]
    show_activity = bool(visible_phases)
    phase_row_count = len(visible_phases)
    height = 294 + phase_row_count * _PHASE_ROW_SPACING if show_activity else 280
    pad_t = 30
    pad_b = 64 + phase_row_count * _PHASE_ROW_SPACING if show_activity else 40
    plot_h = height - pad_t - pad_b

    max_cpu = max(s["tree_cpu_pct"] for s in samples)
    max_ram = max(s["tree_rss_gib"] for s in samples)

    cpu_y_max = max(100.0, max_cpu * 1.15)
    cpu_y_max = math.ceil(cpu_y_max / 50.0) * 50.0

    ram_y_max = max(1.0, max_ram * 1.15)
    ram_y_max = math.ceil(ram_y_max * 2.0) / 2.0 if ram_y_max <= 10.0 else math.ceil(ram_y_max / 5.0) * 5.0

    def my_cpu(val):
        return pad_t + plot_h - (max(0.0, val) / cpu_y_max) * plot_h

    def my_ram(val):
        return pad_t + plot_h - (max(0.0, val) / ram_y_max) * plot_h

    aria_label = "Process tree resource utilization"
    if show_activity:
        aria_label += " and workflow phases"
    aria_label += " over time"
    svg_parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" preserveAspectRatio="xMidYMid meet" role="img" aria-label="{aria_label}">'
    ]

    for i in range(5):
        ratio = i / 4.0
        y = pad_t + plot_h - ratio * plot_h
        cpu_val = ratio * cpu_y_max
        ram_val = ratio * ram_y_max
        dash = ' stroke-dasharray="3,3"' if i > 0 else ""
        svg_parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="var(--line)"{dash} stroke-width="1" />'
        )
        svg_parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="var(--teal-dark)" font-size="11" font-family="system-ui, sans-serif">{cpu_val:.0f}%</text>'
        )
        svg_parts.append(
            f'<text x="{pad_l + plot_w + 8}" y="{y + 4:.1f}" text-anchor="start" fill="{RESOURCE_RAM_COLOR}" font-size="11" font-family="system-ui, sans-serif">{ram_val:.1f} GiB</text>'
        )

    svg_parts.append(
        f'<text transform="rotate(-90)" x="-{pad_t + plot_h / 2:.1f}" y="16" text-anchor="middle" fill="var(--teal-dark)" font-weight="600" font-size="11" font-family="system-ui, sans-serif">CPU (% of one core)</text>'
    )
    svg_parts.append(
        f'<text transform="rotate(90)" x="{pad_t + plot_h / 2:.1f}" y="-{width - 16}" text-anchor="middle" fill="{RESOURCE_RAM_COLOR}" font-weight="600" font-size="11" font-family="system-ui, sans-serif">RAM (GiB)</text>'
    )

    plot_bottom = pad_t + plot_h
    gap_centres = []
    for start, end in axis.gaps:
        gap_x = mx(start)
        centre = gap_x + axis.gap_px / 2.0
        gap_centres.append(centre)
        tooltip = "No resource samples for {} (run stopped)".format(format_gap_duration(end - start))
        hatch = "".join(
            f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" />'
            for xa, ya, xb, yb in gap_hatch_segments(gap_x, pad_t, gap_x + axis.gap_px, plot_bottom)
        )
        svg_parts.append(
            f'<g><title>{_escape(tooltip)}</title>'
            f'<rect x="{gap_x:.1f}" y="{pad_t}" width="{axis.gap_px:.1f}" height="{plot_h}" fill="{GAP_STYLE["fill"]}" />'
            f'<g stroke="{GAP_STYLE["hatch"]}" stroke-opacity="0.55" stroke-width="1">{hatch}</g></g>'
        )
        for edge in (gap_x, gap_x + axis.gap_px):
            svg_parts.append(
                f'<line x1="{edge:.1f}" y1="{pad_t}" x2="{edge:.1f}" y2="{plot_bottom}" stroke="{GAP_STYLE["edge"]}" stroke-width="1.25" />'
            )
            svg_parts.append(
                f'<line x1="{edge - 4:.1f}" y1="{plot_bottom + 6}" x2="{edge + 4:.1f}" y2="{plot_bottom - 6}" stroke="{GAP_STYLE["text"]}" stroke-width="2.25" stroke-linecap="round" />'
            )
        svg_parts.append(
            f'<text x="{centre:.1f}" y="{plot_bottom + 19}" text-anchor="middle" fill="{GAP_STYLE["text"]}" font-size="11" '
            f'font-weight="600" font-family="system-ui, sans-serif">{_escape(format_gap_duration(end - start))}</text>'
        )

    num_x_ticks = 5 if (t_max - t_min) >= 10 else 2
    for j in range(num_x_ticks):
        ratio = j / (num_x_ticks - 1)
        x = pad_l + ratio * plot_w
        t_val = axis.epoch(x)
        # no tick inside a gap or on its duration label
        if t_val is None or any(abs(x - centre) < 30 for centre in gap_centres):
            continue
        dt_sec = t_val - t_min
        if dt_sec < 3600:
            time_lbl = f"+{dt_sec / 60.0:.0f}m"
        else:
            time_lbl = f"+{dt_sec / 3600.0:.1f}h"
        svg_parts.append(
            f'<text x="{x:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" fill="var(--muted)" font-size="11" font-family="system-ui, sans-serif">{time_lbl}</text>'
        )

    activity_top = pad_t + plot_h + 38
    activity_bottom = activity_top + phase_row_count * _PHASE_ROW_SPACING + 2
    if show_activity:
        phase_row_y = {
            phase: activity_top + index * _PHASE_ROW_SPACING
            for index, phase in enumerate(visible_phases)
        }
        for phase in visible_phases:
            label, color = RESOURCE_PHASE_STYLES[phase]
            row_y = phase_row_y[phase]
            svg_parts.append(
                f'<text x="8" y="{row_y + 10}" fill="{color}" font-size="11" font-weight="600" font-family="system-ui, sans-serif">{label}</text>'
            )

        for phase, start_epoch, end_epoch, interval, pieces in phase_bars:
            label, color = RESOURCE_PHASE_STYLES[phase]
            row_y = phase_row_y[phase]
            duration = max(0.0, end_epoch - start_epoch)
            if duration < 60:
                duration_label = f"{duration:.0f}s"
            elif duration < 3600:
                duration_label = f"{duration / 60.0:.1f}m"
            else:
                duration_label = f"{duration / 3600.0:.1f}h"
            cycle = interval.get("cycle")
            cycle_label = f"Cycle {cycle} - " if cycle not in (None, "") else ""
            detail = interval.get("detail")
            detail_label = f": {detail}" if detail else ""
            tooltip = f"{cycle_label}{label}{detail_label} ({duration_label})"
            for bar_x, bar_width in pieces:
                svg_parts.append(
                    f'<rect x="{bar_x:.1f}" y="{row_y}" width="{bar_width:.1f}" height="7" rx="2" fill="{color}"><title>{_escape(tooltip)}</title></rect>'
                )

    prev_cycle = None
    last_label_x = None
    for sample in samples:
        cycle = sample["cycle"]
        if prev_cycle is not None and cycle != prev_cycle:
            x_line = mx(sample["epoch"])
            separator_bottom = activity_bottom if show_activity else pad_t + plot_h
            svg_parts.append(
                f'<line x1="{x_line:.1f}" y1="{pad_t}" x2="{x_line:.1f}" y2="{separator_bottom}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,4" />'
            )
            if last_label_x is None or x_line - last_label_x >= CYCLE_LABEL_SPACING_PX:
                last_label_x = x_line
                svg_parts.append(
                    f'<text x="{x_line + 4:.1f}" y="{pad_t + 12}" fill="var(--ink-secondary)" font-size="10" font-weight="600" font-family="system-ui, sans-serif">Cycle {_escape(str(cycle))}</text>'
                )
        prev_cycle = cycle

    # the curves stop at each gap of the time axis
    for run in _split_at_gaps(samples, axis.gaps):
        cpu_coords = [(mx(s["epoch"]), my_cpu(s["tree_cpu_pct"])) for s in run]
        area_pts = [f"{cpu_coords[0][0]:.1f},{plot_bottom}"] + [f"{x:.1f},{y:.1f}" for x, y in cpu_coords] + [f"{cpu_coords[-1][0]:.1f},{plot_bottom}"]
        svg_parts.append(f'<polygon points="{" ".join(area_pts)}" fill="#0d9488" fill-opacity="0.12" />')
        line_pts = [f"{x:.1f},{y:.1f}" for x, y in cpu_coords]
        svg_parts.append(f'<polyline points="{" ".join(line_pts)}" fill="none" stroke="#0d9488" stroke-width="2" stroke-linejoin="round" />')

    for run in _split_at_gaps(samples, axis.gaps):
        line_pts = [f"{mx(s['epoch']):.1f},{my_ram(s['tree_rss_gib']):.1f}" for s in run]
        svg_parts.append(f'<polyline points="{" ".join(line_pts)}" fill="none" stroke="{RESOURCE_RAM_COLOR}" stroke-width="2.5" stroke-linejoin="round" />')

    svg_parts.append("</svg>")
    return "".join(svg_parts)


_RESOURCE_CHART_BROWSER_JS = r"""
(function () {
    "use strict";

    var SVG_NS = "http://www.w3.org/2000/svg";
    var PHASE_STYLES = __RESOURCE_PHASE_STYLES__;
    // a live page not rewritten for this long belongs to a run that stopped without cleaning up
    var LIVE_STALE_SECONDS = 300;
    var RAM_COLOR = PHASE_STYLES.imaging.color;
    var PHASE_ROW_SPACING = 20;
    var MIN_PHASE_BAR_WIDTH = __MIN_PHASE_BAR_WIDTH__;
    var MIN_WIDENED_PHASE_SECONDS = __MIN_WIDENED_PHASE_SECONDS__;
    var CYCLE_LABEL_SPACING_PX = __CYCLE_LABEL_SPACING_PX__;
    var GAP_MIN_SECONDS = __GAP_MIN_SECONDS__;
    var GAP_MIN_FRACTION = __GAP_MIN_FRACTION__;
    var GAP_WIDTH_PX = __GAP_WIDTH_PX__;
    var GAP_STYLE = __GAP_STYLE__;
    var GAP_HATCH_SPACING_PX = __GAP_HATCH_SPACING_PX__;

    // stretches without samples (a stopped run and its restart), as in find_resource_gaps
    function findGaps(samples) {
        var epochs = samples.map(function (sample) { return Number(sample.epoch); })
            .filter(Number.isFinite).sort(function (a, b) { return a - b; });
        if (epochs.length < 2) return [];
        var threshold = Math.max(GAP_MIN_SECONDS, GAP_MIN_FRACTION * (epochs[epochs.length - 1] - epochs[0]));
        var gaps = [];
        for (var index = 1; index < epochs.length; index++) {
            if (epochs[index] - epochs[index - 1] > threshold) gaps.push([epochs[index - 1], epochs[index]]);
        }
        return gaps;
    }

    function formatGapDuration(seconds) {
        if (seconds < 3600) return Math.round(seconds / 60) + "m";
        if (seconds < 48 * 3600) return (seconds / 3600).toFixed(1) + "h";
        return (seconds / 86400).toFixed(1) + "d";
    }

    // time-to-pixel map in which each gap takes GAP_WIDTH_PX, as _BrokenTimeAxis
    function brokenTimeAxis(timeMin, timeMax, inputGaps, x0, width) {
        var gaps = [];
        inputGaps.map(function (gap) {
            return [Math.max(timeMin, Number(gap[0])), Math.min(timeMax, Number(gap[1]))];
        }).sort(function (a, b) { return a[0] - b[0]; }).forEach(function (gap) {
            if (!(gap[1] > gap[0])) return;
            var last = gaps[gaps.length - 1];
            if (last && gap[0] <= last[1]) last[1] = Math.max(last[1], gap[1]);
            else gaps.push(gap);
        });
        var active = timeMax - timeMin - gaps.reduce(function (sum, gap) { return sum + gap[1] - gap[0]; }, 0);
        if (!gaps.length || active <= 0 || gaps.length * GAP_WIDTH_PX > 0.5 * width) {
            gaps = [];
            active = timeMax - timeMin;
        }
        var gapPx = gaps.length ? GAP_WIDTH_PX : 0;
        var scale = (width - gaps.length * gapPx) / active;
        return {
            gaps: gaps,
            gapPx: gapPx,
            x: function (epoch) {
                epoch = Math.min(timeMax, Math.max(timeMin, epoch));
                var x = x0;
                var previous = timeMin;
                for (var index = 0; index < gaps.length; index++) {
                    if (epoch <= gaps[index][0]) break;
                    x += (gaps[index][0] - previous) * scale;
                    if (epoch < gaps[index][1]) {
                        return x + (epoch - gaps[index][0]) / (gaps[index][1] - gaps[index][0]) * gapPx;
                    }
                    x += gapPx;
                    previous = gaps[index][1];
                }
                return x + (epoch - previous) * scale;
            },
            epoch: function (x) {
                var position = x0;
                var previous = timeMin;
                for (var index = 0; index < gaps.length; index++) {
                    var gapX = position + (gaps[index][0] - previous) * scale;
                    if (x <= gapX) break;
                    if (x < gapX + gapPx) return null;
                    position = gapX + gapPx;
                    previous = gaps[index][1];
                }
                return previous + (x - position) / scale;
            },
            segments: function () {
                var bounds = [timeMin];
                gaps.forEach(function (gap) { bounds.push(gap[0], gap[1]); });
                bounds.push(timeMax);
                var segments = [];
                for (var index = 0; index < bounds.length; index += 2) segments.push([bounds[index], bounds[index + 1]]);
                return segments;
            }
        };
    }

    // diagonal hatch lines clipped to a rectangle, as gap_hatch_segments
    function gapHatchSegments(x0, y0, x1, y1) {
        var segments = [];
        for (var c = x0 + y0 + GAP_HATCH_SPACING_PX; c < x1 + y1; c += GAP_HATCH_SPACING_PX) {
            var xa = Math.max(x0, c - y1);
            var xb = Math.min(x1, c - y0);
            if (xb > xa) segments.push([xa, c - xa, xb, c - xb]);
        }
        return segments;
    }

    function splitAtGaps(samples, gaps) {
        var runs = [[]];
        var gapIndex = 0;
        samples.forEach(function (sample) {
            var epoch = Number(sample.epoch);
            while (gapIndex < gaps.length && epoch >= gaps[gapIndex][1]) {
                gapIndex += 1;
                if (runs[runs.length - 1].length) runs.push([]);
            }
            runs[runs.length - 1].push(sample);
        });
        return runs.filter(function (run) { return run.length; });
    }

    function addElement(parent, name, attributes, text) {
        var element = document.createElementNS(SVG_NS, name);
        Object.keys(attributes || {}).forEach(function (key) {
            element.setAttribute(key, String(attributes[key]));
        });
        if (text !== undefined && text !== null) {
            element.textContent = String(text);
        }
        parent.appendChild(element);
        return element;
    }

    function normalizeIntervals(intervals) {
        return (Array.isArray(intervals) ? intervals : []).reduce(
            function (normalized, interval) {
                if (!interval || typeof interval !== "object") return normalized;
                var phase = String(interval.phase || "").toLowerCase();
                var start = Number(interval.start_epoch);
                var end = Number(interval.end_epoch);
                if (
                    !PHASE_STYLES[phase] ||
                    !Number.isFinite(start) ||
                    !Number.isFinite(end) ||
                    end < start
                ) {
                    return normalized;
                }
                normalized.push({
                    phase: phase,
                    cycle: interval.cycle,
                    detail: interval.detail ? String(interval.detail) : "",
                    start_epoch: start,
                    end_epoch: end
                });
                return normalized;
            },
            []
        );
    }

    // the [x, width] of a phase bar between the gaps of the time axis, as _phase_bar_pieces
    function phaseBarPieces(axis, interval, plotRight) {
        var pieces = [];
        axis.segments().forEach(function (segment) {
            var start = Math.max(segment[0], interval.start_epoch);
            var end = Math.min(segment[1], interval.end_epoch);
            var barX = axis.x(start);
            var barWidth = axis.x(end) - barX;
            if (end <= start || (
                barWidth < MIN_PHASE_BAR_WIDTH &&
                interval.end_epoch - interval.start_epoch < MIN_WIDENED_PHASE_SECONDS
            )) {
                return;
            }
            barWidth = Math.max(barWidth, MIN_PHASE_BAR_WIDTH);
            pieces.push([Math.min(barX, plotRight - barWidth), barWidth]);
        });
        return pieces;
    }

    function renderSvg(target, inputSamples, inputIntervals, inputGaps) {
        var samples = (Array.isArray(inputSamples) ? inputSamples : []).filter(
            function (sample) {
                return (
                    sample &&
                    Number.isFinite(Number(sample.epoch)) &&
                    Number.isFinite(Number(sample.tree_cpu_pct)) &&
                    Number.isFinite(Number(sample.tree_rss_gib))
                );
            }
        );
        while (target.firstChild) target.removeChild(target.firstChild);
        if (!samples.length) {
            target.textContent = "No valid resource samples recorded.";
            return;
        }

        var intervals = normalizeIntervals(inputIntervals);
        var width = 960;
        var padLeft = intervals.length ? 100 : 65;
        var padRight = 110;
        var plotWidth = width - padLeft - padRight;
        var timeMin = Infinity;
        var timeMax = -Infinity;
        var maxCpu = -Infinity;
        var maxRam = -Infinity;
        samples.forEach(function (sample) {
            var epoch = Number(sample.epoch);
            timeMin = Math.min(timeMin, epoch);
            timeMax = Math.max(timeMax, epoch);
            maxCpu = Math.max(maxCpu, Number(sample.tree_cpu_pct));
            maxRam = Math.max(maxRam, Number(sample.tree_rss_gib));
        });
        intervals.forEach(function (interval) {
            timeMin = Math.min(
                timeMin,
                interval.start_epoch,
                interval.end_epoch
            );
            timeMax = Math.max(
                timeMax,
                interval.start_epoch,
                interval.end_epoch
            );
        });
        if (timeMax <= timeMin) timeMax = timeMin + 1;

        var axis = brokenTimeAxis(
            timeMin, timeMax, Array.isArray(inputGaps) ? inputGaps : findGaps(samples), padLeft, plotWidth
        );
        var mapX = axis.x;
        // rows only for phases with a bar to draw
        intervals.forEach(function (interval) {
            interval.pieces = phaseBarPieces(axis, interval, padLeft + plotWidth);
        });
        intervals = intervals.filter(function (interval) { return interval.pieces.length; });
        var visiblePhases = Object.keys(PHASE_STYLES).filter(function (phase) {
            return intervals.some(function (interval) {
                return interval.phase === phase;
            });
        });
        var showActivity = visiblePhases.length > 0;
        var phaseRowCount = visiblePhases.length;
        var height = showActivity ? 294 + phaseRowCount * PHASE_ROW_SPACING : 280;
        var padTop = 30;
        var padBottom = showActivity
            ? 64 + phaseRowCount * PHASE_ROW_SPACING
            : 40;
        var plotHeight = height - padTop - padBottom;

        var cpuMax = Math.max(100, maxCpu * 1.15);
        cpuMax = Math.ceil(cpuMax / 50) * 50;
        var ramMax = Math.max(1, maxRam * 1.15);
        ramMax = ramMax <= 10
            ? Math.ceil(ramMax * 2) / 2
            : Math.ceil(ramMax / 5) * 5;
        var mapCpuY = function (value) {
            return padTop + plotHeight - (Math.max(0, value) / cpuMax) * plotHeight;
        };
        var mapRamY = function (value) {
            return padTop + plotHeight - (Math.max(0, value) / ramMax) * plotHeight;
        };
        var svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 " + width + " " + height);
        svg.setAttribute("width", "100%");
        svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
        svg.setAttribute("role", "img");
        svg.setAttribute(
            "aria-label",
            "Process tree resource utilization" +
                (showActivity ? " and workflow phases" : "") +
                " over time"
        );

        for (var i = 0; i < 5; i += 1) {
            var ratio = i / 4;
            var y = padTop + plotHeight - ratio * plotHeight;
            var dash = i > 0 ? "3,3" : null;
            var lineAttributes = {
                x1: padLeft,
                y1: y.toFixed(1),
                x2: padLeft + plotWidth,
                y2: y.toFixed(1),
                stroke: "var(--line)",
                "stroke-width": 1
            };
            if (dash) lineAttributes["stroke-dasharray"] = dash;
            addElement(svg, "line", lineAttributes);
            addElement(
                svg,
                "text",
                {
                    x: padLeft - 8,
                    y: (y + 4).toFixed(1),
                    "text-anchor": "end",
                    fill: "var(--teal-dark)",
                    "font-size": 11,
                    "font-family": "system-ui, sans-serif"
                },
                (ratio * cpuMax).toFixed(0) + "%"
            );
            addElement(
                svg,
                "text",
                {
                    x: padLeft + plotWidth + 8,
                    y: (y + 4).toFixed(1),
                    "text-anchor": "start",
                    fill: RAM_COLOR,
                    "font-size": 11,
                    "font-family": "system-ui, sans-serif"
                },
                (ratio * ramMax).toFixed(1) + " GiB"
            );
        }

        addElement(
            svg,
            "text",
            {
                transform: "rotate(-90)",
                x: -(padTop + plotHeight / 2),
                y: 16,
                "text-anchor": "middle",
                fill: "var(--teal-dark)",
                "font-weight": 600,
                "font-size": 11,
                "font-family": "system-ui, sans-serif"
            },
            "CPU (% of one core)"
        );
        addElement(
            svg,
            "text",
            {
                transform: "rotate(90)",
                x: padTop + plotHeight / 2,
                y: -(width - 16),
                "text-anchor": "middle",
                fill: RAM_COLOR,
                "font-weight": 600,
                "font-size": 11,
                "font-family": "system-ui, sans-serif"
            },
            "RAM (GiB)"
        );

        var plotBottom = padTop + plotHeight;
        var gapCentres = [];
        axis.gaps.forEach(function (gap) {
            var gapX = mapX(gap[0]);
            var centre = gapX + axis.gapPx / 2;
            gapCentres.push(centre);
            var band = addElement(svg, "g", {});
            addElement(band, "title", {},
                "No resource samples for " + formatGapDuration(gap[1] - gap[0]) + " (run stopped)");
            addElement(band, "rect", {
                x: gapX.toFixed(1), y: padTop, width: axis.gapPx.toFixed(1), height: plotHeight,
                fill: GAP_STYLE.fill
            });
            var hatch = addElement(band, "g", {
                stroke: GAP_STYLE.hatch, "stroke-opacity": 0.55, "stroke-width": 1
            });
            gapHatchSegments(gapX, padTop, gapX + axis.gapPx, plotBottom).forEach(function (segment) {
                addElement(hatch, "line", {
                    x1: segment[0].toFixed(1), y1: segment[1].toFixed(1),
                    x2: segment[2].toFixed(1), y2: segment[3].toFixed(1)
                });
            });
            [gapX, gapX + axis.gapPx].forEach(function (edge) {
                addElement(svg, "line", {
                    x1: edge.toFixed(1), y1: padTop, x2: edge.toFixed(1), y2: plotBottom,
                    stroke: GAP_STYLE.edge, "stroke-width": 1.25
                });
                addElement(svg, "line", {
                    x1: (edge - 4).toFixed(1), y1: plotBottom + 6, x2: (edge + 4).toFixed(1), y2: plotBottom - 6,
                    stroke: GAP_STYLE.text, "stroke-width": 2.25, "stroke-linecap": "round"
                });
            });
            addElement(svg, "text", {
                x: centre.toFixed(1), y: plotBottom + 19, "text-anchor": "middle", fill: GAP_STYLE.text,
                "font-size": 11, "font-weight": 600, "font-family": "system-ui, sans-serif"
            }, formatGapDuration(gap[1] - gap[0]));
        });

        var tickCount = timeMax - timeMin >= 10 ? 5 : 2;
        for (var tick = 0; tick < tickCount; tick += 1) {
            var tickRatio = tick / (tickCount - 1);
            var tickX = padLeft + tickRatio * plotWidth;
            var tickEpoch = axis.epoch(tickX);
            // no tick inside a gap or on its duration label
            if (tickEpoch === null || gapCentres.some(function (centre) {
                return Math.abs(tickX - centre) < 30;
            })) {
                continue;
            }
            var deltaSeconds = tickEpoch - timeMin;
            var timeLabel = deltaSeconds < 3600
                ? "+" + Math.round(deltaSeconds / 60) + "m"
                : "+" + (deltaSeconds / 3600).toFixed(1) + "h";
            addElement(
                svg,
                "text",
                {
                    x: tickX.toFixed(1),
                    y: padTop + plotHeight + 18,
                    "text-anchor": "middle",
                    fill: "var(--muted)",
                    "font-size": 11,
                    "font-family": "system-ui, sans-serif"
                },
                timeLabel
            );
        }

        var activityTop = padTop + plotHeight + 38;
        var activityBottom =
            activityTop + phaseRowCount * PHASE_ROW_SPACING + 2;
        var phaseRowY = {};
        visiblePhases.forEach(function (phase, index) {
            var rowY = activityTop + index * PHASE_ROW_SPACING;
            phaseRowY[phase] = rowY;
            addElement(
                svg,
                "text",
                {
                    x: 8,
                    y: rowY + 10,
                    fill: PHASE_STYLES[phase].color,
                    "font-size": 11,
                    "font-weight": 600,
                    "font-family": "system-ui, sans-serif"
                },
                PHASE_STYLES[phase].label
            );
        });
        intervals.forEach(function (interval) {
            var duration = Math.max(0, interval.end_epoch - interval.start_epoch);
            var durationLabel = duration < 60
                ? duration.toFixed(0) + "s"
                : duration < 3600
                    ? (duration / 60).toFixed(1) + "m"
                    : (duration / 3600).toFixed(1) + "h";
            var cycleLabel =
                interval.cycle === undefined ||
                interval.cycle === null ||
                interval.cycle === ""
                    ? ""
                    : "Cycle " + interval.cycle + " - ";
            var tooltip = cycleLabel +
                PHASE_STYLES[interval.phase].label +
                (interval.detail ? ": " + interval.detail : "") +
                " (" +
                durationLabel +
                ")";
            interval.pieces.forEach(function (piece) {
                var bar = addElement(
                    svg,
                    "rect",
                    {
                        x: piece[0].toFixed(1),
                        y: phaseRowY[interval.phase],
                        width: piece[1].toFixed(1),
                        height: 7,
                        rx: 2,
                        fill: PHASE_STYLES[interval.phase].color
                    }
                );
                addElement(bar, "title", {}, tooltip);
            });
        });

        var hasPreviousCycle = false;
        var lastLabelX = -Infinity;
        var previousCycle;
        samples.forEach(function (sample) {
            var cycle = sample.cycle;
            if (hasPreviousCycle && cycle !== previousCycle) {
                var separatorX = mapX(Number(sample.epoch));
                var separatorBottom = showActivity
                    ? activityBottom
                    : padTop + plotHeight;
                addElement(svg, "line", {
                    x1: separatorX.toFixed(1),
                    y1: padTop,
                    x2: separatorX.toFixed(1),
                    y2: separatorBottom,
                    stroke: "#94a3b8",
                    "stroke-width": 1.5,
                    "stroke-dasharray": "4,4"
                });
                if (separatorX - lastLabelX >= CYCLE_LABEL_SPACING_PX) {
                    lastLabelX = separatorX;
                    addElement(
                        svg,
                        "text",
                        {
                            x: separatorX + 4,
                            y: padTop + 12,
                            fill: "var(--ink-secondary)",
                            "font-size": 10,
                            "font-weight": 600,
                            "font-family": "system-ui, sans-serif"
                        },
                        "Cycle " + cycle
                    );
                }
            }
            previousCycle = cycle;
            hasPreviousCycle = true;
        });

        // the curves stop at each gap of the time axis
        var runs = splitAtGaps(samples, axis.gaps);
        var lastCpu;
        runs.forEach(function (run) {
            var cpuCoordinates = run.map(function (sample) {
                return [
                    mapX(Number(sample.epoch)),
                    mapCpuY(Number(sample.tree_cpu_pct))
                ];
            });
            var firstCpu = cpuCoordinates[0];
            lastCpu = cpuCoordinates[cpuCoordinates.length - 1];
            var areaPoints = [
                firstCpu[0].toFixed(1) + "," + plotBottom
            ].concat(
                cpuCoordinates.map(function (point) {
                    return point[0].toFixed(1) + "," + point[1].toFixed(1);
                }),
                [lastCpu[0].toFixed(1) + "," + plotBottom]
            );
            addElement(svg, "polygon", {
                points: areaPoints.join(" "),
                fill: "#0d9488",
                "fill-opacity": 0.12
            });
            addElement(svg, "polyline", {
                points: cpuCoordinates.map(function (point) {
                    return point[0].toFixed(1) + "," + point[1].toFixed(1);
                }).join(" "),
                fill: "none",
                stroke: "#0d9488",
                "stroke-width": 2,
                "stroke-linejoin": "round"
            });
        });
        runs.forEach(function (run) {
            addElement(svg, "polyline", {
                points: run.map(function (sample) {
                    return (
                        mapX(Number(sample.epoch)).toFixed(1) +
                        "," +
                        mapRamY(Number(sample.tree_rss_gib)).toFixed(1)
                    );
                }).join(" "),
                fill: "none",
                stroke: RAM_COLOR,
                "stroke-width": 2.5,
                "stroke-linejoin": "round"
            });
        });
        // live chart of a running facetselfcal: pulsing markers at the latest values
        var liveContainer = target.closest ? target.closest("[data-live-updated]") : null;
        var liveUpdated = liveContainer ? Number(liveContainer.getAttribute("data-live-updated")) : NaN;
        if (Number.isFinite(liveUpdated) && Date.now() / 1000 - liveUpdated < LIVE_STALE_SECONDS) {
            var lastSample = samples[samples.length - 1];
            [
                [lastCpu[0], lastCpu[1], "#0d9488"],
                [mapX(Number(lastSample.epoch)), mapRamY(Number(lastSample.tree_rss_gib)), RAM_COLOR]
            ].forEach(function (point) {
                addElement(svg, "circle", {
                    "class": "live-now-halo",
                    cx: point[0].toFixed(1), cy: point[1].toFixed(1), r: 6,
                    fill: point[2], "fill-opacity": 0.35
                });
                addElement(svg, "circle", {
                    cx: point[0].toFixed(1), cy: point[1].toFixed(1), r: 3.5,
                    fill: point[2], stroke: "#fff", "stroke-width": 1.5
                });
            });
        }
        target.appendChild(svg);
    }

    function decodeResourceData(data) {
        if (!data || !Array.isArray(data.samples)) {
            throw new Error("Resource chart samples are missing.");
        }
        if (data.version === undefined) {
            if (!data.samples.every(function (sample) {
                return sample && ["epoch", "tree_cpu_pct", "tree_rss_gib"].every(
                    function (key) { return Number.isFinite(sample[key]); }
                );
            })) {
                throw new Error("Invalid resource chart sample.");
            }
            return data;
        }
        if (data.version !== 1) {
            throw new Error("Unsupported resource chart data version.");
        }
        if (!data.decoded) {
            data.decoded = {
                samples: data.samples.map(function (row) {
                    if (!Array.isArray(row) || row.length !== 4 ||
                        ![row[0], row[2], row[3]].every(Number.isFinite)) {
                        throw new Error("Invalid compact resource chart sample.");
                    }
                    return {epoch: row[0], cycle: row[1],
                        tree_cpu_pct: row[2], tree_rss_gib: row[3]};
                }),
                phase_intervals: data.phase_intervals || []
            };
        }
        return data.decoded;
    }

    function downsample(samples) {
        if (samples.length <= 300) return samples;
        var indices = new Set([0, samples.length - 1]);
        var bucketSize = Math.ceil(samples.length / 74);
        for (var start = 0; start < samples.length; start += bucketSize) {
            ["tree_cpu_pct", "tree_rss_gib"].forEach(function (field) {
                var minimum = start;
                var maximum = start;
                for (var index = start; index < Math.min(start + bucketSize, samples.length); index++) {
                    if (samples[index][field] < samples[minimum][field]) minimum = index;
                    if (samples[index][field] > samples[maximum][field]) maximum = index;
                }
                indices.add(minimum);
                indices.add(maximum);
            });
        }
        var gapEdges = new Set();
        findGaps(samples).forEach(function (gap) { gapEdges.add(gap[0]); gapEdges.add(gap[1]); });
        for (var index = 1; index < samples.length; index++) {
            if (samples[index].cycle !== samples[index - 1].cycle || (
                gapEdges.has(Number(samples[index].epoch)) && gapEdges.has(Number(samples[index - 1].epoch))
            )) {
                indices.add(index - 1);
                indices.add(index);
            }
        }
        return Array.from(indices).sort(function (a, b) { return a - b; })
            .map(function (index) { return samples[index]; });
    }

    function renderResourceWindow(target, data, requestedCount) {
        if (!Number.isSafeInteger(requestedCount) || requestedCount < 1) {
            target.textContent = "Enter a positive whole number of samples.";
            return 0;
        }
        data = decodeResourceData(data);
        var samples = data.samples;
        if (!samples.length) {
            target.textContent = "No valid resource samples recorded.";
            return 0;
        }
        var effectiveCount = Math.min(requestedCount, samples.length);
        var recentSamples = samples.slice(-effectiveCount);
        var firstEpoch = Number(recentSamples[0].epoch);
        var lastEpoch = Number(recentSamples[recentSamples.length - 1].epoch);
        var recentIntervals = normalizeIntervals(
            data.phase_intervals
        ).filter(function (interval) {
            return interval.end_epoch >= firstEpoch &&
                interval.start_epoch <= lastEpoch;
        }).map(function (interval) {
            return {
                phase: interval.phase,
                cycle: interval.cycle,
                detail: interval.detail,
                start_epoch: Math.max(firstEpoch, interval.start_epoch),
                end_epoch: Math.min(lastEpoch, interval.end_epoch)
            };
        });
        // gaps from the samples before downsampling, which leaves larger steps between samples
        renderSvg(target, downsample(recentSamples), recentIntervals, findGaps(recentSamples));
        return effectiveCount;
    }

    window.facetselfcalRenderResourceWindow = renderResourceWindow;
    window.facetselfcalDecodeResourceData = decodeResourceData;

    document.addEventListener("DOMContentLoaded", function () {
        document.querySelectorAll("[data-resource-chart-live]").forEach(
            function (container) {
                var target = container.querySelector("[data-resource-chart-target]");
                var dataElement = container.querySelector("[data-resource-chart-data]");
                if (!target || !dataElement) return;
                var data;
                try {
                    data = decodeResourceData(JSON.parse(dataElement.textContent || "{}"));
                } catch (error) {
                    target.textContent = "Resource chart data could not be read.";
                    console.error("Could not parse live resource chart data.", error);
                    return;
                }
                var parameters = new URLSearchParams(window.location.search);
                var rawCount = parameters.get("sample_limit");
                // sample_limit=all draws the full time range of the run
                var fullRange = rawCount === "all";
                var requestedCount = fullRange
                    ? Math.max(1, data.samples.length)
                    : rawCount === null
                        ? __DEFAULT_RESOURCE_SAMPLE_COUNT__
                        : Number(rawCount);
                var displayedCount = renderResourceWindow(
                    target,
                    data,
                    requestedCount
                );
                if (window.parent !== window) {
                    window.parent.postMessage(
                        {
                            type: "facetselfcal-resource-chart-window",
                            fullRange: fullRange,
                            requestedCount: requestedCount,
                            displayedCount: displayedCount,
                            availableCount:
                                data && Array.isArray(data.samples)
                                    ? data.samples.length
                                    : 0
                        },
                        "*"
                    );
                }
            }
        );
    });
})();
"""


def resource_chart_data_json(samples, phase_intervals=None):
    """Serialize chart data safely for embedding in an offline HTML page."""
    serialized = json.dumps(
        {
            "version": 1,
            "samples": [
                [sample["epoch"], sample.get("cycle"), sample["tree_cpu_pct"], sample["tree_rss_gib"]]
                for sample in samples
            ],
            "phase_intervals": phase_intervals or [],
        },
        separators=(",", ":"),
        allow_nan=False,
    )
    return serialized.replace("&", "\\u0026").replace("<", "\\u003c").replace(
        ">", "\\u003e"
    )


def resource_chart_browser_js():
    """Return the browser-side resource SVG renderer with current phase styles."""
    phase_styles = {
        phase: {"label": label, "color": color}
        for phase, (label, color) in RESOURCE_PHASE_STYLES.items()
    }
    browser_js = _RESOURCE_CHART_BROWSER_JS.replace(
        "__RESOURCE_PHASE_STYLES__",
        json.dumps(phase_styles, separators=(",", ":")),
    )
    replacements = {
        "__DEFAULT_RESOURCE_SAMPLE_COUNT__": str(DEFAULT_RESOURCE_SAMPLE_COUNT),
        "__GAP_MIN_SECONDS__": repr(float(GAP_MIN_SECONDS)),
        "__GAP_MIN_FRACTION__": repr(float(GAP_MIN_FRACTION)),
        "__GAP_WIDTH_PX__": repr(float(GAP_WIDTH_PX)),
        "__GAP_STYLE__": json.dumps(GAP_STYLE, separators=(",", ":")),
        "__GAP_HATCH_SPACING_PX__": repr(float(GAP_HATCH_SPACING_PX)),
        "__MIN_PHASE_BAR_WIDTH__": repr(float(_MIN_PHASE_BAR_WIDTH)),
        "__MIN_WIDENED_PHASE_SECONDS__": repr(float(MIN_WIDENED_PHASE_SECONDS)),
        "__CYCLE_LABEL_SPACING_PX__": repr(float(CYCLE_LABEL_SPACING_PX)),
    }
    for placeholder, value in replacements.items():
        browser_js = browser_js.replace(placeholder, value)
    return browser_js
