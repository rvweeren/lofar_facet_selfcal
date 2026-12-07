"""Copy of the HTML report in another directory (--html-mirror).

On a cluster the run directory can be on a disk that only the compute node sees. With
--html-mirror the report is also written to a directory on a shared filesystem after every
refresh, together with the plots it shows, so the run can be followed from a login node (open
the mirrored html_overview/index.html, or serve the mirror directory with any web server).

The mirror keeps the layout of the run directory (html_overview/ next to plots/, logs/, ...), so
the relative links of the report work unchanged. FITS images, h5parms and measurement sets are
not copied (too large); their links do not work in the mirror.

Each run needs its own mirror directory: two runs in one directory would overwrite and prune each
other's pages. claim_mirror_directory records the run in a marker file in the mirror and refuses a
directory that holds another run's report, or other files. A run is identified by a run ID kept in
its run directory (misc/run_id), so a restart (--start) is recognised also on another host or after
the run directory was moved.
"""

import datetime
import json
import os
import re
import shutil
import socket
import tempfile
import uuid
from pathlib import Path
from urllib.parse import unquote

SITE_NAME = "html_overview"
# marker in the mirror directory: which run writes there
MIRROR_MARKER = ".facetselfcal_mirror.json"
# run ID of a run directory, made at its first start
RUN_ID_FILE = Path("misc") / "run_id"

# products the report links to that are copied into the mirror
MIRROR_SUFFIXES = frozenset((
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".pdf",
    ".txt", ".log", ".csv", ".json", ".reg", ".html",
))
# larger files (a long selfcal.log, say) are left out
MIRROR_MAX_BYTES = 200 * 1024 ** 2

# relative links out of html_overview ("../plots/x.png"), in href/src attributes and in the
# HTML-escaped JSON of data attributes (where a quote is written as &quot;)
_RELATIVE_LINK = re.compile(r"""(?:\.\./)+[^"'<>\s&?#]+""")


def check_mirror_directory(mirror, run_directory):
    """Return the mirror directory as an absolute path.

    Raises
    ------
    ValueError
        When the mirror is the run directory or lies inside its html_overview (the report
        would be copied onto itself).
    """
    mirror = Path(mirror).expanduser().resolve()
    run_root = Path(run_directory).resolve()
    site = run_root / SITE_NAME
    if mirror == run_root:
        raise ValueError("--html-mirror must not be the run directory itself.")
    if mirror == site or site in mirror.parents:
        raise ValueError("--html-mirror must not be inside the html_overview of the run directory.")
    return mirror


def run_id(run_directory):
    """Return the run ID of a run directory, made (misc/run_id) at the first call."""
    path = Path(run_directory) / RUN_ID_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            identifier = uuid.uuid4().hex
            handle.write(identifier + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            return identifier
    except FileExistsError:
        identifier = path.read_text(encoding="utf-8").strip()
        if not identifier:
            raise ValueError("The run ID file {} is empty; remove it and start again.".format(path))
        return identifier


def _read_marker(marker):
    """Contents of a mirror marker (a dict); ValueError when it cannot be read."""
    try:
        content = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot read the --html-mirror marker {} ({}). Remove it, or the whole "
                         "directory, if no other run writes there.".format(marker, exc)) from None
    if not isinstance(content, dict):
        raise ValueError("The --html-mirror marker {} is not valid. Remove it, or the whole "
                         "directory, if no other run writes there.".format(marker))
    return content


def _write_marker_atomic(marker, content):
    handle, temporary = tempfile.mkstemp(dir=marker.parent, prefix=marker.name + "-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(content, stream, indent=1)
        os.replace(temporary, marker)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def claim_mirror_directory(mirror, run_directory):
    """Check the --html-mirror directory, create it if needed, and record this run in it.

    The directory is accepted when it is new or empty, or when its marker names this run: the same
    run ID (a restart, also on another host or from a moved run directory), or the same run
    directory on the same host (a run started again from scratch in the same place).

    Returns
    -------
    pathlib.Path
        The mirror directory as an absolute path.

    Raises
    ------
    ValueError
        When the directory is unusable: the run directory itself, inside its html_overview, not
        writable, holding the report of another run, or not empty without a marker.
    OSError
        When the directory cannot be created.
    """
    mirror = check_mirror_directory(mirror, run_directory)
    run_root = Path(run_directory).resolve()
    this_run = {
        "run_id": run_id(run_root),
        "run_directory": str(run_root),
        "host": socket.gethostname(),
        "claimed": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    mirror.mkdir(parents=True, exist_ok=True)
    if not os.access(mirror, os.W_OK):
        raise ValueError("--html-mirror directory {} is not writable.".format(mirror))
    marker = mirror / MIRROR_MARKER

    if not marker.exists():
        others = sorted(entry.name for entry in mirror.iterdir() if entry.name != MIRROR_MARKER)
        if others:
            raise ValueError(
                "--html-mirror directory {} is not empty ({}{}) and does not hold the report of this "
                "run. Give each run its own mirror directory, for example "
                "/shared/reports/<run name>.".format(
                    mirror, ", ".join(others[:3]), ", ..." if len(others) > 3 else ""))
        try:
            with marker.open("x", encoding="utf-8") as stream:
                json.dump(this_run, stream, indent=1)
            return mirror
        except FileExistsError:
            pass  # another run claimed the directory at the same moment: check whose it is

    recorded = _read_marker(marker)
    same_run = recorded.get("run_id") == this_run["run_id"]
    same_place = (recorded.get("host") == this_run["host"]
                  and recorded.get("run_directory") == this_run["run_directory"])
    if not (same_run or same_place):
        raise ValueError(
            "--html-mirror directory {} holds the report of another run (run directory {} on {}, "
            "last started {}). Give each run its own mirror directory, or remove this one if that "
            "report is no longer needed.".format(mirror, recorded.get("run_directory", "unknown"),
                                          recorded.get("host", "unknown"),
                                          recorded.get("claimed", "unknown")))
    _write_marker_atomic(marker, this_run)
    return mirror


def clear_mirror_subdirectory(mirror, relative):
    """Remove <mirror>/<relative>, the mirror of a nested run that starts again from scratch.

    The nested run (a phase calibrator self-calibration of --meerkatcal or --vlacal) gets a new
    run directory and so a new run ID; its old mirror would otherwise be refused.
    """
    if not mirror:
        return
    root = Path(mirror).resolve()
    target = (root / relative).resolve()
    if target != root and root in target.parents and target.is_dir():
        shutil.rmtree(target, ignore_errors=True)


def _files_differ(source_stat, target):
    try:
        target_stat = target.stat()
    except FileNotFoundError:
        return True
    # copies keep the modification time (copystat); whole seconds, for filesystems with coarse times
    return (target_stat.st_size != source_stat.st_size
            or int(target_stat.st_mtime) != int(source_stat.st_mtime))


def _copy_atomic(source, target):
    """Copy source to target through a temporary file, so a viewer never sees a partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix="." + target.name + "-", suffix=".tmp")
    os.close(handle)
    try:
        shutil.copyfile(source, temporary)
        shutil.copystat(source, temporary)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _sync(source, target):
    """Copy source to target when it changed; return 1 when copied, 0 otherwise."""
    source_stat = source.stat()
    if not _files_differ(source_stat, target):
        return 0
    _copy_atomic(source, target)
    return 1


def mirror_html_report(run_directory, mirror):
    """Bring the mirror up to date with the report of a run directory.

    Copies the changed files of html_overview (without its .cache) and of the products the
    report pages link to, and removes mirrored report files that the report no longer has.

    Parameters
    ----------
    run_directory : str or pathlib.Path
        facetselfcal run directory.
    mirror : str or pathlib.Path
        Mirror directory (see check_mirror_directory).

    Returns
    -------
    int
        Number of files copied.
    """
    run_root = Path(run_directory).resolve()
    site = run_root / SITE_NAME
    mirror = Path(mirror)
    mirror_site = mirror / SITE_NAME
    if not site.is_dir():
        return 0

    copied = 0
    report_files = set()
    products = set()
    for directory, subdirectories, files in os.walk(site):
        subdirectories[:] = [name for name in subdirectories if name != ".cache"]
        for name in files:
            if name.startswith(".") and name.endswith(".tmp"):
                continue  # a page being written
            path = Path(directory) / name
            relative = path.relative_to(site)
            report_files.add(relative)
            try:
                copied += _sync(path, mirror_site / relative)
            except FileNotFoundError:
                continue  # replaced or removed while copying; the next refresh copies it
            if path.suffix == ".html":
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for link in set(_RELATIVE_LINK.findall(text)):
                    target = Path(os.path.normpath(path.parent / unquote(link)))
                    try:
                        relative_product = target.relative_to(run_root)
                    except ValueError:
                        continue  # outside the run directory
                    if relative_product.parts and relative_product.parts[0] != SITE_NAME:
                        products.add(relative_product)

    for relative in sorted(products):
        source = run_root / relative
        if source.suffix.lower() not in MIRROR_SUFFIXES:
            continue
        try:
            if not source.is_file() or source.stat().st_size > MIRROR_MAX_BYTES:
                continue
            copied += _sync(source, mirror / relative)
        except FileNotFoundError:
            continue

    # pages and assets the report no longer has (products are kept: older pages may show them)
    for directory, _, files in os.walk(mirror_site):
        for name in files:
            path = Path(directory) / name
            if path.relative_to(mirror_site) not in report_files and not name.endswith(".tmp"):
                try:
                    path.unlink()
                except OSError:
                    pass
    return copied


def mirror_live_page(mirror, page_name, text):
    """Write one live page of the resource monitor into the mirrored html_overview."""
    from .report_support import atomic_write_text

    atomic_write_text(Path(mirror) / SITE_NAME / page_name, text)
