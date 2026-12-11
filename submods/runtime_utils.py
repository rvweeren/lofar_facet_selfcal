"""Shared runtime helpers for facetselfcal: terminal output, shell command execution,
resource-phase tracking, machine-info logging and the run-directory lock.

These live outside ``facetselfcal/main.py`` so that submodules can use them
without importing ``main``. ``main`` registers its logger and the active
resource monitor here via :func:`set_logger` and :func:`set_resource_monitor`.
"""
import builtins
import fcntl
import json
import logging
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import uuid
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

try:
    from facetselfcal.resource_chart import (DP3_EXECUTION_END_MARKER,
                                             DP3_EXECUTION_START_MARKER,
                                             describe_command,
                                             dp3_command_phases,
                                             dp3_workflow_step_kinds,
                                             wsclean_workflow_step_kind)
except ImportError:
    from resource_chart import (DP3_EXECUTION_END_MARKER,
                                DP3_EXECUTION_START_MARKER,
                                describe_command,
                                dp3_command_phases,
                                dp3_workflow_step_kinds,
                                wsclean_workflow_step_kind)

logger = logging.getLogger(__name__)
_RESOURCE_MONITOR = None
_TMPDIR = None


def set_logger(new_logger):
    """Set the logger used by :func:`run` (main.py passes its own logger)."""
    global logger
    logger = new_logger


def get_logger():
    """Return the logger registered with :func:`set_logger`."""
    return logger


def set_resource_monitor(monitor):
    """Register the active ResourceMonitor (or None) used by :func:`run`."""
    global _RESOURCE_MONITOR
    _RESOURCE_MONITOR = monitor


def get_resource_monitor():
    """Return the active ResourceMonitor, or None."""
    return _RESOURCE_MONITOR


def set_tmpdir(path):
    """Set the directory (--tmpdir) for the working MSs and the WSClean temporary files, or None."""
    global _TMPDIR
    _TMPDIR = os.path.abspath(path) if path else None


def get_tmpdir():
    """Return the --tmpdir directory, or None."""
    return _TMPDIR


def work_path(name):
    """Path of a working MS (or folder of them) called ``name``: inside --tmpdir if set, else ``name``."""
    if _TMPDIR is None or os.path.isabs(name):
        return name
    return os.path.join(_TMPDIR, name)


def in_tmpdir(path):
    """True if ``path`` is inside the --tmpdir directory."""
    if _TMPDIR is None:
        return False
    return os.path.commonpath([_TMPDIR, os.path.abspath(path)]) == _TMPDIR


def _add_wsclean_temp_dir(command):
    """Add -temp-dir <--tmpdir> to a WSClean command that does not set one."""
    if _TMPDIR is None or not isinstance(command, str) or '-temp-dir' in command:
        return command
    return re.sub(r'^(\s*\S*wsclean)(\s)', lambda m: m.group(1) + ' -temp-dir ' + shlex.quote(_TMPDIR) + m.group(2),
                  command, count=1)


def terminal_print(*args, **kwargs):
    """Print a message with the facetselfcal terminal prefix.

    Parameters
    ----------
    *args : object
        Message values to join with ``sep`` and print.
    **kwargs : object
        Keyword arguments forwarded to :func:`print`; ``sep`` controls the
        separator used to join message values.

    Returns
    -------
    None
    """
    if not args:
        builtins.print(**kwargs)
        return

    separator = kwargs.pop("sep", " ") or " "
    message = separator.join(str(arg) for arg in args)
    prefixed_message = "\n".join(
        f"[facetselfcal] {line}" for line in message.split("\n")
    )
    builtins.print(prefixed_message, **kwargs)


COMMAND_LOG_HEADER = '# facetselfcal command: '


def _run_with_logfile(command, logfile):
    """
    Run a shell command, pass its output on to stdout unchanged, and keep a copy in ``logfile``.

    The output (stdout and stderr together) is read in blocks, not lines, so progress bars that
    use carriage returns still update in the terminal. The first line of the log file is the
    command itself (``COMMAND_LOG_HEADER``), so that the log can be interpreted on its own.

    Parameters
    ----------
    command : str
        Shell command to execute.
    logfile : str
        Path of the copy of the output; its directory is created if needed. An existing file is
        overwritten.

    Returns
    -------
    int
        The return code of the command.
    """
    logdir = os.path.dirname(logfile)
    if logdir:
        os.makedirs(logdir, exist_ok=True)
    out = getattr(sys.stdout, 'buffer', None)
    try:
        copy = open(logfile, 'wb')
        copy.write((COMMAND_LOG_HEADER + command + '\n').encode('utf-8', errors='replace'))
    except OSError as exc:  # the copy is only for diagnostics: run the command anyway
        logger.warning('Cannot write %s: %s' % (logfile, exc))
        copy = None
    sys.stdout.flush()
    process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    fd = process.stdout.fileno()
    try:
        while True:
            block = os.read(fd, 65536)
            if not block:
                break
            if copy is not None:
                try:
                    copy.write(block)
                except OSError as exc:  # e.g. disk full: stop the copy, keep passing the output on
                    logger.warning('Cannot write %s: %s' % (logfile, exc))
                    copy.close()
                    copy = None
            if out is not None:
                out.write(block)
                out.flush()
            else:  # stdout without a binary buffer (e.g. replaced by a test harness)
                sys.stdout.write(block.decode('utf-8', errors='replace'))
                sys.stdout.flush()
    finally:
        process.stdout.close()
        if copy is not None:
            copy.close()
    return process.wait()


def run(command, log=False, taql=False, logfile=None):
    """
    Execute a shell command through subprocess

    Parameters
    ----------
    command : str
        Shell command to execute.
    log : bool, optional
        Print and log the command before running it.
    taql : bool, optional
        Capture and decode the command output using the TAQL execution path.
    logfile : str or None, optional
        Also write the output of the command to this file (not with ``taql``). The output still
        goes to stdout as it is produced. Used for the WSClean imaging runs, whose log is read
        afterwards (submods/auto_niter.py).

    Returns
    -------
    retval : int
        the return code of the executed process.
    """
    command = _add_wsclean_temp_dir(command)
    dp3_phases = dp3_command_phases(command)
    # start/end markers with the exit code, for the workflow steps in the HTML report
    dp3_execution_id = (
        uuid.uuid4().hex
        if dp3_workflow_step_kinds(command) or wsclean_workflow_step_kind(command)
        else None
    )
    if log:
        terminal_print('Command:', command)
    if log or dp3_phases:
        logger.info(command)
    if dp3_execution_id is not None:
        logger.info(
            DP3_EXECUTION_START_MARKER
            + json.dumps(
                {"id": dp3_execution_id, "command": command},
                separators=(",", ":"),
            )
        )
    resource_monitor = _RESOURCE_MONITOR
    command_label = describe_command(command) if resource_monitor is not None else ""
    # Open the DP3 phase bars now so they grow with the resource curves.
    dp3_phase_token = (
        resource_monitor.begin_phase_intervals(dp3_phases, detail=command_label)
        if resource_monitor is not None and dp3_phases
        else None
    )
    # the command as the current step (live status text, hover label of the open phase bar)
    step_token = (
        resource_monitor.push_step(command_label)
        if resource_monitor is not None and command_label
        else None
    )
    stderr = None
    try:
        if taql:
            process = subprocess.run(
                command, shell=True, capture_output=True, encoding="utf-8"
            )
            retval = process.returncode
            stderr = process.stderr
        elif logfile is not None:
            retval = _run_with_logfile(command, logfile)
        else:
            process = subprocess.run(
                command, shell=True, stderr=subprocess.STDOUT, encoding="utf-8"
            )
            retval = process.returncode
        if dp3_execution_id is not None:
            logger.info(
                DP3_EXECUTION_END_MARKER
                + json.dumps(
                    {
                        "id": dp3_execution_id,
                        "returncode": retval,
                    },
                    separators=(",", ":"),
                )
            )
    finally:
        if step_token is not None:
            resource_monitor.pop_step(step_token)
        if dp3_phase_token is not None:
            resource_monitor.end_phase_intervals(dp3_phase_token)

    if taql: # to catch the error in taql which does not give a non-zero return value but instead writes "Error" in the output
        if "Error" in stderr:
            terminal_print("FAILED to run", command)
            terminal_print("stderr is", stderr)
            raise Exception(command)

    if retval!= 0:
        terminal_print("FAILED to run", command)
        terminal_print("return value is", retval)
        terminal_print("stderr is", stderr)
        #print("stdout is", stdout)
        raise Exception(command)
    return retval


_RUN_LOCK_FILE = ".facetselfcal.lock"


class _RunDirectoryBusyError(RuntimeError):
    pass


@contextmanager
def _run_directory_lock(run_directory):
    """Hold an exclusive, process-released lock for a run directory."""
    misc_directory = Path(run_directory) / "misc"
    misc_directory.mkdir(parents=True, exist_ok=True)
    lock_path = misc_directory / _RUN_LOCK_FILE

    with lock_path.open("a", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(
                lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError as exc:
            raise _RunDirectoryBusyError(
                "Another facetselfcal run is already active in {}.".format(
                    Path(run_directory).resolve()
                )
            ) from exc
        yield


@contextmanager
def resource_phase(phase):
    """Mark a block as a resource-monitor phase (a row of bars in the resource chart).

    Phases nest: the enclosing phase is resumed when the block ends.
    """
    monitor = get_resource_monitor()
    if monitor is None:
        yield
        return
    previous_phase = monitor.set_phase(phase)
    try:
        yield
    finally:
        monitor.set_phase(previous_phase)


@contextmanager
def resource_step(text):
    """Name the work of a block for the live status text and the hover label of the phase bar.

    External commands started with ``run`` are named automatically; use this for longer
    in-process work, e.g. ``with resource_step("PyBDSF on error map 1/3"):``.
    """
    monitor = get_resource_monitor()
    token = monitor.push_step(text) if monitor is not None else None
    try:
        yield
    finally:
        if token is not None:
            monitor.pop_step(token)


def set_resource_phase(phase):
    """Set the current resource-monitor phase (None: no phase); returns the previous one.

    For long stretches of the workflow that are not a single function, e.g. the setup before
    the first cycle. Phases set by ``resource_phase`` or ``_track_resource_phase`` inside such a
    stretch resume it when they end.
    """
    monitor = get_resource_monitor()
    return None if monitor is None else monitor.set_phase(phase)


def _track_resource_step(text):
    """Name a workflow function's execution as a step (see ``resource_step``)."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with resource_step(text):
                return function(*args, **kwargs)

        return wrapped

    return decorate


def _track_resource_phase(phase):
    """Mark a workflow function's execution as a resource-monitor phase."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with resource_phase(phase):
                return function(*args, **kwargs)

        return wrapped

    return decorate


@_track_resource_phase("predict")
def _run_predict_command(command):
    return run(command)


_SLURM_CPU_WARNING_SHOWN = False


def allocated_cpu_count():
    """
    Return the number of CPU cores this process may use.

    ``multiprocessing.cpu_count()`` and ``os.cpu_count()`` return all cores of the
    node. In a Slurm job, or under ``taskset``, fewer cores are allocated, and
    starting a thread per node core then oversubscribes the allocation. This
    function takes the smallest of the CPU affinity of the process and
    ``SLURM_CPUS_PER_TASK`` (if set), and falls back to ``os.cpu_count()``.

    Returns
    -------
    int
        Number of usable CPU cores, at least 1.
    """
    global _SLURM_CPU_WARNING_SHOWN
    limits = []
    try:
        available = len(os.sched_getaffinity(0))
        if available > 0:
            limits.append(available)
    except (AttributeError, OSError):  # sched_getaffinity is not available on macOS
        pass
    requested = os.environ.get('SLURM_CPUS_PER_TASK', '').strip()
    if requested:
        try:
            requested = int(requested)
            if requested < 1:
                raise ValueError
            limits.append(requested)
        except ValueError:
            if not _SLURM_CPU_WARNING_SHOWN:
                logger.warning('Ignoring invalid SLURM_CPUS_PER_TASK=%s', requested)
                _SLURM_CPU_WARNING_SHOWN = True
    return min(limits) if limits else (os.cpu_count() or 1)


def _format_machine_bytes(byte_count):
    if byte_count is None:
        return "unavailable"
    return "{:.1f} GiB".format(byte_count / (1024 ** 3))


def _log_machine_info():
    try:
        hostname = socket.gethostname()
    except OSError:
        hostname = "unavailable"
    logger.info("Run host: %s", hostname)
    logger.info("Operating system: %s", platform.platform())
    container = os.environ.get("APPTAINER_CONTAINER", "").strip()
    if container:
        # Equivalent of `readlink -f "$APPTAINER_CONTAINER"`.
        logger.info("Container image: %s", os.path.realpath(container))

    logical_cpus = os.cpu_count()
    try:
        available_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available_cpus = None
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK", "").strip()
    logger.info(
        "CPU count: %s logical; %s available to process%s; %s used for threads",
        logical_cpus,
        available_cpus if available_cpus is not None else "unavailable",
        "; SLURM_CPUS_PER_TASK=" + slurm_cpus if slurm_cpus else "",
        allocated_cpu_count(),
    )

    ram_total = None
    ram_available = None
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and total_pages > 0:
            ram_total = page_size * total_pages
    except (AttributeError, OSError, ValueError):
        pass
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        if page_size > 0 and available_pages >= 0:
            ram_available = page_size * available_pages
    except (AttributeError, OSError, ValueError):
        pass
    logger.info(
        "RAM: %s total; %s available",
        _format_machine_bytes(ram_total),
        _format_machine_bytes(ram_available),
    )
    try:  # memory for this run: job limits (cgroup, SLURM, ulimit) and the node's MemAvailable
        from submods.wsclean_memory import available_memory
        job_available, _, limiting = available_memory()
        logger.info("Memory available to this run: %s (limited by %s)",
                    _format_machine_bytes(job_available), limiting)
    except Exception:  # logging only
        pass

    run_directory = Path.cwd()
    try:
        disk_usage = shutil.disk_usage(run_directory)
    except OSError:
        logger.info("Disk at run directory %s: unavailable", run_directory)
    else:
        logger.info(
            "Disk at run directory %s: %s free of %s total",
            run_directory,
            _format_machine_bytes(disk_usage.free),
            _format_machine_bytes(disk_usage.total),
        )


def print_title(version):
    """
    Print the facetselfcal program title and version.

    Parameters
    ----------
    version : str
        Version string to display.

    Returns
    -------
    None
        The title is printed to standard output.
    """
    title = r"""
               _______    ___       ______  _______ .___________.
              |   ____|  /   \     /      ||   ____||           |
              |  |__    /  ^  \   |  ,----'|  |__   `---|  |----`
              |   __|  /  /_\  \  |  |     |   __|      |  |
              |  |    /  _____  \ |  `----.|  |____     |  |
              |__|   /__/     \__\ \______||_______|    |  |

         _______. _______  __       _______   ______      ___       __
        /       ||   ____||  |     |   ____| /      |    /   \     |  |
       |   (----`|  |__   |  |     |  |__   |  ,----'   /  ^  \    |  |
        \   \    |   __|  |  |     |   __|  |  |       /  /_\  \   |  |
    .----)   |   |  |____ |  `----.|  |     |  `----. /  _____  \  |  `----.
    |_______/    |_______||_______||__|      \______|/__/     \__\ |_______|


                                          Reinout van Weeren

                                 Reference: van Weeren et al.
                                      A&A, 651, A115 (2021)

                                  Facet-based self-calibration
                                             Version {version}

                                     Starting facetselfcal...
          """.format(version=version)

    lines = title.splitlines()
    artwork_line = max(
        (line for line in lines if line.strip() and line.strip()[0] in "_|/\\."),
        key=lambda line: len(line.strip()),
    )
    artwork_start = len(artwork_line) - len(artwork_line.lstrip())
    artwork_end = len(artwork_line.rstrip()) - 1
    artwork_center = (artwork_start + artwork_end) / 2
    centered_captions = {
        "Reinout van Weeren",
        "Reference: van Weeren et al.",
        "A&A, 651, A115 (2021)",
        "Facet-based self-calibration",
        f"Version {version}",
        "Starting facetselfcal...",
    }
    for index, line in enumerate(lines):
        caption = line.strip()
        if caption in centered_captions:
            padding = round(artwork_center - (len(caption) - 1) / 2)
            lines[index] = " " * padding + caption
    print("\n".join(lines))

    logger.info("VERSION: %s", version)
    return


def which(file_name):
    """
    Find an executable on ``PATH``.

    Parameters
    ----------
    file_name : str
        Executable filename to search for.

    Returns
    -------
    str or None
        Full executable path, or ``None`` when not found.
    """
    for path in os.environ["PATH"].split(os.pathsep):
        full_path = os.path.join(path, file_name)
        if os.path.exists(full_path) and os.access(full_path, os.X_OK):
            return full_path
    return None


def _with_run_directory_lock(run_function, check_arguments=None):
    """Prevent simultaneous workflows from sharing one working directory.

    Parameters
    ----------
    run_function : callable
        The workflow.
    check_arguments : callable or None, optional
        Called without arguments before the lock is taken, normally the command-line parser: a
        command line it refuses (or -h) exits before misc/ and the lock file are made in the
        working directory.
    """
    @wraps(run_function)
    def wrapped(*run_args, **run_kwargs):
        if any(argument in ("-h", "--help") for argument in sys.argv[1:]):
            return run_function(*run_args, **run_kwargs)
        if check_arguments is not None:
            check_arguments()

        try:
            with _run_directory_lock(Path.cwd()):
                return run_function(*run_args, **run_kwargs)
        except _RunDirectoryBusyError as exc:
            terminal_print(str(exc))
            raise SystemExit(1) from None

    return wrapped
