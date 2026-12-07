"""
The facetselfcal command: a small parent process that runs facetselfcal in a child process.

A settings update during a run (misc/update_settings, see submods/run_control.py) is applied by
continuing the run with the next cycle in a new process, so that every value derived from the
settings is set up again exactly as at a start. The child checks the update at the end of a
cycle, writes misc/restart_next.json with the options of the new process and exits with
RESTART_EXIT_CODE. This parent then starts the next child in the same run directory. Any other
exit ends the parent with the exit code of the child.

This module imports only the standard library, so the parent stays small.

Signals: SIGTERM, SIGHUP, SIGUSR1 and SIGUSR2 are passed on to the child. SIGINT (Ctrl-C) is not:
the child receives it from the terminal, as it is in the same process group.
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

RESTART_EXIT_CODE = 75  # EX_TEMPFAIL: "try again"
RESTART_NEXT = Path('misc') / 'restart_next.json'
SUPERVISOR_ENV = 'FACETSELFCAL_SUPERVISOR_PID'
_FORWARDED_SIGNALS = ('SIGTERM', 'SIGHUP', 'SIGUSR1', 'SIGUSR2')


def is_supervised():
    """
    True in a child started by the facetselfcal parent process. A facetselfcal that this child
    starts itself (for example the phase-calibrator runs of --meerkatcal) has another parent and
    supervises its own child.
    """
    return os.environ.get(SUPERVISOR_ENV) == str(os.getppid())


def read_restart_next(run_directory, child_pid):
    """
    The options for the next child from misc/restart_next.json, or None when the file is missing,
    unreadable or not written by the child that just exited. The file is removed after reading.
    """
    path = Path(run_directory) / RESTART_NEXT
    try:
        spec = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    try:
        path.unlink()
    except OSError:
        pass
    if not isinstance(spec, dict) or spec.get('pid') != child_pid:
        return None
    options = spec.get('options')
    if not isinstance(options, list) or not all(isinstance(item, str) for item in options):
        return None
    return spec


def _exit_code(returncode):
    """Exit code of the parent for a child return code (128 + N for a child killed by signal N)."""
    return 128 - returncode if returncode < 0 else returncode


def supervise(program, options, run_directory=None, python=None):
    """
    Run facetselfcal as a child process, and again with the options it gives when it exits with
    RESTART_EXIT_CODE. Returns the exit code of the last child.

    Parameters
    ----------
    program : str
        The facetselfcal script (facetselfcal.py or the installed facetselfcal command).
    options : list of str
        The command-line options of the first child.
    run_directory : str, optional
        The run directory (default: the current directory).
    python : str, optional
        The Python interpreter (default: the one running this parent).
    """
    run_directory = os.path.abspath(run_directory or os.getcwd())
    python = python or sys.executable
    state = {'child': None, 'terminating': False}

    def forward(signum, frame):
        if signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            state['terminating'] = True  # no restart after this, also when it races with one
        child = state['child']
        if child is not None and child.poll() is None and signum != signal.SIGINT:
            try:
                child.send_signal(signum)
            except ProcessLookupError:
                pass

    previous = {}
    for name in _FORWARDED_SIGNALS + ('SIGINT',):
        signum = getattr(signal, name, None)
        if signum is not None:
            previous[signum] = signal.signal(signum, forward)
    try:
        while True:
            env = dict(os.environ, **{SUPERVISOR_ENV: str(os.getpid())})
            child = subprocess.Popen([python, program] + list(options), cwd=run_directory, env=env)
            state['child'] = child
            while True:
                try:
                    returncode = child.wait()
                    break
                except KeyboardInterrupt:  # pragma: no cover - SIGINT is handled by forward()
                    continue
            if returncode != RESTART_EXIT_CODE or state['terminating']:
                return _exit_code(returncode)
            spec = read_restart_next(run_directory, child.pid)
            if spec is None:
                print('[facetselfcal] The run asked to continue in a new process, but {} is missing '
                      'or invalid: stopping.'.format(RESTART_NEXT), flush=True)
                return _exit_code(returncode)
            options = spec['options']
            print('[facetselfcal] Continuing the run with cycle {} in a new process, with the '
                  'changed settings ({}).'.format(spec.get('cycle'), spec.get('config')), flush=True)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main():
    """Entry point of the facetselfcal command: supervise, or run facetselfcal in the child."""
    if is_supervised():
        from facetselfcal.main import main as run_facetselfcal
        return run_facetselfcal()
    sys.exit(supervise(os.path.abspath(sys.argv[0]), sys.argv[1:]))
