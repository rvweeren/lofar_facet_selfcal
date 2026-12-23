"""
Stopping and restarting a facetselfcal run.

- misc/stop: a request to change the number of self-calibration cycles while the run is going.
  The file holds a number N, which means the same as --stop=N, or nothing, which means "stop
  after the current cycle". It is read at the end of every cycle, in the run directory and in the
  --html-mirror directory, and renamed to misc/stop.cycleNNN.done (or .rejected) once handled.
- misc/restart_state.json: values a restart uses when the command line and the config file do
  not give them (now the effective --stop, which facetselfcal can change during a run).
- misc/restart_command.txt: after every cycle, the command that continues the run with --start
  at the next cycle. facetselfcal never reads it; it is a suggestion for the user.
- misc/update_settings: a request to change settings while the run is going ("key = value" lines,
  as in the config file). It is read at the end of every cycle (same places as misc/stop) and
  checked as at a start. A valid update is written, together with the settings of the config file
  in use, to misc/config_cycleNNN.txt, and the run continues with the next cycle in a new process
  that uses that config file (see facetselfcal/supervisor.py).

See submods/documentation/run_control.md.
"""

import argparse
import ast
import configparser
import datetime
import json
import os
import re
import shlex
import shutil
import tempfile
from pathlib import Path

STOP_REQUEST = Path('misc') / 'stop'
UPDATE_SETTINGS = Path('misc') / 'update_settings'
RESTART_STATE = Path('misc') / 'restart_state.json'
RESTART_COMMAND = Path('misc') / 'restart_command.txt'
RESTART_NEXT = Path('misc') / 'restart_next.json'  # read by facetselfcal/supervisor.py

# Settings that a settings update cannot change, with the reason. The data preparation of the first
# start (selection, averaging, splitting, phase-up, flagging, the backup copy) and the image name
# also fix the names of the data and images that later cycles use.
_FIRST_START = 'acts only when the run starts with cycle 0 (data preparation)'
FIXED_SETTINGS = {
    'ms': 'the data of a run cannot change',
    'start': 'set by facetselfcal for the next cycle',
    'stop': 'use misc/stop to change the number of cycles',
    'configpath': 'set by facetselfcal to the new config file',
    'imagename': 'later cycles read the images of earlier cycles by this name',
    'DDE': 'the run mode cannot change during a run',
    'bandpass': 'the run mode cannot change during a run',
    'meerkatcal': 'the run mode cannot change during a run',
    'vlacal': 'the run mode cannot change during a run',
    'gmrtcal': 'the run mode cannot change during a run',
    'stack': 'fixes how the data are combined (first start)',
    'avgfreqstep': _FIRST_START,
    'avgtimestep': _FIRST_START,
    'msinnchan': _FIRST_START,
    'msinstartchan': _FIRST_START,
    'msinntimes': _FIRST_START,
    'msinstarttimeslot': _FIRST_START,
    'removeinternational': _FIRST_START,
    'removemostlyflaggedstations': _FIRST_START,
    'phaseshiftbox': _FIRST_START,
    'flag_antenna_list': _FIRST_START,
    'phaseupstations': _FIRST_START,
    'split_fieldname': _FIRST_START,
    'timesplitbefore': _FIRST_START,
    'remove_flagged_from_startend': _FIRST_START,
    'skipbackup': _FIRST_START,
    'tmpdir': 'the working MSs are copied to it at the first start',
    'aoflagger': _FIRST_START,
    'aoflaggerbeforeavg': _FIRST_START,
    'aoflagger_strategy': _FIRST_START,
    'weightspectrum_clipvalue': _FIRST_START,
    'data_clipvalue': _FIRST_START,
    'flagtimesmeared': _FIRST_START,
    'fitsmask_start': _FIRST_START,
    'startfromcorrecteddata': _FIRST_START,
    'groupms_h5facetspeedup': _FIRST_START,
    'dysco': 'the storage of the data columns is set up at the first start',
    'metadata_compression': 'the storage of the data is set up at the first start',
}


def _mirror_belongs_to_run(mirror, run_directory):
    """True when the --html-mirror marker names this run (run ID), see report_mirror."""
    try:
        from facetselfcal.report_mirror import MIRROR_MARKER, run_id
    except ImportError:  # pragma: no cover - standalone use
        return False
    try:
        marker = json.loads((Path(mirror) / MIRROR_MARKER).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return isinstance(marker, dict) and marker.get('run_id') == run_id(run_directory)


def request_files(run_directory, mirror=None, name=STOP_REQUEST):
    """
    Existing requests misc/<name>: in the run directory, and in the --html-mirror directory when
    that mirror belongs to this run. Ordered by modification time, oldest first.
    """
    candidates = [Path(run_directory) / name]
    if mirror:
        candidates.append(Path(mirror) / name)
    found = []
    for index, path in enumerate(candidates):
        if not path.is_file():
            continue
        if index > 0 and not _mirror_belongs_to_run(mirror, run_directory):
            continue
        try:
            found.append((path.stat().st_mtime, index, path))
        except FileNotFoundError:
            continue
    return [path for _, _, path in sorted(found)]


def stop_request_files(run_directory, mirror=None):
    """Existing stop requests (misc/stop), see request_files."""
    return request_files(run_directory, mirror, STOP_REQUEST)


def parse_stop_request(text):
    """
    The number of cycles a stop request asks for: an int N >= 1 (as --stop=N), or None for an
    empty file (stop after the current cycle). Lines starting with # are ignored.

    Raises
    ------
    ValueError
        When the file holds anything else.
    """
    lines = [line.strip() for line in text.splitlines()]
    values = [line for line in lines if line and not line.startswith('#')]
    if not values:
        return None
    if len(values) > 1:
        raise ValueError('more than one value ({})'.format(', '.join(values)))
    value = values[0]
    if value.lower().startswith('stop') and '=' in value:  # also accept "stop = 14"
        value = value.split('=', 1)[1].strip()
    try:
        number = int(value)
    except ValueError:
        raise ValueError('not a whole number: {!r}'.format(value)) from None
    if number < 1:
        raise ValueError('the number of cycles must be at least 1, not {}'.format(number))
    return number


def _rename_handled(path, cycle, suffix, run_directory=None):
    """
    Rename a handled request to <name>.cycleNNN.<suffix>; return the new path or None. A request
    from the --html-mirror directory is also recorded in the run directory, as
    misc/<name>.cycleNNN.mirror.<suffix>, so that the record stays with the run.
    """
    target = path.with_name('{}.cycle{:03d}.{}'.format(path.name, cycle, suffix))
    try:
        os.replace(path, target)
    except OSError:
        return None
    if run_directory is not None:
        misc = Path(run_directory) / 'misc'
        try:
            from_mirror = target.parent.resolve() != misc.resolve()
        except OSError:
            from_mirror = False
        if from_mirror:
            try:
                shutil.copyfile(target, misc / '{}.cycle{:03d}.mirror.{}'.format(path.name, cycle, suffix))
            except OSError:
                pass
    return target


def apply_stop_request(run_directory, cycle, stop, mirror=None):
    """
    Read the stop requests at the end of a cycle and decide the new number of cycles.

    Parameters
    ----------
    run_directory : str or pathlib.Path
        The run directory.
    cycle : int
        The cycle that has just finished.
    stop : int
        The current number of cycles (--stop).
    mirror : str or None
        The --html-mirror directory, if any.

    Returns
    -------
    tuple
        (new stop or None when no valid request was found, list of (level, message)). The new
        stop is at least cycle + 1: a request for fewer cycles stops the run after this cycle.
        When several requests are found, the newest valid one is used. Every request found is
        renamed to misc/stop.cycleNNN.done, or .rejected when it cannot be read.
    """
    new_stop = None
    messages = []
    for path in stop_request_files(run_directory, mirror):
        try:
            requested = parse_stop_request(path.read_text(encoding='utf-8', errors='replace'))
        except (OSError, ValueError) as exc:
            renamed = _rename_handled(path, cycle, 'rejected', run_directory)
            messages.append(('warning', 'Stop request {} ignored ({}){}'.format(
                path, exc, '; renamed to {}'.format(renamed.name) if renamed else '')))
            continue
        if requested is None:
            new_stop = cycle + 1
            what = 'stop after cycle {}'.format(cycle)
        else:
            new_stop = max(requested, cycle + 1)
            what = '--stop {}'.format(requested)
            if requested < cycle + 1:
                what += ' (cycle {} has already finished: stop after it)'.format(requested - 1)
        renamed = _rename_handled(path, cycle, 'done', run_directory)
        if renamed is None:
            messages.append(('warning', 'Could not rename the stop request {}; remove it, or it is '
                                        'applied again at the end of the next cycle'.format(path)))
        messages.append(('info', 'Stop request {} at the end of cycle {}: {}; --stop {} -> {}'.format(
            path, cycle, what, stop, new_stop)))
    return new_stop, messages


def _write_atomic(path, text):
    """Write text to path through a temporary file in the same directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + '-', suffix='.tmp')
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_restart_state(run_directory):
    """The stored restart values (a dict; empty when there are none or the file is unreadable)."""
    try:
        state = json.loads((Path(run_directory) / RESTART_STATE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def save_restart_state(run_directory, **values):
    """Update the stored restart values (atomic write)."""
    state = load_restart_state(run_directory)
    state.update(values)
    state['updated'] = _utc_now()
    _write_atomic(Path(run_directory) / RESTART_STATE, json.dumps(state, indent=1))


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')


def fill_stop_from_restart_state(args, run_directory):
    """
    On a restart (--start > 0) without --stop on the command line or in the config file, take the
    stored effective --stop of the earlier run. Returns a message for the log, or None.
    """
    if args.get('start', 0) <= 0 or args.get('stop') is not None:
        return None
    stored = load_restart_state(run_directory).get('stop')
    if not isinstance(stored, int) or stored < 1:
        return None
    args['stop'] = stored
    return ('--stop not given: using --stop {} of the earlier run ({}); give --stop to change '
            'it'.format(stored, RESTART_STATE))


def raw_config_values(text):
    """
    The keys and raw (text) values of config-file text ("key = value" lines, # comments).

    Raises
    ------
    configparser.Error
        When the text cannot be read (for example a key given twice, or a line without "=").
    """
    parser = configparser.ConfigParser()
    parser.optionxform = str  # keep upper case in the keys
    parser.read_string('[DEFAULT]\n' + text)
    return dict(parser['DEFAULT'].items())


def config_value(raw):
    """
    The value of a raw config-file value, as facetselfcal reads it: an existing path stays text,
    true/false are the booleans, anything else is a Python literal (numbers, True/False/None,
    lists, quoted text).

    Raises
    ------
    ValueError
        When the value is not a Python literal (for example text without quotes).
    """
    if os.path.exists(os.path.expanduser(raw)):
        return raw
    if raw.strip() in ('true', 'false'):  # lower case, as in other config formats
        return raw.strip() == 'true'
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        raise ValueError('cannot read {!r}: give a number, True/False/None, a list, or text in '
                         'quotes'.format(raw)) from None


def config_values(configpath):
    """The keys and raw values of a facetselfcal config file ({} when it does not exist)."""
    if not configpath or not os.path.isfile(configpath):
        return {}
    try:
        with open(configpath) as stream:
            return raw_config_values(stream.read())
    except (OSError, configparser.Error):
        return {}


def _without_option(argv, option):
    """argv without the exact forms '--option value' and '--option=value'."""
    result = []
    skip = False
    for token in argv:
        if skip:
            skip = False
            continue
        if token == option:
            skip = True
            continue
        if token.startswith(option + '='):
            continue
        result.append(token)
    return result


_SAFE_SHELL_WORD = re.compile(r"[\w@%+=:,./-]+")


def readable_shell_join(argv):
    """
    Join argv into a readable shell command that shlex.split turns back into argv.

    Arguments are quoted as a user would type them: values with brackets or quotes, such as
    --solint-list=['2min','10min'], are wrapped in double quotes (--solint-list="['2min','10min']")
    rather than shlex.join's nested single quotes. Values with characters that are special inside
    double quotes (", $, `, \\, !) are quoted with shlex.quote.
    """
    def quote(value):
        if value and _SAFE_SHELL_WORD.fullmatch(value):
            return value
        if not re.search(r'["$`\\!]', value):
            return '"{}"'.format(value)
        return shlex.quote(value)

    words = []
    for arg in argv:
        option, separator, value = arg.partition("=")
        if separator and option.startswith("-") and _SAFE_SHELL_WORD.fullmatch(option):
            words.append(option + "=" + quote(value))
        else:
            words.append(quote(arg))
    return " ".join(words)


def restart_command(argv, next_cycle, stop, run_directory, configpath=None):
    """
    The text of misc/restart_command.txt: comments and the command that continues the run at
    next_cycle with the effective stop.

    The original options are kept. --start and --stop are removed in their exact forms and given
    again at the end, where they win over any earlier (also abbreviated) form. The config file
    overrides the command line, so a start or stop in it is pointed out.
    """
    program = argv[0]
    if program.endswith('.py'):
        command = ['python', os.path.abspath(program)]
    else:
        command = [program]
    options = _without_option(_without_option(list(argv[1:]), '--start'), '--stop')
    command += options + ['--start={}'.format(next_cycle), '--stop={}'.format(stop)]

    lines = ['# Command that continues this run with cycle {} (written by facetselfcal after every '
             'cycle).'.format(next_cycle),
             '# facetselfcal does not read this file: run it as it is, change it, or use your own command.',
             '# Run it in the run directory: {}'.format(Path(run_directory).resolve())]
    if next_cycle >= stop:
        lines.append('# The run has done all {} cycles: raise --stop to run more.'.format(stop))
    config = config_values(configpath)
    if config:
        lines.append('# The config file {} overrides the command line; change settings that are in it '
                     'there. It sets:'.format(configpath))
        lines += ['#   {} = {}'.format(key, ' '.join(value.split())) for key, value in config.items()
                  if key not in ('start', 'stop')]
        for key in ('start', 'stop'):
            if key in config:
                lines.append('# NOTE: the config file sets {} = {}, which overrides --{} '
                             'below.'.format(key, config[key], key))
    lines.append(readable_shell_join(command))
    return '\n'.join(lines) + '\n'


def write_restart_command(run_directory, argv, next_cycle, stop, configpath=None):
    """Write misc/restart_command.txt (atomic); returns its path."""
    path = Path(run_directory) / RESTART_COMMAND
    _write_atomic(path, restart_command(argv, next_cycle, stop, run_directory, configpath=configpath))
    return path


# ---------------------------------------------------------------------------------------------
# Settings updates during a run (misc/update_settings)
# ---------------------------------------------------------------------------------------------

def parse_settings_update(text):
    """
    The settings of an update request: {key: (raw text, value)}, read as the config file is.

    Raises
    ------
    ValueError
        When the text cannot be read or holds no settings.
    """
    try:
        raw = raw_config_values(text)
    except configparser.Error as exc:
        raise ValueError(' '.join(str(exc).split())) from None
    if not raw:
        raise ValueError('no settings ("key = value" lines) found')
    settings = {}
    for key, raw_value in raw.items():
        try:
            settings[key] = (raw_value, config_value(raw_value))
        except ValueError as exc:
            raise ValueError('{}: {}'.format(key, exc)) from None
    return settings


def _is_bool_action(action):
    return isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction,
                               argparse.BooleanOptionalAction))


def _type_error(action, raw, value):
    """Why a value does not fit the type of an option, or None when it fits."""
    kind = action.type
    if kind is None:
        return None
    if kind is str:
        return None if isinstance(value, str) else 'needs text (in quotes)'
    if kind in (int, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 'needs a number'
        if kind is int and not isinstance(value, int):
            return 'needs a whole number'
        return None
    try:  # the custom types of the parser read the text form of the value
        kind(value if isinstance(value, str) else raw)
    except (argparse.ArgumentTypeError, TypeError, ValueError, SyntaxError) as exc:
        return 'not a valid value ({})'.format(exc)
    return None


def flag_values(parser_actions):
    """
    The values a config file may give each flag option: {dest: set of True/False}. An option
    with only an on-switch (such as --docircular) can only be set to True, one with only an
    off-switch only to False; with both (such as --multiscale and --multiscale-off, or
    --auto-niter and --no-auto-niter) both are allowed.

    Parameters
    ----------
    parser_actions : iterable of argparse.Action
        All actions of the parser (several can share a dest).
    """
    values = {}
    for action in parser_actions:
        if isinstance(action, argparse.BooleanOptionalAction):
            values.setdefault(action.dest, set()).update((True, False))
        elif isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            values.setdefault(action.dest, set()).add(action.const)
    return values


def flag_value(value):
    """A flag value as read from a config file: quoted 'True'/'False' (any case) count as the
    booleans, so that "False" in quotes cannot switch an option on."""
    if isinstance(value, str) and value.strip().lower() in ('true', 'false'):
        return value.strip().lower() == 'true'
    return value


def setting_error(key, raw, value, actions, flags=None):
    """
    Why a setting cannot be changed during a run or does not fit its option, or None.

    Parameters
    ----------
    key : str
        The option name as in the config file (the argparse dest).
    raw, value
        The raw text and the value read from it.
    actions : dict
        argparse actions by dest.
    flags : dict, optional
        flag_values of the parser (needed for options with an on- and an off-switch).
    """
    if key not in actions:
        return 'not a facetselfcal option'
    if key in FIXED_SETTINGS:
        return 'cannot be changed during a run: ' + FIXED_SETTINGS[key]
    return option_value_error(key, raw, value, actions[key], flags)


def option_value_error(key, raw, value, action, flags=None):
    """
    Why a config-file value does not fit its option, or None.

    A flag option (one given without a value on the command line, such as --docircular) needs
    True or False (quoted text counts as the boolean). An option with only an on-switch can only
    be set to True in a config file, one with only an off-switch only to False: the other value
    is what the option is without the switch, so the line is removed instead.

    Parameters
    ----------
    key : str
        The option name (the argparse dest).
    raw, value
        The raw text and the value read from it.
    action : argparse.Action
        The option.
    flags : dict, optional
        flag_values of the parser; without it the allowed values follow from action alone.
    """
    if _is_bool_action(action):
        allowed = (flags or {}).get(key) or flag_values([action])[key]
        value = flag_value(value)
        if not isinstance(value, bool):
            return 'needs True or False'
        if value not in allowed:
            return ('can only be set to {0} in a config file (the option is {1} without it): remove the '
                    'line to leave it {1}'.format(not value, 'off' if value is False else 'on'))
        return None
    if value is None:
        return None if action.default is None else 'None is not allowed'
    elements = value if (action.nargs in ('+', '*') and isinstance(value, list)) else [value]
    for element in elements:
        reason = _type_error(action, raw if len(elements) == 1 else repr(element), element)
        if reason:
            return reason
        if action.choices is not None and element not in action.choices:
            return 'must be one of {}'.format(', '.join(repr(choice) for choice in action.choices))
    return None


def settings_config_text(configpath, settings, cycle, sources):
    """
    The text of misc/config_cycleNNN.txt: the settings of the config file in use (without start and
    stop, which the new process gets on its command line) with the updated settings.

    Parameters
    ----------
    configpath : str or None
        The config file in use (may not exist).
    settings : dict
        {key: (raw text, value)} of the update.
    cycle : int
        The cycle at whose end the update is applied.
    sources : list
        The request files the update came from.
    """
    values = {key: raw for key, raw in config_values(configpath).items() if key not in ('start', 'stop')}
    for key, (raw, _) in settings.items():
        values[key] = raw
    lines = ['# Config file written by facetselfcal at the end of cycle {} ({})'.format(cycle, _utc_now()),
             '# from {}'.format(configpath if config_values(configpath) else '(no config file)'),
             '# with the settings update {}.'.format(', '.join(str(path) for path in sources)),
             '# The run continues with this file (--configpath). start and stop are given on the',
             '# command line.']
    lines += ['{} = {}'.format(key, raw) for key, raw in values.items()]
    return '\n'.join(lines) + '\n'


def settings_config_path(cycle):
    """misc/config_cycleNNN.txt for an update applied at the end of cycle."""
    return Path('misc') / 'config_cycle{:03d}.txt'.format(cycle)


def continue_options(options, next_cycle, stop, configpath):
    """
    The options of the process that continues the run: the original options without the exact
    forms of --start, --stop and --configpath, which are given again at the end (where they also
    win over abbreviated forms).
    """
    kept = list(options)
    for option in ('--start', '--stop', '--configpath'):
        kept = _without_option(kept, option)
    return kept + ['--configpath={}'.format(configpath), '--start={}'.format(next_cycle),
                   '--stop={}'.format(stop)]


def write_restart_next(run_directory, options, next_cycle, configpath, pid=None):
    """Write misc/restart_next.json, read by the facetselfcal parent process."""
    spec = {'options': list(options), 'cycle': next_cycle, 'config': str(configpath),
            'pid': os.getpid() if pid is None else pid, 'written': _utc_now()}
    path = Path(run_directory) / RESTART_NEXT
    _write_atomic(path, json.dumps(spec, indent=1))
    return path


def rename_handled(path, cycle, suffix, run_directory=None):
    """Rename a handled request to <name>.cycleNNN.<suffix> (see _rename_handled)."""
    return _rename_handled(path, cycle, suffix, run_directory)
