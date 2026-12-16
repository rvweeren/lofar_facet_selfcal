import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

START_MARKER = 'FACETSELFCAL_DP3_STEP_START '


def is_ms(path):
    return path.is_dir() and (path / 'table.dat').is_file()


def tree_digest(path):
    """sha256 over the relative names and contents of all files below path."""
    digest = hashlib.sha256()
    for file in sorted(p for p in Path(path).rglob('*') if p.is_file()):
        digest.update(str(file.relative_to(path)).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def find_ms(root):
    """The MSs below root (not descending into an MS)."""
    found = []
    for directory, subdirs, _ in os.walk(root):
        for name in list(subdirs):
            path = Path(directory) / name
            if is_ms(path):
                found.append(path)
                subdirs.remove(name)
    return found


def executed_wsclean_commands(logfile):
    commands = []
    for line in Path(logfile).read_text(errors='replace').splitlines():
        if START_MARKER in line:
            command = json.loads(line.split(START_MARKER, 1)[1])['command']
            if re.match(r'\s*\S*wsclean\s', command):
                commands.append(command)
    return commands


def check(run_dir, tmpdir, input_ms, digest_file):
    errors = []
    run_dir, tmpdir, input_ms = Path(run_dir), Path(tmpdir).resolve(), Path(input_ms)

    if tree_digest(input_ms) != Path(digest_file).read_text().strip():
        errors.append('the input MS was changed: ' + str(input_ms))

    in_run_dir = [p for p in find_ms(run_dir) if '.extracted' not in p.name]
    if in_run_dir:
        errors.append('working MSs in the run directory: ' + ', '.join(map(str, in_run_dir)))

    in_tmpdir = find_ms(tmpdir)
    # the working copy: <ms>.copy made by the backup step, or a full copy <ms> when it was needed
    copies = [name for name in (input_ms.name, input_ms.name + '.copy') if str(tmpdir / name) in map(str, in_tmpdir)]
    if not copies:
        errors.append('no copy of ' + input_ms.name + ' in --tmpdir, found: ' + ', '.join(map(str, in_tmpdir)))
    if len(copies) == 2:
        errors.append('both a full copy and the backup copy of ' + input_ms.name + ' in --tmpdir')

    commands = executed_wsclean_commands(run_dir / 'logs' / 'selfcal.log')
    if not commands:
        errors.append('no WSClean commands found in logs/selfcal.log')
    for command in commands:
        if not re.search(r'-temp-dir\s+\'?' + re.escape(str(tmpdir)) + r'\b', command):
            errors.append('WSClean run without -temp-dir ' + str(tmpdir) + ': ' + command[:200])
        for token in command.split():
            path = (run_dir / token).resolve()
            if is_ms(path) and tmpdir not in path.parents and '.extracted' not in path.name:
                errors.append('WSClean used an MS outside --tmpdir: ' + token)

    print('checked', len(commands), 'WSClean runs and', len(in_tmpdir), 'MSs in --tmpdir')
    return errors


def main():
    parser = argparse.ArgumentParser(description='Check a facetselfcal run with --tmpdir.')
    sub = parser.add_subparsers(dest='mode', required=True)
    digest = sub.add_parser('digest', help='Write the checksum of the input MS.')
    digest.add_argument('ms', help='Input MS.')
    digest.add_argument('output', help='File for the checksum.')
    verify = sub.add_parser('check', help='Check the run.')
    verify.add_argument('run_dir', help='Run directory.')
    verify.add_argument('tmpdir', help='The --tmpdir of the run.')
    verify.add_argument('ms', help='Input MS.')
    verify.add_argument('digest', help='Checksum file from digest.')
    args = parser.parse_args()

    if args.mode == 'digest':
        Path(args.output).write_text(tree_digest(args.ms) + '\n')
        return
    errors = check(args.run_dir, args.tmpdir, args.ms, args.digest)
    for error in errors:
        print('ERROR:', error)
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
