import os
import stat
import tempfile
import unittest
from pathlib import Path

from submods import runtime_utils
from submods.ms_fixes import changes_ms_in_place
from submods.ms_operations import copy_mslist_to_tmpdir
from submods.runtime_utils import _add_wsclean_temp_dir, in_tmpdir, run, set_tmpdir, work_path


def make_fake_ms(path):
    """A directory that looks like a Measurement Set, with a file in a subtable."""
    (path / 'ANTENNA').mkdir(parents=True)
    (path / 'table.dat').write_text('main')
    (path / 'ANTENNA' / 'table.dat').write_text('antenna')
    return path


class TmpdirTestCase(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary_directory.name)
        self.tmpdir = self.base / 'scratch dir'
        self.tmpdir.mkdir()
        set_tmpdir(str(self.tmpdir))

    def tearDown(self):
        set_tmpdir(None)
        self.temporary_directory.cleanup()


class PathHelperTests(TmpdirTestCase):
    def test_work_path(self):
        self.assertEqual(work_path('a.ms.avg'), os.path.join(str(self.tmpdir), 'a.ms.avg'))
        self.assertEqual(work_path('/abs/a.ms'), '/abs/a.ms')
        set_tmpdir(None)
        self.assertEqual(work_path('a.ms.avg'), 'a.ms.avg')

    def test_in_tmpdir(self):
        self.assertTrue(in_tmpdir(str(self.tmpdir / 'a.ms')))
        self.assertFalse(in_tmpdir(str(self.tmpdir) + 'x/a.ms'))  # same prefix, other directory
        self.assertFalse(in_tmpdir(str(self.base / 'a.ms')))
        set_tmpdir(None)
        self.assertFalse(in_tmpdir(str(self.tmpdir / 'a.ms')))


class WscleanTempDirTests(TmpdirTestCase):
    def test_added_to_wsclean(self):
        quoted = "'" + str(self.tmpdir) + "'"
        self.assertEqual(_add_wsclean_temp_dir('wsclean -size 10 10 a.ms'),
                         'wsclean -temp-dir ' + quoted + ' -size 10 10 a.ms')
        self.assertEqual(_add_wsclean_temp_dir('/opt/bin/wsclean -predict a.ms'),
                         '/opt/bin/wsclean -temp-dir ' + quoted + ' -predict a.ms')

    def test_left_alone(self):
        for command in ['wsclean -temp-dir own a.ms', 'wsclean-wrnnls -size 1 a.ms',
                        'DP3 msin=a.ms msout=wsclean', "taql 'select from a.ms'"]:
            self.assertEqual(_add_wsclean_temp_dir(command), command)
        set_tmpdir(None)
        self.assertEqual(_add_wsclean_temp_dir('wsclean a.ms'), 'wsclean a.ms')

    def test_run_passes_temp_dir(self):
        # a fake wsclean on PATH records the arguments it gets from run()
        bindir = self.base / 'bin'
        bindir.mkdir()
        argsfile = self.base / 'args.txt'
        fake = bindir / 'wsclean'
        fake.write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done > "' + str(argsfile) + '"\n')
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        path = os.environ['PATH']
        os.environ['PATH'] = str(bindir) + os.pathsep + path
        monitor = runtime_utils.get_resource_monitor()
        runtime_utils.set_resource_monitor(None)
        try:
            run('wsclean -size 10 10 a.ms')
        finally:
            os.environ['PATH'] = path
            runtime_utils.set_resource_monitor(monitor)
        self.assertEqual(argsfile.read_text().split('\n')[:3], ['-temp-dir', str(self.tmpdir), '-size'])


class CopyToTmpdirTests(TmpdirTestCase):
    def test_copy_keeps_input(self):
        ms = make_fake_ms(self.base / 'in' / 'a.ms')
        before = sorted(p.relative_to(ms) for p in ms.rglob('*'))
        copies = copy_mslist_to_tmpdir([str(ms)])
        self.assertEqual(copies, [str(self.tmpdir / 'a.ms')])
        self.assertEqual(sorted(p.relative_to(copies[0]) for p in Path(copies[0]).rglob('*')), before)
        self.assertEqual(sorted(p.relative_to(ms) for p in ms.rglob('*')), before)

    def test_fresh_start_replaces_old_copy(self):
        ms = make_fake_ms(self.base / 'in' / 'a.ms')
        old = make_fake_ms(self.tmpdir / 'a.ms')
        (old / 'stale').write_text('from an earlier run')
        copy_mslist_to_tmpdir([str(ms)])
        self.assertFalse((old / 'stale').exists())

    def test_restart_reuses_copy(self):
        ms = make_fake_ms(self.base / 'in' / 'a.ms')
        copy_mslist_to_tmpdir([str(ms)])
        (self.tmpdir / 'a.ms' / 'CORRECTED_DATA').write_text('made in the first run')
        self.assertEqual(copy_mslist_to_tmpdir([str(ms)], start=2), [str(self.tmpdir / 'a.ms')])
        self.assertTrue((self.tmpdir / 'a.ms' / 'CORRECTED_DATA').exists())

    def test_restart_without_copy(self):
        ms = make_fake_ms(self.base / 'in' / 'a.ms')
        with self.assertRaises(SystemExit):
            copy_mslist_to_tmpdir([str(ms)], start=1)

    def test_same_names(self):
        first = make_fake_ms(self.base / 'in1' / 'a.ms')
        second = make_fake_ms(self.base / 'in2' / 'a.ms')
        with self.assertRaises(SystemExit):
            copy_mslist_to_tmpdir([str(first), str(second)])

    def test_ms_in_tmpdir_kept(self):
        regularised = make_fake_ms(self.tmpdir / 'a.ms.regularised')
        self.assertEqual(copy_mslist_to_tmpdir([str(regularised)]), [str(regularised)])

    def test_no_copy(self):
        ms = make_fake_ms(self.base / 'in' / 'a.ms')
        self.assertEqual(copy_mslist_to_tmpdir([str(ms)], copy=False), [str(ms)])
        self.assertEqual(list(self.tmpdir.iterdir()), [])
        with self.assertRaises(SystemExit):  # a restart needs the backup copy
            copy_mslist_to_tmpdir([str(ms)], start=1, copy=False)
        make_fake_ms(self.tmpdir / 'a.ms.copy')
        self.assertEqual(copy_mslist_to_tmpdir([str(ms)], start=1, copy=False), [str(ms)])


class ChangesInPlaceTests(unittest.TestCase):
    def test_changes_ms_in_place(self):
        data = Path(__file__).resolve().parents[1] / 'data'
        self.assertFalse(changes_ms_in_place(str(data / 'test.ms')))
        self.assertTrue(changes_ms_in_place(str(data / 'gmrt_3C147_bandpass.ms')))


class RunDirectoryLockTests(unittest.TestCase):
    """The run-directory lock is taken only after the command line has been checked."""

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.temporary_directory.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.temporary_directory.cleanup()

    def test_refused_command_line_leaves_no_lock(self):
        def refuse():
            raise SystemExit(2)

        wrapped = runtime_utils._with_run_directory_lock(lambda: 'ran', check_arguments=refuse)
        with self.assertRaises(SystemExit):
            wrapped()
        self.assertFalse(Path('misc').exists())

    def test_accepted_command_line_takes_lock(self):
        def workflow():
            return Path('misc', runtime_utils._RUN_LOCK_FILE).exists()

        wrapped = runtime_utils._with_run_directory_lock(workflow, check_arguments=lambda: None)
        self.assertTrue(wrapped())


if __name__ == '__main__':
    unittest.main()
