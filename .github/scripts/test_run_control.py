import json
import os
import shlex
import tempfile
import time
import unittest
from pathlib import Path

from facetselfcal.report_mirror import MIRROR_MARKER, claim_mirror_directory
from submods.imaging_params import mask_threshold_lists
from facetselfcal.arguments import build_parser, flag_value_error, option_parser
from facetselfcal.supervisor import RESTART_EXIT_CODE, RESTART_NEXT, read_restart_next, supervise
from submods.run_control import (FIXED_SETTINGS, RESTART_COMMAND, RESTART_STATE, STOP_REQUEST,
                                 UPDATE_SETTINGS, apply_stop_request, continue_options,
                                 fill_stop_from_restart_state, load_restart_state,
                                 flag_values, option_value_error, parse_settings_update, parse_stop_request,
                                 request_files,
                                 restart_command, save_restart_state, setting_error,
                                 settings_config_text, stop_request_files, write_restart_command,
                                 write_restart_next)


class StopRequestTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        base = Path(self.temporary_directory.name)
        self.run_root = base / "run"
        (self.run_root / "misc").mkdir(parents=True)
        self.mirror = base / "mirror"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _request(self, text, root=None):
        path = (root or self.run_root) / STOP_REQUEST
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_parse(self):
        self.assertIsNone(parse_stop_request(""))
        self.assertIsNone(parse_stop_request("\n# comment\n"))
        self.assertEqual(parse_stop_request("14\n"), 14)
        self.assertEqual(parse_stop_request("stop = 7"), 7)
        for bad in ("0", "-2", "abc", "3.5", "4\n5"):
            with self.assertRaises(ValueError):
                parse_stop_request(bad)

    def test_no_request(self):
        self.assertEqual(apply_stop_request(self.run_root, 3, 10), (None, []))

    def test_raise_and_lower_number_of_cycles(self):
        self._request("14")
        new_stop, _ = apply_stop_request(self.run_root, 3, 10)
        self.assertEqual(new_stop, 14)
        self.assertFalse((self.run_root / STOP_REQUEST).exists())
        self.assertTrue((self.run_root / "misc" / "stop.cycle003.done").is_file())
        self._request("6")
        self.assertEqual(apply_stop_request(self.run_root, 4, 14)[0], 6)

    def test_empty_request_and_past_cycle_stop_after_current_cycle(self):
        self._request("")
        self.assertEqual(apply_stop_request(self.run_root, 3, 10)[0], 4)
        self._request("2")  # cycle 1 has already finished
        new_stop, messages = apply_stop_request(self.run_root, 5, 10)
        self.assertEqual(new_stop, 6)
        self.assertIn("already finished", messages[-1][1])

    def test_invalid_request_is_rejected(self):
        self._request("fourteen")
        new_stop, messages = apply_stop_request(self.run_root, 2, 10)
        self.assertIsNone(new_stop)
        self.assertEqual(messages[0][0], "warning")
        self.assertTrue((self.run_root / "misc" / "stop.cycle002.rejected").is_file())

    def test_mirror_request_only_for_this_run(self):
        claim_mirror_directory(self.mirror, self.run_root)
        self._request("8", root=self.mirror)
        self.assertEqual(stop_request_files(self.run_root, self.mirror), [self.mirror / STOP_REQUEST])
        self.assertEqual(apply_stop_request(self.run_root, 1, 10, mirror=self.mirror)[0], 8)
        self.assertTrue((self.mirror / "misc" / "stop.cycle001.done").is_file())
        # the record of a request from the mirror is also kept in the run directory
        self.assertEqual((self.run_root / "misc" / "stop.cycle001.mirror.done").read_text(), "8")
        self.assertFalse((self.run_root / "misc" / "stop.cycle001.done").exists())
        # a mirror whose marker names another run is ignored
        marker = json.loads((self.mirror / MIRROR_MARKER).read_text())
        marker["run_id"] = "another-run"
        (self.mirror / MIRROR_MARKER).write_text(json.dumps(marker))
        self._request("3", root=self.mirror)
        self.assertEqual(stop_request_files(self.run_root, self.mirror), [])
        self.assertIsNone(apply_stop_request(self.run_root, 1, 10, mirror=self.mirror)[0])

    def test_newest_request_wins(self):
        claim_mirror_directory(self.mirror, self.run_root)
        old = self._request("12")
        past = time.time() - 60
        os.utime(old, (past, past))
        self._request("5", root=self.mirror)
        self.assertEqual(apply_stop_request(self.run_root, 2, 10, mirror=self.mirror)[0], 5)
        self.assertEqual(stop_request_files(self.run_root, self.mirror), [])


class RestartStateTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.run_root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_save_and_load(self):
        self.assertEqual(load_restart_state(self.run_root), {})
        save_restart_state(self.run_root, stop=10)
        save_restart_state(self.run_root, last_cycle=3)
        state = load_restart_state(self.run_root)
        self.assertEqual((state["stop"], state["last_cycle"]), (10, 3))
        (self.run_root / RESTART_STATE).write_text("{broken")
        self.assertEqual(load_restart_state(self.run_root), {})

    def test_fill_stop_only_on_restart_without_stop(self):
        save_restart_state(self.run_root, stop=14)
        args = {"start": 0, "stop": None}
        self.assertIsNone(fill_stop_from_restart_state(args, self.run_root))
        self.assertIsNone(args["stop"])
        args = {"start": 3, "stop": 6}  # given by the user: wins
        self.assertIsNone(fill_stop_from_restart_state(args, self.run_root))
        self.assertEqual(args["stop"], 6)
        args = {"start": 3, "stop": None}
        self.assertIn("14", fill_stop_from_restart_state(args, self.run_root))
        self.assertEqual(args["stop"], 14)


class RestartCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.run_root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _command(self, text):
        return shlex.split([line for line in text.splitlines() if not line.startswith("#")][-1])

    def test_start_and_stop_replaced_at_the_end(self):
        argv = ["/repo/facetselfcal.py", "--start", "0", "--stop=10", "--imsize", "1024", "a.ms", "b b.ms"]
        command = self._command(restart_command(argv, 4, 14, self.run_root))
        self.assertEqual(command[:2], ["python", "/repo/facetselfcal.py"])
        self.assertEqual(command[2:], ["--imsize", "1024", "a.ms", "b b.ms", "--start=4", "--stop=14"])

    def test_command_parses_with_the_facetselfcal_options(self):
        from unittest.mock import patch
        from facetselfcal.arguments import option_parser
        argv = ["facetselfcal", "--start", "2", "--stop", "6", "--imsize", "512", "x.ms", "y.ms"]
        command = self._command(restart_command(argv, 5, 9, self.run_root))
        self.assertEqual(command[0], "facetselfcal")
        with patch("sys.argv", command):
            options = option_parser()
        self.assertEqual((options.start, options.stop, options.imsize, options.ms), (5, 9, 512, ["x.ms", "y.ms"]))

    def test_list_options_quoted_as_typed(self):
        argv = ["facetselfcal", "--soltype-list=['treemf','scalarcomplexgain']", "--solint-list",
                "['24s','60min']", "--imagename=a$b", "x.ms"]
        text = restart_command(argv, 4, 8, self.run_root)
        line = [line for line in text.splitlines() if not line.startswith("#")][-1]
        self.assertIn("""--soltype-list="['treemf','scalarcomplexgain']\"""", line)
        self.assertIn(""""['24s','60min']\"""", line)
        self.assertNotIn("""'"'"'""", line)
        self.assertEqual(shlex.split(line)[1:5], argv[1:5])

    def test_notes(self):
        config = self.run_root / "cfg.txt"
        config.write_text("stop = 10\nimsize = 1024\n")
        text = restart_command(["facetselfcal", "x.ms"], 10, 10, self.run_root, configpath=str(config))
        self.assertIn("all 10 cycles", text)
        self.assertIn("sets stop = 10", text)
        self.assertIn("#   imsize = 1024", text)
        self.assertNotIn("#   stop = 10", text)
        self.assertNotIn("sets start", text)

    def test_write(self):
        path = write_restart_command(self.run_root, ["facetselfcal", "x.ms"], 2, 5)
        self.assertEqual(path, self.run_root / RESTART_COMMAND)
        self.assertTrue(path.read_text().rstrip().endswith("--start=2 --stop=5"))


class MaskThresholdListTests(unittest.TestCase):
    def test_lists_follow_stop(self):
        args = {"maskthreshold": [5.0, 4.5], "automask_threshold": [6.0, 3.0], "stop": 3}
        mask, automask = mask_threshold_lists(args)
        self.assertEqual(mask, [5.0, 4.5, 4.5, 4.5])
        self.assertEqual(automask, [5.0, 3.0, 3.0, 3.0])  # never above the mask threshold
        args["stop"] = 6
        self.assertEqual(len(mask_threshold_lists(args)[0]), 7)


class SettingsUpdateTests(unittest.TestCase):
    """misc/update_settings: reading, checks against the options, the new config file and options."""

    @classmethod
    def setUpClass(cls):
        parser_actions = build_parser()._actions
        cls.actions = {action.dest: action for action in parser_actions}
        cls.flags = flag_values(parser_actions)

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.run_root = Path(self.temporary_directory.name)
        (self.run_root / "misc").mkdir()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _errors(self, text):
        return {key: setting_error(key, raw, value, self.actions, self.flags)
                for key, (raw, value) in parse_settings_update(text).items()}

    def test_parse(self):
        update = parse_settings_update("# comment\nniter = 50000\nsoltype_list = ['scalarphase']\n")
        self.assertEqual(update["niter"], ("50000", 50000))
        self.assertEqual(update["soltype_list"][1], ["scalarphase"])
        for bad in ("", "# only a comment\n", "niter = 5\nniter = 6\n", "robust = abc\n", "no equals sign\n"):
            with self.assertRaises(ValueError, msg=bad):
                parse_settings_update(bad)

    def test_fixed_settings_are_options(self):
        self.assertFalse([key for key in FIXED_SETTINGS if key not in self.actions])

    def test_checks(self):
        errors = self._errors(
            "niter = 50000\nrobust = 0.0\nmultiscale = True\nsoltype_list = ['scalarphase', 'complexgain']\n")
        self.assertEqual(errors, {"niter": None, "robust": None, "multiscale": None, "soltype_list": None})
        errors = self._errors(
            "niter = 5.5\nmgain = 'low'\nrobust = 'uniform'\nmultiscale = 1\nnot_an_option = 3\navgfreqstep = 4\n"
            "stop = 9\nimagename = 'other'\nDDE = True\n")
        self.assertIn("whole number", errors["niter"])
        self.assertIn("number", errors["mgain"])
        self.assertIsNone(errors["robust"])  # text or a number
        self.assertIn("True or False", errors["multiscale"])
        self.assertIn("not a facetselfcal option", errors["not_an_option"])
        for key in ("avgfreqstep", "stop", "imagename", "DDE"):
            self.assertIn("cannot be changed during a run", errors[key])
        # an option with choices
        choice_key = next(dest for dest, action in self.actions.items()
                          if action.choices and dest not in FIXED_SETTINGS and action.type in (None, str))
        errors = self._errors("{} = 'certainly-not-a-choice'\n".format(choice_key))
        self.assertIn("must be one of", errors[choice_key])

    def test_config_text(self):
        config = self.run_root / "facetselfcal_config.txt"
        config.write_text("imsize = 2048\nstart = 0\nstop = 8\nniter = 1000\n")
        update = parse_settings_update("niter = 50000\nrobust = 0.0\n")
        text = settings_config_text(str(config), update, 3, [self.run_root / UPDATE_SETTINGS])
        values = parse_settings_update(text)
        self.assertEqual({key: value for key, (_, value) in values.items()},
                         {"imsize": 2048, "niter": 50000, "robust": 0.0})
        # without a config file: only the update
        text = settings_config_text(str(self.run_root / "missing.txt"), update, 3, [])
        self.assertEqual(set(parse_settings_update(text)), {"niter", "robust"})

    def test_continue_options(self):
        options = ["--auto", "--start", "2", "--stop=6", "--configpath", "my.txt", "-i", "img", "a.ms"]
        new = continue_options(options, 3, 6, "misc/config_cycle002.txt")
        self.assertEqual(new, ["--auto", "-i", "img", "a.ms", "--configpath=misc/config_cycle002.txt",
                               "--start=3", "--stop=6"])
        parsed = build_parser().parse_args(new)
        self.assertEqual((parsed.start, parsed.stop, parsed.configpath, parsed.ms),
                         (3, 6, "misc/config_cycle002.txt", ["a.ms"]))

    def test_request_files(self):
        self.assertEqual(request_files(self.run_root, None, UPDATE_SETTINGS), [])
        (self.run_root / UPDATE_SETTINGS).write_text("niter = 5\n")
        self.assertEqual(request_files(self.run_root, None, UPDATE_SETTINGS), [self.run_root / UPDATE_SETTINGS])
        self.assertEqual(stop_request_files(self.run_root), [])


class SupervisorTests(unittest.TestCase):
    """The facetselfcal parent process: restart on RESTART_EXIT_CODE with the options of the child."""

    CHILD = """
import json, os, sys
from pathlib import Path
Path('calls.txt').open('a').write(' '.join(sys.argv[1:]) + '\\n')
if '--restart' in sys.argv:
    Path('misc').mkdir(exist_ok=True)
    Path('misc/restart_next.json').write_text(json.dumps(
        {'options': ['--second'], 'cycle': 1, 'config': 'misc/config_cycle000.txt', 'pid': os.getpid()}))
    sys.exit(%d)
if '--fake-restart' in sys.argv:
    sys.exit(%d)  # without misc/restart_next.json
sys.exit(3)
""" % (RESTART_EXIT_CODE, RESTART_EXIT_CODE)

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.run_root = Path(self.temporary_directory.name)
        self.program = self.run_root / "child.py"
        self.program.write_text(self.CHILD)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _calls(self):
        return (self.run_root / "calls.txt").read_text().splitlines()

    def test_restart_then_exit_code(self):
        code = supervise(str(self.program), ["--restart"], run_directory=str(self.run_root))
        self.assertEqual(code, 3)
        self.assertEqual(self._calls(), ["--restart", "--second"])
        self.assertFalse((self.run_root / RESTART_NEXT).exists())

    def test_no_restart_without_spec(self):
        code = supervise(str(self.program), ["--fake-restart"], run_directory=str(self.run_root))
        self.assertEqual(code, RESTART_EXIT_CODE)
        self.assertEqual(self._calls(), ["--fake-restart"])

    def test_sigterm_is_passed_on(self):
        import signal
        import subprocess
        import sys
        sleeper = self.run_root / "sleeper.py"
        sleeper.write_text("import pathlib, time\npathlib.Path('child_started').touch()\ntime.sleep(60)\n")
        parent = subprocess.Popen(
            [sys.executable, "-c",
             "import sys; from facetselfcal.supervisor import supervise; "
             "sys.exit(supervise({!r}, [], run_directory={!r}))".format(str(sleeper), str(self.run_root))],
            cwd=os.getcwd())
        deadline = time.time() + 30
        while not (self.run_root / "child_started").exists() and time.time() < deadline:
            time.sleep(0.1)
        parent.send_signal(signal.SIGTERM)
        self.assertEqual(parent.wait(timeout=30), 128 + signal.SIGTERM)

    def test_spec_of_another_process_is_ignored(self):
        (self.run_root / "misc").mkdir()
        write_restart_next(self.run_root, ["--x"], 2, "misc/config_cycle001.txt", pid=1)
        self.assertIsNone(read_restart_next(self.run_root, child_pid=2))
        self.assertFalse((self.run_root / RESTART_NEXT).exists())


class FlagOptionTests(unittest.TestCase):
    """Flag options (such as --docircular) take no value, on the command line or in a config file."""

    @classmethod
    def setUpClass(cls):
        cls.parser = build_parser()
        cls.actions = {action.dest: action for action in cls.parser._actions}
        cls.flags = flag_values(cls.parser._actions)

    def _config_error(self, text):
        (key, (raw, value)), = parse_settings_update(text).items()
        return option_value_error(key, raw, value, self.actions[key], self.flags)

    def test_config_values(self):
        # an option with only an on-switch: only true/True, quoted or not
        for good in ("docircular = True\n", "docircular = true\n", 'docircular = "True"\n',
                     "dolinear = 'true'\n", "niter = 5000\n", "robust = -0.5\n"):
            self.assertIsNone(self._config_error(good), good)
        for text in ("docircular = False\n", "docircular = false\n", 'docircular = "False"\n',
                     "dolinear = 'false'\n", 'forwidefield = "FALSE"\n'):
            self.assertIn("remove the line to leave it off", self._config_error(text), text)
        for text in ("docircular = 1\n", "docircular = 0\n", "docircular = None\n", "docircular = 'yes'\n"):
            self.assertIn("True or False", self._config_error(text), text)
        # an option with only an off-switch: only False
        import argparse
        off_only = argparse.ArgumentParser().add_argument("--x-off", dest="x", action="store_false")
        self.assertIsNone(option_value_error("x", "False", False, off_only))
        self.assertIn("remove the line to leave it on", option_value_error("x", "True", True, off_only))
        # an on- and an off-switch (--multiscale/--multiscale-off, --auto-niter/--no-auto-niter): both
        for text in ("multiscale = False\n", "multiscale = True\n", 'update_multiscale = "True"\n',
                     "auto_niter = False\n", "auto_niter = true\n"):
            self.assertIsNone(self._config_error(text), text)
        self.assertIn("needs a number", self._config_error('niter = "5000"\n'))

    def test_command_line(self):
        for good in (["--docircular", "a.ms"], ["--docirc", "a.ms"], ["--no-auto-niter", "a.ms"],
                     ["--imagename", "False", "a.ms"], ["--docircular", "--", "False"]):
            self.assertIsNone(flag_value_error(self.parser, good), good)
            option_parser(good)
        for bad in (["--docircular=False", "a.ms"], ["--docircular", "False", "a.ms"],
                    ["--dolinear", "true", "a.ms"], ["--docirc=0", "a.ms"],
                    ["--auto-niter=False", "a.ms"], ["--no-auto-niter", "no", "a.ms"]):
            self.assertIn("takes no value", flag_value_error(self.parser, bad), bad)
            with self.assertRaises(SystemExit, msg=bad):
                option_parser(bad)


if __name__ == "__main__":
    unittest.main()
