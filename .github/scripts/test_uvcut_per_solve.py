"""Tests for the per-solve uv-cuts of the solves: --uvmin/--uvmin-list and --uvmax/--uvmax-list (one
value or one entry per --soltype-list entry), the defaults for the solves without a value, and the
input checks."""
import unittest
from unittest.mock import patch

from facetselfcal import main as fs
from facetselfcal.arguments import option_parser
from submods import imaging_params
from submods import input_checks
from submods.solints import per_solve_value, set_default_uvmin


def parse(*opts):
    return option_parser(list(opts) + ["input.ms"])


class Parser(unittest.TestCase):
    def test_single_value(self):
        self.assertEqual(parse("--uvmin=2000").uvmin, 2000.0)
        self.assertEqual(parse("-u", "300").uvmin, 300.0)
        self.assertIsNone(parse().uvmin)

    def test_list_names_are_the_same_option(self):
        self.assertEqual(parse("--uvmin-list=[2000,None]").uvmin, [2000, None])
        self.assertEqual(parse("--uvmin=[2000,20000]").uvmin, [2000, 20000])
        self.assertEqual(parse("--uvmax-list=[None,1e5]").uvmax, [None, 1e5])

    def test_rejects_other_entries(self):
        with patch("sys.stderr"):
            for bad in ("--uvmin-list=['a']", "--uvmin-list=[True]", "--uvmax=abc"):
                with self.assertRaises(SystemExit):
                    parse(bad)


class PerSolve(unittest.TestCase):
    def test_per_solve_value(self):
        self.assertEqual(per_solve_value(2000.0, 3), 2000.0)
        self.assertEqual(per_solve_value([2000, None], 0), 2000)
        self.assertIsNone(per_solve_value([2000, None], 1))
        self.assertIsNone(per_solve_value([2000], 1))  # past the end of the list
        self.assertIsNone(per_solve_value(None, 0))

    def test_solve_uvmin_falls_back_to_the_telescope_default(self):
        args = {"uvmin": [2000, None], "uvmax": None, "uvmin_per_telescope": {"LOFAR": 20000.0}}
        with patch.object(fs, "args", args, create=True), patch.object(fs, "telescope_of", return_value="LOFAR"):
            self.assertEqual(fs.solve_uvmin("a.ms", 0), 2000)
            self.assertEqual(fs.solve_uvmin("a.ms", 1), 20000.0)
            self.assertEqual(fs.solve_uvmin("a.ms", 2), 20000.0)
            self.assertIsNone(fs.solve_uvmax(1))

    def test_automatic_settings_change_only_the_default(self):
        args = {"uvmin": [2000, None], "uvmin_per_telescope": {"LOFAR": 80.0}, "stack": False, "update_uvmin": True}
        with patch.object(imaging_params, "getlargestislandsize", return_value=5000), \
                patch.object(imaging_params, "terminal_print"), patch.object(imaging_params, "get_logger"):
            imaging_params.update_uvmin("mask.fits", False, True, args, telescope="LOFAR")
        self.assertEqual(args["uvmin"], [2000, None])
        self.assertEqual(args["uvmin_per_telescope"], {"LOFAR": 250})
        set_default_uvmin(args, 20000)
        self.assertEqual(args["uvmin_per_telescope"], {"LOFAR": 20000})


class Checks(unittest.TestCase):
    def args(self, **kw):
        a = {"soltype_list": ["treemf", "scalarcomplexgain"], "uvmin": None, "uvmax": None,
             "uvminscalarphasediff": None, "auto": False}
        a.update(kw)
        return a

    def check(self, **kw):
        with patch.object(input_checks, "terminal_print") as tp:
            input_checks.check_per_solve_uvcuts(self.args(**kw))
        return [" ".join(str(x) for x in c.args) for c in tp.call_args_list]

    def test_valid(self):
        self.assertEqual(self.check(uvmin=[2000, 20000], uvmax=[None, 1e6]), [])
        self.assertEqual(self.check(uvmin=2000.0), [])

    def test_errors(self):
        for kw in ({"uvmin": [2000, 20000, 300]}, {"uvmin": [-1, None]}, {"uvmax": [0, None]},
                   {"uvmin": [2000, 20000], "uvmax": [None, 10000]}, {"uvmin": 5000.0, "uvmax": [4000, None]}):
            with self.assertRaises(Exception, msg=str(kw)):
                self.check(**kw)

    def test_phasediff_warning(self):
        msgs = self.check(soltype_list=["scalarphasediff", "scalarphase"], uvmin=[300, 2000], uvminscalarphasediff=0.0)
        self.assertTrue(any("replaces the --uvmin value" in m for m in msgs))
        self.assertEqual(self.check(soltype_list=["scalarphasediff", "scalarphase"], uvmin=[None, 2000],
                                    uvminscalarphasediff=0.0), [])


if __name__ == "__main__":
    unittest.main()
