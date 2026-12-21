"""Tests for the losoto command with the fast soltab cache read (submods/losoto_runner.py)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import tables
from losoto.h5parm import Soltab, h5parm

from submods import losoto_runner

RUNNER = os.path.abspath(losoto_runner.__file__)


def _rowwise_setcache(self, val, weight):
    """Soltab.setCache of LoSoTo before PR #203."""
    self.cacheVal = np.copy(val)
    self.cacheWeight = np.copy(weight)


def make_h5parm(path, ntime=40, nant=3):
    """A small h5parm with a chunked, compressed phase soltab (time, ant)."""
    rng = np.random.default_rng(1)
    vals = rng.uniform(-np.pi, np.pi, (ntime, nant))
    h5 = h5parm(path, readonly=False, complevel=4)
    try:
        solset = h5.makeSolset('sol000')
        solset.makeSoltab('phase', 'phase000', axesNames=['time', 'ant'],
                          axesVals=[np.arange(float(ntime)), np.array(['CS001LBA', 'CS002LBA', 'RS106LBA'][:nant])],
                          vals=vals, weights=np.ones((ntime, nant)), chunkShape=(8, nant))
    finally:
        h5.close()
    return vals


class SetCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.h5 = os.path.join(self.tmp.name, 'sol.h5')
        self.vals = make_h5parm(self.h5)
        self.installed = Soltab.setCache

    def tearDown(self):
        Soltab.setCache = self.installed
        losoto_runner._command = None
        self.tmp.cleanup()

    def test_fast_setcache_gives_the_same_cache(self):
        h5 = h5parm(self.h5)
        try:
            soltab = h5.getSolset('sol000').getSoltab('phase000')
            self.assertIsInstance(soltab.obj.val, tables.Array)
            losoto_runner._fast_setcache(soltab, soltab.obj.val, soltab.obj.weight)
            fast_val, fast_weight = soltab.cacheVal, soltab.cacheWeight
            _rowwise_setcache(soltab, soltab.obj.val, soltab.obj.weight)
            np.testing.assert_array_equal(fast_val, soltab.cacheVal)
            np.testing.assert_array_equal(fast_weight, soltab.cacheWeight)
            np.testing.assert_allclose(fast_val, self.vals)
            # numpy input (as losoto operations pass) is copied
            losoto_runner._fast_setcache(soltab, self.vals, np.ones_like(self.vals))
            self.assertIsNot(soltab.cacheVal, self.vals)
            np.testing.assert_array_equal(soltab.cacheVal, self.vals)
        finally:
            h5.close()

    def test_probe_finds_the_row_by_row_read(self):
        Soltab.setCache = _rowwise_setcache
        self.assertIs(losoto_runner.setcache_reads_rowwise(), True)
        Soltab.setCache = losoto_runner._fast_setcache
        self.assertIs(losoto_runner.setcache_reads_rowwise(), False)
        # the probe leaves tables.Array as it was
        self.assertNotIn('counting', tables.Array.__next__.__qualname__)
        self.assertNotIn('counting', tables.Array.__getitem__.__qualname__)

    def test_command(self):
        with mock.patch.object(losoto_runner, 'setcache_reads_rowwise', return_value=True), \
                mock.patch.object(losoto_runner.shutil, 'which', return_value='/usr/bin/losoto'):
            losoto_runner._command = None
            self.assertTrue(losoto_runner.losoto_command().endswith(os.path.basename(RUNNER)))
        for result in (False, None):
            with mock.patch.object(losoto_runner, 'setcache_reads_rowwise', return_value=result), \
                    mock.patch.object(losoto_runner.shutil, 'which', return_value='/usr/bin/losoto'):
                losoto_runner._command = None
                self.assertEqual(losoto_runner.losoto_command(), 'losoto')
        with mock.patch.object(losoto_runner.shutil, 'which', return_value=None):
            losoto_runner._command = None
            self.assertEqual(losoto_runner.losoto_command(), 'losoto')


@unittest.skipIf(shutil.which('losoto') is None, 'no losoto command')
class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.h5 = os.path.join(self.tmp.name, 'sol.h5')
        make_h5parm(self.h5)

    def tearDown(self):
        self.tmp.cleanup()

    def run_runner(self, parset_text):
        parset = os.path.join(self.tmp.name, 'run.parset')
        with open(parset, 'w') as f:
            f.write(parset_text)
        env = dict(os.environ, MPLBACKEND='Agg')
        return subprocess.run([sys.executable, RUNNER, self.h5, parset], cwd=self.tmp.name, env=env,
                              capture_output=True, text=True, timeout=300)

    def test_runs_losoto(self):
        prefix = os.path.join(self.tmp.name, 'plot_')
        result = self.run_runner('soltab = [sol000/*]\n\n[plotphase]\noperation = PLOT\n'
                                 'soltab = [sol000/phase000]\naxesInPlot = [time]\naxisInTable = ant\n'
                                 'prefix = ' + prefix + '\n')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue([f for f in os.listdir(self.tmp.name) if f.startswith('plot_') and f.endswith('.png')],
                        result.stdout + result.stderr)

    def test_failure_is_passed_on(self):
        result = self.run_runner('soltab = [sol000/*]\n\n[bad]\nsoltab = [sol000/phase000]\n')
        self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
