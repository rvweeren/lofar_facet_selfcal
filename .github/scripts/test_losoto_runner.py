"""Tests for the losoto command with fast soltab reads and selections (submods/losoto_runner.py)."""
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
        for rowwise, copies, runner in ((True, False, True), (False, True, True), (True, True, True),
                                        (None, True, True), (False, False, False), (None, None, False)):
            with mock.patch.object(losoto_runner, 'setcache_reads_rowwise', return_value=rowwise), \
                    mock.patch.object(losoto_runner, 'selection_copies_other_axes', return_value=copies), \
                    mock.patch.object(losoto_runner.shutil, 'which', return_value='/usr/bin/losoto'):
                losoto_runner._command = None
                command = losoto_runner.losoto_command()
                if runner:
                    self.assertTrue(command.endswith(os.path.basename(RUNNER)), command)
                else:
                    self.assertEqual(command, 'losoto')
        with mock.patch.object(losoto_runner.shutil, 'which', return_value=None):
            losoto_runner._command = None
            self.assertEqual(losoto_runner.losoto_command(), 'losoto')


def _copying_selection(self, data, selection, ignoreSelection=False):
    """Soltab._applyAdvSelection that applies the first index list before the others."""
    lists = [axis for axis, sel in enumerate(selection) if type(sel) is list]
    if len(lists) < 2:
        return data[tuple(selection)]
    first = data[tuple(slice(None) if axis in lists[1:] else sel for axis, sel in enumerate(selection))]
    second = [list(range(first.shape[axis])) if axis not in lists[1:] else sel
              for axis, sel in enumerate(selection)]
    return first[np.ix_(*second)]


class SelectionTests(unittest.TestCase):
    AXES = ['time', 'freq', 'ant', 'dir', 'pol']
    SHAPE = (6, 5, 7, 4, 4)

    def setUp(self):
        self.installed = Soltab._applyAdvSelection
        self.tmp = tempfile.TemporaryDirectory()
        path = os.path.join(self.tmp.name, 'sol.h5')
        rng = np.random.default_rng(2)
        self.vals = rng.uniform(-np.pi, np.pi, self.SHAPE)
        self.weights = (rng.uniform(size=self.SHAPE) > 0.2).astype(float)
        self.ants = ['CS%03dLBA' % i for i in range(self.SHAPE[2])]
        self.h5 = h5parm(path, readonly=False)
        solset = self.h5.makeSolset('sol000')
        solset.makeSoltab('phase', 'phase000', axesNames=self.AXES,
                          axesVals=[np.arange(6.), np.arange(5.), np.array(self.ants),
                                    np.array(['Dir%02d' % i for i in range(4)]), np.array(['XX', 'XY', 'YX', 'YY'])],
                          vals=self.vals, weights=self.weights)
        self.soltab = solset.getSoltab('phase000', useCache=True)

    def tearDown(self):
        Soltab._applyAdvSelection = self.installed
        self.h5.close()
        self.tmp.cleanup()

    def test_same_values_as_numpy(self):
        def not_used(*args):
            raise AssertionError('the installed method was used')
        fast = losoto_runner._fast_selection(not_used)
        rng = np.random.default_rng(3)
        for _ in range(300):
            selection = [slice(None) if rng.uniform() < 0.3 else slice(1, n - 1) if rng.uniform() < 0.2 else
                         [int(i) for i in rng.choice(n, rng.integers(1, n + 1), replace=False)] for n in self.SHAPE]
            if sum(type(sel) is list for sel in selection) < 2:
                continue
            before = [sel if type(sel) is slice else list(sel) for sel in selection]
            result = fast(self.soltab, self.vals, selection)
            index = np.ix_(*[np.arange(n)[sel] for sel, n in zip(selection, self.SHAPE)])
            np.testing.assert_array_equal(result, self.vals[index])
            self.assertFalse(np.shares_memory(result, self.vals))  # callers change the result in place
            self.assertEqual(selection, before)

    def test_other_selections_use_the_installed_method(self):
        fast = losoto_runner._fast_selection(lambda *args: 'installed')
        one, every = [1], slice(None)
        for data, selection in ((self.soltab.obj.val, [every, every, one, one, one]),  # an HDF5 array
                                (self.vals, [every, every, one, every, every]),  # one list
                                (self.vals, [every, every, [-1], one, one]),
                                (self.vals, [every, every, [99], one, one]),
                                (self.vals, [every, every, [True], one, one]),
                                (self.vals, [every, every, np.array([1]), one, one])):
            self.assertEqual(fast(self.soltab, data, selection), 'installed')

    def test_get_values_with_a_reference_antenna(self):
        results = []
        for method in (self.installed, losoto_runner._fast_selection(self.installed)):
            Soltab._applyAdvSelection = method
            found = []
            for ant in (['CS002LBA'], ['CS001LBA', 'CS004LBA', 'CS006LBA'], None):
                for ref in (None, 'CS003LBA'):
                    self.soltab.setSelection(ant=ant, dir=['Dir02'], pol=['XX', 'YY'])
                    for item in self.soltab.getValuesIter(returnAxes=['time', 'freq'], weight=True, refAnt=ref):
                        found += [np.array(item[0]), np.array(item[1])]
            results.append(found)
        self.assertEqual(len(results[0]), len(results[1]))
        self.assertGreater(len(results[0]), 30)
        for installed, fast in zip(*results):
            np.testing.assert_array_equal(installed, fast)
        np.testing.assert_array_equal(self.soltab.cacheVal, self.vals)  # the cache is not changed
        np.testing.assert_array_equal(self.soltab.cacheWeight, self.weights)

    def test_check_finds_the_extra_copies(self):
        Soltab._applyAdvSelection = _copying_selection
        self.assertIs(losoto_runner.selection_copies_other_axes(), True)
        Soltab._applyAdvSelection = losoto_runner._fast_selection(_copying_selection)
        self.assertIs(losoto_runner.selection_copies_other_axes(), False)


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
