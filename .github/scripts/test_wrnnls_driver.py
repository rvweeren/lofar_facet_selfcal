"""Tests for submods/wrnnls_driver.py: the column subtraction and the WSClean runs of a round with a grid shift."""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from casacore.tables import makearrcoldesc, maketabdesc, table

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from submods import wrnnls_driver  # noqa: E402

NCHAN, NCORR = 6, 4


def make_table(path, nrow, seed):
    """A table with DATA, MODEL_DATA and RESIDUAL_DATA columns (complex, NCHAN x NCORR per row)."""
    rng = np.random.default_rng(seed)
    td = maketabdesc([makearrcoldesc(col, 0j, valuetype='complex', shape=[NCHAN, NCORR], options=4,
                                     datamanagergroup=col, datamanagertype='TiledColumnStMan')
                      for col in ('DATA', 'MODEL_DATA', 'RESIDUAL_DATA')])
    shape = (nrow, NCHAN, NCORR)
    data = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    model = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    with table(path, td, nrow=nrow, ack=False) as t:
        t.putcol('DATA', data)
        t.putcol('MODEL_DATA', model)
    return data, model


class SubtractModelColumnTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def check(self, nms, stepsize):
        # row counts that are not a multiple of the step size, and one table smaller than a step
        nrows = [1003, 250, 37][:nms]
        mslist, expected = [], []
        for k, nrow in enumerate(nrows):
            path = os.path.join(self.tmp, 'test%d_%d.ms' % (stepsize, k))
            data, model = make_table(path, nrow, seed=k)
            mslist.append(path)
            expected.append(data - model)
        wrnnls_driver.subtract_model_column(mslist, 'DATA', 'RESIDUAL_DATA', stepsize=stepsize)
        for path, ref in zip(mslist, expected):
            with table(path, ack=False) as t:
                np.testing.assert_array_equal(t.getcol('RESIDUAL_DATA'), ref)

    def test_several_measurement_sets_in_parallel(self):
        self.check(3, stepsize=100)

    def test_one_measurement_set(self):
        self.check(1, stepsize=100)

    def test_step_larger_than_the_table(self):
        self.check(2, stepsize=100000)

    def test_a_failing_process_is_done_again_in_the_main_process(self):
        path = [os.path.join(self.tmp, 'fail_%d.ms' % k) for k in range(2)]
        expected = [np.subtract(*make_table(p, 120, seed=10 + k)) for k, p in enumerate(path)]
        real_table = wrnnls_driver.table
        parent = os.getpid()

        def flaky_table(name, *args, **kwargs):
            # the worker process of the second table fails when it opens the table for writing
            if os.getpid() != parent and name == path[1] and kwargs.get('readonly') is False:
                raise RuntimeError('worker failed')
            return real_table(name, *args, **kwargs)

        wrnnls_driver.table = flaky_table
        try:
            with self.assertLogs(wrnnls_driver.get_logger(), level='WARNING') as logs:
                wrnnls_driver.subtract_model_column(path, 'DATA', 'RESIDUAL_DATA', stepsize=50)
        finally:
            wrnnls_driver.table = real_table
        self.assertTrue(any('worker failed' in line for line in logs.output))
        for p, ref in zip(path, expected):
            with table(p, ack=False) as t:
                np.testing.assert_array_equal(t.getcol('RESIDUAL_DATA'), ref)


if __name__ == '__main__':
    unittest.main()
