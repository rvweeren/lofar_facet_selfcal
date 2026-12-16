import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tables

from facetselfcal.supervisor import main as facetselfcal
from submods.source_selection import early_stopping

REPO = Path(__file__).resolve().parents[2]
TEST_MS = REPO / '.github' / 'data' / 'test.ms'
RUN_ENV = 'TEST_EARLY_STOPPING_RUN'  # set when this script runs facetselfcal (see the end of the file)


def run_facetselfcal(run_dir, *options):
    """Run facetselfcal with --early-stopping on test.ms, without the neural network (no model download)."""
    env = dict(os.environ, PYTHONPATH=str(REPO), **{RUN_ENV: '1'})
    subprocess.run([sys.executable, __file__, '--auto', '--testing', '--early-stopping', '--channelsout', '2',
                    '--fitspectralpol', '1', *options, str(TEST_MS)], cwd=run_dir, env=env, check=True)


def soltab_values(h5):
    """{soltab: val array} of sol000."""
    with tables.open_file(str(h5)) as f:
        return {name: f.get_node('/sol000/' + name + '/val')[:] for name in f.root.sol000._v_groups}


class TestEarlyStopping(unittest.TestCase):

    def check_best_outputs(self, run_dir, cycle):
        """The best_ image and skymodel of a cycle, and one best_ h5parm with the config, which is returned."""
        run_dir = Path(run_dir)
        images = [p.name for p in run_dir.glob('fits_images/best_*-MFS-image.fits')]
        self.assertEqual(images, [f'best_image_{cycle:03d}-MFS-image.fits'])
        self.assertTrue(list(run_dir.glob(f'fits_images/best_image_{cycle:03d}-sources*.txt')))
        h5s = list(run_dir.glob('h5_solutions/best_*solutions.h5'))
        self.assertEqual(len(h5s), 1)
        with tables.open_file(str(h5s[0])) as f:
            self.assertIn('config', f.root._v_attrs)
            self.assertIn('facetselfcal_version', f.root._v_attrs)
        return h5s[0]

    def test_last_cycle_is_best(self):
        # stop after cycle 1: its image, with the solutions of cycle 0 that made it
        with tempfile.TemporaryDirectory() as run_dir:
            run_facetselfcal(run_dir, '--stop', '2')
            best_h5 = self.check_best_outputs(run_dir, 1)
            merged = list(Path(run_dir).glob('h5_solutions/merged_selfcalcycle000_*.h5'))
            self.assertEqual(len(merged), 1)
            best, expected = soltab_values(best_h5), soltab_values(merged[0])
            self.assertEqual(best.keys(), expected.keys())
            for name in best:
                np.testing.assert_array_equal(best[name], expected[name])

    def test_diverged_calibration_cycle_zero_is_best(self):
        # the noise check stops at cycle 1, the best earlier cycle is 0: identity solutions
        with tempfile.TemporaryDirectory() as run_dir:
            run_facetselfcal(run_dir, '--stop', '3', '--stop-noise-increase-factor', '0.01')
            best_h5 = self.check_best_outputs(run_dir, 0)
            with tables.open_file(str(best_h5)) as f:
                self.assertEqual(sorted(f.root.sol000._v_groups), ['amplitude000', 'phase000'])
                for name, value in (('phase000', 0.), ('amplitude000', 1.)):
                    st = f.get_node('/sol000/' + name)
                    self.assertEqual(st.val.attrs['AXES'], b'time,freq,ant,dir')
                    self.assertTrue(np.all(st.val[:] == value))
                    self.assertTrue(np.all(st.weight[:] == 1.))


if __name__ == '__main__':
    if os.environ.get(RUN_ENV):
        # facetselfcal without the neural network: score 99.9, as when no model is available; the run child
        # starts this script again (sys.argv[0]) with the same environment, so it runs without it as well
        early_stopping._initialize_nn_model = lambda nn_model_cache, skip_neural_network: None
        early_stopping._get_predict_score = lambda images, cycle: 99.9
        facetselfcal()
    else:
        unittest.main()
