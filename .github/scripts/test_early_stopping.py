import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tables

from facetselfcal.supervisor import main as facetselfcal
from submods.h5_helpers.make_template_h5 import set_identity_solutions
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

    def assert_identity(self, h5):
        """Amplitudes 1 (cross-hands 0), other solutions 0 and weights 1."""
        with tables.open_file(str(h5)) as f:
            for name, st in f.root.sol000._v_groups.items():
                self.assertTrue(np.all(st.weight[:] == 1.))
                if not name.startswith('amplitude'):
                    self.assertTrue(np.all(st.val[:] == 0.))
                    continue
                axes = st.val.attrs['AXES'].decode('utf8').split(',')
                if 'pol' not in axes:
                    self.assertTrue(np.all(st.val[:] == 1.))
                    continue
                values = np.moveaxis(st.val[:], axes.index('pol'), 0)
                for pol, val in zip(st.pol[:], values):
                    self.assertTrue(np.all(val == (0. if pol in (b'XY', b'YX', b'RL', b'LR') else 1.)), pol)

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
            self.assert_identity(self.check_best_outputs(run_dir, 0))

    def test_identity_solutions_polarizations(self):
        # amplitudes 1 for the parallel hands and 0 for the cross-hands, also without polarization axis
        for pols in (None, ['XX', 'YY'], ['XX', 'XY', 'YX', 'YY'], ['RR', 'RL', 'LR', 'LL']):
            for pol_first in (False, True):
                with self.subTest(pols=pols, pol_first=pol_first), tempfile.TemporaryDirectory() as run_dir:
                    h5 = os.path.join(run_dir, 'test.h5')
                    axes, shape = ['time', 'freq', 'ant', 'dir'], [3, 2, 4, 1]
                    if pols:
                        position = 0 if pol_first else len(axes)
                        axes.insert(position, 'pol')
                        shape.insert(position, len(pols))
                    with tables.open_file(h5, 'w') as f:
                        for name in ('phase000', 'amplitude000', 'tec000'):
                            st = f.create_group('/sol000', name, createparents=True)
                            if pols:
                                f.create_array(st, 'pol', np.array(pols, dtype='S2'))
                            for array in ('val', 'weight'):
                                f.create_array(st, array, np.full(shape, np.nan, dtype='f4'))
                                st._f_get_child(array).attrs['AXES'] = ','.join(axes).encode('utf8')
                    set_identity_solutions(h5)
                    self.assert_identity(h5)


if __name__ == '__main__':
    if os.environ.get(RUN_ENV):
        # facetselfcal without the neural network: score 99.9, as when no model is available; the run child
        # starts this script again (sys.argv[0]) with the same environment, so it runs without it as well
        early_stopping._initialize_nn_model = lambda nn_model_cache, skip_neural_network: None
        early_stopping._get_predict_score = lambda images, cycle: 99.9
        facetselfcal()
    else:
        unittest.main()
