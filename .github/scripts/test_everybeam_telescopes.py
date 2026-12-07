"""Tests for the choice between the WSClean (EveryBeam) primary beam and the manual correction."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from submods import telescopes as T  # noqa: E402

TELESCOPE = {'vla1.ms': 'VLA', 'vla2.ms': 'VLA', 'mk.ms': 'MeerKAT', 'evla.ms': 'EVLA'}


class EveryBeamTelescopesTests(unittest.TestCase):
    def setUp(self):
        T._everybeam_support.clear()
        patcher = mock.patch.object(T, 'telescope_of', side_effect=lambda ms: TELESCOPE[ms])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(T._everybeam_support.clear)

    def test_no_check_without_optional_telescope(self):
        with mock.patch.object(T, '_everybeam_loads') as check:
            self.assertEqual(T.everybeam_telescopes(['mk.ms', 'evla.ms']), T.EVERYBEAM_TELESCOPES)
            check.assert_not_called()

    def test_vla_supported(self):
        with mock.patch.object(T, '_everybeam_loads', return_value=(True, '')) as check:
            beam = T.everybeam_telescopes(['mk.ms', 'vla1.ms', 'vla2.ms'])
            self.assertIn('VLA', beam)
            self.assertTrue(T.unique_telescopes(['mk.ms', 'vla1.ms']) <= beam)
            check.assert_called_once_with('vla1.ms')

    def test_vla_not_supported_checked_once(self):
        with mock.patch.object(T, '_everybeam_loads',
                               return_value=(False, 'telescope type VLA is not implemented')) as check:
            for _ in range(3):
                beam = T.everybeam_telescopes(['vla1.ms', 'evla.ms'])
                self.assertNotIn('VLA', beam)
                self.assertFalse(T.unique_telescopes(['vla1.ms', 'evla.ms']) <= beam)
            self.assertEqual(check.call_count, 1)
        # without the WSClean beam, VLA + EVLA images keep their shared manual correction
        self.assertEqual(T.pbcor_function_name({'VLA', 'EVLA'}), 'VLA_pbcor')


if __name__ == '__main__':
    unittest.main()
