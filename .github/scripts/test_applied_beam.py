"""Tests for the applied-beam keywords and the checks of --meerkat-beam-model holography."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table  # noqa: E402

from submods import applied_beam as AB  # noqa: E402
from submods import input_checks as IC  # noqa: E402
from submods.wsclean_cmdline import FIXED_ARITY, WSCleanCommand  # noqa: E402
from submods.wsclean_wrnnls import PREDICT_KEEP, PREDICT_KEEP_FACETS  # noqa: E402

POINTING = (3.40909345, 0.48183208)            # FIELD DELAY_DIR / REFERENCE_DIR
POINTING_WRAPPED = (POINTING[0] - 2 * np.pi, POINTING[1])  # the same direction, RA 2 pi lower
SHIFTED = (3.41, 0.49)                         # PHASE_DIR after a phase shift


def make_ms(path, telescope='MeerKAT', phase_dir=POINTING, delay_dir=POINTING, reference_dir=POINTING,
            columns=('DATA',), meerkatcal=None):
    """Small MS with complex data columns, one FIELD row and a telescope name."""
    desc = maketabdesc([makearrcoldesc(c, 0j, ndim=2, valuetype='complex') for c in columns])
    default_ms(path, desc).close()
    with table(path + '::OBSERVATION', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('TELESCOPE_NAME', 0, telescope)
    with table(path + '::FIELD', readonly=False, ack=False) as t:
        t.addrows(1)
        for col, d in (('PHASE_DIR', phase_dir), ('DELAY_DIR', delay_dir), ('REFERENCE_DIR', reference_dir)):
            t.putcell(col, 0, np.array([d]))
    if meerkatcal is not None:
        with table(path, readonly=False, ack=False) as t:
            t.putkeyword('MEERKATCAL_APPLIED', meerkatcal)
            t.putkeyword('MEERKATCAL_FRAME', 'sky')
    return path


def options(**kw):
    base = dict(meerkat_beam_model='holography', makeimage_fullpol=False, DDE=False, disable_primary_beam=False)
    base.update(kw)
    return base


def check(args, mslist):
    with mock.patch.object(IC, 'terminal_print'):
        IC.check_meerkat_holography_beam(args, mslist, test_wsclean=False)


class AppliedBeamKeywordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def ms(self, name, **kw):
        return make_ms(os.path.join(self.tmp.name, name), **kw)

    def test_write_read_dp3_layout(self):
        ms = self.ms('a.ms')
        self.assertIsNone(AB.read_applied_beam(ms, 'DATA'))
        AB.write_applied_beam(ms, 'DATA', 'Full', POINTING)
        with table(ms, ack=False) as t:
            kw = t.getcolkeywords('DATA')
        self.assertEqual(kw['LOFAR_APPLIED_BEAM_MODE'], 'Full')
        self.assertEqual(kw['LOFAR_APPLIED_BEAM_DIR']['refer'], 'J2000')
        self.assertEqual(kw['LOFAR_APPLIED_BEAM_DIR']['m0']['unit'], 'rad')
        read = AB.read_applied_beam(ms, 'DATA')
        self.assertEqual(read['mode'], 'Full')
        np.testing.assert_allclose(read['direction'], POINTING)

    def test_none_mode_needs_no_direction(self):
        ms = self.ms('a.ms')
        AB.write_applied_beam(ms, 'DATA', 'None')
        self.assertEqual(AB.read_applied_beam(ms, 'DATA'), {'mode': 'None', 'direction': None})
        with self.assertRaises(ValueError):
            AB.write_applied_beam(ms, 'DATA', 'Full')

    def test_separation_ra_wrap(self):
        self.assertLess(AB.separation_arcsec(POINTING, POINTING_WRAPPED), 1e-3)
        self.assertTrue(AB.same_applied_beam({'mode': 'Full', 'direction': POINTING},
                                             {'mode': 'full', 'direction': POINTING_WRAPPED}))
        self.assertFalse(AB.same_applied_beam({'mode': 'Full', 'direction': POINTING},
                                              {'mode': 'Full', 'direction': SHIFTED}))
        self.assertFalse(AB.same_applied_beam({'mode': 'Full', 'direction': POINTING},
                                              {'mode': 'None', 'direction': None}))

    def test_sync_imaged_column(self):
        ms = self.ms('a.ms', columns=('DATA', 'CORRECTED_DATA'))
        self.assertFalse(AB.sync_applied_beam(ms, 'CORRECTED_DATA'))  # DATA has no keywords
        AB.write_applied_beam(ms, 'DATA', 'Full', POINTING)
        self.assertTrue(AB.sync_applied_beam(ms, 'CORRECTED_DATA'))
        self.assertFalse(AB.sync_applied_beam(ms, 'CORRECTED_DATA'))  # already the same
        # a DP3 run from a column without keywords sets the mode to None: corrected again
        AB.write_applied_beam(ms, 'CORRECTED_DATA', 'None')
        self.assertTrue(AB.sync_applied_beam(ms, 'CORRECTED_DATA'))
        self.assertTrue(AB.same_applied_beam(AB.read_applied_beam(ms, 'CORRECTED_DATA'),
                                             AB.read_applied_beam(ms, 'DATA')))
        self.assertFalse(AB.sync_applied_beam(ms, 'WRNNLS_DATA'))  # column does not exist
        self.assertFalse(AB.sync_applied_beam(ms, 'DATA'))


class HolographyCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def ms(self, name, **kw):
        return make_ms(os.path.join(self.tmp.name, name), **kw)

    def test_polynomial_changes_nothing(self):
        ms = self.ms('plain.ms')
        check(options(meerkat_beam_model='polynomial'), [ms])
        self.assertIsNone(AB.read_applied_beam(ms, 'DATA'))

    def test_meerkatcal_output_backfilled_at_pointing(self):
        # phase-shifted meerkatcal output: the keywords go to DELAY_DIR, not the new phase centre
        ms = self.ms('cal.ms', phase_dir=SHIFTED, meerkatcal='feedswap,a.h5,parang')
        check(options(), [ms])
        kw = AB.read_applied_beam(ms, 'DATA')
        self.assertEqual(kw['mode'], 'Full')
        self.assertLess(AB.separation_arcsec(kw['direction'], POINTING), 1e-3)
        self.assertGreater(AB.separation_arcsec(kw['direction'], SHIFTED), 10.)

    def test_existing_keywords_kept(self):
        ms = self.ms('kw.ms')
        AB.write_applied_beam(ms, 'DATA', 'None')
        check(options(), [ms])
        self.assertEqual(AB.read_applied_beam(ms, 'DATA')['mode'], 'None')

    def test_plain_meerkat_refused(self):
        ms = self.ms('plain.ms')
        with self.assertRaises(Exception) as ctx:
            check(options(), [ms])
        self.assertIn('setbeam', str(ctx.exception))
        self.assertIsNone(AB.read_applied_beam(ms, 'DATA'))

    def test_meerkatcal_without_parang_refused(self):
        ms = self.ms('cal.ms', meerkatcal='feedswap,a.h5')
        with self.assertRaises(Exception):
            check(options(), [ms])

    def test_other_dish_telescopes_untouched(self):
        mk = self.ms('mk.ms', meerkatcal='feedswap,parang')
        vla = self.ms('vla.ms', telescope='EVLA')
        check(options(), [mk, vla])
        self.assertIsNone(AB.read_applied_beam(vla, 'DATA'))

    def test_aperture_array_refused(self):
        mk = self.ms('mk.ms', meerkatcal='feedswap,parang')
        lofar = self.ms('lofar.ms', telescope='LOFAR')
        with self.assertRaises(Exception):
            check(options(), [mk, lofar])

    def test_fullpol_warns_not_refused(self):
        ms = self.ms('mk.ms', meerkatcal='feedswap,parang')
        with mock.patch.object(IC, 'get_logger') as logger:
            check(options(makeimage_fullpol=True), [ms])
            logger.return_value.warning.assert_called_once()
        check(options(makeimage_fullpol=True, DDE=True), [ms])

    def test_wsclean_test_failure_refused(self):
        ms = self.ms('mk.ms', meerkatcal='feedswap,parang')
        with mock.patch.object(IC, 'meerkat_holography_available',
                               return_value=(False, 'unknown beam model')), \
                mock.patch.object(IC, 'terminal_print'):
            with self.assertRaises(Exception) as ctx:
                IC.check_meerkat_holography_beam(options(), [ms])
        self.assertIn('unknown beam model', str(ctx.exception))


class WSCleanOptionTests(unittest.TestCase):
    def test_beam_model_in_facet_predict(self):
        self.assertEqual(FIXED_ARITY['-beam-model'], 1)
        self.assertNotIn('-beam-model', PREDICT_KEEP)
        cmd = WSCleanCommand(('wsclean -size 100 100 -facet-regions f.reg -apply-facet-beam '
                              '-beam-model MEERKAT_HOLOGRAPHY -facet-beam-update 120 -name x a.ms').split())
        kept = cmd.copy().keep(PREDICT_KEEP + PREDICT_KEEP_FACETS)
        self.assertEqual(kept.get('-beam-model'), ['MEERKAT_HOLOGRAPHY'])
        self.assertEqual(kept.mslist, ['a.ms'])


if __name__ == '__main__':
    unittest.main()
