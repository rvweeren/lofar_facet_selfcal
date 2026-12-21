"""Tests for the WSClean log parser and niter diagnostics (submods/auto_niter.py) and the log copy of run()."""
import io
import json
import logging
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from submods import auto_niter
from submods.auto_niter import command_settings, diagnose, parse_wsclean_log
from submods.runtime_utils import COMMAND_LOG_HEADER, get_logger, run

get_logger().addHandler(logging.NullHandler())  # the expected warnings are not printed

CMD = ('wsclean -size 1152 1152 -mgain 0.75 -join-channels -channels-out 2 -auto-mask 2.5 '
       '-auto-threshold 0.5 {extra}-name fits_images/img_000 -scale 0.25arcsec -nmiter 12 -niter {niter} a.ms')


def log(body, niter=15000, extra='-multiscale '):
    return COMMAND_LOG_HEADER + CMD.format(niter=niter, extra=extra) + '\n' + body


# multi-scale clean that stops at niter; WSClean then starts one more (empty) major cycle
MULTISCALE_NITER = """\
 == Deconvolving (1) ==
Estimated standard deviation of background noise: 1.16 mJy
Starting multi-scale cleaning. Start peak=85.3 mJy, major iteration threshold=21.3 mJy
Iteration 52, scale 0 px : 30.1 mJy at 10,10
Minor loop finished, continuing cleaning after inversion/prediction round.
 == Deconvolving (2) ==
Estimated standard deviation of background noise: 440.3 µJy
Starting multi-scale cleaning. Start peak=21.0 mJy, major iteration threshold=5.25 mJy
Iteration 470, scale 0 px : 6.0 mJy at 10,10
Minor loop finished, continuing cleaning after inversion/prediction round.
 == Deconvolving (3) ==
Estimated standard deviation of background noise: 174.11 µJy
Starting multi-scale cleaning. Start peak=5.2 mJy, major iteration threshold=1.3 mJy
Iteration 3582, scale 0 px : 1.4 mJy at 10,10
Minor loop finished, continuing cleaning after inversion/prediction round.
 == Deconvolving (4) ==
Estimated standard deviation of background noise: 60 µJy
Starting multi-scale cleaning. Start peak=1.3 mJy, major iteration threshold=325 µJy
Iteration 15000, scale 19 px : 126.49 µJy at 573,601
Cleaning finished because maximum number of iterations was reached.
 == Deconvolving (5) ==
Estimated standard deviation of background noise: 52.98 µJy
Starting multi-scale cleaning. Start peak=126.31 µJy, major iteration threshold=31.58 µJy
Cleaning finished because maximum number of iterations was reached.
5 major iterations were performed.
Inversion: 00:00:12.862211, prediction: 00:00:11.501380, deconvolution: 00:00:23.687073
"""

# Hogbom clean that stops at niter within a major cycle
HOGBOM_NITER = """\
 == Deconvolving (1) ==
Estimated standard deviation of background noise: 100 µJy
Iteration 100: 10 mJy at 1,1
Stopped on peak 1 mJy, because the minor-loop threshold was reached. Continuing cleaning after inversion/prediction round.
 == Deconvolving (2) ==
Estimated standard deviation of background noise: 60 µJy
Performed 15000 iterations in total, 3320 in this major iteration with sub-minor optimization.
Stopped on peak -143.61 µJy, because maximum number of iterations was reached.
Maximum number of minor deconvolution iterations was reached: not continuing deconvolution.
2 major iterations were performed.
"""

# reaches the auto-mask threshold, continues in the mask, and finishes at the final threshold
COMPLETED = """\
 == Deconvolving (1) ==
Estimated standard deviation of background noise: 55.54 µJy
Starting multi-scale cleaning. Start peak=-233.24 µJy, major iteration threshold=145.71 µJy (final)
Iteration 6263, scale 0 px : 150 µJy at 1,1
Cleaning finished because the final threshold was reached.
Auto-masking threshold reached; continuing next major iteration with deeper threshold and mask.
 == Deconvolving (2) ==
Estimated standard deviation of background noise: 50 µJy
Starting multi-scale cleaning. Start peak=157.05 µJy, major iteration threshold=25 µJy (final)
Iteration 9000, scale 0 px : 40 µJy at 1,1
Cleaning finished because the final threshold was reached.
2 major iterations were performed.
"""

# parallel deconvolution: a sub-image below its threshold still reports "maximum number of iterations"
PARALLEL_TRAP = """\
 == Deconvolving (1) ==
Estimated standard deviation of background noise: 5 µJy
 Starting multi-scale cleaning. Start peak=21.89 mJy, major iteration threshold=22.95 mJy
 Cleaning finished because maximum number of iterations was reached.
 Starting multi-scale cleaning. Start peak=91.79 mJy, major iteration threshold=22.95 mJy
(7) Iteration 67, scale 0 px : 21.89 mJy at 433,417
 Cleaning finished because the final threshold was reached.
9 / 9 sub-images finished: Deconvolution finished.
 Cleaning finished because maximum number of iterations was reached.
1 major iterations were performed.
"""


# Hogbom clean with -join-channels (WSClean 3.8): no 'Start peak' or 'Iteration' lines; timing table
HOGBOM_38 = """\
 == Deconvolving (1) ==
Estimated standard deviation of background noise: 124.61 µJy
Initial peak: 400 mJy at 511,511
Next major iteration at: 96.2 mJy
Performed 73 iterations in total, 73 in this major iteration with sub-minor optimization.
Stopped on peak 96.18 mJy, because the minor-loop threshold was reached. Continuing cleaning after inversion/prediction round.
 == Deconvolving (2) ==
Estimated standard deviation of background noise: 73.41 µJy
Initial peak: 48.21 mJy at 511,511
Next major iteration at: 12.05 mJy
Performed 214 iterations in total, 141 in this major iteration with sub-minor optimization.
Stopped on peak 12.05 mJy, because the minor-loop threshold was reached. Continuing cleaning after inversion/prediction round.
Continuing image-based deconvolution with auto-mask.
Initial peak: -10.94 mJy at 513,514
Next major iteration at: 2.74 mJy
Performed 375 iterations in total, 161 in this major iteration with sub-minor optimization.
Stopped on peak 2.71 mJy, because the minor-loop threshold was reached. Continuing cleaning after inversion/prediction round.
 == Deconvolving (3) ==
Estimated standard deviation of background noise: 65.65 µJy
Initial peak: 3.1 mJy at 511,511
Next major iteration at: 935 µJy
Performed 1003 iterations in total, 628 in this major iteration with sub-minor optimization.
Stopped on peak 934.98 µJy, because the minor-loop threshold was reached. Continuing cleaning after inversion/prediction round.
 == Deconvolving (4) ==
Estimated standard deviation of background noise: 61.45 µJy
Initial peak: 1.2 mJy at 511,511
Next major iteration at: 300 µJy
Performed 3000 iterations in total, 1997 in this major iteration with sub-minor optimization.
Stopped on peak 518.63 µJy, because maximum number of iterations was reached.
Auto-masking threshold reached; continuing next major iteration with deeper threshold and mask.
Maximum number of minor deconvolution iterations was reached: not continuing deconvolution.
Job timings of the whole run (wall time 87.756 s):
  job type         jobs   wall (s)  total run (s)  longest (s)
  invert             72     12.031         68.970        1.118
  predict            60     11.183         60.921        1.340
  deconvolution       5      2.392          2.392        0.612
"""


class ParserTests(unittest.TestCase):
    def test_hogbom_wsclean38(self):
        d = diagnose(parse_wsclean_log(log(HOGBOM_38, niter=3000, extra='-parallel-deconvolution 1024 ')))
        self.assertEqual(d['reason'], 'niter')
        self.assertEqual(d['iterations'], 3000)
        self.assertAlmostEqual(d['t_last'], 518.63e-6)
        self.assertEqual(len(d['points']), 3)  # the cycle that stopped at niter is not a fit point
        self.assertAlmostEqual(d['points'][1][0], 2.74e-3)  # deepest threshold of the cycle
        self.assertIsNotNone(d['beta_unmasked_fit'])
        self.assertAlmostEqual(d['times']['deconvolution'], 2.392)
        self.assertAlmostEqual(d['times']['inversion'], 12.031)

    def test_multiscale_niter_stop(self):
        d = diagnose(parse_wsclean_log(log(MULTISCALE_NITER)))
        self.assertEqual(d['reason'], 'niter')
        self.assertEqual(d['iterations'], 15000)
        self.assertEqual(d['n_major'], 5)
        # residual peak from the start of the empty major cycle after the stop
        self.assertAlmostEqual(d['t_last'], 126.31e-6)
        self.assertAlmostEqual(d['t_end'], 0.5 * 52.98e-6)
        self.assertAlmostEqual(d['ratio'], 126.31 / (0.5 * 52.98), places=4)
        # the stop is below the auto-mask threshold (2.5 sigma): masked stage, no masked cycles to fit
        self.assertAlmostEqual(d['t_automask'], 2.5 * 52.98e-6)
        self.assertEqual(d['beta'], auto_niter.BETA_MASKED_DEFAULT)
        self.assertIsNotNone(d['beta_unmasked_fit'])
        self.assertAlmostEqual(d['n_needed'], 15000 * d['ratio'] ** auto_niter.BETA_MASKED_DEFAULT)
        self.assertEqual(d['suggested'] % 1000, 0)
        self.assertTrue(1.5 * 15000 <= d['suggested'] <= 4 * 15000)
        self.assertAlmostEqual(d['times']['deconvolution'], 23.687073)
        self.assertIsNotNone(d['extra_deconvolution_time'])

    def test_hogbom_niter_stop(self):
        d = diagnose(parse_wsclean_log(log(HOGBOM_NITER, extra='')))
        self.assertEqual(d['reason'], 'niter')
        self.assertEqual(d['iterations'], 15000)
        self.assertAlmostEqual(d['t_last'], 143.61e-6)
        self.assertIsNone(d['beta_fit'])  # too few major cycles: default slope
        self.assertEqual(d['beta'], auto_niter.BETA_MASKED_DEFAULT)

    def test_two_stage_extrapolation(self):
        # stop above the auto-mask threshold: unmasked slope down to it, masked slope below it
        d = diagnose(parse_wsclean_log(log(MULTISCALE_NITER.replace('Start peak=126.31 µJy', 'Start peak=1 mJy'))))
        t_am = 2.5 * 52.98e-6
        expected = 15000 * (1e-3 / t_am) ** d['beta_unmasked'] * (t_am / d['t_end']) ** d['beta_masked']
        self.assertAlmostEqual(d['n_needed'], expected)
        self.assertEqual(d['beta_masked'], auto_niter.BETA_MASKED_DEFAULT)
        self.assertIsNotNone(d['n_automask'])

    def test_completed_run(self):
        d = diagnose(parse_wsclean_log(log(COMPLETED)))
        self.assertEqual(d['reason'], 'threshold')
        self.assertIsNone(d['ratio'])
        self.assertIsNone(d['suggested'])

    def test_parallel_subimage_message_is_ignored(self):
        d = diagnose(parse_wsclean_log(log(PARALLEL_TRAP, niter=150000,
                                           extra='-multiscale -parallel-deconvolution 1200 ')))
        self.assertTrue(d['parallel'])
        self.assertEqual(d['iterations'], 67)
        self.assertEqual(d['reason'], 'threshold')

    def test_no_threshold_gives_no_suggestion(self):
        text = log(MULTISCALE_NITER).replace('-auto-mask 2.5 -auto-threshold 0.5 ', '')
        d = diagnose(parse_wsclean_log(text))
        self.assertEqual(d['reason'], 'niter')
        self.assertIsNone(d['t_end'])
        self.assertIsNone(d['suggested'])
        self.assertIn('no threshold', d['rule'])

    def test_close_to_target_gives_no_suggestion(self):
        text = log(MULTISCALE_NITER.replace('Start peak=126.31 µJy', 'Start peak=28 µJy'))
        d = diagnose(parse_wsclean_log(text))
        self.assertEqual(d['reason'], 'niter')
        self.assertIsNone(d['suggested'])

    def test_carriage_returns(self):
        text = log(MULTISCALE_NITER.replace('\n', '\r\n').replace(
            ' == Deconvolving (2) ==', '0%....10%....100%\r == Deconvolving (2) =='))
        self.assertEqual(diagnose(parse_wsclean_log(text))['iterations'], 15000)

    def test_automask_nmiter_stop(self):
        # WSClean stops a fixed number of major cycles after the auto-mask threshold (-auto-mask-nmiter)
        body = """\
 == Deconvolving (1) ==
Estimated standard deviation of background noise: 1 mJy
Starting multi-scale cleaning. Start peak=50 mJy, major iteration threshold=12.5 mJy
Iteration 200, scale 0 px : 13 mJy at 10,10
Minor loop finished, continuing cleaning after inversion/prediction round.
 == Deconvolving (2) ==
Estimated standard deviation of background noise: 1 mJy
Starting multi-scale cleaning. Start peak=12.4 mJy, major iteration threshold=3.1 mJy
Iteration 900, scale 0 px : 2.5 mJy at 10,10
Auto-masking threshold reached; continuing next major iteration with deeper threshold and mask.
 == Deconvolving (3) ==
Estimated standard deviation of background noise: 1 mJy
Starting multi-scale cleaning. Start peak=2.4 mJy, major iteration threshold=1.2 mJy
Iteration 2400, scale 0 px : 1.3 mJy at 10,10
Minor loop finished, continuing cleaning after inversion/prediction round.
 == Deconvolving (4) ==
Estimated standard deviation of background noise: 1 mJy
Starting multi-scale cleaning. Start peak=1.25 mJy, major iteration threshold=0.9 mJy
Iteration 3100, scale 0 px : 0.95 mJy at 10,10
Minor loop finished, continuing cleaning after inversion/prediction round.
Performed 2 major iterations after reaching the auto-mask threshold. The stopping criterion is 2: not continuing deconvolution.
4 major iterations were performed.
"""
        parsed = parse_wsclean_log(log(body))
        self.assertEqual(parsed['events'][-1], 'automask_nmiter')
        d = diagnose(parsed)
        self.assertEqual(d['reason'], 'auto-mask-nmiter')
        self.assertIsNone(d['suggested'])
        self.assertGreater(d['ratio'], 1.0)
        entry = {'niter': 15000, 'images': [d]}
        self.assertEqual(auto_niter.decide_next(entry, None, 150000),
                         (15000, 'WSClean -auto-mask-nmiter was the limit'))

    def test_unknown_format(self):
        d = diagnose(parse_wsclean_log('nothing useful here\n'), command_settings('wsclean -niter 1000'))
        self.assertEqual(d['reason'], 'unknown')
        self.assertIsNone(d['suggested'])

    def test_command_settings(self):
        s = command_settings('wsclean -niter 500 -nmiter 3 -threshold 1mJy -local-rms-window 50 '
                             '-parallel-deconvolution 600 -multiscale x.ms')
        self.assertEqual((s['niter'], s['nmiter']), (500, 3))
        self.assertAlmostEqual(s['threshold'], 1e-3)
        self.assertTrue(s['local_rms'] and s['parallel'] and s['multiscale'])


class NiterCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def test_state_file_and_restart_from_earlier_cycle(self):
        args = {'imager': 'WSCLEAN', 'imagename': 'img_', 'niter': 15000, 'stack': False}
        for cycle in range(3):
            path = Path(auto_niter.wsclean_logfile('img_%03d' % cycle))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(log(MULTISCALE_NITER if cycle < 2 else COMPLETED))
            with redirect_stdout(io.StringIO()):
                auto_niter.niter_check(cycle, [], args, images=['img_%03d' % cycle])
        state = json.loads(Path(auto_niter.STATE_FILE).read_text())
        self.assertEqual(sorted(state['cycles']), ['0', '1', '2'])
        self.assertEqual(state['cycles']['0']['reason'], 'niter')
        self.assertEqual(state['cycles']['2']['reason'], 'threshold')
        # a restart from cycle 1 drops the entries of the later cycles
        with redirect_stdout(io.StringIO()):
            auto_niter.niter_check(1, [], args, images=['img_001'])
        state = json.loads(Path(auto_niter.STATE_FILE).read_text())
        self.assertEqual(sorted(state['cycles']), ['0', '1'])
        # the start of a run drops the cycles it replaces at once (the report reads the file)
        self.assertEqual(auto_niter.drop_cycles(1), 1)
        self.assertEqual(sorted(auto_niter.read_state()['cycles']), ['0'])
        self.assertEqual(auto_niter.drop_cycles(0), 1)
        self.assertEqual(auto_niter.read_state()['cycles'], {})

    def test_missing_log(self):
        args = {'imager': 'WSCLEAN', 'imagename': 'img_', 'niter': 1000, 'stack': False}
        entry = auto_niter.niter_check(0, [], args, images=['img_000'])
        self.assertEqual(entry['reason'], 'no log')


def _entry(niter, images):
    return {'niter': niter, 'images': images}


def _image(reason='niter', suggested=40000, sigma=1e-4, rule='formula'):
    return {'reason': reason, 'suggested': suggested, 'sigma': sigma, 'rule': rule}


class DecideNextTests(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(auto_niter.decide_next(_entry(15000, [_image()]), None, 150000), (40000, 'formula'))

    def test_largest_over_images(self):
        entry = _entry(15000, [_image(suggested=30000), _image(suggested=50000, rule='x8 maximum')])
        self.assertEqual(auto_niter.decide_next(entry, None, 150000), (50000, 'x8 maximum'))

    def test_threshold_reached_keeps_niter(self):
        value, rule = auto_niter.decide_next(_entry(15000, [_image('threshold', None)]), None, 150000)
        self.assertEqual(value, 15000)
        self.assertIn('final threshold', rule)

    def test_no_threshold_keeps_niter(self):
        image = _image(suggested=None, rule='no threshold: niter is the stopping criterion')
        self.assertEqual(auto_niter.decide_next(_entry(15000, [image]), None, 150000)[0], 15000)

    def test_noise_guard(self):
        prev = _entry(15000, [_image(sigma=1.0e-4)])
        value, rule = auto_niter.decide_next(_entry(15000, [_image(sigma=1.1e-4)]), prev, 150000)
        self.assertEqual(value, 15000)
        self.assertIn('noise rose', rule)
        # a small rise is allowed
        self.assertEqual(auto_niter.decide_next(_entry(15000, [_image(sigma=1.04e-4)]), prev, 150000)[0], 40000)

    def test_limit(self):
        value, rule = auto_niter.decide_next(_entry(15000, [_image(suggested=60000)]), None, 50000)
        self.assertEqual(value, 50000)
        self.assertIn('limit', rule)
        value, rule = auto_niter.decide_next(_entry(50000, [_image(suggested=200000)]), None, 50000)
        self.assertEqual(value, 50000)
        self.assertIn('at the --auto-niter-max limit', rule)

    def test_niter_max_default(self):
        self.assertEqual(auto_niter.niter_max({'niter_start': 15000}), 150000)
        self.assertEqual(auto_niter.niter_max({'niter_start': 15000, 'auto_niter_max': 20000}), 20000)


class SettingsTests(unittest.TestCase):
    OLD = auto_niter.clean_settings(CMD.format(niter=15000, extra='-multiscale '), wrnnls=False)

    def changes(self, extra, args=None, same_cycle=True, wrnnls=False, cmd=CMD):
        new = auto_niter.clean_settings(cmd.format(niter=99, extra=extra), wrnnls=wrnnls)
        return auto_niter.settings_changes(self.OLD, new, args or {}, same_cycle=same_cycle)

    def test_settings_read(self):
        self.assertEqual(self.OLD['-size'], '1152 1152')
        self.assertTrue(self.OLD['-multiscale'])
        self.assertEqual(self.OLD['-auto-mask'], '2.5')
        self.assertNotIn('-niter', self.OLD)
        self.assertFalse(self.OLD['facets'])

    def test_same_settings(self):
        self.assertEqual(self.changes('-multiscale '), [])  # niter does not count

    def test_user_changes(self):
        self.assertTrue(any(c.startswith('-multiscale:') for c in self.changes('')))  # multiscale switched off
        self.assertTrue(self.changes('-multiscale ', cmd=CMD.replace('1152 1152', '2048 2048')))
        self.assertTrue(self.changes('-multiscale -taper-tukey 30 '))  # taper without --auto-tapertukey

    def test_automatic_upgrades_do_not_count(self):
        args = {'auto_tapertukey': True, 'auto_ddpsfgrid': True, 'update_channelsout': True, 'auto_wrnnls': True}
        extra = '-multiscale -taper-tukey 30 -maxuv-l 50000 -parallel-deconvolution 384 '
        self.assertEqual(self.changes(extra, args, wrnnls=True, cmd=CMD.replace('-channels-out 2', '-channels-out 6')), [])

    def test_auto_mask_per_cycle(self):
        cmd = CMD.replace('-auto-mask 2.5', '-auto-mask 3.0')
        self.assertTrue(self.changes('-multiscale ', cmd=cmd))  # same cycle: a change
        self.assertEqual(self.changes('-multiscale ', same_cycle=False, cmd=cmd), [])  # previous cycle: per-cycle list


class AutoNiterRunTests(unittest.TestCase):
    """niter_check, update_niter and the restart functions together, on log files in a temporary run directory."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    @staticmethod
    def write_log(cycle, body, niter=15000, extra='-multiscale '):
        path = Path(auto_niter.wsclean_logfile('img_%03d' % cycle))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(log(body, niter=niter, extra=extra))

    @staticmethod
    def args(**kw):
        args = {'imager': 'WSCLEAN', 'imagename': 'img_', 'niter': 15000, 'niter_start': 15000, 'stack': False,
                'auto_niter': True}
        args.update(kw)
        return args

    def check(self, cycle, args):
        with redirect_stdout(io.StringIO()):
            entry = auto_niter.niter_check(cycle, [], args, images=['img_%03d' % cycle])
            auto_niter.update_niter(cycle, args)
        return entry

    def test_niter_raised_then_kept(self):
        args = self.args()
        self.write_log(0, MULTISCALE_NITER)
        entry = self.check(0, args)
        self.assertEqual((entry['next'], args['niter']), (56000, 56000))
        self.write_log(1, COMPLETED, niter=56000)
        entry = self.check(1, args)
        self.assertEqual((entry['next'], args['niter']), (56000, 56000))  # reached the threshold: kept
        state = json.loads(Path(auto_niter.STATE_FILE).read_text())
        self.assertEqual((state['niter_start'], state['niter_max'], state['auto_niter']), (15000, 150000, True))

    def test_off_reports_only(self):
        args = self.args(auto_niter=False)
        self.write_log(0, MULTISCALE_NITER)
        entry = self.check(0, args)
        self.assertNotIn('next', entry)
        self.assertEqual(args['niter'], 15000)

    def restart(self, start, args, extra='-multiscale ', wrnnls=False):
        args['wrnnls_active'] = wrnnls
        with redirect_stdout(io.StringIO()):
            auto_niter.restart_niter(start, args)
            cmd = CMD.format(niter=0, extra=extra).split(' -nmiter')[0]
            return auto_niter.restart_settings_check(cmd, 'fits_images/img_%03d' % start, start, args['niter'], args)

    def earlier_run(self):
        args = self.args()
        self.write_log(0, MULTISCALE_NITER)
        self.check(0, args)
        return args

    def test_restart_same_settings_keeps_niter(self):
        self.earlier_run()
        args = self.args()
        self.assertEqual(self.restart(1, args), 56000)
        self.assertEqual(args['niter'], 56000)

    def test_restart_changed_settings_resets(self):
        self.earlier_run()
        args = self.args()
        with self.assertLogs(get_logger(), level='WARNING'):
            self.assertEqual(self.restart(1, args, extra=''), 15000)  # multiscale switched off
        self.assertEqual(args['niter'], 15000)
        self.write_log(1, COMPLETED, niter=15000, extra='')
        entry = self.check(1, args)
        self.assertTrue(entry['reset'])

    def test_restart_again_after_reset(self):
        # the image of cycle 1 made after a reset does not count: the value of cycle 0 belongs to the
        # settings of cycle 0, so a second restart with the changed settings resets again
        self.earlier_run()
        args = self.args()
        with self.assertLogs(get_logger(), level='WARNING'):
            self.restart(1, args, extra='')
        self.write_log(1, COMPLETED, niter=15000, extra='')
        self.check(1, args)
        args = self.args()
        with self.assertLogs(get_logger(), level='WARNING'):
            self.assertEqual(self.restart(1, args, extra=''), 15000)

    def test_no_noise_guard_after_reset(self):
        # new settings (here no multiscale) can raise the noise; the earlier run's noise does not count
        self.earlier_run()
        args = self.args()
        with self.assertLogs(get_logger(), level='WARNING'):
            self.restart(1, args, extra='')
        self.write_log(1, MULTISCALE_NITER.replace('52.98 µJy', '80 µJy'), niter=15000, extra='')
        entry = self.check(1, args)
        self.assertTrue(entry['reset'])
        self.assertGreater(entry['next'], 15000)
        self.assertEqual(args['niter'], entry['next'])

    def test_restart_with_new_start_niter(self):
        self.earlier_run()
        args = self.args(niter=20000, niter_start=20000)
        self.assertEqual(self.restart(1, args), 20000)

    def test_restart_start_niter_of_the_deciding_run(self):
        # a later restart with another --niter rewrote the top-level starting niter; a restart with the
        # original --niter still continues from the value of cycle 0
        self.earlier_run()
        state = json.loads(Path(auto_niter.STATE_FILE).read_text())
        state['niter_start'] = 20000
        Path(auto_niter.STATE_FILE).write_text(json.dumps(state))
        self.assertEqual(self.restart(1, self.args()), 56000)

    def test_restart_from_earlier_cycle(self):
        # the earlier run reached cycle 2; a restart at cycle 1 compares with its own image of cycle 1
        args = self.earlier_run()
        self.write_log(1, MULTISCALE_NITER, niter=56000)
        self.check(1, args)
        args = self.args()
        self.assertEqual(self.restart(1, args), 56000)

    def test_restart_without_auto_niter_in_earlier_run(self):
        args = self.args(auto_niter=False)
        self.write_log(0, MULTISCALE_NITER)
        self.check(0, args)
        args = self.args()
        self.assertEqual(self.restart(1, args), 56000)


class RunLogfileTests(unittest.TestCase):
    def test_output_copied_and_passed_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            logfile = os.path.join(tmp, 'sub', 'out.log')
            command = '%s -c "import sys; sys.stdout.write(\'a\\\\rb\\\\n\'); sys.stderr.write(\'err\\\\n\')"' % sys.executable
            run(command, logfile=logfile)
            with open(logfile, newline='') as f:  # keep the carriage returns
                text = f.read()
            self.assertTrue(text.startswith(COMMAND_LOG_HEADER))
            self.assertIn('a\rb\n', text)
            self.assertIn('err', text)

    def test_failure_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(Exception):
                    run('exit 3', logfile=os.path.join(tmp, 'out.log'))


if __name__ == '__main__':
    unittest.main()
