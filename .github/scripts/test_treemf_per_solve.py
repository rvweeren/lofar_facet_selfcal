"""Tests for the treemf options set per --soltype-list entry (facetselfcal arguments, config
values, the solver command per solve and the input checks)."""
import argparse
import os
import tempfile
import unittest

from facetselfcal.arguments import build_parser, option_parser
from submods.input_checks import check_treemf_fr, check_treemf_per_solve
from submods.run_control import config_value, flag_values, option_value_error
from submods.treemf.command import TREEMF_PER_SOLVE, treemf_command, treemf_solve_settings

THREE = ['treemf', 'scalarcomplexgain', 'treemf']


def parse(*opts):
    """facetselfcal options parsed from the command line, with a measurement set last."""
    return vars(option_parser(['--soltype-list=' + str(THREE)] + list(opts) + ['x.ms']))


def keys(cmd):
    return dict(t.split('=', 1) for t in cmd.split() if t.startswith('ddecal.treemf.'))


class TestArguments(unittest.TestCase):
    def test_defaults_match(self):
        a = parse()
        for key, default in TREEMF_PER_SOLVE.items():
            self.assertEqual(a[key], default, key)

    def test_lists_and_single_values(self):
        a = parse('--treemf-tecmax=[4,None,1.5]', '--treemf-model', "['tec+phase+delay',None,'tec']",
                  '--treemf-delayadapt=2', '--treemf-tecprior', 'none')
        self.assertEqual(a['treemf_tecmax'], [4.0, None, 1.5])
        self.assertEqual(a['treemf_model'], ['tec+phase+delay', None, 'tec'])
        self.assertEqual(a['treemf_delayadapt'], 2)
        self.assertEqual(a['treemf_tecprior'], 'none')

    def test_switches(self):
        # a switch given alone before the measurement set must not take it as its value
        a = vars(option_parser(['--treemf-propagate', 'x.ms']))
        self.assertIs(a['treemf_propagate'], True)
        self.assertEqual(a['ms'], ['x.ms'])
        self.assertIs(parse('--no-treemf-delayshare')['treemf_delayshare'], False)
        self.assertEqual(parse('--treemf-offsetshare=[True,None,False]')['treemf_offsetshare'],
                         [True, None, False])
        self.assertIs(parse('--no-treemf-tiecore')['treemf_tiecore'], False)
        self.assertEqual(parse('--treemf-tiecore=[True,None,False]')['treemf_tiecore'], [True, None, False])
        a = vars(option_parser(['--treemf-tiecore', 'x.ms']))
        self.assertEqual((a['treemf_tiecore'], a['ms']), (True, ['x.ms']))
        for bad in (['--treemf-propagate', '[True,None,False]', 'x.ms'],
                    ['--treemf-tecmax=banana', 'x.ms'],
                    ['--treemf-delayadapt=1.5', 'x.ms'],
                    ['--treemf-propagate=[1,0]', 'x.ms'],
                    ['--treemf-tiecore', '[True,None,False]', 'x.ms'],
                    ['--treemf-delayshare', '--no-treemf-delayshare', 'x.ms']):
            with self.assertRaises(SystemExit, msg=str(bad)):
                option_parser(bad)

    def test_config_values(self):
        """Config-file lines (key = value) are checked against the same types."""
        parser_actions = build_parser()._actions
        actions = {action.dest: action for action in parser_actions}
        flags = flag_values(parser_actions)
        good = {'treemf_tecmax': '[4.0,None,1.0]', 'treemf_tecmax ': '2', 'treemf_model': "['tec',None,'tec']",
                'treemf_propagate': 'True', 'treemf_delayshare': '[True,None,False]', 'treemf_delayshare ': 'False',
                'treemf_tiecore': '[True,None,False]', 'treemf_tiecore ': 'False',
                'treemf_tec3': "'auto'", 'treemf_delayadapt': '[1,None,0]', 'treemf_fr': "['tied',None,'free']"}
        for key, raw in good.items():
            key = key.strip()
            self.assertIsNone(option_value_error(key, raw, config_value(raw), actions[key], flags), key + raw)
        bad = {'treemf_tecmax': "'x'", 'treemf_propagate': '[1,2]', 'treemf_delayadapt': '1.5'}
        for key, raw in bad.items():
            self.assertIsNotNone(option_value_error(key, raw, config_value(raw), actions[key], flags), key + raw)


class TestSolveSettings(unittest.TestCase):
    def args(self, **kw):
        a = dict(TREEMF_PER_SOLVE, soltype_list=THREE, treemf_fr='none', DDE=False)
        a.update(kw)
        return a

    def test_settings_per_solve(self):
        a = self.args(treemf_model="['tec+phase+delay',None,'tec']", treemf_tecmax=[4.0, None, None],
                      treemf_propagate=[True, None, False], treemf_delaycentre='track', treemf_delayadapt=1)
        s0, s2 = treemf_solve_settings(a, 0), treemf_solve_settings(a, 2)
        self.assertEqual((s0['treemf_model'], s0['treemf_tecmax'], s0['treemf_propagate']),
                         ('tec+phase+delay', 4.0, True))
        self.assertEqual(s2['treemf_tecmax'], TREEMF_PER_SOLVE['treemf_tecmax'])  # None: the default
        self.assertEqual(s0['treemf_delaycentre'], 'track')
        # a model without a delay does not use the delay centre or the adaptation
        self.assertEqual((s2['treemf_delaycentre'], s2['treemf_delayadapt'], s2['treemf_delaysigma']),
                         ('zero', 0, None))
        k0 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=0))
        k2 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=2))
        self.assertEqual(k0['ddecal.treemf.delaycentre'], 'track')
        self.assertEqual(k0['ddecal.treemf.delayadapt'], '1')
        self.assertEqual(k0['ddecal.treemf.propagate'], 'True')
        self.assertNotIn('ddecal.treemf.delaycentre', k2)
        self.assertNotIn('ddecal.treemf.delayadapt', k2)
        self.assertEqual((k2['ddecal.treemf.model'], k2['ddecal.treemf.propagate']), ('tec', 'False'))

    def test_bandpass_per_solve(self):
        a = self.args(treemf_bandpass="['measure',None,'none']")
        k0 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=0))
        k2 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=2))
        self.assertEqual(k0['ddecal.treemf.bandpass'], 'measure')
        self.assertNotIn('ddecal.treemf.bandpass', k2)  # 'none': the solver default, not passed
        self.assertEqual(parse('--treemf-bandpass', 'measure')['treemf_bandpass'], 'measure')
        with tempfile.TemporaryDirectory() as tmp:
            txt = os.path.join(tmp, 'Bandpass_LBA.txt')  # a file name keeps its case
            open(txt, 'w').close()
            a = self.args(treemf_bandpass=[txt, None, 'MEASURE'], treemf_bandpass_intl=[2.0, None, None])
            check_treemf_per_solve(a)
            k0 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=0))
            k2 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=2))
            self.assertEqual((k0['ddecal.treemf.bandpass'], k0['ddecal.treemf.bandpass_intl']), (txt, '2.0'))
            self.assertEqual(k2['ddecal.treemf.bandpass'], 'measure')
            self.assertNotIn('ddecal.treemf.bandpass_intl', k2)
            for kw in (dict(treemf_bandpass=[txt, None, None], treemf_bandpass_intl=[0.0, None, None]),
                       dict(treemf_bandpass=['measure', None, None], treemf_bandpass_intl=[2.0, None, None]),
                       dict(treemf_bandpass=[os.path.join(tmp, 'missing.txt'), None, None])):
                with self.assertRaises(Exception, msg=str(kw)):
                    check_treemf_per_solve(self.args(**kw))

    def test_search_per_solve(self):
        a = self.args(treemf_search="['AUTO',None,'none']")
        check_treemf_per_solve(a)
        self.assertEqual(keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=0))['ddecal.treemf.search'], 'auto')
        self.assertNotIn('ddecal.treemf.search', keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=2)))
        self.assertEqual(parse('--treemf-search', 'always')['treemf_search'], 'always')
        with self.assertRaises(ValueError):
            treemf_command('DP3 msin=x.ms', a, dirs=[[0.1, 0.2], [0.3, 0.4]], soltypenumber=0)
        for kw in (dict(treemf_model='tec+phase'), dict(treemf_tec3='12.5'), dict(treemf_fr=['tied', 'none', 'none'])):
            check_treemf_per_solve(self.args(**{'treemf_search': ['auto', None, 'none'], **kw}))
        for kw in (dict(treemf_search='yes'), dict(treemf_model='tec'), dict(treemf_tecprior='none'),
                   dict(treemf_tec3='auto'), dict(treemf_propagate=True), dict(DDE=True),
                   dict(treemf_fr=['free', 'none', 'none'])):
            with self.assertRaises(Exception, msg=str(kw)):
                check_treemf_per_solve(self.args(**{'treemf_search': ['auto', None, 'none'], **kw}))

    def test_tiecore_per_solve(self):
        for value, want in ((True, ('True', 'True')), (False, ('False', 'False')),
                            ([True, None, False], ('True', 'False')), ('[False,None,None]', ('False', 'True'))):
            a = self.args(treemf_tiecore=value)
            check_treemf_per_solve(a)
            got = tuple(keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=i))['ddecal.treemf.tiecore']
                        for i in (0, 2))
            self.assertEqual(got, want, str(value))

    def test_dd_keys_per_solve(self):
        a = self.args(treemf_delayshare=[True, None, False], treemf_offsetshare='[False,None,True]',
                      treemf_tec3="['auto',None,'0']", treemf_tec3_ddprofile=['all', None, None])
        dirs = [[1.0, 0.5], [1.01, 0.5]]
        k0 = keys(treemf_command('DP3 msin=x.ms', a, dirs=dirs, soltypenumber=0))
        k2 = keys(treemf_command('DP3 msin=x.ms', a, dirs=dirs, soltypenumber=2))
        self.assertEqual((k0['ddecal.treemf.delayshare'], k0['ddecal.treemf.offsetshare']), ('True', 'False'))
        self.assertEqual((k2['ddecal.treemf.delayshare'], k2['ddecal.treemf.offsetshare']), ('False', 'True'))
        self.assertEqual((k0['ddecal.treemf.tec3'], k0['ddecal.treemf.tec3_ddprofile']), ('auto', 'all'))
        self.assertNotIn('ddecal.treemf.tec3', k2)

    def test_input_checks(self):
        check_treemf_per_solve(self.args())
        check_treemf_per_solve(self.args(treemf_model=['tec+phase+delay', None, 'tec'], treemf_delaycentre='track'))
        # the delay centre of a solve without a delay is not used, so --DDE does not refuse it
        check_treemf_per_solve(self.args(treemf_model=['tec', None, 'tec'], treemf_delaycentre='track', DDE=True))
        with tempfile.TemporaryDirectory() as tmp:
            fof2 = os.path.join(tmp, 'fof2.txt')
            open(fof2, 'w').close()
            check_treemf_per_solve(self.args(treemf_tec3=['auto', None, '0'], treemf_tec3_fof2file=[fof2, None, None]))
            bad = [dict(treemf_tecmax=[4.0, None]),
                   dict(treemf_model=['tec', None, 'banana']),
                   dict(treemf_tecmax=[4.0, None, 0.0]),
                   dict(treemf_tecprior=['geometric', None, 'wide']),
                   dict(treemf_propagate=[True, None, 'maybe']),
                   dict(treemf_tiecore=[True, None, 'maybe']),
                   dict(treemf_tiecore=[True, False]),
                   dict(treemf_delaysigma=[None, None, -1.0], treemf_model='tec+delay'),
                   dict(treemf_delaycentre=['track', None, 'missing.h5']),
                   dict(treemf_delayadapt=[1, None, 0], DDE=True),
                   dict(treemf_delaytrack_fallback=[1.5, None, 0], treemf_delaycentre='track'),
                   dict(treemf_delaytrack_fallback=[-1, None, 0], treemf_delaycentre='track'),
                   dict(treemf_tec3=['auto', None, 'x']),
                   dict(treemf_tec3_fof2file=[fof2, None, None]),
                   dict(treemf_tec3_ddprofile=['bright', None, 'some']),
                   dict(treemf_bandpass=['measure', None, 'yes'])]
            for kw in bad:
                with self.assertRaises(Exception, msg=str(kw)):
                    check_treemf_per_solve(self.args(**kw))

    def test_delaytrack_fallback(self):
        a = self.args(treemf_delaycentre='track', treemf_delaytrack_fallback=[0, None, None])
        k0 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=0))
        k2 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=2))
        self.assertEqual(k0['ddecal.treemf.delaytrack_fallback'], '0')
        self.assertEqual(k2['ddecal.treemf.delaytrack_fallback'], '2')
        self.assertNotIn('ddecal.treemf.delaytrack_fallback',
                         keys(treemf_command('DP3 msin=x.ms', self.args(), soltypenumber=0)))
        self.assertEqual(parse('--treemf-delaytrack-fallback=[1,None,0]')['treemf_delaytrack_fallback'], [1, None, 0])

    def test_clock_model_keys(self):
        """--treemf-delaycentre clock passes the clock keys; the tracker's delay model is passed with
        the tracker, and the clock keys also when only the tracker uses the clock model."""
        a = self.args(treemf_delaycentre=['clock', None, 'zero'], treemf_clock_sigma=[3.0, None, None],
                      treemf_timetrack=[False, None, True], treemf_timetrack_delaymodel=[None, None, 'clock'])
        k0 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=0))
        k2 = keys(treemf_command('DP3 msin=x.ms', a, soltypenumber=2))
        self.assertEqual(k0['ddecal.treemf.delaycentre'], 'clock')
        self.assertEqual((k0['ddecal.treemf.clock_sigma'], k0['ddecal.treemf.clock_ratemax'],
                          k0['ddecal.treemf.clock_minseg']), ('3.0', '60.0', '30.0'))
        self.assertNotIn('ddecal.treemf.timetrack_delaymodel', k0)
        self.assertNotIn('ddecal.treemf.delaycentre', k2)
        self.assertNotIn('ddecal.treemf.clock_sigma', k2)
        self.assertEqual((k2['ddecal.treemf.timetrack_delaymodel'], k2['ddecal.treemf.clock_ratemax']),
                         ('clock', '60.0'))
        none = keys(treemf_command('DP3 msin=x.ms', self.args(), soltypenumber=0))
        self.assertFalse([k for k in none if 'clock' in k])
        check_treemf_per_solve(self.args(treemf_delaycentre='clock', treemf_timetrack=True,
                                         treemf_timetrack_delaymodel='clock'))
        with self.assertRaises(Exception):
            check_treemf_per_solve(self.args(treemf_clock_ratemax=0.0))
        with self.assertRaises(Exception):
            check_treemf_per_solve(self.args(treemf_timetrack=True, treemf_timetrack_delaymodel="spline"))

    def test_fr_list_from_the_parser(self):
        """--treemf-fr as the parser gives it (a list object) goes through the Faraday-rotation checks."""
        a = parse("--treemf-fr=['free',None,'free']")
        self.assertEqual(a['treemf_fr'], ['free', None, 'free'])
        a.update(DDE=False, preapplyH5_list=[None], preapplybandpassH5_list=[None])
        check_treemf_fr(a, [])
        a['treemf_fr'] = ['free', None, 'tied']
        with self.assertRaises(Exception):
            check_treemf_fr(a, [])


if __name__ == '__main__':
    unittest.main()
