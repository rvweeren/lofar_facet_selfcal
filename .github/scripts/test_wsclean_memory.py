"""Tests for the WSClean -in-memory decision (submods/wsclean_memory.py)."""
import os
import tempfile
import unittest
from unittest import mock

from submods import wsclean_memory as wm
from submods.wsclean_cmdline import WSCleanCommand

GB = 10 ** 9


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


class FakeSystem:
    """A fake /proc/meminfo, /proc/self/cgroup and cgroup tree in a temporary directory."""

    def __init__(self, tmp, memavailable_gb=470, cgroup_lines='0::/slurm/job_1/step_0\n'):
        self.meminfo = os.path.join(tmp, 'meminfo')
        self.proc_cgroup = os.path.join(tmp, 'cgroup')
        self.root = os.path.join(tmp, 'sys_fs_cgroup')
        write(self.meminfo, 'MemTotal: 527000000 kB\nMemAvailable: {} kB\n'.format(int(memavailable_gb * 1e6)))
        write(self.proc_cgroup, cgroup_lines)
        os.makedirs(self.root, exist_ok=True)

    def available(self, environ=None, user_limit_gb=None):
        return wm.available_memory(user_limit_gb=user_limit_gb, environ=environ or {}, meminfo=self.meminfo,
                                   proc_cgroup=self.proc_cgroup, cgroup_root=self.root)


class AvailableMemory(unittest.TestCase):
    def test_node_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            available, _, limiting = FakeSystem(tmp).available()
        self.assertAlmostEqual(available / GB, 470 * 1.024, places=1)
        self.assertTrue(limiting.startswith('node MemAvailable'))

    def test_nested_cgroup_v2_limit_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeSystem(tmp)
            job = os.path.join(fake.root, 'slurm', 'job_1')
            write(os.path.join(job, 'memory.max'), str(64 * GB))
            write(os.path.join(job, 'memory.current'), str(10 * GB))
            write(os.path.join(job, 'memory.stat'), 'anon 1\nactive_file {}\ninactive_file {}\n'.format(1 * GB, 3 * GB))
            write(os.path.join(job, 'step_0', 'memory.max'), 'max')
            write(os.path.join(fake.root, 'slurm', 'memory.max'), 'max')
            available, _, limiting = fake.available()
        self.assertEqual(available, 64 * GB - (10 * GB - 4 * GB))
        self.assertIn('job_1', limiting)

    def test_cgroup_v1(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeSystem(tmp, cgroup_lines='5:cpuset:/x\n4:memory:/user/job\n0::/\n')
            job = os.path.join(fake.root, 'memory', 'user', 'job')
            write(os.path.join(job, 'memory.limit_in_bytes'), str(32 * GB))
            write(os.path.join(job, 'memory.usage_in_bytes'), str(2 * GB))
            write(os.path.join(fake.root, 'memory', 'memory.limit_in_bytes'), str(2 ** 63 - 4096))
            available, _, _ = fake.available()
        self.assertEqual(available, 30 * GB)

    def test_unlimited_cgroup_and_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeSystem(tmp, cgroup_lines='0::/not/visible\n')
            write(os.path.join(fake.root, 'memory.max'), 'max')
            available, _, limiting = fake.available()
        self.assertTrue(limiting.startswith('node MemAvailable'))

    def test_cgroup_limit_above_physical_memory_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeSystem(tmp, cgroup_lines='0::/user.slice\n')
            write(os.path.join(fake.root, 'user.slice', 'memory.max'), str(600 * GB))
            write(os.path.join(fake.root, 'user.slice', 'memory.current'), str(300 * GB))
            available, _, limiting = fake.available()
        self.assertTrue(limiting.startswith('node MemAvailable'))

    def test_slurm(self):
        self.assertEqual(wm.slurm_limit({'SLURM_MEM_PER_NODE': '64000'}), 64 * GB)
        self.assertEqual(wm.slurm_limit({'SLURM_MEM_PER_NODE': '100G'}), 100 * GB)
        self.assertEqual(wm.slurm_limit({'SLURM_MEM_PER_CPU': '4000', 'SLURM_CPUS_ON_NODE': '16'}), 64 * GB)
        self.assertIsNone(wm.slurm_limit({}))
        with tempfile.TemporaryDirectory() as tmp:
            available, _, limiting = FakeSystem(tmp).available(environ={'SLURM_MEM_PER_NODE': '16000'})
        self.assertLess(available, 16 * GB)
        self.assertTrue(limiting.startswith('SLURM'))

    def test_user_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            available, _, limiting = FakeSystem(tmp).available(user_limit_gb=8)
        self.assertLess(available, 8 * GB)
        self.assertTrue(limiting.startswith('--max-memory-GB'))


class Estimates(unittest.TestCase):
    def test_gridded_correlations(self):
        self.assertEqual(wm.gridded_correlations('wsclean -pol i -gridder wgridder'), 1)
        self.assertEqual(wm.gridded_correlations('wsclean -pol i -apply-facet-solutions a.h5 amplitude000,phase000 '
                                                 '-diagonal-visibilities'), 2)
        self.assertEqual(wm.gridded_correlations('wsclean -pol i -apply-facet-solutions a.h5 x '
                                                 '-scalar-visibilities'), 1)
        self.assertEqual(wm.gridded_correlations('wsclean -pol i -apply-facet-solutions a.h5 x'), 4)
        self.assertEqual(wm.gridded_correlations('wsclean -pol iquv -join-polarizations'), 4)
        self.assertEqual(wm.gridded_correlations('wsclean -gridder idg -idg-mode cpu -pol i'), 4)

    def test_estimate(self):
        # one MS: 1e6 rows x 100 channels, 4 correlations, Stokes I, 1 output channel, read alone
        est = wm.estimate_inmemory_bytes([(10 ** 6, 10 ** 8, 4)], 1, channels_out=1)
        steady = 10 ** 8 * 20 + 10 ** 6 * (wm.BYTES_PER_ROW + wm.BYTES_PER_ROW_PART)
        raw = 10 ** 8 * 4 * 12 + 10 ** 6 * wm.BYTES_PER_ROW
        self.assertEqual(est, steady + raw)
        # with parallel reading only the largest MSs count for the raw rows
        sizes = [(1, 100, 4), (1, 300, 4), (1, 200, 4)]
        est2 = wm.estimate_inmemory_bytes(sizes, 1, parallel_reordering=2)
        est1 = wm.estimate_inmemory_bytes(sizes, 1, parallel_reordering=1)
        self.assertEqual(est2 - est1, 200 * 4 * 12 + wm.BYTES_PER_ROW)

    def test_decision(self):
        sizes = [(10 ** 6, 10 ** 9, 4)]  # ~ 20 GB gridded + 48 GB raw
        with mock.patch.object(wm, 'ms_visibility_count', side_effect=sizes * 4):
            with mock.patch.object(wm, 'available_memory', return_value=(500 * GB, 'x', 'node')):
                use, msg = wm.decide_in_memory('auto', 'wsclean -pol i', ['a.ms'], 1024, 6)
                self.assertTrue(use, msg)
            with mock.patch.object(wm, 'available_memory', return_value=(64 * GB, 'x', 'cgroup')):
                use, msg = wm.decide_in_memory('auto', 'wsclean -pol i', ['a.ms'], 1024, 6)
                self.assertFalse(use, msg)
                self.assertIn('cgroup', msg)
        self.assertFalse(wm.decide_in_memory('False', '', [], 1024, 1)[0])
        self.assertTrue(wm.decide_in_memory('True', '', [], 1024, 1)[0])

    def test_beam_allows_in_memory(self):
        self.assertEqual(wm.on_disk_options('wsclean -pol i -apply-primary-beam -use-differential-lofar-beam'), [])
        self.assertEqual(wm.on_disk_options('wsclean -apply-facet-beam -facet-regions f.reg'), [])
        self.assertEqual(wm.on_disk_options('wsclean -pol i -gridder wgridder'), [])
        self.assertTrue(wm.decide_in_memory('True', 'wsclean -apply-facet-beam -facet-regions f.reg', ['a.ms'], 1024, 1)[0])

    def test_idg_blocks_in_memory(self):
        self.assertEqual(wm.on_disk_options('wsclean -gridder idg -grid-with-beam'), ['-grid-with-beam', '-gridder idg'])
        self.assertEqual(wm.on_disk_options('wsclean -gridder idg'), ['-gridder idg'])
        for mode in ('auto', 'True'):
            use, msg = wm.decide_in_memory(mode, 'wsclean -gridder idg -grid-with-beam', ['a.ms'], 1024, 1)
            self.assertFalse(use)
            self.assertIn('idg', msg)

    def test_no_verified_version(self):
        self.assertFalse(wm.in_memory_verified((3, 8)))
        self.assertFalse(wm.in_memory_verified((9, 9)))
        with mock.patch.object(wm, 'INMEMORY_MIN_WSCLEAN_VERSION', (3, 10)):
            self.assertFalse(wm.in_memory_verified((3, 9)))
            self.assertTrue(wm.in_memory_verified((3, 10, 1)))

    def test_unreadable_ms(self):
        with mock.patch.object(wm, 'ms_visibility_count', side_effect=RuntimeError('no table')):
            use, msg = wm.decide_in_memory('auto', 'wsclean -pol i', ['a.ms'], 1024, 1)
        self.assertFalse(use)
        self.assertIn('no table', msg)


class CommandParse(unittest.TestCase):
    def test_in_memory_takes_no_value(self):
        cmd = WSCleanCommand('wsclean -size 10 10 -in-memory -name x a.ms b.ms')
        self.assertTrue(cmd.has('-in-memory'))
        self.assertEqual(cmd.mslist, ['a.ms', 'b.ms'])


if __name__ == '__main__':
    unittest.main()
