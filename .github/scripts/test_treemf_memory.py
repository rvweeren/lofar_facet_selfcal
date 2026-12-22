"""Tests for the memory-aware worker processes of the treeMF driver (parallel_map, pool_size)."""
import os
import tempfile
import time
import unittest

from submods.treemf import DP3_Python_treeMF as drv


def configure(nproc=4, maxmem=None, nant=10, interval_vis=1000, ndir=1):
    drv.G.clear()
    drv.G.update(c=dict(nproc=nproc, ndir=ndir, treemf=dict(maxmem=maxmem, fr="none")),
                 S=dict(nant=nant, interval_vis=interval_vis))


def square(x):
    return x * x


def fail_on_three(x):
    if x == 3:
        raise ValueError("job three")
    return x


def concurrent_count(arg):
    """Job that records how many jobs run at the same time (files in a directory), holding
    nbytes of memory."""
    import numpy as np
    d, x, nbytes = arg
    marker = os.path.join(d, str(os.getpid()))
    open(marker, "w").close()
    n = len(os.listdir(d))
    hold = np.ones(int(nbytes) // 8)  # touched: resident
    time.sleep(0.3)
    n = max(n, len(os.listdir(d)))
    os.remove(marker)
    return n + 0 * hold[0]


def sum_of_big(x):
    """Job that reads the main process's array G['big'] (no write)."""
    return float(drv.G["big"].sum())


def grow_and_wait(q):
    import numpy as np
    x = np.ones(int(0.2e9) // 8)
    q.put(float(x[0]))
    time.sleep(60)


def killed_once(arg):
    """Job 2 is killed (as by the out-of-memory killer) the first time it runs."""
    d, x = arg
    flag = os.path.join(d, "killed")
    if x == 2 and not os.path.exists(flag):
        open(flag, "w").close()
        os.kill(os.getpid(), 9)
    time.sleep(0.2)
    return x


class TestParallelMap(unittest.TestCase):
    def test_small_jobs_use_the_pool(self):
        configure(nproc=3)
        self.assertLess(drv.worker_memory("solve")[0], drv.MEM_FRESH_BYTES)
        self.assertEqual(sorted(drv.parallel_map(square, range(10), "solve")), [x * x for x in range(10)])
        self.assertEqual(list(drv.parallel_map(square, range(10), "solve", ordered=True, chunksize=3)),
                         [x * x for x in range(10)])
        self.assertIn("solve", drv.G["worker_peak"])

    def test_large_jobs_scheduled(self):
        configure(nproc=3, nant=200)  # estimate above MEM_FRESH_BYTES: one process per job
        self.assertGreaterEqual(drv.worker_memory("solve")[0], drv.MEM_FRESH_BYTES)
        out = list(drv.parallel_map(square, range(7), "solve", ordered=True, chunksize=2))
        self.assertEqual(out, [x * x for x in range(7)])
        self.assertEqual(sorted(drv.parallel_map(square, range(7), "solve")), [x * x for x in range(7)])
        # a measured peak replaces the estimate for later pools of the same kind (any pass)
        self.assertEqual(drv.worker_memory("solve (update 2)")[1], "measured")
        with self.assertRaises(RuntimeError) as err:
            list(drv.parallel_map(fail_on_three, range(6), "other"))
        self.assertIn("job three", str(err.exception))

    def test_memory_cap_limits_concurrency(self):
        # jobs of 0.8 GB with a 2 GB cap: one at a time, before (estimate) and after (measured peak)
        # the first job has finished: two would need more than 80 % of the cap
        configure(nproc=8, nant=100, maxmem=2.0)
        with tempfile.TemporaryDirectory() as d:
            counts = list(drv.parallel_map(concurrent_count, [(d, x, 0.8e9) for x in range(4)], "solve"))
        self.assertEqual(max(counts), 1)
        # 1 % margin: the kernel's count of the resident memory is approximate
        self.assertGreater(drv.G["worker_peak"]["solve"], 0.79e9)
        configure(nproc=8, nant=100)  # no cap: several at a time on a node with free memory
        with tempfile.TemporaryDirectory() as d:
            counts = list(drv.parallel_map(concurrent_count, [(d, x, 1e6) for x in range(8)], "solve"))
        self.assertGreater(max(counts), 1)

    def test_shared_memory_of_the_main_process_not_counted(self):
        # the workers map the main process's array after the fork: their own memory is small,
        # in the pool (small jobs) and with one process per job (large jobs)
        import numpy as np
        for nant in (10, 200):
            configure(nproc=3, nant=nant)
            drv.G["big"] = np.ones(int(0.6e9) // 8)  # touched: resident in the main process
            out = sorted(drv.parallel_map(sum_of_big, range(4), "solve"))
            self.assertEqual(out, [float(len(drv.G["big"]))] * 4)
            self.assertLess(drv.G["worker_peak"]["solve"], 0.3e9)
            self.assertLess(drv.estimated_memory(), 0.3e9 if nant == 10 else 4e9)
        drv.G.pop("big", None)

    def test_shared_block_sums_not_in_the_base_of_a_worker(self):
        # a forked worker does not map the main process's shared memory (the block sums of the
        # delay track): its base is the main process's private memory, so its own memory while it
        # runs (_proc_own) is what it allocated, not that minus the shared memory
        import multiprocessing as mp
        from submods.treemf.delaytrack import shared_zeros
        sums = shared_zeros((int(0.6e9) // 4,))
        sums += 1.0  # touched: resident in the main process
        self.assertGreater(drv._own_rss() - drv._fork_base(), 0.5e9)
        ctx = mp.get_context("fork")
        q = ctx.Queue()
        p = ctx.Process(target=grow_and_wait, args=(q,))
        base = drv._fork_base()
        p.start()
        try:
            q.get(timeout=60)  # the child has allocated its 0.2 GB
            own = drv._proc_own(p.pid, base)
            self.assertGreater(own, 0.15e9)
            self.assertLess(own, 0.45e9)
        finally:
            p.terminate()
            p.join()
        del sums

    def test_killed_job_runs_again(self):
        configure(nproc=3, nant=200)
        with tempfile.TemporaryDirectory() as d:
            out = sorted(drv.parallel_map(killed_once, [(d, x) for x in range(5)], "solve"))
        self.assertEqual(out, list(range(5)))

    def test_pool_size(self):
        configure(nproc=64, nant=200, maxmem=10.0)
        n, per = drv.pool_size(100, "solve")
        self.assertEqual(n, max(1, int(drv.MEM_FRACTION * 10e9 // per)))
        configure(nproc=4)
        self.assertEqual(drv.pool_size(2, "solve")[0], 2)
        self.assertEqual(drv.pool_size(1, "solve")[0], 1)

    def test_several_directions_estimate(self):
        """Per direction less than the constant part with the read-ahead; more where the process
        reads the columns itself, and with shared terms."""
        def est(ndir, feed, fr="tied", shared=False):
            configure(nant=0, interval_vis=1e7, ndir=ndir)
            drv.G["c"].update(nsubs=[4] * ndir)
            drv.G["c"]["treemf"].update(fr=fr, delayshare_used=shared)
            drv.G["S"]["solint"] = 8
            drv.G["feed_active"] = feed
            return drv.estimated_memory()
        one = est(1, True)
        self.assertEqual(one, 2 * drv.MEM_BYTES_PER_VIS * 1e7)
        self.assertLess(est(14, True), 14 * one / 4)
        for fr in ("tied", "none"):
            self.assertGreater(est(14, False, fr), est(14, True, fr) + 14 * 32e7)  # the raw columns
            self.assertGreater(est(14, True, fr, True), est(14, True, fr))

    def test_several_directions_use_physical_cores(self):
        n = drv.physical_cores()
        self.assertGreaterEqual(n, 1)
        self.assertLessEqual(n, len(os.sched_getaffinity(0)))
        configure(nproc=10 * n)
        self.assertEqual(drv.max_processes(), 10 * n)
        configure(nproc=10 * n, ndir=2)
        self.assertEqual(drv.max_processes(), n)
        configure(nproc=1, ndir=2)
        self.assertEqual(drv.max_processes(), 1)

    def test_mapped_shared_memory_is_not_own_memory(self):
        """The pages of the read-ahead that a worker maps count with the read-ahead."""
        import multiprocessing as mp
        from submods.treemf.feed import _shared
        ring = _shared("f8", (int(0.4e9) // 8,))
        ring[:] = 1.0
        ctx = mp.get_context("fork")
        q = ctx.Queue()

        def job(x):
            return float(ring.sum())
        p = ctx.Process(target=drv._run_job, args=(job, 0, 0, q))
        p.start()
        _, ok, res, peak = q.get(timeout=60)
        p.join()
        self.assertTrue(ok)
        self.assertEqual(res, len(ring))
        self.assertLess(peak, 0.1e9)


if __name__ == "__main__":
    unittest.main()
