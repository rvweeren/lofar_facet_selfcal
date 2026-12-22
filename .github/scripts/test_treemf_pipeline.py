"""Tests for the tied Faraday rotation passes pipelined per slow-RM block (submods/treemf/pipeline.py,
DP3_Python_treeMF.fr_run_pipelined)."""
import contextlib
import io
import multiprocessing as mp
import os
import random
import shutil
import signal
import tempfile
import unittest

import numpy as np

from submods.treemf import DP3_Python_treeMF as drv
from submods.treemf import feed
from submods.treemf.pipeline import MAX_STREAMS, PassPipeline


class FakeFeed:
    """A read-ahead that reads one interval per step into a ring of cap intervals."""
    live = 0

    def __init__(self, n, cap):
        self.n, self.cap, self.nread = n, cap, 0
        self.taken = np.zeros(n, bool)
        self.freed = self.failed = False

    def start(self, q, ctx, tag=0):
        FakeFeed.live += 1

    def step(self):
        lo = int(np.argmin(self.taken)) if not self.taken.all() else self.n
        if self.nread < min(self.n, lo + self.cap):
            self.nread += 1

    def ready(self, ivals):
        return all(i < self.nread for i in ivals)

    def release(self, ivals):
        self.taken[ivals] = True

    def all_taken(self):
        return bool(self.taken.all())

    def dead(self):
        return self.failed

    def reading(self):
        return self.nread < self.n

    def memory(self):
        return 100

    def free(self):
        assert not self.freed
        self.freed = True
        FakeFeed.live -= 1


class TestPassPipeline(unittest.TestCase):
    def simulate(self, seed, nworker, cap, block_of, npass=4, room=lambda extra: True, again=0.0):
        """Run the jobs with random durations; returns the start order as (pass, interval)."""
        rng = random.Random(seed)
        n = len(block_of)
        FakeFeed.live = 0
        pipe = PassPipeline(npass, range(n), block_of, lambda: FakeFeed(n, cap))
        pipe.start(None, None)
        left = {(p, b): block_of.count(b) for p in range(npass) for b in set(block_of)}
        for b in set(block_of):
            pipe.open_block(0, b, (0, b))
        running, started, steps = {}, [], 0
        while pipe.left() or running:
            steps += 1
            self.assertLess(steps, 100000, "no progress")
            pipe.open_feeds(room)
            self.assertLessEqual(FakeFeed.live, MAX_STREAMS)
            while len(running) < nworker:
                idx = pipe.next()
                if idx is None:
                    break
                f, p, i, state = pipe.take(idx)
                self.assertEqual(state, (p, block_of[i]))
                if p:  # the whole block has finished the pass before
                    self.assertEqual(left[p - 1, block_of[i]], 0)
                if f is not None:
                    f.release([i])
                running[idx] = (rng.randint(1, 30), p, i)
                started.append((p, i))
            for f in pipe.feeds:
                if f is not None and rng.random() < 0.7:
                    f.step()
            for idx, (t, p, i) in list(running.items()):
                if t > 1:
                    running[idx] = (t - 1, p, i)
                    continue
                del running[idx]
                if rng.random() < again:
                    started.remove((p, i))
                    pipe.again(idx)
                    continue
                pipe.finished(idx)
                left[p, block_of[i]] -= 1
                if left[p, block_of[i]] == 0 and p + 1 < npass:
                    pipe.open_block(p + 1, block_of[i], (p + 1, block_of[i]))
        pipe.open_feeds(room)
        self.assertEqual(FakeFeed.live, 0)  # every read-ahead has been freed
        self.assertEqual(pipe.passes_done, npass)
        self.assertEqual(sorted(started), [(p, i) for p in range(npass) for i in range(n)])
        return started

    def test_order_and_progress(self):
        block_of = [0] * 5 + [1] * 5 + [2] * 5 + [3] * 7
        overlap = False
        for seed in range(30):
            for nworker, cap in ((1, 1), (3, 2), (9, 3), (40, 3), (9, 16)):
                out = self.simulate(seed, nworker, cap, block_of)
                overlap |= [p for p, _ in out] != sorted(p for p, _ in out)
        self.assertTrue(overlap)  # a pass starts before the one before it has started all jobs
        self.simulate(1, 9, 3, block_of, again=0.2)  # stopped jobs run again
        # no memory for a second read-ahead: one after the other
        self.simulate(1, 9, 3, block_of, room=lambda extra: False)

    def test_single_worker_goes_pass_by_pass(self):
        out = self.simulate(0, 1, 3, [0, 0, 1, 1])
        self.assertEqual(out, [(p, i) for p in range(4) for i in range(4)])

    def test_stuck(self):
        pipe = PassPipeline(2, range(4), [0, 0, 1, 1], lambda: None)
        self.assertTrue(pipe.stuck())
        pipe.open_block(0, 1, None)
        self.assertFalse(pipe.stuck())


class TestPipelinedSolve(unittest.TestCase):
    """The driver with the blocks pipelined and pass by pass: the same output, bit for bit."""

    @classmethod
    def setUpClass(cls):
        from test_treemf_readahead import make_ms
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.ms = os.path.join(cls.tmp, "dd.ms")
        make_ms(cls.ms)  # 24 slots of 8 s
        cls.barrier = cls.solve("barrier", pipelined=False)

    @classmethod
    def solve(cls, tag, extra=(), pipelined=True, nproc=3, patch=None, job=None):
        """Two directions, 6 intervals of 32 s in 3 slow-RM blocks. Returns (arrays, log)."""
        import h5py
        h5 = os.path.join(cls.tmp, f"{tag}.h5")
        args = [f"msin={cls.ms}", "msin.datacolumn=DATA", "steps=[ddecal]", "ddecal.type=ddecal",
                "ddecal.mode=tec+phase+delay", "ddecal.modeldatacolumns=[MODEL_A,MODEL_B]",
                "ddecal.solint=4", "ddecal.solutions_per_direction=[2,1]", "ddecal.nchan=1",
                "ddecal.treemf.model=tec+phase", "ddecal.treemf.tecmax=0.5", "ddecal.treemf.fr=tied",
                "ddecal.treemf.fr_kappa=0.1", "ddecal.treemf.fr_term2=none", "ddecal.treemf.fr_slowblock=1.066",
                "ddecal.treemf.fr_tol=0", "ddecal.treemf.readahead=True", f"ddecal.h5parm={h5}",
                f"numthreads={nproc}"] + list(extra)
        orig = drv.MEM_FRESH_BYTES, drv.fr_pipelined, feed.read_model, drv.solve_chunk
        drv.MEM_FRESH_BYTES = 0
        if not pipelined:
            drv.fr_pipelined = lambda nblock: False
        if patch is not None:
            feed.read_model = patch
        if job is not None:
            drv.solve_chunk = job
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                drv.main(args)
        finally:
            drv.MEM_FRESH_BYTES, drv.fr_pipelined, feed.read_model, drv.solve_chunk = orig
            drv.G.clear()
        res = {}
        for fn in (h5, h5 + ".terms.h5"):
            with h5py.File(fn, "r") as f:
                for name, st in f["sol000"].items():
                    if isinstance(st, h5py.Group):
                        for k in ("val", "weight"):
                            res[os.path.basename(fn)[len(tag):], name, k] = st[k][()]
        with np.load(h5 + ".fr.npz") as z:
            res.update({k: z[k] for k in z.files})
        return res, out.getvalue()

    def check(self, out):
        a, b = self.barrier[0], out[0]
        self.assertEqual(sorted(map(str, a)), sorted(map(str, b)))
        self.assertEqual(a["slow_rm_blocks"].shape[:2], (3, 3))  # tied passes, blocks
        self.assertGreater(np.abs(a["slow_rm_blocks"]).max(), 0)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=str(k))

    @staticmethod
    def updates(log):
        return [ln.rsplit(" (", 1)[0] for ln in log.splitlines() if "slow RM update" in ln]

    def test_same_as_pass_by_pass(self):
        blog = self.barrier[1]
        self.assertEqual(len(self.updates(blog)), 2)
        for nproc in (1, 2, 5):
            out = self.solve(f"pipe{nproc}", nproc=nproc)
            self.check(out)
            self.assertEqual(self.updates(out[1]), self.updates(blog))
            for lab in ("free RM", "tied, pass 1", "tied, pass 2", "tied, pass 3"):
                self.assertIn(f"6/6 intervals ({lab}) done", out[1])
            self.assertEqual(out[1].count("at a time"), 1)  # one pool for all passes
        self.assertGreater(blog.count("at a time"), 1)
        self.check(self.solve("direct", ["ddecal.treemf.readahead=False"]))

    def test_convergence_test_keeps_the_passes_apart(self):
        _, log = self.solve("tol", ["ddecal.treemf.fr_tol=1e-9"])
        self.assertEqual(log.count("at a time"), 4)

    def test_reader_failure(self):
        calls = [0]
        orig = feed.read_model

        def failing(sel, r0, nr, info, column, reduce):
            if column == "MODEL_B":
                calls[0] += 1
                if calls[0] == 3:
                    raise RuntimeError("test: reader failure")
            return orig(sel, r0, nr, info, column, reduce)

        out = self.solve("failing", patch=failing)
        self.assertIn("test: reader failure", out[1])
        self.check(out)

    def test_killed_job_runs_again(self):
        orig = drv.solve_chunk
        flag = os.path.join(self.tmp, "killed")

        def killed_once(intervals):
            res = orig(intervals)
            if intervals == [3] and drv.G["fr_mode"] == "tied" and not os.path.exists(flag):
                open(flag, "w").close()
                os.kill(os.getpid(), signal.SIGKILL)
            return res

        out = self.solve("killed", job=killed_once)
        self.assertTrue(os.path.exists(flag))
        self.assertIn("its job runs again", out[1])
        self.check(out)


class TestFreeRing(unittest.TestCase):
    def test_memory_returned_while_mapped(self):
        """free() gives the pages back although a mapping of them exists (as in a running worker)."""
        import mmap
        a = feed._shared(np.uint8, (int(2e8),))
        a[:] = 1
        f = feed.SlotFeed.__new__(feed.SlotFeed)
        f.readers, f.flags, f.ring = [], np.zeros(2, int), [dict(x=a)]
        before = drv._own_rss()
        f.free()
        if hasattr(mmap, "MADV_REMOVE"):
            self.assertLess(drv._own_rss(), before - 1.5e8)
            self.assertEqual(int(a[::4096].max()), 0)

    def test_peak_of_a_worker_when_the_ring_is_freed(self):
        """The ring that a worker used and that is freed while it runs is not in its own peak
        memory; what it held itself during and after the conversion is."""
        ctx = mp.get_context("fork")
        a = feed._shared(np.uint8, (int(8e8),))
        a[:] = 1
        for during, after in ((3e8, 0), (0, 3e8)):
            f = feed.SlotFeed.__new__(feed.SlotFeed)
            f.readers, f.flags, f.ring = [], np.zeros(2, int), [dict(x=a)]
            f.index, f.taken = {0: 0}, feed._shared(np.uint8, (1,))
            q, converted, freed = ctx.Queue(), ctx.Event(), ctx.Event()

            def job(_):
                hold = np.ones(int(during) // 8)
                n = int(a[::4096].sum())
                del hold
                drv._ring_done(f, 0)
                converted.set()
                freed.wait(60)
                hold = np.ones(int(after) // 8)
                return n + 0 * len(hold)

            p = ctx.Process(target=drv._run_job, args=(job, 0, 0, q))
            p.start()
            self.assertTrue(converted.wait(60))
            self.assertEqual(int(f.taken[0]), 1)
            self.assertEqual(int(a[-1]), 1)  # the worker dropped its own mapping only
            f.free()
            freed.set()
            _, ok, _, peak = q.get(timeout=60)
            p.join()
            self.assertTrue(ok)
            self.assertGreater(peak, 2.5e8)
            self.assertLess(peak, 4.5e8)
            a[:] = 1

    def test_pipeline_uses_physical_cores(self):
        """numthreads above the physical cores does not start more processes in the pipeline."""
        seen = []
        orig = drv._scheduled_map, drv.make_feed, drv.worker_memory, drv.close_ms
        drv._scheduled_map = lambda fun, jobs, label, nmax, *a: seen.append(nmax)
        drv.make_feed = lambda needs, label: None
        drv.worker_memory = lambda label: (drv.MEM_FRESH_BYTES, "estimated")
        drv.close_ms = lambda: None
        try:
            drv.G.clear()
            drv.G.update(c=dict(nproc=64, ndir=3, treemf=dict(maxmem=None, fr="tied")), cores=5)
            drv.pipeline_map(None, 4, range(8), [0] * 4 + [1] * 4, "solve")
        finally:
            drv._scheduled_map, drv.make_feed, drv.worker_memory, drv.close_ms = orig
            drv.G.clear()
        self.assertEqual(seen, [5])


if __name__ == "__main__":
    unittest.main()
