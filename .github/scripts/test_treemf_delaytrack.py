"""Tests for the delay-bound check of the treeMF delay windows (submods/treemf/delaytrack.py):
the pile-up rule, and its restriction to some stations with a least number of solutions at the
edge (the fallback for stations whose delay track was rejected)."""
import unittest

import numpy as np

from submods.treemf.delaytrack import BlockStack, check_bound, shared_zeros

BOUND = 100e-9


def solutions(nint, edge):
    """Delays (nint, 3) inside the window of three stations, with the first `edge[a]` intervals
    of station a at the lower edge; all weights 1, centres 0, one block."""
    rng = np.random.default_rng(1)
    delay = rng.uniform(-0.8 * BOUND, 0.8 * BOUND, (nint, 3))
    for a, n in enumerate(edge):
        delay[:n, a] = -BOUND
    return delay, np.ones_like(delay), np.zeros_like(delay), np.zeros(nint, int)


class TestCheckBound(unittest.TestCase):
    def test_pile_up_moves_towards_it(self):
        shift, found = check_bound(*solutions(40, (20, 0, 0))[:3], BOUND, np.zeros(40, int))
        self.assertEqual(found, [(0, 0, -1, 0.5)])
        self.assertTrue(np.all(shift[:, 0] == -BOUND / 2))
        self.assertFalse(np.any(shift[:, 1:]))

    def test_only_the_given_stations(self):
        d, w, c, blk = solutions(40, (20, 20, 0))
        _, found = check_bound(d, w, c, BOUND, blk, ants=[1])
        self.assertEqual([a for _, a, _, _ in found], [1])

    def test_least_number_at_the_edge(self):
        # 2 of 5 solutions at the edge pass the fraction rule but not 5 solutions
        d, w, c, blk = solutions(5, (2, 0, 0))
        self.assertEqual(len(check_bound(d, w, c, BOUND, blk)[1]), 1)
        self.assertEqual(check_bound(d, w, c, BOUND, blk, minpile=5)[1], [])
        d, w, c, blk = solutions(40, (5, 0, 0))
        self.assertEqual(len(check_bound(d, w, c, BOUND, blk, minpile=5)[1]), 1)

    def test_both_edges_is_no_pile_up(self):
        d, w, c, blk = solutions(40, (10, 0, 0))
        d[10:20, 0] = BOUND
        self.assertEqual(check_bound(d, w, c, BOUND, blk)[1], [])


def fill(stack, nint, seed=1, nshort=0):
    """Random interval maps into stack: antenna 0 the reference (NaN), antenna 3 without data in
    every third interval."""
    rng = np.random.default_rng(seed)
    nant, ntec, ntau = stack.nant, stack.shape[2], stack.ntau
    for i in range(nint):
        maps = rng.standard_normal((nant, ntec, ntau)).astype(np.float32)
        maps[0] = np.nan
        if i % 3 == 0:
            maps[3] = np.nan
        lp = rng.standard_normal((nant, ntec)).astype(np.float32)
        stack.add(i // 4, maps, lp, i // 2 if nshort else None)


class TestBlockStack(unittest.TestCase):
    def test_threads_give_the_same_sums_and_track(self):
        nint, nant, ntec, ntau = 16, 6, 9, 32
        stacks = [BlockStack(nint // 4, nant, ntec, ntau, nperm=5, nshort=nint // 2, threads=t)
                  for t in (1, 4)]
        for st in stacks:
            fill(st, nint, nshort=nint // 2)
        one, four = stacks
        self.assertEqual(sorted(one.sums), [1, 2, 3, 4, 5])
        for a in one.sums:
            for p in range(one.nperm + 1):
                np.testing.assert_array_equal(one.block_sum(a, p), four.block_sum(a, p))
            np.testing.assert_array_equal(one.short[a], four.short[a])
        for k in ("lp", "count", "short_lp", "short_count"):
            np.testing.assert_array_equal(getattr(one, k), getattr(four, k))
        self.assertEqual(one.count[:, 3].sum(), nint - len(range(0, nint, 3)))
        taus = np.fft.fftfreq(ntau, 1 / (ntau * 10e-9))
        r1, r4 = one.track(taus, 15e-9, 0.5, 5.0), four.track(taus, 15e-9, 0.5, 5.0)
        np.testing.assert_array_equal(r1[0], r4[0])
        for k in r1[1]:
            np.testing.assert_array_equal(r1[1][k], r4[1][k])

    def test_sums_match_private_rolls(self):
        # the shifted sums are the circularly shifted maps, as with np.roll on private arrays
        nint, nant, ntec, ntau, nperm = 8, 4, 5, 16, 3
        st = BlockStack(2, nant, ntec, ntau, nperm=nperm, threads=3)
        rng = np.random.default_rng(7)
        ref = {a: np.zeros((nperm + 1, 2, ntec, ntau), np.float32) for a in range(nant)}
        shifts = np.random.default_rng(0)  # the stack's own generator, same seed
        for i in range(nint):
            maps = rng.standard_normal((nant, ntec, ntau)).astype(np.float32)
            st.add(i // 4, maps, np.zeros((nant, ntec)))
            for a in range(nant):
                ref[a][0, i // 4] += maps[a]
                for p, k in enumerate(shifts.integers(0, ntau, nperm)):
                    ref[a][p + 1, i // 4] += np.roll(maps[a], k, axis=1)
        for a in range(nant):
            for p in range(nperm + 1):
                got = st.block_sum(a, p)
                self.assertTrue(got.flags.c_contiguous)
                np.testing.assert_array_equal(got, ref[a][p])
        # without the permutation test the sums keep the order of the maps
        st0 = BlockStack(2, nant, ntec, ntau, nperm=0, threads=2)
        rng = np.random.default_rng(7)
        for i in range(nint):
            st0.add(i // 4, rng.standard_normal((nant, ntec, ntau)).astype(np.float32), np.zeros((nant, ntec)))
        for a in range(nant):
            np.testing.assert_array_equal(st0.block_sum(a), ref[a][0])
            self.assertEqual(st0.sums[a].shape, (1, 2, ntec, ntau))

    def test_maps_as_dict(self):
        # the maps of only the antennas with data, as profile_interval returns them
        nint, nant, ntec, ntau = 12, 5, 6, 20
        full, part = (BlockStack(3, nant, ntec, ntau, nperm=4, nshort=6, threads=2) for _ in range(2))
        rng = np.random.default_rng(3)
        for i in range(nint):
            maps = rng.standard_normal((nant, ntec, ntau)).astype(np.float32)
            maps[0] = np.nan
            maps[2, 1, 1] = np.inf
            lp = rng.standard_normal((nant, ntec))
            full.add(i // 4, maps, lp, i // 2)
            part.add(i // 4, {a: maps[a] for a in (4, 1, 3)}, lp, i // 2)
        self.assertEqual(sorted(part.sums), [1, 3, 4])
        for a in part.sums:
            for p in range(5):
                np.testing.assert_array_equal(full.block_sum(a, p), part.block_sum(a, p))
            np.testing.assert_array_equal(full.short[a], part.short[a])
        np.testing.assert_array_equal(full.count, part.count)

    def test_shared_zeros(self):
        z = shared_zeros((3, 4))
        self.assertEqual(z.dtype, np.float32)
        self.assertTrue(z.flags.writeable)
        self.assertFalse(np.any(z))
        z += 2
        self.assertEqual(float(z.sum()), 24.0)
        self.assertEqual(shared_zeros((0, 4)).shape, (0, 4))


class TestTrackReference(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from submods.treemf import DP3_Python_treeMF as drv
        self.drv = drv
        self.saved = dict(drv.G)
        names = ["CS001", "CS002", "CS003", "RS106", "RS205", "DE601"]
        drv.G["S"] = dict(info=SimpleNamespace(names=names), group_of=np.arange(len(names)), nant=len(names))
        drv.G["c"] = dict(treemf=dict(tiecore=False))

    def tearDown(self):
        self.drv.G.clear()
        self.drv.G.update(self.saved)

    def test_core_stations_stand_for_the_tied_core(self):
        key = self.drv.track_ref_key
        self.assertEqual(key(0), key(1))
        self.assertEqual(key(2), -2)
        self.assertNotEqual(key(3), key(0))
        self.assertNotEqual(key(3), key(4))

    def test_core_solved_as_one_group(self):
        # tiecore: the core is one group, whose first station is the reference
        self.drv.G["c"]["treemf"]["tiecore"] = True
        self.drv.G["S"]["group_of"] = np.array([0, 0, 0, 3, 4, 5])
        key = self.drv.track_ref_key
        self.assertEqual(key(0), key(1))
        self.assertEqual(key(0), 0)
        self.assertNotEqual(key(3), key(0))


if __name__ == '__main__':
    unittest.main()
