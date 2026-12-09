"""Tests for the delay-bound check of the treeMF delay windows (submods/treemf/delaytrack.py):
the pile-up rule, and its restriction to some stations with a least number of solutions at the
edge (the fallback for stations whose delay track was rejected)."""
import unittest

import numpy as np

from submods.treemf.delaytrack import check_bound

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


if __name__ == '__main__':
    unittest.main()
