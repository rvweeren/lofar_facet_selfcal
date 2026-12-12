"""Tests for submods.treemf.solver.isolate: nodes without a chain of baselines with data to the
reference are not solved."""
import unittest

import numpy as np

from submods.treemf.solver import build_nodes, isolate

NANT, SOLINT = 6, 3  # antennas 0-2 'Dutch' (0 the reference), 3-5 'international'
A1, A2 = np.triu_indices(NANT, 1)
BLOCKS = np.array([0, 2])


def slot(dutch_ok):
    """One time slot; without dutch_ok all baselines to antennas 0-2 are flagged (weight 0)."""
    m = np.ones((len(A1), 4), complex)
    if not dutch_ok:
        m[(A1 < 3) | (A2 < 3)] = 0
    return dict(a1=A1, a2=A2, d=m.copy(), m=m)


def isolated(slots, nsub):
    prob = build_nodes(slots, NANT, SOLINT, nsub, np.ones(NANT, int), np.arange(NANT), BLOCKS)
    out = isolate(prob, set(prob["node_of"][:, 0]))
    for k in out:
        assert prob["nodes"][k]["sens"] == 0.0
    return sorted((int(np.flatnonzero(prob["node_of"] == k)[0] // NANT), int(prob["nodes"][k]["ant"]))
                  for k in out)


class Isolate(unittest.TestCase):
    def test_per_slot_nodes_without_dutch_baselines(self):
        got = isolated([slot(False), slot(False), slot(True)], nsub=SOLINT)
        self.assertEqual(got, [(t, a) for t in (0, 1) for a in (3, 4, 5)])

    def test_interval_node_linked_through_one_slot(self):
        self.assertEqual(isolated([slot(False), slot(False), slot(True)], nsub=1), [])

    def test_no_dutch_baselines_in_the_interval(self):
        self.assertEqual(isolated([slot(False)] * SOLINT, nsub=1), [(0, 3), (0, 4), (0, 5)])

    def test_missing_slot(self):
        self.assertEqual(isolated([None, slot(True), slot(True)], nsub=SOLINT), [])


if __name__ == "__main__":
    unittest.main()
