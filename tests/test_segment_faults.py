"""Brute-force controls for final/segment_faults.py."""
import os
import random
import sys
import unittest

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from final import segment_faults as SF  # noqa: E402
from tests.test_roundtrip import random_network  # noqa: E402


def distances(net, arcs, h):
    G = nx.DiGraph()
    G.add_nodes_from(range(net.n))
    G.add_weighted_edges_from((int(net.a[e]), int(net.b[e]), net.H[e, h]) for e in arcs)
    return dict(nx.all_pairs_dijkstra_path_length(G))


class TestSegmentFaults(unittest.TestCase):
    def test_arc_fails_without_an_endpoint_inside(self):
        p, q = np.array([[-5.0, 0.0]]), np.array([[5.0, 0.0]])
        self.assertEqual(SF.segment_family(p, q, [np.array([0.0, 0.5])], 1.0), [frozenset({0})])
        self.assertEqual(SF.segment_family(p, q, [np.array([0.0, 2.0])], 1.0), [])

    def test_greedy_is_an_all_pairs_robust_spanner(self):
        rng = random.Random(0)
        for _ in range(30):
            net = SF.F.S.Network(random_network(rng, n=7))
            faults = [frozenset(rng.sample(range(net.m), 3)) for _ in range(6)]
            keep = SF.greedy(net, 2.0, faults)
            for failed in faults + [frozenset()]:
                alive = [e for e in range(net.m) if e not in failed]
                for h in range(net.H.shape[1]):
                    G = distances(net, alive, h)
                    H = distances(net, [e for e in alive if keep[e]], h)
                    for x in range(net.n):
                        for y, d in G[x].items():
                            self.assertLessEqual(H[x].get(y, np.inf), 2.0 * d * (1 + 1e-8))
            self.assertEqual(SF.violating_share(net, keep, 2.0, faults), 0.0)


if __name__ == "__main__":
    unittest.main()
