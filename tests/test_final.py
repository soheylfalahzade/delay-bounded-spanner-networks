"""Brute-force controls for final/run_all.py."""
import itertools
import os
import random
import sys
import unittest

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from final import run_all as F  # noqa: E402
from tests.test_roundtrip import random_network  # noqa: E402


def distances(net, keep, h, banned=frozenset()):
    G = nx.DiGraph()
    G.add_nodes_from(set(range(net.n)) - banned)
    G.add_weighted_edges_from(
        (int(net.a[e]), int(net.b[e]), net.H[e, h]) for e in np.flatnonzero(keep)
        if net.a[e] not in banned and net.b[e] not in banned)
    return dict(nx.all_pairs_dijkstra_path_length(G))


def anyhour_holds(net, keep, t):
    hours = range(net.H.shape[1])
    full = [distances(net, np.ones(net.m, bool), h) for h in hours]
    sub = [distances(net, keep, h) for h in hours]
    return all(sub[a][x].get(y, np.inf) + sub[b][y].get(x, np.inf)
               <= t * (full[a][x][y] + full[b][y][x]) * (1 + 1e-8)
               for x, y in itertools.permutations(range(net.n), 2)
               for a in hours for b in hours)


class TestFinal(unittest.TestCase):
    def test_anyhour_feasible_and_minimal(self):
        rng = random.Random(0)
        for _ in range(15):
            net = F.S.Network(random_network(rng, n=6))
            keep = F.reverse_delete(net, 1.5, "anyhour")
            self.assertTrue(anyhour_holds(net, keep, 1.5))
            for e in np.flatnonzero(keep):
                smaller = keep.copy()
                smaller[e] = False
                self.assertFalse(anyhour_holds(net, smaller, 1.5))

    def test_forced_arcs_are_in_every_solution(self):
        rng = random.Random(1)
        for _ in range(8):
            net = F.S.Network(random_network(rng, n=4))
            if net.m > 10:
                continue
            low = F.forced(net, 2.0, "anyhour")
            for bits in itertools.product((False, True), repeat=net.m):
                keep = np.array(bits)
                if anyhour_holds(net, keep, 2.0):
                    self.assertFalse((low & ~keep).any())

    def test_fault_greedy_matches_brute_force(self):
        rng = random.Random(2)
        for _ in range(30):
            net = F.S.Network(random_network(rng, n=8))
            faults = [frozenset(rng.sample(range(8), 2)) for _ in range(6)]
            keep = F.fault_greedy(net, 2.0, faults)
            for Fset in faults + [frozenset()]:
                for h in range(net.H.shape[1]):
                    D = distances(net, keep, h, Fset)
                    for e in np.flatnonzero(~keep):
                        u, v = int(net.a[e]), int(net.b[e])
                        if u not in Fset and v not in Fset:
                            self.assertLessEqual(D[u].get(v, np.inf),
                                                 2.0 * net.H[e, h] * (1 + 1e-8))
            self.assertEqual(F.violated_discs(net, keep, 2.0, faults), 0.0)

    def test_cover_family_protects_arbitrary_discs(self):
        rng = random.Random(4)
        for _ in range(30):
            net = F.S.Network(random_network(rng, n=8))
            xy = np.array([(rng.uniform(0, 4), rng.uniform(0, 4)) for _ in range(net.n)])
            keep = F.fault_greedy(net, 2.0, F.disc_family(xy, xy, 1.6), exempt=True)
            discs = F.disc_family(
                xy, [(rng.uniform(-1, 5), rng.uniform(-1, 5)) for _ in range(200)], 0.8)
            self.assertEqual(F.violated_discs(net, keep, 2.0, discs), 0.0)


if __name__ == "__main__":
    unittest.main()
