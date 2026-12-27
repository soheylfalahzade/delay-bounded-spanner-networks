"""Controls for roundtrip/roundtrip_spanner.py, verified with networkx."""
import os
import random
import sys
import unittest

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roundtrip import roundtrip_spanner as S  # noqa: E402


def holds(G, arcs, t, mode, hours):
    for h in range(hours):
        full, sub = nx.DiGraph(), nx.DiGraph()
        sub.add_nodes_from(G)
        full.add_weighted_edges_from((u, v, d["tt"][h]) for u, v, d in G.edges(data=True))
        sub.add_weighted_edges_from((u, v, G[u][v]["tt"][h]) for u, v in arcs)
        D = dict(nx.all_pairs_dijkstra_path_length(full))
        E = dict(nx.all_pairs_dijkstra_path_length(sub))
        for x in G:
            for y in G:
                if x == y:
                    continue
                a, b = E[x].get(y, np.inf), D[x][y]
                if mode == "roundtrip":
                    a, b = a + E[y].get(x, np.inf), b + D[y][x]
                if a > t * b * (1 + 1e-8):
                    return False
    return True


def random_network(rng, n=8, hours=3):
    G = nx.DiGraph()
    ring = [(i, (i + 1) % n) for i in range(n)]
    extra = [(i, j) for i in range(n) for j in range(n) if i != j and rng.random() < 0.35]
    for u, v in ring + extra:
        G.add_edge(u, v, tt=[rng.uniform(1, 5) for _ in range(hours)])
    return G


class TestRoundtrip(unittest.TestCase):
    def test_feasible_minimal_and_nested(self):
        rng = random.Random(0)
        for _ in range(40):
            net = S.Network(random_network(rng))
            order = rng.sample(range(net.m), net.m)
            t = rng.choice([1.2, 1.5, 2.5])
            one = S.minimal_spanner(net, t, "oneway", order)
            rt = S.minimal_spanner(net, t, "roundtrip", order)
            nested = S.minimal_spanner(net, t, "roundtrip", order, one)
            self.assertFalse((nested & ~one).any())
            for keep, mode in ((one, "oneway"), (rt, "roundtrip"), (nested, "roundtrip")):
                arcs = [e for e, k in zip(net.arcs, keep) if k]
                self.assertTrue(holds(net.G, arcs, t, mode, 3))
                for e in arcs:  # inclusion-minimality
                    self.assertFalse(holds(net.G, [f for f in arcs if f != e], t, mode, 3))

    def test_capped_variant(self):
        rng = random.Random(3)
        for _ in range(25):
            net = S.Network(random_network(rng))
            order = rng.sample(range(net.m), net.m)
            one = S.minimal_spanner(net, 1.5, "oneway", order)
            keep = S.minimal_spanner(net, 1.5, "roundtrip", order, one, beta=2.0)
            arcs = [e for e, k in zip(net.arcs, keep) if k]
            self.assertFalse((keep & ~one).any())
            self.assertTrue(holds(net.G, arcs, 1.5, "roundtrip", 3))
            self.assertTrue(holds(net.G, arcs, 2.0, "oneway", 3))

    def test_arcwise_roundtrip_test_is_unsound(self):
        A = [(0, 2, 4), (0, 3, 1), (1, 2, 1), (1, 3, 4), (2, 0, 4), (2, 3, 1),
             (3, 0, 8), (3, 1, 1)]
        G = nx.DiGraph()
        for u, v, w in A:
            G.add_edge(u, v, tt=[float(w)])
        H = [(u, v) for u, v, _ in A if (u, v) not in ((0, 3), (2, 0))]

        def rt(arcs, x, y):
            K = nx.DiGraph((u, v, {"w": G[u][v]["tt"][0]}) for u, v in arcs)
            return (nx.dijkstra_path_length(K, x, y, "w")
                    + nx.dijkstra_path_length(K, y, x, "w"))

        self.assertTrue(all(rt(H, u, v) <= 2 * rt(G.edges, u, v) for u, v in G.edges))
        self.assertEqual((rt(G.edges, 0, 1), rt(H, 0, 1)), (7, 16))


if __name__ == "__main__":
    unittest.main()
