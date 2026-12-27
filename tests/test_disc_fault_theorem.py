"""Numerical controls for docs/THEOREM_DISC_FAULTS.md (random and analytic instances)."""
import itertools
import math
import random
import unittest

import networkx as nx

INF = math.inf


def dist(nodes, arcs, w, s, q, fault=frozenset()):
    G = nx.DiGraph()
    G.add_nodes_from(set(nodes) - set(fault))
    G.add_weighted_edges_from((u, v, w[u, v]) for u, v in arcs
                              if u not in fault and v not in fault)
    try:
        return nx.dijkstra_path_length(G, s, q)
    except nx.NetworkXNoPath:
        return INF


def disc(pos, c, r):
    return frozenset(x for x, p in pos.items() if math.dist(p, c) <= r)


def condition(nodes, H, A, L, U, t, faults):
    """Edge-wise condition of Theorem D1."""
    return all(dist(nodes, H, U, u, v, F) <= t * L[u, v] + 1e-9
               for u, v in A if (u, v) not in H
               for F in faults if u not in F and v not in F)


def brute_force(nodes, H, A, L, U, t, faults):
    """Definition of robustness over all vertices of the weight box."""
    for pick in itertools.product((0, 1), repeat=len(A)):
        w = {e: (U if b else L)[e] for e, b in zip(A, pick)}
        for F in faults:
            for s, q in itertools.permutations(set(nodes) - F, 2):
                base = dist(nodes, A, w, s, q, F)
                if base < INF and dist(nodes, H, w, s, q, F) > t * base + 1e-9:
                    return False
    return True


def instance(rng, n=5, p=0.6):
    pos = {i: (rng.uniform(0, 4), rng.uniform(0, 4)) for i in range(n)}
    A = [e for e in itertools.permutations(range(n), 2) if rng.random() < p][:9]
    L = {e: math.dist(pos[e[0]], pos[e[1]]) for e in A}
    U = {e: L[e] * rng.uniform(1, 1.5) for e in A}
    H = [e for e in A if rng.random() < 0.8]
    return pos, A, H, L, U


class TestDiscFaultTheorems(unittest.TestCase):
    def test_d1_matches_definition(self):
        rng, seen = random.Random(1), set()
        for _ in range(150):
            pos, A, H, L, U = instance(rng)
            faults = {disc(pos, (rng.uniform(0, 4), rng.uniform(0, 4)), 1.0)
                      for _ in range(4)} | {frozenset()}
            got = condition(pos, H, A, L, U, 2.5, faults)
            self.assertEqual(got, brute_force(pos, H, A, L, U, 2.5, faults))
            seen.add(got)
        self.assertEqual(seen, {True, False})

    def test_d3_high_connectivity_without_dilation_or_disc_robustness(self):
        k, M = 6, 50.0
        arcs = [e for i in range(k) for e in (("u", i), (i, "v"))]
        nodes = ["u", "v", *range(k)]
        w = {e: M / 2 for e in arcs}
        G = nx.DiGraph(arcs)
        self.assertEqual(len(list(nx.node_disjoint_paths(G, "u", "v"))), k)
        self.assertEqual(dist(nodes, arcs, w, "u", "v"), M)
        pos = {"u": (-10, 0), "v": (10, 0), **{i: (0, i * 0.1) for i in range(k)}}
        self.assertEqual(dist(nodes, arcs, w, "u", "v", disc(pos, (0, 0.25), 1)), INF)

    def test_node_centred_discs_are_not_enough(self):
        pos = {"u": (-10, 0), "v": (10, 0), "x": (0, 0.9), "y": (0, -0.9)}
        arcs = [("u", "x"), ("x", "v"), ("u", "y"), ("y", "v")]
        w = dict.fromkeys(arcs, 1.0)
        for c in pos.values():
            F = disc(pos, c, 1.0)
            if not F & {"u", "v"}:
                self.assertEqual(dist(pos, arcs, w, "u", "v", F), 2.0)
        self.assertEqual(dist(pos, arcs, w, "u", "v", disc(pos, (0, 0), 1.0)), INF)

    def test_d5_implies_robustness_for_arbitrary_discs(self):
        rng, hits = random.Random(2), 0
        for _ in range(6000):
            pos, A, H, L, U = instance(rng)
            rho = 0.5
            ok = all(dist(pos, H, U, u, v, disc(pos, pos[x], 2 * rho) - {u, v})
                     <= 3.0 * L[u, v] + 1e-9
                     for u, v in A if (u, v) not in H for x in pos)
            if not ok or len(H) == len(A):
                continue
            hits += 1
            faults = [disc(pos, (rng.uniform(-1, 5), rng.uniform(-1, 5)),
                           rng.uniform(0, rho)) for _ in range(100)]
            self.assertTrue(condition(pos, H, A, L, U, 3.0, faults))
        self.assertGreater(hits, 20)


if __name__ == "__main__":
    unittest.main()
