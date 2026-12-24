"""Analytic controls for calibration/mu_calibration.py."""
import itertools
import os
import sys
import unittest

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from calibration import mu_calibration as M  # noqa: E402


def triangle():
    G = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    return G, list(G.edges())


class TestMuCalibration(unittest.TestCase):
    def test_extreme_envelope_ignores_missing(self):
        tt = np.array([[10.0], [np.nan], [30.0]])
        lo, hi = M.envelope(tt, np.zeros(3, int), 1.0, hourly=False)
        self.assertEqual((lo[0, 0], hi[0, 0]), (10.0, 30.0))

    def test_unobserved_hour_falls_back_to_all_hours(self):
        tt = np.array([[10.0], [30.0]])
        lo, hi = M.envelope(tt, np.array([0, 0]), 1.0, hourly=True)
        self.assertEqual((lo[0, 5], hi[0, 5]), (10.0, 30.0))

    def test_worst_case_decides_retention(self):
        G, arcs = triangle()
        direct = arcs.index((0, 2))
        lo = np.ones((3, 1))
        lo[direct] = 2.0
        for mu, expected in ((1.0, 2), (1.5, 2), (1.6, 3)):   # threshold t*2/2
            hi = lo * mu
            kept = M.robust_spanner(G, arcs, lo, hi, 1.5)
            self.assertEqual(len(kept), expected, mu)
            self.assertEqual(M.violations(G, arcs, kept, lo, hi, 1.5), 0)

    def test_certificate_is_exact_against_brute_force(self):
        """Box vertices reproduce accept/reject of the edge-wise condition."""
        rng = np.random.default_rng(0)
        for _ in range(40):
            G = nx.gnp_random_graph(5, 0.5, seed=int(rng.integers(1e9)), directed=True)
            arcs = list(G.edges())
            if not 3 <= len(arcs) <= 11:
                continue
            lo = rng.uniform(1, 3, (len(arcs), 1))
            hi = lo * rng.uniform(1, 2, (len(arcs), 1))
            kept = [e for e in arcs if rng.random() < 0.8]
            certified = M.violations(G, arcs, kept, lo, hi, 2.0) == 0
            truth = True
            for pick in itertools.product((0, 1), repeat=len(arcs)):
                w = {e: (hi if b else lo)[k, 0] for k, (e, b) in enumerate(zip(arcs, pick))}
                full, sub = nx.DiGraph(), nx.DiGraph()
                full.add_nodes_from(G)
                sub.add_nodes_from(G)
                full.add_weighted_edges_from((u, v, w[u, v]) for u, v in arcs)
                sub.add_weighted_edges_from((u, v, w[u, v]) for u, v in kept)
                D = dict(nx.all_pairs_dijkstra_path_length(sub))
                for u, row in nx.all_pairs_dijkstra_path_length(full):
                    truth &= all(D[u].get(v, np.inf) <= 2.0 * d + 1e-9 for v, d in row.items())
                if not truth:
                    break
            self.assertEqual(certified, truth)


if __name__ == "__main__":
    unittest.main()
