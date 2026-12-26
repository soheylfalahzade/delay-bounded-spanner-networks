"""Controls for final/remaining.py."""
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from final import remaining as M  # noqa: E402
from tests.test_roundtrip import random_network  # noqa: E402


class TestRemaining(unittest.TestCase):
    def setUp(self):
        self.net = M.S.Network(random_network(random.Random(0), n=9))

    def test_union_of_hourly_spanners_is_certified(self):
        keep = M.union_hourly(self.net, 1.5)
        self.assertLessEqual(M.S.metrics(self.net, keep)["max_oneway"], 1.5 * (1 + 1e-8))

    def test_trees_of_all_hubs_preserve_every_distance(self):
        keep = M.hub_trees(self.net, self.net.n)
        self.assertAlmostEqual(M.S.metrics(self.net, keep)["max_oneway"], 1.0, places=8)

    def test_response_of_full_network_is_exact(self):
        out = M.response_metrics(self.net, np.ones(self.net.m, bool),
                                 [frozenset(), frozenset({0, 1})], [0], [0, 3])
        self.assertEqual(out["sites_lost_pct"], 0.0)
        self.assertAlmostEqual(out["cycle_max"], 1.0, places=12)

    def test_scaling_fit_recovers_exponent(self):
        x = np.array([10.0, 20, 40, 80, 160])
        slope, low, high = M.scaling_fit(x, 3 * x ** 2, np.array(list("abcde")))
        for value in (slope, low, high):
            self.assertAlmostEqual(value, 2.0, places=8)


if __name__ == "__main__":
    unittest.main()
