#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the base->site backbone extension (extensions/terminal_spanner.py).
Run with: python -m unittest discover -s tests -v"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "extensions"))

import run_spanner_benchmark as R  # noqa: E402
from terminal_spanner import terminal_spanner, verify_terminal, farthest_point_bases  # noqa: E402


class TerminalSpannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = [c for c in R.CITY_REGISTRY if c["name"] == "Yazd"][0]
        cls.G = R.build_city_network(spec, grid_n=9, force_synthetic=True, use_cache=False)

    def test_bound_holds_for_all_bases_and_hours(self):
        for t in (1.0, 1.5, 3.0):
            bases = farthest_point_bases(self.G, 3)
            H = terminal_spanner(self.G, bases, t)
            res = verify_terminal(self.G, H, bases, t)
            self.assertEqual(res["violations"], 0)
            self.assertLessEqual(res["worst_ratio"], t * (1 + 1e-9))

    def test_subgraph_and_size(self):
        bases = farthest_point_bases(self.G, 2)
        H = terminal_spanner(self.G, bases, 1.5)
        self.assertTrue(set(H.edges()) <= set(self.G.edges()))
        self.assertLessEqual(H.number_of_edges(), self.G.number_of_edges())


if __name__ == "__main__":
    unittest.main()
