"""The baseline must deliver its stretch-3 round-trip guarantee."""
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from final import cdg  # noqa: E402
from tests.test_roundtrip import holds, random_network  # noqa: E402


class TestCDG(unittest.TestCase):
    def test_roundtrip_stretch_three(self):
        rng = random.Random(0)
        for _ in range(150):
            net = cdg.S.Network(random_network(rng, n=rng.randrange(4, 25), hours=1))
            keep = cdg.cdg_hour(net, 0)
            arcs = [e for e, k in zip(net.arcs, keep) if k]
            self.assertTrue(holds(net.G, arcs, 3.0, "roundtrip", 1))


if __name__ == "__main__":
    unittest.main()
