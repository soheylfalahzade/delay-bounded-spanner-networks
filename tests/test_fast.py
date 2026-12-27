"""The local engine must reproduce the dense exact engine arc for arc."""
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from final import fast  # noqa: E402
from tests.test_roundtrip import random_network  # noqa: E402


class TestFast(unittest.TestCase):
    def test_identical_to_dense_engine(self):
        rng = random.Random(0)
        for _ in range(150):
            net = fast.S.Network(random_network(rng, n=rng.randrange(5, 16)))
            t = rng.choice([1.0, 1.2, 1.5, 2.0, 3.0])
            np.testing.assert_array_equal(
                fast.oneway_local(net, t), fast.F.reverse_delete(net, t, "oneway"))


if __name__ == "__main__":
    unittest.main()
