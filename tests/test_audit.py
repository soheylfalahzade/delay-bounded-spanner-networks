"""Controls for the audit package."""
import itertools
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audit import exact, stats, verify  # noqa: E402
from final import run_all as F  # noqa: E402
from tests.test_roundtrip import random_network  # noqa: E402


class TestAudit(unittest.TestCase):
    def test_milp_equals_exhaustive_minimum(self):
        rng, done = random.Random(0), 0
        for _ in range(60):
            net = F.S.Network(random_network(rng, n=4, hours=2))
            if net.m > 10:
                continue
            t = rng.choice([1.3, 2.0, 3.0])
            best = min(sum(bits) for bits in itertools.product((0, 1), repeat=net.m)
                       if verify.violations(net.n, net.a, net.b, net.W,
                                            np.array(bits, bool), t, "oneway") == 0)
            res = exact.minimum_spanner(net.n, net.a, net.b, net.W, t)
            self.assertTrue(res["optimal"])
            self.assertEqual(int(res["keep"].sum()), best)
            done += 1
        self.assertGreater(done, 10)

    def test_verifier_accepts_engine_output_and_rejects_damage(self):
        rng = random.Random(1)
        for mode in ("oneway", "roundtrip", "anyhour"):
            net = F.S.Network(random_network(rng, n=8))
            keep = F.reverse_delete(net, 1.5, mode)
            args = (net.n, net.a, net.b, net.W)
            self.assertEqual(verify.violations(*args, keep, 1.5, mode), 0)
            damaged = keep.copy()
            damaged[np.flatnonzero(keep)[0]] = False
            self.assertGreater(verify.violations(*args, damaged, 1.5, mode), 0)

    def test_holm(self):
        np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
