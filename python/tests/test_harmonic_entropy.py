"""Tests for the Python port. Run: python3 -m pytest python/tests
or plain: python3 -m unittest discover -s python/tests
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from harmonic_entropy import (  # noqa: E402
    chao_shen_entropy_counts,
    entropy_of_probs,
    estimate_all,
    harmonic_entropy_counts,
    harmonic_entropy_samples,
    harmonic_number,
    miller_madow_entropy_counts,
    plug_in_entropy_counts,
    var_log_p,
    zipf_probs,
)


class TestHarmonicEntropy(unittest.TestCase):
    def test_harmonic_numbers(self):
        self.assertEqual(harmonic_number(0), 0.0)
        self.assertAlmostEqual(harmonic_number(1), 1.0)
        self.assertAlmostEqual(harmonic_number(4), 25.0 / 12.0, places=14)
        self.assertAlmostEqual(harmonic_number(10), 2.9289682539682538, places=13)
        m = 1_000_000
        self.assertAlmostEqual(
            harmonic_number(m), math.log(m) + 0.5772156649015329 + 1 / (2 * m), places=9
        )

    def test_degenerate_and_empty(self):
        self.assertEqual(harmonic_entropy_counts([1000]), 0.0)
        self.assertIsNone(harmonic_entropy_counts([]))
        self.assertIsNone(harmonic_entropy_counts([0, 0]))
        self.assertIsNone(estimate_all([]))

    def test_uniform(self):
        counts = [100] * 10
        e = estimate_all(counts)
        self.assertAlmostEqual(e["plug_in"], math.log(10), places=12)
        self.assertAlmostEqual(
            e["harmonic"], harmonic_number(1000) - harmonic_number(100), places=12
        )
        self.assertLess(e["harmonic"], e["plug_in"])
        self.assertGreater(e["miller_madow"], e["plug_in"])

    def test_all_singletons(self):
        e = estimate_all([1] * 100)
        self.assertAlmostEqual(e["plug_in"], math.log(100), places=12)
        self.assertAlmostEqual(e["harmonic"], harmonic_number(100) - 1.0, places=12)
        self.assertAlmostEqual(e["chao_shen"], e["plug_in"], places=12)

    def test_known_distribution(self):
        truth = entropy_of_probs([0.5, 0.3, 0.2])
        self.assertAlmostEqual(truth, 1.0296530140645737, places=12)
        e = estimate_all([500, 300, 200])
        for key in ("harmonic", "plug_in", "miller_madow", "chao_shen"):
            self.assertAlmostEqual(e[key], truth, delta=0.01, msg=key)
        self.assertAlmostEqual(var_log_p([0.25] * 4), 0.0, places=14)

    def test_samples_api(self):
        sample = [1, 2, 2, 3, 3, 3, 1, 2, 3, 3]
        self.assertAlmostEqual(
            harmonic_entropy_samples(sample),
            harmonic_entropy_counts([2, 3, 5]),
            places=14,
        )
        self.assertIsNone(harmonic_entropy_samples([]))

    def test_zipf(self):
        for s in (1.5, 2.0, 2.5, 3.0):
            p = zipf_probs(s, 200_000)
            self.assertAlmostEqual(sum(p), 1.0, places=9)
        self.assertEqual(zipf_probs(1.0, 100), [])
        self.assertGreater(
            entropy_of_probs(zipf_probs(1.5, 200_000)),
            entropy_of_probs(zipf_probs(2.5, 200_000)),
        )

    def test_comparators_direct(self):
        counts = [50, 30, 20]
        self.assertIsNotNone(plug_in_entropy_counts(counts))
        self.assertGreater(
            miller_madow_entropy_counts(counts), plug_in_entropy_counts(counts)
        )
        self.assertIsNotNone(chao_shen_entropy_counts(counts))


if __name__ == "__main__":
    unittest.main()
