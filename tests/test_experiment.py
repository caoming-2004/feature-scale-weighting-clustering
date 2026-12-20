"""Protocol tests. Run with python -m unittest discover -s tests."""

import unittest

import numpy as np

from clustering.algorithms import dbscan, initial_centers
from clustering.experiment import load_dataset, run_dataset, summarize
from clustering.features import transform, weights
from run import verify


class ProtocolTests(unittest.TestCase):
    def test_rank_averages_ties(self):
        x = np.array([[4., 0.], [1., 0.], [4., 3.]])
        expected = np.array([[2.5, 1.5], [1., 1.5], [2.5, 3.]]) / 3
        np.testing.assert_allclose(transform(x, "Rank"), expected)

    def test_weighted_distance_ignores_constant_columns(self):
        x = np.array([[0., 2., 7.], [1., 5., 7.], [3., 1., 7.]])
        for method in ("PCA", "Corr"):
            with self.subTest(method=method):
                w = weights(x, method)
                self.assertAlmostEqual(w[:2].mean(), 1.0)
                self.assertEqual(w[2], 1.0)
                z = transform(x, method)
                expected = w @ ((x[0] - x[1]) ** 2)
                self.assertAlmostEqual(np.sum((z[0] - z[1]) ** 2), expected)

    def test_matched_initialization(self):
        x, _ = load_dataset("Iris")
        starts = initial_centers(x, 3)
        self.assertEqual(list(starts), [17, 43, 89])
        self.assertEqual(np.shape(list(starts.values())), (3, 6, 3))
        np.testing.assert_array_equal(starts[17], initial_centers(x, 3)[17])

    def test_radius_counts_self(self):
        # Fifth distances including self are 4, 3, 2, 3, 4.
        _, eps = dbscan(np.arange(5.)[:, None])
        self.assertAlmostEqual(eps, 3.0)

    def test_wdbc_retains_single_cluster_case(self):
        runs = run_dataset("WDBC")
        self.assertEqual(len(runs), 20)
        rows = summarize(runs)
        verify(rows, ["WDBC"])
        weak = next(r for r in rows if r["algorithm"] == "DBSCAN"
                    and r["method"] == "Log1p")
        self.assertEqual((weak["min_clusters"], weak["noise"]), (1, 179))
        with self.assertRaises(ValueError):
            verify(rows[:-1], ["WDBC"])
        weak["ari"] += 0.01
        with self.assertRaises(ValueError):
            verify(rows, ["WDBC"])
