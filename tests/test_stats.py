import math
import unittest

from drift_sentinel import stats


class TestBasicStats(unittest.TestCase):
    def test_mean_and_population_std_known_values(self):
        # Classic textbook dataset: mean 5, population std 2.
        data = [2, 4, 4, 4, 5, 5, 7, 9]
        self.assertEqual(stats.mean(data), 5.0)
        self.assertEqual(stats.std(data), 2.0)
        self.assertAlmostEqual(stats.std(data, sample=True), math.sqrt(32 / 7))

    def test_quantile_linear_interpolation(self):
        data = [1, 2, 3, 4]
        self.assertEqual(stats.quantile(data, 0.0), 1.0)
        self.assertEqual(stats.quantile(data, 0.5), 2.5)
        self.assertEqual(stats.quantile(data, 0.25), 1.75)
        self.assertEqual(stats.quantile(data, 1.0), 4.0)
        self.assertEqual(stats.quantile([7], 0.9), 7.0)

    def test_quantile_rejects_bad_q_and_empty(self):
        with self.assertRaises(ValueError):
            stats.quantile([1, 2], 1.5)
        with self.assertRaises(ValueError):
            stats.quantile([], 0.5)

    def test_decile_edges_and_bin_proportions(self):
        values = list(range(100))  # 0..99
        edges = stats.decile_edges(values)
        self.assertEqual(len(edges), 9)
        self.assertAlmostEqual(edges[0], 9.9)
        props = stats.bin_proportions(values, edges)
        self.assertEqual(len(props), 10)
        self.assertAlmostEqual(sum(props), 1.0)
        for p in props:
            self.assertAlmostEqual(p, 0.1, delta=0.011)

    def test_bin_proportions_edge_value_goes_to_lower_bin(self):
        self.assertEqual(stats.bin_proportions([5.0], [5.0]), [1.0, 0.0])
        self.assertEqual(stats.bin_proportions([5.1], [5.0]), [0.0, 1.0])

    def test_decile_edges_deduplicates_discrete_column(self):
        edges = stats.decile_edges([0] * 90 + [1] * 10)
        self.assertEqual(edges, sorted(set(edges)))
        self.assertLess(len(edges), 9)


class TestPsi(unittest.TestCase):
    def test_psi_identical_is_zero(self):
        self.assertAlmostEqual(stats.psi([0.5, 0.5], [0.5, 0.5]), 0.0)

    def test_psi_known_value(self):
        # (0.6-0.5)*ln(1.2) + (0.4-0.5)*ln(0.8)
        expected = 0.1 * math.log(1.2) - 0.1 * math.log(0.8)
        self.assertAlmostEqual(stats.psi([0.5, 0.5], [0.6, 0.4]), expected)

    def test_psi_grows_with_shift_and_handles_zero_bins(self):
        small = stats.psi([0.5, 0.5], [0.55, 0.45])
        large = stats.psi([0.5, 0.5], [0.9, 0.1])
        emptied = stats.psi([0.5, 0.5], [1.0, 0.0])  # smoothing, no crash
        self.assertLess(small, large)
        self.assertGreater(emptied, large)
        self.assertTrue(math.isfinite(emptied))

    def test_psi_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            stats.psi([0.5, 0.5], [1.0])


class TestKs(unittest.TestCase):
    def test_ks_identical_is_zero(self):
        self.assertEqual(stats.ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)

    def test_ks_disjoint_is_one(self):
        self.assertEqual(stats.ks_statistic([1, 2], [3, 4]), 1.0)

    def test_ks_known_value(self):
        # F_a jumps to 1/3,2/3,1 at 1,2,3; F_b to 1/3,2/3,1 at 2,3,4.
        # Max gap is 1/3 (e.g. just after x=1).
        self.assertAlmostEqual(stats.ks_statistic([1, 2, 3], [2, 3, 4]), 1 / 3)

    def test_ks_symmetric_and_bounded(self):
        a, b = [1, 1, 2, 5, 9], [2, 3, 3, 4]
        self.assertAlmostEqual(stats.ks_statistic(a, b), stats.ks_statistic(b, a))
        self.assertTrue(0.0 <= stats.ks_statistic(a, b) <= 1.0)


class TestJsAndChiSquare(unittest.TestCase):
    def test_js_identical_is_zero_disjoint_is_one(self):
        self.assertAlmostEqual(stats.js_divergence({"a": 0.5, "b": 0.5},
                                                   {"a": 0.5, "b": 0.5}), 0.0)
        self.assertAlmostEqual(stats.js_divergence({"a": 1.0}, {"b": 1.0}), 1.0)

    def test_js_known_value(self):
        # p=(1,0), q=(0.5,0.5), m=(0.75,0.25)
        kl_pm = math.log2(1 / 0.75)
        kl_qm = 0.5 * math.log2(0.5 / 0.75) + 0.5 * math.log2(0.5 / 0.25)
        self.assertAlmostEqual(stats.js_divergence([1, 0], [0.5, 0.5]),
                               0.5 * kl_pm + 0.5 * kl_qm)

    def test_js_accepts_counts_and_is_symmetric(self):
        p, q = {"a": 80, "b": 20}, {"a": 30, "b": 70}
        self.assertAlmostEqual(stats.js_divergence(p, q), stats.js_divergence(q, p))
        self.assertTrue(0 < stats.js_divergence(p, q) < 1)

    def test_chi_square_zero_when_counts_match_reference(self):
        stat, df = stats.chi_square({"a": 0.5, "b": 0.5}, {"a": 50, "b": 50})
        self.assertAlmostEqual(stat, 0.0)
        self.assertEqual(df, 1)

    def test_chi_square_known_value_and_unseen_inflates(self):
        stat, _ = stats.chi_square({"a": 0.5, "b": 0.5}, {"a": 60, "b": 40})
        self.assertAlmostEqual(stat, 4.0)  # 10^2/50 + 10^2/50
        unseen, _ = stats.chi_square({"a": 1.0}, {"a": 90, "new": 10})
        self.assertGreater(unseen, 100)


if __name__ == "__main__":
    unittest.main()
