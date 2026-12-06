"""Analytic field oracles for the independent cross-grid comparison."""

import unittest

import numpy as np

from .resolution import NestedP1Comparator, _nodes


class ComparisonOracles(unittest.TestCase):
    def test_same_affine_function_is_exact_on_nested_grids(self):
        coarse, fine = _nodes(4), _nodes(8)
        field = lambda points: 1 + 2 * points[..., 0] - 3 * points[..., 1]
        result = NestedP1Comparator(8).compare(field(coarse), 4, field(fine))
        self.assertLess(result["absolute_l2"], 1e-14)
        self.assertLess(result["absolute_h1_seminorm"], 1e-13)

    def test_constant_error_has_unit_square_l2_and_zero_gradient(self):
        # Integral (1+x+2y)^2 over the unit square is 20/3.
        coarse, fine = _nodes(4), _nodes(8)
        field = lambda points: 1 + points[..., 0] + 2 * points[..., 1]
        result = NestedP1Comparator(8).compare(field(coarse) + 2, 4, field(fine))
        self.assertAlmostEqual(result["absolute_l2"], 2, places=13)
        self.assertAlmostEqual(result["reference_l2"], np.sqrt(20 / 3), places=13)
        self.assertAlmostEqual(result["relative_l2"], 2 / np.sqrt(20 / 3), places=13)
        self.assertAlmostEqual(result["reference_h1_seminorm"], np.sqrt(5), places=13)
        self.assertLess(result["absolute_h1_seminorm"], 1e-13)

    def test_double_affine_prediction_has_unit_relative_errors(self):
        coarse, fine = _nodes(4), _nodes(8)
        field = lambda points: 1 + points[..., 0] + 2 * points[..., 1]
        result = NestedP1Comparator(8).compare(2 * field(coarse), 4, field(fine))
        self.assertAlmostEqual(result["relative_l2"], 1, places=13)
        self.assertAlmostEqual(result["relative_h1_seminorm"], 1, places=13)

    def test_agrees_with_independent_quadrature_comparison(self):
        from neuralpde_opt.chapter3.reference import Solution, compare_p1

        comparator = NestedP1Comparator(8)
        rng = np.random.default_rng(19)
        coarse, fine = rng.normal(size=(5, 5)), rng.normal(size=(9, 9))
        actual = comparator.compare(coarse, 4, fine)
        expected = compare_p1(coarse, 4, Solution(comparator.mesh, fine.ravel(), {}), order=3)
        for name in ("relative_l2", "relative_h1_seminorm"):
            self.assertAlmostEqual(actual[name], expected[name], places=13)

    def test_rejects_non_nested_or_invalid_fields(self):
        comparator = NestedP1Comparator(8)
        with self.assertRaisesRegex(ValueError, "nested"):
            comparator.compare(np.zeros((4, 4)), 3, np.zeros((9, 9)))
        with self.assertRaisesRegex(ValueError, "each grid node"):
            comparator.compare(np.zeros((4, 4)), 4, np.zeros((9, 9)))
        invalid = np.zeros((5, 5)); invalid[1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            comparator.compare(invalid, 4, np.zeros((9, 9)))


if __name__ == "__main__":
    unittest.main()
