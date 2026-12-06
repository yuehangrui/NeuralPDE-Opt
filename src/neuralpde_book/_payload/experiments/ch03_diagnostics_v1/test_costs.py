"""Accuracy/cost accounting oracles; no timing-speed threshold assertions."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from .costs import classical_query, conditional_break_even, cold_accounting, distribution, weighted_residual


class CostOracles(unittest.TestCase):
    def test_actual_weighted_residual_not_solver_status(self):
        matrix = sparse.eye(2, format="csr")
        rhs = np.array([3., 4.]); weights = np.array([1., 4.])
        self.assertEqual(weighted_residual(matrix, rhs, rhs, weights), 0.)
        self.assertAlmostEqual(weighted_residual(matrix, rhs + [1., 2.], rhs, weights), np.sqrt(2 / 13), places=14)
        self.assertAlmostEqual(weighted_residual(matrix, np.zeros(2), rhs, weights), 1., places=14)

    def test_accuracy_failure_cannot_have_finite_break_even(self):
        result = conditional_break_even(100., 3., 1., False)
        self.assertFalse(result["finite_threshold"])
        self.assertIsNone(result["threshold_queries"])

    def test_no_finite_break_even_without_positive_online_saving(self):
        for online in (3., 4.):
            result = conditional_break_even(100., 3., online, True)
            self.assertFalse(result["finite_threshold"])
            self.assertIsNone(result["threshold_queries"])

    def test_declared_lower_bound_scenario_and_integer_equality(self):
        result = conditional_break_even(10., 3., 1., True)
        self.assertEqual(result["threshold_queries"], 5.)
        self.assertEqual(result["nonworse_integer_queries"], 5)
        self.assertEqual(result["strict_savings_integer_queries"], 6)
        self.assertFalse(result["complete_offline_cost_measured"])

    def test_cold_load_and_geometry_not_charged_to_warm_query(self):
        # Geometry 2s, fresh load 5s, first query 3s imply a 10s cold cost.
        # A later 0.2s query remains 0.2s; none of the 7s setup is hidden in it.
        cold = cold_accounting(2., 5., 3.)
        self.assertEqual(cold["cold_total_seconds"], 10.)
        self.assertEqual(cold["first_query_seconds"], 3.)
        self.assertTrue(cold["warm_query_excludes_geometry_and_load"])
        self.assertEqual(distribution([.2] * 5)["median"], .2)

    def test_repeat_summary_uses_median_and_iqr(self):
        result = distribution([9., 1., 3., 1., 2.])
        self.assertEqual(result["median"], 2.)
        self.assertEqual(result["q25"], 1.)
        self.assertEqual(result["q75"], 3.)
        self.assertEqual(result["iqr"], 2.)

    def test_classical_routes_solve_known_spd_diagonal_problem(self):
        matrix = sparse.diags([2., 5., 10.], format="csr")
        expected = np.array([2., -1., .5]); rhs = matrix @ expected
        class DiagonalProblem:
            def assemble(self, field):return matrix, rhs, None
        for method in ("lu", "cg_jacobi"):
            with self.subTest(method=method):
                solution, _, _, record = classical_query(
                    DiagonalProblem(), None, np.arange(3), np.array([1., 2., 3.]), method)
                np.testing.assert_allclose(solution, expected, atol=1e-14, rtol=0)
                self.assertTrue(record["converged"])
                self.assertLess(record["true_weighted_relative_residual"], 1e-14)
                components = sum(record[name] for name in (
                    "assembly_seconds", "setup_seconds", "solve_seconds", "residual_verification_seconds"))
                self.assertGreaterEqual(record["online_seconds"], components)

    def test_cg_success_status_cannot_hide_wrong_final_iterate(self):
        matrix = sparse.eye(2, format="csr"); rhs = np.array([1., 2.])
        class DiagonalProblem:
            def assemble(self, field):return matrix, rhs, None
        with patch("experiments.ch03_diagnostics_v1.costs.cg", return_value=(np.zeros(2), 0)):
            _, _, _, record = classical_query(DiagonalProblem(), None, np.arange(2), np.ones(2), "cg_jacobi")
        self.assertEqual(record["scipy_info"], 0)
        self.assertEqual(record["true_weighted_relative_residual"], 1.)
        self.assertFalse(record["converged"])


if __name__ == "__main__":
    unittest.main()
