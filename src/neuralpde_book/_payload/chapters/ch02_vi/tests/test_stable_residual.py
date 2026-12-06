"""Cancellation-free normalized residual and fixed-network diagnostics."""
import unittest

import torch

from chapters.ch02_vi.core import (ProximalObjective, VIProblem,
                                    normalized_proximal_residual, proximal_residual)
from chapters.ch02_vi.metrics import evaluate_vi


class StableResidualTests(unittest.TestCase):
    def test_small_tau_does_not_turn_nonstationarity_into_zero(self):
        class Constant(torch.nn.Module):
            def forward(self, x):
                return torch.full_like(x, .09)

        points = torch.tensor([[.2], [.8]], dtype=torch.float64)
        weights = torch.tensor([[.3], [.7]], dtype=torch.float64)
        for kind in ("obstacle", "l1"):
            problem = VIProblem(kind)
            with self.subTest(kind=kind):
                self.assertAlmostEqual(float(ProximalObjective(problem, points, weights, .1)(Constant())), .81)
                self.assertAlmostEqual(float(ProximalObjective(problem, points, weights, 1e-20)(Constant())), 4.)
                report = evaluate_vi(Constant(), problem, n=20, order=4, tau=1e-20)
                self.assertAlmostEqual(report["prox_residual_scaled_l2"], 2.)
                self.assertAlmostEqual(report["prox_residual_scaled_max"], 2.)

    def test_both_signs_nonzero_obstacle_and_zero_l1_parameter(self):
        y = torch.tensor([[-.3], [0.], [.2], [.7]], dtype=torch.float64)
        q = torch.tensor([[.7], [-2.], [1.], [-.4]], dtype=torch.float64)
        for tau in (.03, .2, 1.):
            for kind in ("obstacle", "l1"):
                actual = normalized_proximal_residual(y, q, kind=kind, tau=tau, alpha=2., obstacle=.1)
                z = y-tau*q
                prox = torch.maximum(z, torch.full_like(z, .1)) if kind == "obstacle" else \
                    z.sign()*(z.abs()-2*tau).clamp_min(0)
                torch.testing.assert_close(actual, (y-prox)/tau, rtol=1e-12, atol=1e-13)
                torch.testing.assert_close(proximal_residual(y, q, kind=kind, tau=tau, obstacle=.1),
                                           tau*actual, rtol=1e-12, atol=1e-13)
        torch.testing.assert_close(normalized_proximal_residual(y, q, kind="l1", tau=1e-20, alpha=0), q)

    def test_small_tau_keeps_finite_correct_parameter_gradient(self):
        parameter = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
        y = torch.full((3, 1), .09, dtype=torch.float64)
        residual = normalized_proximal_residual(y, parameter.expand_as(y), kind="obstacle", tau=1e-20)
        residual.square().mean().backward()
        self.assertEqual(float(parameter.grad), 4.)

    def test_unrepresentable_tau_and_mismatched_inputs_are_rejected(self):
        y = torch.ones((2, 1), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "representable"):
            normalized_proximal_residual(y, y, kind="obstacle", tau=1e-100)
        with self.assertRaisesRegex(ValueError, "dtype"):
            normalized_proximal_residual(y, y.double(), kind="obstacle", tau=.1)
        with self.assertRaisesRegex(ValueError, "broadcast"):
            normalized_proximal_residual(y, y, kind="obstacle", tau=.1, obstacle=torch.ones((3, 2)))


if __name__ == "__main__":
    unittest.main()
