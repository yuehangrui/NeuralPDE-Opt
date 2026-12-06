"""Mathematical contracts for the new Chapter 2.5 representative VI solvers.

These tests are written before implementation.  Numerical execution belongs on
the audit server; the initial missing-feature failures are intentional.
"""
import importlib
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuralpde_ch02.models import CoordinateMLP


class VIContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def api(self, module="core"):
        name = "chapters.ch02_vi." + module
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name in {"chapters.ch02_vi", name}:
                self.fail("Chapter 2.5 VI feature is not implemented: " + name)
            raise

    @staticmethod
    def field(problem, uplift=0.0):
        class Field(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

            def forward(self, x):
                return problem.exact(x) + uplift * 4 * x * (1-x) + 0*self.anchor

        return Field()

    def test_manufactured_obstacle_has_correct_field_source_and_multiplier(self):
        core = self.api()
        problem = core.VIProblem("obstacle")
        x = torch.tensor([[0.0], [0.1], [0.4], [0.5], [0.6], [0.9], [1.0]],
                         dtype=torch.float64)
        torch.testing.assert_close(problem.exact(x), torch.tensor(
            [[.09], [.04], [0.], [0.], [0.], [.04], [.09]], dtype=torch.float64),
            atol=1e-14, rtol=0)
        torch.testing.assert_close(problem.gradient(x), torch.tensor(
            [[-.6], [-.4], [0.], [0.], [0.], [.4], [.6]], dtype=torch.float64),
            atol=1e-14, rtol=0)
        torch.testing.assert_close(problem.source(x), torch.full_like(x, -2.))
        multiplier = -problem.exact_laplacian(x)-problem.source(x)
        torch.testing.assert_close(multiplier, torch.tensor(
            [[0.], [0.], [2.], [2.], [2.], [0.], [0.]], dtype=torch.float64))
        self.assertTrue(bool(torch.all(problem.exact(x) >= problem.obstacle(x))))
        self.assertEqual(float((multiplier*problem.exact(x)).abs().max()), 0.)

    def test_manufactured_l1_has_correct_dead_core_inclusion(self):
        core = self.api()
        problem = core.VIProblem("l1", alpha=2.)
        x = torch.tensor([[.1], [.2], [.4], [.5], [.6], [.8], [.9]], dtype=torch.float64)
        torch.testing.assert_close(problem.source(x), torch.zeros_like(x))
        q = -problem.exact_laplacian(x)-problem.source(x)
        subgradient = -q/2.
        torch.testing.assert_close(subgradient, torch.tensor(
            [[1.], [1.], [0.], [0.], [0.], [1.], [1.]], dtype=torch.float64))
        self.assertTrue(bool(torch.all(subgradient.abs() <= 1)))
        for tau in (.05, .1, .2):
            residual = core.proximal_residual(problem.exact(x), q,
                                             kind="l1", tau=tau, alpha=2.)
            self.assertLess(float(residual.abs().max()), 1e-14)

    def test_projection_respects_nonzero_obstacle_and_equality_case(self):
        core = self.api()
        z = torch.tensor([[-2.], [.1], [.2], [.7]], dtype=torch.float64)
        expected = torch.tensor([[.2], [.2], [.2], [.7]], dtype=torch.float64)
        torch.testing.assert_close(core.project_obstacle(z, .2), expected)

    def test_shrinkage_handles_both_signs_and_threshold_endpoints(self):
        core = self.api()
        z = torch.tensor([-3., -1., -.5, 0., .5, 1., 3.], dtype=torch.float64)
        expected = torch.tensor([-2., 0., 0., 0., 0., 0., 2.], dtype=torch.float64)
        torch.testing.assert_close(core.soft_threshold(z, 1.), expected)
        torch.testing.assert_close(core.soft_threshold(z, 0.), z)

    def test_proximal_residual_uses_operator_minus_source_with_correct_sign(self):
        core = self.api()
        y = torch.tensor([[0.], [.2], [.2]], dtype=torch.float64)
        q = torch.tensor([[2.], [-1.], [1.]], dtype=torch.float64)
        expected = torch.tensor([[0.], [-.1], [.1]], dtype=torch.float64)
        torch.testing.assert_close(core.proximal_residual(y, q, kind="obstacle", tau=.1),
                                   expected, atol=1e-14, rtol=0)

    def test_proximal_parameters_reject_invalid_values(self):
        core = self.api()
        z = torch.zeros((3, 1), dtype=torch.float64)
        for tau in (0., -.1, math.inf, math.nan):
            with self.subTest(tau=tau):
                with self.assertRaises(ValueError):
                    core.proximal_residual(z, z, kind="obstacle", tau=tau)
        for threshold in (-1., math.inf, math.nan):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    core.soft_threshold(z, threshold)
        for alpha in (-1., math.inf, math.nan):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    core.VIProblem("l1", alpha=alpha)

    def test_shared_coordinate_model_satisfies_nonzero_boundary_exactly(self):
        core = self.api()
        for kind in ("obstacle", "l1"):
            with self.subTest(kind=kind):
                model = CoordinateMLP(core.VIProblem(kind), 8, 2).double()
                boundary = torch.tensor([[0.], [1.]], dtype=torch.float64)
                torch.testing.assert_close(model(boundary), torch.full_like(boundary, .09),
                                           rtol=0, atol=1e-14)

    def test_objective_preserves_physical_weights_and_tau_normalization(self):
        core = self.api()

        class ConstantBoundaryField(torch.nn.Module):
            def forward(self, x):
                # Keep a valid second-derivative graph even for a constant field.
                return .09 + 0*x**3

        x = torch.tensor([[.2], [.8]], dtype=torch.float64)
        weights = torch.tensor([[.3], [.7]], dtype=torch.float64)
        for kind in ("obstacle", "l1"):
            with self.subTest(kind=kind):
                objective = core.ProximalObjective(core.VIProblem(kind), x, weights, tau=.1)
                # r=.09 at both points. Integral weights sum to 1, and r/tau=.9.
                self.assertAlmostEqual(float(objective(ConstantBoundaryField())), .81, places=12)
                doubled = core.ProximalObjective(core.VIProblem(kind), x, 2*weights, tau=.1)
                self.assertAlmostEqual(float(doubled(ConstantBoundaryField())), 1.62, places=12)

    def test_manufactured_field_has_zero_proximal_objective_for_multiple_taus(self):
        core = self.api()
        x = torch.tensor([[.1], [.2], [.4], [.5], [.6], [.8], [.9]], dtype=torch.float64)
        weights = torch.full_like(x, 1/7)
        for kind in ("obstacle", "l1"):
            problem = core.VIProblem(kind)
            for tau in (.05, .1, .2):
                with self.subTest(kind=kind, tau=tau):
                    objective = core.ProximalObjective(problem, x, weights, tau=tau)
                    self.assertLess(float(objective(problem.exact)), 1e-24)

    def test_training_objective_never_reads_exact_solution_labels(self):
        core = self.api()
        x = torch.linspace(.01, .99, 31, dtype=torch.float64)[:, None]
        weights = torch.full_like(x, 1/31)
        for kind in ("obstacle", "l1"):
            torch.manual_seed(19)
            problem = core.VIProblem(kind)
            model = CoordinateMLP(problem, 8, 2).double()
            with patch.object(core.VIProblem, "exact", side_effect=AssertionError("training label leak")):
                objective = core.ProximalObjective(problem, x, weights, tau=.1)
                loss = objective(model)
                loss.backward()
            self.assertTrue(bool(torch.isfinite(loss)))
            gradients = [parameter.grad for parameter in model.parameters()]
            self.assertTrue(all(grad is not None and bool(torch.isfinite(grad).all()) for grad in gradients))
            self.assertTrue(any(float(grad.abs().max()) > 0 for grad in gradients))

    def test_independent_exact_metrics_are_zero_and_preserve_fixed_parameters(self):
        core, metrics = self.api(), self.api("metrics")
        for kind in ("obstacle", "l1"):
            problem = core.VIProblem(kind)
            model = self.field(problem)
            before = {key: value.clone() for key, value in model.state_dict().items()}
            result = metrics.evaluate_vi(model, problem, n=100, order=5, tau=.1)
            for key in ("l2_abs", "h1_semi_abs", "boundary_max", "prox_residual_scaled_l2"):
                with self.subTest(kind=kind, key=key):
                    self.assertLess(abs(result[key]), 1e-11)
            if kind == "obstacle":
                for key in ("primal_violation_max", "dual_violation_l2", "complementarity_l1"):
                    self.assertLess(abs(result[key]), 1e-11)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)
            self.assertTrue(all(np.isfinite(value) for value in result.values()
                                if isinstance(value, (int, float))))

    def test_vi_energy_uses_growth_inequality_instead_of_poisson_equality(self):
        core, metrics = self.api(), self.api("metrics")
        for kind in ("obstacle", "l1"):
            with self.subTest(kind=kind):
                problem = core.VIProblem(kind)
                result = metrics.evaluate_vi(self.field(problem, uplift=.1), problem,
                                             n=100, order=5, tau=.1)
                # For v=y*+.1*4x(1-x), the active/dead-core contribution is
                # 2*.1*integral_[.3,.7] 4x(1-x) dx = 142/1875, not zero.
                self.assertAlmostEqual(result["energy_growth_slack"], 142/1875, places=10)
                self.assertGreater(result["energy_gap"], .5*result["h1_semi_abs"]**2+.05)

    def test_obstacle_metrics_detect_infeasible_and_nonstationary_field(self):
        core, metrics = self.api(), self.api("metrics")
        problem = core.VIProblem("obstacle")
        result = metrics.evaluate_vi(self.field(problem, uplift=-.1), problem,
                                     n=100, order=5, tau=.1)
        self.assertGreater(result["primal_violation_max"], .09)
        self.assertGreater(result["prox_residual_scaled_l2"], .1)


if __name__ == "__main__":
    unittest.main()
