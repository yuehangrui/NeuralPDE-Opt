"""Obstacle identities, projection signs and differentiable training checks."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from neuralpde_ch02.models import CoordinateMLP, gradient, laplacian
from neuralpde_ch02.obstacle_problems import ObstaclePoisson
from neuralpde_ch02.obstacle_objectives import ObstacleObjective, projected_residual


class ObstacleTests(unittest.TestCase):
    def test_exact_contact_and_complementarity(self):
        problem = ObstaclePoisson(1)
        # Keep points away from free boundaries, where y'' is not classical.
        x = torch.tensor([[0.0], [0.1], [0.2], [0.3], [0.5], [0.7], [0.8], [0.9], [1.0]],
                         dtype=torch.float64, requires_grad=True)
        y = problem.exact(x)
        gap = y - problem.obstacle(x)
        q = -laplacian(y, x) - problem.source(x)
        self.assertTrue(torch.all(gap >= 0))
        self.assertTrue(torch.all(q >= 0))
        self.assertLess(float((gap * q).abs().max().detach()), 1e-14)
        self.assertTrue(torch.equal(q.detach(), problem.reaction(x)))
        self.assertLess(float((gradient(y, x) - problem.gradient(x)).abs().max().detach()), 1e-14)
        for tau in (0.01, 0.1, 1.0):
            residual = projected_residual(y, q, problem.obstacle(x), tau)
            self.assertLess(float(residual.abs().max().detach()), 1e-14)
        self.assertEqual(float(y[0].detach()), 0.0)
        self.assertEqual(float(y[-1].detach()), 0.0)
        self.assertLess(float(y[1].detach()), 0.0)
        self.assertEqual(float(y[4].detach()), -1 / 32)

    def test_projection_detects_each_kkt_violation(self):
        # gap<0 violates primal feasibility; q<0 violates dual feasibility;
        # gap>0 and q>0 violates complementarity. None may yield zero loss.
        gap = torch.tensor([[-0.2], [0.0], [0.2], [0.2], [0.0]], dtype=torch.float64)
        q = torch.tensor([[1.0], [-1.0], [-1.0], [1.0], [1.0]], dtype=torch.float64)
        r = projected_residual(gap, q, torch.zeros_like(gap), 0.1)
        self.assertTrue(torch.all(r[:4].abs() > 0))
        self.assertEqual(float(r[4]), 0.0)
        # With an inactive obstacle the residual is the physical PDE residual.
        r = projected_residual(torch.ones_like(q) * 100, q, torch.zeros_like(q), 0.1)
        self.assertTrue(torch.equal(r, q))

    def test_numpy_torch_problem_agreement_and_hard_boundaries(self):
        for dim in (1, 2):
            problem = ObstaclePoisson(dim)
            x = np.random.default_rng(42).random((13, dim))
            xt = torch.as_tensor(x, dtype=torch.float64)
            for method in ("source", "obstacle", "lifting", "boundary_factor"):
                function = getattr(problem, method)
                np.testing.assert_allclose(function(x), function(xt).numpy(), atol=1e-15)
            torch.manual_seed(2)
            model = CoordinateMLP(problem, 8, 2).double()
            xb = torch.as_tensor(problem.boundary_points(), dtype=torch.float64)
            self.assertEqual(float(model(xb).abs().max().detach()), 0.0)
            self.assertTrue(torch.all(problem.obstacle(xb) < 0))
        with self.assertRaises(NotImplementedError):
            ObstaclePoisson(2).exact(np.zeros((1, 2)))
        with self.assertRaises(ValueError):
            ObstaclePoisson(3)

    def test_normalized_projection_has_finite_branch_gradients(self):
        y = torch.tensor([[0.1], [1.0]], dtype=torch.float64, requires_grad=True)
        q = torch.tensor([[2.0], [0.2]], dtype=torch.float64, requires_grad=True)
        psi = torch.zeros_like(y)
        residual = projected_residual(y, q, psi, 0.25)
        residual.square().sum().backward()
        # The first point takes the gap branch, the second the PDE branch.
        self.assertGreater(float(y.grad[0]), 0)
        self.assertEqual(float(y.grad[1]), 0)
        self.assertEqual(float(q.grad[0]), 0)
        self.assertGreater(float(q.grad[1]), 0)
        for tau in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                projected_residual(y, q, psi, tau)

    def test_exact_objective_and_network_backpropagation(self):
        problem = ObstaclePoisson(1)
        # The grid resolves the known free boundaries; Gauss points lie inside
        # each smooth piece, allowing a strict analytic zero-residual check.
        objective = ObstacleObjective(problem, 16, 4, 0.1, "cpu", torch.float64)
        self.assertLess(float(objective(problem.exact).detach()), 1e-25)
        for dim in (1, 2):
            torch.manual_seed(3)
            problem = ObstaclePoisson(dim)
            model = CoordinateMLP(problem, 8, 2).double()
            objective = ObstacleObjective(problem, 4, 3, 0.1, "cpu", torch.float64)
            loss = objective(model)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(loss.detach()), 0)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_checkpoint_resume_reload_skip_and_source_guard(self):
        from neuralpde_ch02.obstacle_training import run_obstacle
        from neuralpde_ch02.obstacle_metrics import evaluate_obstacle
        config = dict(
            learning_rate=0.001, adam_steps=2, lbfgs_steps=1,
            lbfgs_block=1, log_every=1, quadrature_order=3,
            validation_order=4,
            problems={"1": dict(width=8, depth=2, train_n=4, validation_n=9)},
        )
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            # Simulate interruption after all optimization but before final
            # evaluation; the optimizer checkpoint must be independently usable.
            with patch("neuralpde_ch02.obstacle_training.evaluate_obstacle", side_effect=RuntimeError("simulated evaluation interruption")):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    run_obstacle(config, 1, 7, 0.1, output, "cpu")
            run_dir = output / "obstacle1d_tau0.1_seed7"
            saved = torch.load(run_dir / "checkpoint.pt", weights_only=False)
            self.assertEqual(saved["progress"]["adam_done"], 2)
            self.assertEqual(saved["progress"]["lbfgs_budget_done"], 1)
            self.assertFalse((run_dir / "metrics.json").exists())
            with patch("neuralpde_ch02.obstacle_training.source_identity", return_value={"changed.py": "different"}):
                with self.assertRaisesRegex(ValueError, "source/configuration changed"):
                    run_obstacle(config, 1, 7, 0.1, output, "cpu")
            metrics = run_obstacle(config, 1, 7, 0.1, output, "cpu")
            self.assertEqual(metrics["objective_evaluations"], saved["progress"]["objective_evaluations"])
            problem = ObstaclePoisson(1)
            reloaded = CoordinateMLP(problem, 8, 2).double()
            portable_weights = torch.load(run_dir / "model.pt", weights_only=True)
            reloaded.load_state_dict(portable_weights)
            for name, value in saved["model"].items():
                self.assertTrue(torch.equal(value.cpu(), portable_weights[name]))
            evaluated = evaluate_obstacle(reloaded, problem, 9, 4, 0.1)
            for key in ("l2_rel", "h1_semi_rel", "obstacle_violation_l2", "complementarity_l2"):
                self.assertAlmostEqual(evaluated[key], metrics[key], places=13)
            # A completed run returns before constructing a new training graph.
            with patch("neuralpde_ch02.obstacle_training.ObstacleObjective", side_effect=AssertionError("completed run restarted")):
                self.assertEqual(run_obstacle(config, 1, 7, 0.1, output, "cpu"), metrics)
            with patch("neuralpde_ch02.obstacle_training.source_identity", return_value={"changed.py": "different"}):
                with self.assertRaisesRegex(ValueError, "different identity"):
                    run_obstacle(config, 1, 7, 0.1, output, "cpu")


if __name__ == "__main__":
    unittest.main()
