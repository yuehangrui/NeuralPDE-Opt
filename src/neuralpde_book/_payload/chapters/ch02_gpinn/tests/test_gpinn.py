"""Contracts for the fixed-grid Chapter 2 gradient-enhanced PINN example.

These tests are intended for the numerical server. They are authored before
the solver implementation; local project tests and numerical code are not run
during the static implementation pass.
"""
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch

from neuralpde_ch02.problems import Poisson
from chapters.ch02_gpinn.objective import GPINNObjective
from chapters.ch02_gpinn.training import RunConfig, build_model, load_run, train


class ZeroSource:
    dim = 1

    def source(self, x):
        return torch.zeros_like(x)


class CubicField(torch.nn.Module):
    def forward(self, x):
        return x**3


class GPINNObjectiveContracts(unittest.TestCase):
    def test_manufactured_poisson_solution_has_zero_residual_and_residual_gradient(self):
        problem = Poisson(1)
        points = torch.linspace(0.03, 0.97, 19, dtype=torch.float64).reshape(-1, 1)
        weights = torch.full_like(points, 1.0 / len(points))
        objective = GPINNObjective(problem, points, weights, gamma_g=0.25)

        residual, residual_gradient = objective.residual_components(problem.exact)

        self.assertLess(float(residual.abs().max()), 1e-10)
        self.assertLess(float(residual_gradient.abs().max()), 1e-10)

    def test_cubic_field_checks_derivative_of_residual_not_solution_gradient(self):
        points = torch.linspace(0.1, 0.9, 11, dtype=torch.float64).reshape(-1, 1)
        weights = torch.full_like(points, 1.0 / len(points))
        objective = GPINNObjective(ZeroSource(), points, weights, gamma_g=1.0)

        residual, residual_gradient = objective.residual_components(CubicField())

        torch.testing.assert_close(residual, -6.0 * points, rtol=0, atol=1e-12)
        torch.testing.assert_close(residual_gradient, -6.0 * torch.ones_like(points),
                                   rtol=0, atol=1e-12)

    def test_residual_gradient_keeps_source_coordinate_derivative(self):
        problem = Poisson(1)
        points = torch.linspace(0.07, 0.93, 13, dtype=torch.float64).reshape(-1, 1)
        weights = torch.full_like(points, 1.0 / len(points))
        objective = GPINNObjective(problem, points, weights, gamma_g=0.5)
        field = CubicField()

        residual, residual_gradient = objective.residual_components(field)
        expected_residual = -6.0 * points - problem.source(points)
        expected_residual_gradient = -6.0 - math.pi**3 * torch.cos(math.pi * points)

        torch.testing.assert_close(residual, expected_residual, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(residual_gradient, expected_residual_gradient,
                                   rtol=1e-11, atol=1e-11)

    def test_zero_gamma_is_exact_pinn_loss_and_parameter_gradient(self):
        points = torch.linspace(0.04, 0.96, 17, dtype=torch.float64).reshape(-1, 1)
        weights = torch.full_like(points, 1.0 / len(points))
        problem = Poisson(1)
        model_a = torch.nn.Sequential(torch.nn.Linear(1, 5), torch.nn.Tanh(),
                                      torch.nn.Linear(5, 1)).double()
        model_b = torch.nn.Sequential(torch.nn.Linear(1, 5), torch.nn.Tanh(),
                                      torch.nn.Linear(5, 1)).double()
        model_b.load_state_dict(model_a.state_dict())
        pinn = GPINNObjective(problem, points, weights, gamma_g=0.0)
        gpinn_zero = GPINNObjective(problem, points, weights, gamma_g=0.0)

        loss_a = pinn.components(model_a).pinn_loss
        loss_b = gpinn_zero.components(model_b).total_loss
        loss_a.backward()
        loss_b.backward()

        torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)
        for left, right in zip(model_a.parameters(), model_b.parameters()):
            torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)

    def test_weighted_objective_is_pinn_plus_gamma_times_residual_gradient_term(self):
        points = torch.linspace(0.05, 0.95, 23, dtype=torch.float64).reshape(-1, 1)
        weights = torch.full_like(points, 1.0 / len(points))
        objective = GPINNObjective(Poisson(1), points, weights, gamma_g=0.125)
        model = CubicField()

        terms = objective.components(model)

        self.assertAlmostEqual(float(terms.total_loss),
                               float(terms.pinn_loss + 0.125 * terms.residual_gradient_loss),
                               places=13)
        self.assertTrue(torch.isfinite(terms.total_loss))


class GPINNLifecycleContracts(unittest.TestCase):
    def tiny_config(self, **overrides):
        values = dict(method="gpinn", seed=7, width=8, depth=2, train_order=12,
                      validation_order=32, adam_steps=2, learning_rate=1e-3,
                      gamma_g=0.1, device="cpu", dtype="float64")
        values.update(overrides)
        return RunConfig(**values)

    def test_tiny_run_records_fixed_quadrature_and_reloads_independent_metrics(self):
        config = self.tiny_config()
        initial = build_model(config).state_dict()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            trained = train(config, output)

            loaded_model, loaded_config, evaluated = load_run(output, device="cpu")

            self.assertEqual(loaded_config, config)
            self.assertEqual(trained["config_id"], evaluated["config_id"])
            self.assertEqual(trained["method"], "gpinn")
            self.assertTrue(evaluated["independent_evaluation"])
            self.assertFalse(evaluated["reference_used_for_training"])
            self.assertGreater(evaluated["validation_order"], config.train_order)
            self.assertTrue(all(torch.isfinite(value).all()
                                for value in loaded_model.state_dict().values()))
            self.assertTrue(any(not torch.equal(initial[name], loaded_model.state_dict()[name])
                                for name in initial))
            for name in ("config.json", "model.pt", "checkpoint.pt", "history.json",
                         "collocation.json", "metrics.json", "artifact_identity.json"):
                self.assertTrue((output / name).is_file(), name)

    def test_pinn_mode_requires_zero_gamma_and_has_no_rar_controls(self):
        config = self.tiny_config(method="pinn", gamma_g=0.0)
        self.assertEqual(config.method, "pinn")
        self.assertEqual(config.gamma_g, 0.0)
        with self.assertRaises(ValueError):
            self.tiny_config(method="pinn", gamma_g=0.1)
        self.assertFalse(hasattr(config, "candidate_points"))
        self.assertFalse(hasattr(config, "refinement_rounds"))

    def test_gpinn_mode_requires_positive_residual_gradient_weight(self):
        with self.assertRaises(ValueError):
            self.tiny_config(method="gpinn", gamma_g=0.0)

    def test_invalid_gamma_and_device_are_rejected(self):
        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(gamma=value), self.assertRaises(ValueError):
                self.tiny_config(gamma_g=value)
        with self.assertRaises(ValueError):
            self.tiny_config(device="cuda")

    def test_artifact_identity_rejects_tampered_metrics_or_fixed_grid(self):
        config = self.tiny_config(adam_steps=1)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            train(config, output)
            for name in ("metrics.json", "collocation.json"):
                with self.subTest(artifact=name):
                    saved = (output / name).read_bytes()
                    try:
                        (output / name).write_bytes(saved + b" ")
                        with self.assertRaises(ValueError):
                            load_run(output, device="cpu")
                    finally:
                        (output / name).write_bytes(saved)

    def test_saved_metrics_must_match_recomputed_reload_evaluation(self):
        config = self.tiny_config(adam_steps=1)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            train(config, output)
            path = output / "metrics.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            metrics["residual_gradient_l2"] += 1.0
            path.write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
            identity_path = output / "artifact_identity.json"
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            import hashlib
            identity["files"]["metrics.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
            identity_path.write_text(json.dumps(identity, sort_keys=True), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_run(output, device="cpu")


if __name__ == "__main__":
    unittest.main()
