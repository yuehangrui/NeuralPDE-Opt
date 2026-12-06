"""Representative 1D interface distributed-control contracts; server runs only."""

import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch


def modules():
    prefix = "chapters.ch05_interface."
    return tuple(importlib.import_module(prefix + name) for name in ("problem", "reference", "model", "training"))


class InterfaceAuditTests(unittest.TestCase):
    def test_default_analytic_reference_has_nonzero_state_jumps_and_kkt(self):
        problem_module, reference, _, _ = modules()
        problem = problem_module.InterfaceProblem()
        self.assertEqual(problem.value_jump, .3)
        self.assertEqual(problem.flux_jump, 1.2)
        minus = reference.exact_reference(problem, np.array([.5]), "minus")
        plus = reference.exact_reference(problem, np.array([.5]), "plus")
        self.assertAlmostEqual(float(plus["state"][0] - minus["state"][0]), .3, places=12)
        self.assertAlmostEqual(float(4 * plus["state_dx"][0] - minus["state_dx"][0]), 1.2, places=12)
        self.assertAlmostEqual(float(plus["adjoint"][0] - minus["adjoint"][0]), 0., places=12)
        self.assertAlmostEqual(float(4 * plus["adjoint_dx"][0] - minus["adjoint_dx"][0]), 0., places=12)
        for side, beta, points in (("minus", 1., np.array([.1, .3, .49])), ("plus", 4., np.array([.51, .7, .9]))):
            exact = reference.exact_reference(problem, points, side)
            x = torch.tensor(points[:, None], dtype=torch.float64)
            f = problem.forcing(x, side).detach().numpy().ravel()
            yd = problem.desired_state(x, side).detach().numpy().ravel()
            np.testing.assert_allclose(-beta * exact["state_dxx"] - exact["control"] - f, 0., atol=1e-12)
            np.testing.assert_allclose(-beta * exact["adjoint_dxx"] - exact["state"] + yd, 0., atol=1e-12)
            np.testing.assert_allclose(exact["control"], np.clip(-exact["adjoint"] / .1, -.15, .15), atol=1e-12)
        x = np.linspace(.001, .499, 101)
        control = reference.exact_reference(problem, x, "minus")["control"]
        self.assertTrue(np.any(control < .14))
        self.assertTrue(np.any(control == .15))

    def test_reference_matches_independently_written_default_polynomials(self):
        problem_module, reference, _, _ = modules()
        problem = problem_module.InterfaceProblem()
        x = np.array([.13, .37])
        minus = reference.exact_reference(problem, x, "minus")
        np.testing.assert_allclose(minus["state"], x - x*x, atol=1e-13)
        np.testing.assert_allclose(minus["adjoint"], -.1*x*x, atol=1e-13)
        x = np.array([.61, .87]); t = 1-x
        plus = reference.exact_reference(problem, x, "plus")
        np.testing.assert_allclose(plus["state"], 2.5*t-2.8*t*t, atol=1e-13)
        np.testing.assert_allclose(plus["adjoint"], -.125*t+.15*t*t, atol=1e-13)

    def test_hard_network_embeds_boundary_and_value_but_not_flux(self):
        problem_module, _, model_module, _ = modules()
        problem = problem_module.InterfaceProblem()
        model = model_module.InterfaceNet(problem, formulation="hard", width=8, seed=23)
        self.assertGreater(sum(p.numel() for p in model.parameters() if p.requires_grad), 20)
        zero = torch.tensor([[0.]], dtype=torch.float64)
        one = torch.tensor([[1.]], dtype=torch.float64)
        gamma = torch.tensor([[.5]], dtype=torch.float64)
        left, right = model.fields(zero, "minus"), model.fields(one, "plus")
        for values in (left, right):
            self.assertLess(float(values["state"].abs().max()), 1e-14)
            self.assertLess(float(values["adjoint"].abs().max()), 1e-14)
        minus, plus = model.fields(gamma, "minus"), model.fields(gamma, "plus")
        self.assertAlmostEqual(float(plus["state"] - minus["state"]), .3, places=13)
        self.assertAlmostEqual(float(plus["adjoint"] - minus["adjoint"]), 0., places=13)
        xm = torch.linspace(.02, .48, 9, dtype=torch.float64)[:, None]
        xp = torch.linspace(.52, .98, 9, dtype=torch.float64)[:, None]
        residuals = model_module.optimality_residuals(model, problem, xm, xp)
        self.assertGreater(float(residuals["flux_jump_state"].abs().max()), 1e-6)
        loss = sum(v.square().mean() for v in residuals.values())
        loss.backward()
        for network in (model.state_net, model.adjoint_net):
            gradients = [p.grad for p in network.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 1e-8)

    def test_one_sided_ad_residual_uses_fixed_normal_and_weighted_flux(self):
        problem_module, _, model_module, _ = modules()
        problem = problem_module.InterfaceProblem()

        class ExactFields(torch.nn.Module):
            def fields(self, x, side):
                if side == "minus":
                    state = x-x*x
                    adjoint = -.1*x*x
                else:
                    t = 1-x
                    state = 2.5*t-2.8*t*t
                    adjoint = -.125*t+.15*t*t
                return {"state": state, "adjoint": adjoint, "control": (-adjoint/.1).clamp(-.15, .15)}

        xm = torch.tensor([[.11], [.27], [.46]], dtype=torch.float64)
        xp = torch.tensor([[.54], [.73], [.91]], dtype=torch.float64)
        residuals = model_module.optimality_residuals(ExactFields(), problem, xm, xp)
        self.assertEqual(set(residuals), {"state_minus", "state_plus", "adjoint_minus", "adjoint_plus", "boundary_state", "boundary_adjoint", "value_jump_state", "value_jump_adjoint", "flux_jump_state", "flux_jump_adjoint"})
        for name, value in residuals.items():
            self.assertLess(float(value.abs().max()), 2e-12, name)

    def test_soft_and_hard_training_updates_both_networks_and_reloads(self):
        problem_module, _, _, training = modules()
        problem = problem_module.InterfaceProblem()
        for formulation in ("soft", "hard"):
            with self.subTest(formulation=formulation), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)/"run"
                report = training.train_interface(problem, output, formulation=formulation, steps=2, width=8, seed=4)
                self.assertTrue(report["budget_completed"])
                self.assertEqual(report["optimizer_steps"], 2)
                self.assertTrue(report["state_parameters_changed"])
                self.assertTrue(report["adjoint_parameters_changed"])
                self.assertTrue(report["state_hidden_parameters_changed"])
                self.assertTrue(report["adjoint_hidden_parameters_changed"])
                self.assertIsInstance(report["accuracy_targets_met"], bool)
                self.assertTrue((output/"checkpoint.pt").is_file())
                self.assertTrue((output/"report.json").is_file())
                model = training.load_model(output)
                evaluation = training.evaluate_interface(model, problem, points_per_side=17)
                for name in ("state_minus_rms", "state_plus_rms", "adjoint_minus_rms", "adjoint_plus_rms", "state_boundary_max", "adjoint_boundary_max", "state_value_jump_error", "adjoint_value_jump_error", "state_flux_jump_error", "adjoint_flux_jump_error", "control_bound_violation", "state_l2_error", "adjoint_l2_error", "control_l2_error"):
                    self.assertIn(name, evaluation)
                    self.assertTrue(np.isfinite(evaluation[name]), name)
                self.assertEqual(evaluation["control_bound_violation"], 0.)
                json.dumps(report, allow_nan=False)
                x = torch.tensor([[.13], [.31]], dtype=torch.float64)
                restored = training.load_model(output)
                for name, values in model.fields(x, "minus").items():
                    torch.testing.assert_close(values, restored.fields(x, "minus")[name], rtol=0, atol=0)
                with self.assertRaises(FileExistsError):
                    training.train_interface(problem, output, formulation=formulation, steps=2, width=8, seed=4)
                (output/"report.json").write_text("{}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "(?i)checksum"):
                    training.load_model(output)

    def test_nondefault_interface_and_boundary_data_satisfy_hard_and_reference_conditions(self):
        problem_module, reference, model_module, _ = modules()
        problem = problem_module.InterfaceProblem(interface=.37, beta_minus=2., beta_plus=5.,
                                                   boundary_left=.2, boundary_right=-.1,
                                                   value_jump=-.4, flux_jump=.7)
        model = model_module.InterfaceNet(problem, formulation="hard", width=8, seed=9)
        for x, side, expected in ((0., "minus", .2), (1., "plus", -.1)):
            fields = model.fields(torch.tensor([[x]], dtype=torch.float64), side)
            self.assertAlmostEqual(float(fields["state"]), expected, places=13)
            self.assertAlmostEqual(float(fields["adjoint"]), 0., places=13)
        gamma = torch.tensor([[.37]], dtype=torch.float64)
        minus, plus = model.fields(gamma, "minus"), model.fields(gamma, "plus")
        self.assertAlmostEqual(float(plus["state"]-minus["state"]), -.4, places=13)
        self.assertAlmostEqual(float(plus["adjoint"]-minus["adjoint"]), 0., places=13)
        exact_minus = reference.exact_reference(problem, np.array([.37]), "minus")
        exact_plus = reference.exact_reference(problem, np.array([.37]), "plus")
        self.assertAlmostEqual(float(exact_plus["state"][0]-exact_minus["state"][0]), -.4, places=12)
        self.assertAlmostEqual(float(5*exact_plus["state_dx"][0]-2*exact_minus["state_dx"][0]), .7, places=12)
        for side, beta, points in (("minus", 2., [.11, .3]), ("plus", 5., [.48, .91])):
            exact = reference.exact_reference(problem, np.array(points), side)
            x = torch.tensor(points, dtype=torch.float64)[:, None]
            np.testing.assert_allclose(-beta*exact["state_dxx"]-exact["control"]-
                                       problem.forcing(x, side).numpy().ravel(), 0., atol=1e-12)
            np.testing.assert_allclose(-beta*exact["adjoint_dxx"]-exact["state"]+
                                       problem.desired_state(x, side).numpy().ravel(), 0., atol=1e-12)

    def test_invalid_points_budgets_and_mismatched_evaluation_are_rejected(self):
        problem_module, _, model_module, training = modules()
        problem = problem_module.InterfaceProblem()
        model = model_module.InterfaceNet(problem, width=8)
        for points, side in ((torch.empty((0, 1), dtype=torch.float64), "minus"),
                             (torch.tensor([[float("nan")]], dtype=torch.float64), "minus"),
                             (torch.tensor([[.7]], dtype=torch.float64), "minus"),
                             (torch.tensor([[.2]], dtype=torch.float64), "unknown")):
            with self.subTest(side=side, points=points), self.assertRaises(ValueError):
                model.fields(points, side)
        with self.assertRaisesRegex(ValueError, "(?i)(problem|match)"):
            training.evaluate_interface(model, problem_module.InterfaceProblem(alpha=.2))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"never-created"
            for kwargs in ({"steps": 0}, {"points_per_side": 0}, {"learning_rate": float("nan")}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    training.train_interface(problem, output, **kwargs)
                self.assertFalse(output.exists())

    def test_invalid_interface_data_are_rejected(self):
        problem_module, _, _, _ = modules()
        for kwargs in ({"beta_minus": 0.}, {"beta_plus": -1.}, {"interface": 0.}, {"interface": 1.}, {"alpha": 0.}, {"lower": 1., "upper": -1.}, {"flux_jump": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                problem_module.InterfaceProblem(**kwargs)


if __name__ == "__main__":
    unittest.main()
