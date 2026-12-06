"""Contracts for book (5.47), (5.50), and the sequential S2-FOBA (5.57)."""
import importlib
import unittest

import numpy as np
import torch


class ObstacleCompletionTests(unittest.TestCase):
    def api(self):
        try:
            return importlib.import_module("chapters.ch05_obstacle.core")
        except ModuleNotFoundError as error:
            if error.name in {"chapters.ch05_obstacle", "chapters.ch05_obstacle.core"}:
                self.fail("Missing Chapter 5.4 obstacle-control/S2-FOBA implementation")
            raise

    def test_s2foba_step_has_correct_moreau_signs_and_new_state_control_gradient(self):
        core = self.api()
        y = torch.tensor([2.], dtype=torch.float64)
        u = torch.tensor([.3], dtype=torch.float64)
        z = torch.tensor([1.], dtype=torch.float64)
        calls = []

        def upper(a, b, batch):
            calls.append(("upper", float(a.detach()[0]), batch))
            return .5 * ((a - 1.) ** 2).sum() + .1 * (b ** 2).sum()

        def lower(a, b, batch):
            calls.append(("lower", float(a.detach()[0]), batch))
            return .5 * (a ** 2).sum() - (a * b).sum()

        result = core.s2foba_step(y, u, z, "state-batch", "independent-control-batch",
                                 upper, lower, gamma=.5, penalty=2.,
                                 eta=.1, step_y=.05, step_u=.04)
        torch.testing.assert_close(result["tracker"], torch.tensor([1.13], dtype=y.dtype))
        torch.testing.assert_close(result["state"], torch.tensor([1.977], dtype=y.dtype))
        torch.testing.assert_close(result["control"], torch.tensor([.33268], dtype=y.dtype))
        upper_calls = [call for call in calls if call[0] == "upper"]
        self.assertEqual(upper_calls[0][2], "state-batch")
        self.assertEqual(upper_calls[-1][2], "independent-control-batch")
        self.assertAlmostEqual(upper_calls[-1][1], 1.977)
        torch.testing.assert_close(y, torch.tensor([2.], dtype=y.dtype))
        torch.testing.assert_close(u, torch.tensor([.3], dtype=y.dtype))

    def test_state_and_control_representations_enforce_only_declared_admissibility(self):
        core = self.api()
        problem = core.ObstacleProblem()
        state, control = core.initial_parameters(width=4, seed=4)
        x = torch.linspace(0, 1, 23, dtype=torch.float64)[:, None]
        y = core.state_field(state, x)
        u = core.control_field(control, x, problem)
        self.assertGreaterEqual(float(y.min()), 0.)
        self.assertEqual(float(y[0]), 0.)
        self.assertEqual(float(y[-1]), 0.)
        self.assertTrue(bool(torch.all((u >= problem.lower) & (u <= problem.upper))))

    def test_lower_energy_parameter_gradient_matches_independent_finite_difference(self):
        core = self.api()
        problem = core.ObstacleProblem()
        state, control = core.initial_parameters(width=3, seed=2)
        state.requires_grad_(True)
        x = torch.linspace(.01, .99, 71, dtype=torch.float64)[:, None]
        value = core.lower_energy(state, control, x, problem)
        gradient, = torch.autograd.grad(value, state)
        direction = torch.zeros_like(state)
        direction[-1] = 1.
        eps = 1e-6
        fd = (core.lower_energy(state.detach()+eps*direction, control, x, problem)
              - core.lower_energy(state.detach()-eps*direction, control, x, problem))/(2*eps)
        self.assertAlmostEqual(float(gradient[-1]), float(fd), delta=2e-8)

    def test_independent_lower_reference_has_contact_free_nodes_and_kkt(self):
        core = self.api()
        problem = core.ObstacleProblem()
        result = core.obstacle_reference(np.zeros(63), problem, n=64)
        self.assertTrue(result["converged"])
        self.assertGreater(np.count_nonzero(result["y"] > 1e-5), 5)
        self.assertGreater(np.count_nonzero(result["reaction"] > 1e-5), 5)
        for key in ["primal_violation", "dual_violation", "stationarity_inf", "complementarity_inf"]:
            self.assertLess(result[key], 1e-9, key)
        # Separate stencil, without using the solver's assembled matrix.
        full = np.pad(result["y"], (1, 1))
        ay = 64**2 * (2*full[1:-1] - full[:-2] - full[2:])
        x = np.arange(1, 64) / 64
        np.testing.assert_allclose(ay - 3*np.sin(2*np.pi*x), result["reaction"], atol=1e-9)

    def test_fixed_control_refinement_preserves_control_and_reduces_energy(self):
        core = self.api()
        problem = core.ObstacleProblem()
        state, control = core.initial_parameters(width=4, seed=3)
        before_control = control.clone()
        x = torch.linspace(.005, .995, 128, dtype=torch.float64)[:, None]
        before = float(core.lower_energy(state, control, x, problem))
        result = core.refine_fixed_control(state, control, x, problem, steps=15, lr=.01)
        torch.testing.assert_close(control, before_control, rtol=0, atol=0)
        torch.testing.assert_close(result["control"], before_control, rtol=0, atol=0)
        after = float(core.lower_energy(result["state"], control, x, problem))
        self.assertLess(after, before)
        self.assertFalse(torch.equal(result["state"], state))

    def test_invalid_steps_and_reference_shapes_are_rejected(self):
        core = self.api()
        y = torch.tensor([1.], dtype=torch.float64)
        fun = lambda a, b, batch: ((a-b)**2).sum()
        for name in ["gamma", "penalty", "eta", "step_y", "step_u"]:
            for value in [0., -1., float("inf"), float("nan")]:
                parameters = dict(gamma=.5, penalty=1., eta=.01, step_y=.01, step_u=.01)
                parameters[name] = value
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    core.s2foba_step(y, y, y, None, None, fun, fun, **parameters)
        with self.assertRaises(ValueError):
            core.obstacle_reference(np.zeros(62), core.ObstacleProblem(), n=64)


if __name__ == "__main__":
    unittest.main()
