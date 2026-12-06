"""Independent compatibility, work-accounting and observation regressions."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chapters.ch02_structured import solver as api


class StructuredReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_relative_integral_does_not_require_removed_numpy_trapz(self):
        x = np.array([0., .1, .45, 1.])
        reference = np.ones_like(x)
        estimate = reference+2*x
        numerator = 4*sum((x[i+1]-x[i])*(x[i]**2+x[i+1]**2)/2
                          for i in range(len(x)-1))
        with patch.object(np, "trapz", side_effect=AssertionError("removed NumPy API"), create=True):
            actual = api._relative_l2(estimate, reference, x)
        self.assertAlmostEqual(actual, math.sqrt(numerator), places=14)

    def test_physics_objectives_do_not_read_manufactured_labels(self):
        for mode in api.MODES:
            with self.subTest(mode=mode):
                config = api.Config(mode=mode, width=5, depth=1, n_train=16)
                model = api.build_model(config)
                interior = api.collocation(config)
                supplied = (torch.tensor([[.13], [.74]], dtype=torch.float64),
                            torch.tensor([[.2], [.1]], dtype=torch.float64))
                with patch.object(api, "exact_state", side_effect=AssertionError("state label leak")), \
                     patch.object(api, "exact_flux", side_effect=AssertionError("flux label leak")), \
                     patch.object(api, "observations", side_effect=AssertionError("unrequested labels")):
                    loss = api.loss_terms(model, config, interior, supplied)["total"]
                    loss.backward()
                self.assertTrue(bool(torch.isfinite(loss)))
                self.assertTrue(any(parameter.grad is not None and
                                    float(parameter.grad.abs().max()) > 0
                                    for parameter in model.parameters()))

    def test_clean_and_noisy_data_use_identical_disjoint_coordinates(self):
        clean_config = api.Config(mode="data", seed=2, observation_mode="clean")
        noisy_config = api.Config(mode="data", seed=2, observation_mode="noisy")
        clean = api.observations(clean_config)
        noisy = api.observations(noisy_config)
        for (cx, cy), (nx, ny) in zip(clean, noisy):
            torch.testing.assert_close(cx, nx, rtol=0, atol=0)
            self.assertGreater(float((cy-ny).abs().max()), 0.)
            torch.testing.assert_close(cy, api.exact_state(cx, "data"), rtol=0, atol=0)
        self.assertTrue(set(clean[0][0].flatten().tolist()).isdisjoint(clean[1][0].flatten().tolist()))

    def test_lbfgs_early_return_is_reported_as_actual_not_requested_iterations(self):
        class EarlyLBFGS:
            def __init__(self, parameters, **kwargs):
                self.parameters = list(parameters)
                self.state = {self.parameters[0]: {"n_iter": 0, "func_evals": 0}}

            def zero_grad(self, set_to_none=True):
                for parameter in self.parameters:
                    parameter.grad = None

            def step(self, closure):
                for _ in range(2):
                    value = closure()
                self.state[self.parameters[0]]["n_iter"] = 2
                self.state[self.parameters[0]]["func_evals"] = 2
                return value

        config = api.Config(mode="data", observation_mode="clean", seed=4,
                            width=5, depth=1, n_train=16, n_eval=129,
                            adam_steps=2, lbfgs_steps=7)
        with tempfile.TemporaryDirectory() as temp, patch.object(api.torch.optim, "LBFGS", EarlyLBFGS):
            output = Path(temp)/"run"
            report = api.train(config, output)
            self.assertEqual(report["lbfgs_steps"], 7)  # Legacy budget field.
            self.assertEqual(report["lbfgs_actual_iterations"], 2)
            progress = report["optimizer_progress"]
            self.assertEqual(progress["lbfgs_closure_evaluations"], 2)
            self.assertEqual(progress["training_objective_evaluations"], 4)
            self.assertEqual(progress["training_interior_point_evaluations"], 64)
            self.assertEqual(progress["training_observation_evaluations"], 64)
            history_path = output/"history.json"
            history = json.loads(history_path.read_text())
            self.assertEqual(history[-2]["step"], 2)
            self.assertEqual(history[-1]["stage"], "final")
            self.assertEqual(history[-1]["loss_evaluation"], "post_update")
            self.assertEqual(history[-2]["requested_iterations"], 7)
            # Even a whitespace-only changed ledger must be detected by its
            # checkpoint-bound byte identity, not silently ignored.
            history_path.write_bytes(history_path.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "history identity or checkpoint agreement failed"):
                api.load_run(output)


if __name__ == "__main__":
    unittest.main()
