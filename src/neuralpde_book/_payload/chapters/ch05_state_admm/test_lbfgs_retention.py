"""The selected fusion keeps the real L-BFGS inner method and verifies its output.

All runs below are disposable software fixtures, not formal scientific cases.
"""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chapters.ch05.reference import Grid
from .models import NeuralInner
from .problem import Config, Problem
from . import training


class RetainedLBFGSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_real_inner_calls_lbfgs_and_reports_observed_closure_work(self):
        grid = Grid(4)
        inner = NeuralInner(grid, Problem(source=.15), beta=1., width=4,
                            depth=1, steps=4, seed=3)
        before = inner.net.net[0].weight.detach().clone()
        native = torch.optim.LBFGS.step
        observed = dict(calls=0, closures=0)

        def record(optimizer, closure):
            self.assertIsInstance(optimizer, torch.optim.LBFGS)
            self.assertEqual(optimizer.param_groups[0]["max_iter"], 4)
            self.assertEqual(optimizer.param_groups[0]["line_search_fn"], "strong_wolfe")
            observed["calls"] += 1

            def counted():
                observed["closures"] += 1
                return closure()

            return native(optimizer, counted)

        with patch.object(torch.optim.LBFGS, "step", record):
            result = inner(np.zeros((3, 3)), np.zeros((3, 3)))
        self.assertEqual(observed["calls"], 1)
        self.assertEqual(result["function_evaluations"], observed["closures"])
        self.assertGreater(result["optimizer_iterations"], 0)
        self.assertLessEqual(result["optimizer_iterations"], 4)
        self.assertGreater(float((inner.net.net[0].weight-before).abs().sum()), 0.)
        with torch.no_grad():
            expected = inner.net(torch.tensor(grid.points.reshape(-1, 2))).numpy().reshape(3, 3)
        np.testing.assert_array_equal(result["y"], expected)
        np.testing.assert_allclose(result["u"], grid.apply(expected)-.15, atol=1e-13)

    def test_checkpoint_binds_retained_optimizer_and_rejects_changed_method(self):
        settings = Config(grid=4, width=4, depth=1, outer_steps=1, inner_steps=2)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)/"run"
            report = training.run(settings, folder)
            self.assertEqual(report["inner_optimizer"], "lbfgs_strong_wolfe")
            self.assertTrue(training.verify(folder)["verified"])
            checkpoint = torch.load(folder/"best.pt", weights_only=True)
            self.assertEqual(checkpoint["inner_optimizer"], "lbfgs_strong_wolfe")
            checkpoint["inner_optimizer"] = "unsupported_method"
            bad = Path(temporary)/"bad.pt"
            torch.save(checkpoint, bad)
            with self.assertRaisesRegex(ValueError, "inner optimizer"):
                training.load(bad)

    def test_rehashed_foreign_optimizer_work_is_rejected(self):
        settings = Config(grid=4, width=4, depth=1, outer_steps=1, inner_steps=2)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)/"run"
            training.run(settings, folder)
            path = folder/"history.json"
            original = json.loads(path.read_text())
            for key, value in (("optimizer_method", "unsupported_method"),
                               ("jacobian_evaluations", 1),
                               ("optimizer_progress", [])):
                changed = copy.deepcopy(original)
                changed[0][key] = value
                path.write_text(json.dumps(changed))
                manifest_path = folder/"run_manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["artifacts"]["history.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "unsupported.*optimizer"):
                    training.verify(folder)

    def test_default_budgets_and_inner_model_source_are_preserved(self):
        settings = Config()
        self.assertEqual((settings.beta, settings.outer_steps, settings.inner_steps,
                          settings.width, settings.depth, settings.learning_rate),
                         (1., 20, 40, 16, 2, 1.))
        # This source pin protects the explicit user choice across future merges.
        path = Path(__file__).with_name("models.py")
        expected = "df3ba3489867717edf65861fe42ec1e041ce49736b1454905d44d98c37c2dd23"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
