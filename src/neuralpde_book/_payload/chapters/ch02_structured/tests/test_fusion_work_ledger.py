"""Fusion work-view tests supplement the retained canonical journal tests."""
import json
from pathlib import Path
import tempfile
import unittest

from chapters.ch02_structured import solver


class FusionOptimizerLedgerTests(unittest.TestCase):
    def test_common_ledger_cannot_disagree_with_canonical_counters(self):
        config = solver.Config(mode="data", observation_mode="clean", seed=5,
                               width=5, depth=1, n_train=16, n_eval=65,
                               adam_steps=2, lbfgs_steps=0)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"run"
            result = solver.train(config, output)
            self.assertTrue(result["training_objective_audit"]["verified"])
            self.assertEqual(result["optimizer_progress"]["diagnostic_objective_evaluations"], 1)
            checkpoint_path = output/"checkpoint.pt"
            checkpoint = json.loads(checkpoint_path.read_text())
            checkpoint["optimizer_progress"]["training_interior_point_evaluations"] += 1
            solver._write_json(checkpoint_path, checkpoint)
            with self.assertRaisesRegex(ValueError, "work ledger"):
                solver.load_run(output)

    def test_boolean_work_counter_is_not_an_integer_count(self):
        config = solver.Config(mode="data", observation_mode="clean", seed=6,
                               width=5, depth=1, n_train=16, n_eval=65,
                               adam_steps=1, lbfgs_steps=0)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"run"
            solver.train(config, output)
            checkpoint_path = output/"checkpoint.pt"
            checkpoint = json.loads(checkpoint_path.read_text())
            checkpoint["optimizer_progress"]["adam_updates"] = True
            solver._write_json(checkpoint_path, checkpoint)
            with self.assertRaisesRegex(ValueError, "work ledger"):
                solver.verify_run(output)


if __name__ == "__main__":
    unittest.main()
