"""Tiny optimizer fixture and negative completion-evidence checks.

The fixture uses five Adam updates and two nominal L-BFGS iterations. It is
an execution/audit unit test, with no scientific-acceptance claim.
"""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import torch

from chapters.ch02_structured import solver


class CompletionRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary = tempfile.TemporaryDirectory(prefix="structured-tiny-repair-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixture = Path(cls.temporary.name)/"run"
        cls.config = solver.Config(mode="xpinn", seed=4, width=6, depth=1, n_train=32,
                                   adam_steps=5, lbfgs_steps=2, n_eval=65)
        cls.result = solver.train(cls.config, cls.fixture)

    def setUp(self):
        self.temporary_case = tempfile.TemporaryDirectory(prefix="structured-corruption-")
        self.addCleanup(self.temporary_case.cleanup)
        self.run = Path(self.temporary_case.name)/"run"
        shutil.copytree(self.fixture, self.run)

    def checkpoint(self):
        return json.loads((self.run/"checkpoint.pt").read_text())

    def save_checkpoint(self, checkpoint):
        solver._write_json(self.run/"checkpoint.pt", checkpoint)

    def test_real_optimizer_counters_and_budget_labels_are_reloaded(self):
        checkpoint = self.checkpoint()
        record = checkpoint["training"]
        result = solver.evaluate_run(self.run)
        verification = solver.verify_run(self.run)
        self.assertTrue(result["training_budget_verified"])
        self.assertTrue(verification["integrity_passed"])
        self.assertEqual(verification["scientific_acceptance"], "not_assessed")
        self.assertEqual(result["training_steps"], 5)
        self.assertEqual(result["lbfgs_steps"], 2)
        self.assertEqual(result["lbfgs_steps_kind"], "nominal_max_iter_budget")
        self.assertEqual(set(record["adam_parameter_steps"].values()), {5})
        self.assertLessEqual(record["lbfgs_actual_iterations"], 2)
        self.assertEqual(record["lbfgs_function_evaluations"], record["lbfgs_closure_calls"])
        self.assertEqual(result["lbfgs_actual_iterations"], record["lbfgs_actual_iterations"])

    def test_missing_history_is_rejected(self):
        (self.run/"history.json").unlink()
        with self.assertRaises(ValueError):
            solver.load_run(self.run)

    def test_history_corruption_is_rejected_even_if_rehashed_and_mirrored(self):
        for journal in ([], self.checkpoint()["history"][:-1]):
            checkpoint = self.checkpoint()
            solver._write_json(self.run/"history.json", journal)
            checkpoint["history"] = journal
            checkpoint["history_sha256"] = solver._sha(self.run/"history.json")
            self.save_checkpoint(checkpoint)
            with self.assertRaisesRegex(ValueError, "history"):
                solver.load_run(self.run)

    def test_actual_counters_cannot_be_replaced_by_the_requested_budget(self):
        original = self.checkpoint()
        for key, value in (("lbfgs_actual_iterations", 3), ("lbfgs_closure_calls", 999),
                           ("adam_steps_completed", 4)):
            checkpoint = copy.deepcopy(original)
            checkpoint["training"][key] = value
            self.save_checkpoint(checkpoint)
            with self.subTest(counter=key), self.assertRaises(ValueError):
                solver.load_run(self.run)

    def test_parameter_counter_and_history_byte_changes_are_rejected(self):
        original = self.checkpoint()
        name = next(iter(original["training"]["adam_parameter_steps"]))
        checkpoint = copy.deepcopy(original)
        checkpoint["training"]["adam_parameter_steps"][name] = 4
        self.save_checkpoint(checkpoint)
        with self.assertRaisesRegex(ValueError, "parameter"):
            solver.load_run(self.run)
        self.save_checkpoint(original)
        with (self.run/"history.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "history"):
            solver.load_run(self.run)

    def test_legacy_or_malformed_metadata_is_not_silently_upgraded(self):
        checkpoint = self.checkpoint()
        checkpoint.pop("schema")
        self.save_checkpoint(checkpoint)
        with self.assertRaisesRegex(ValueError, "schema"):
            solver.load_run(self.run)
        solver._write_json(self.run/"checkpoint.pt", [])
        with self.assertRaises(ValueError):
            solver.load_run(self.run)


if __name__ == "__main__":
    unittest.main()
