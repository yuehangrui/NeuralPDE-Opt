"""Two-step VI optimizer fixture for required journal/counter integrity."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import torch

from chapters.ch02_vi import training


class JournalRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary = tempfile.TemporaryDirectory(prefix="vi-tiny-journal-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixture = Path(cls.temporary.name)/"run"
        config = training.RunConfig(seed=17, width=4, depth=1, adam_steps=2,
                                    lbfgs_steps=2, lbfgs_block=1, log_every=1,
                                    train_n=8, quadrature_order=3,
                                    validation_n=20, validation_order=4)
        cls.result = training.run_one(config, cls.fixture)

    def setUp(self):
        self.temporary_case = tempfile.TemporaryDirectory(prefix="vi-journal-corrupt-")
        self.addCleanup(self.temporary_case.cleanup)
        self.run = Path(self.temporary_case.name)/"run"
        shutil.copytree(self.fixture, self.run)

    def checkpoint(self):
        return torch.load(self.run/"checkpoint.pt", map_location="cpu", weights_only=True)

    def test_real_journal_matches_checkpoint_and_optimizer_counts(self):
        checkpoint = self.checkpoint()
        journal = json.loads((self.run/"history.json").read_text())
        self.assertEqual(checkpoint["history"], journal)
        self.assertEqual(checkpoint["progress"]["objective_evaluations"],
                         2+checkpoint["lbfgs"]["state"][0]["func_evals"]+len(journal))
        self.assertEqual(training.evaluate_run(self.run)["final_training_loss"], journal[-1]["loss"])

    def test_missing_journal_is_not_a_completed_run(self):
        (self.run/"history.json").unlink()
        with self.assertRaisesRegex(ValueError, "history"):
            training.load_run(self.run)

    def test_empty_or_truncated_history_is_rejected_even_if_rehashed(self):
        original = self.checkpoint()
        for journal in ([], original["history"][:-1]):
            checkpoint = copy.deepcopy(original)
            training._write_json(self.run/"history.json", journal)
            checkpoint["history"] = journal
            checkpoint["history_sha256"] = training._sha(self.run/"history.json")
            torch.save(checkpoint, self.run/"checkpoint.pt")
            with self.assertRaisesRegex(ValueError, "history"):
                training.load_run(self.run)

    def test_actual_adam_and_lbfgs_counter_damage_is_rejected(self):
        original = self.checkpoint()
        checkpoint = copy.deepcopy(original)
        first = next(iter(checkpoint["adam"]["state"]))
        checkpoint["adam"]["state"][first]["step"] -= 1
        torch.save(checkpoint, self.run/"checkpoint.pt")
        with self.assertRaisesRegex(ValueError, "Adam"):
            training.load_run(self.run)
        checkpoint = copy.deepcopy(original)
        checkpoint["lbfgs"]["state"][0]["func_evals"] += 1
        torch.save(checkpoint, self.run/"checkpoint.pt")
        with self.assertRaisesRegex(ValueError, "counters"):
            training.load_run(self.run)


if __name__ == "__main__":
    unittest.main()
