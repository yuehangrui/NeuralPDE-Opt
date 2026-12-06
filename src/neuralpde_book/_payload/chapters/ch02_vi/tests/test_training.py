"""End-to-end contracts for genuine neural VI training and portable reload.

Write-first tests: the training/CLI modules are intentionally absent until the
server confirms the corresponding missing-feature failures.
"""
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from neuralpde_ch02.models import CoordinateMLP
from chapters.ch02_vi.core import VIProblem


PAYLOAD = Path(__file__).resolve().parents[3]


class TrainingContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ch02-vi-training-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def api(self, module="training"):
        name = "chapters.ch02_vi."+module
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name == name:
                self.fail("Chapter 2.5 training feature is not implemented: "+name)
            raise

    def config(self, kind="obstacle", **overrides):
        training = self.api()
        values = dict(kind=kind, seed=17, width=8, depth=2, adam_steps=6, lbfgs_steps=0,
                      train_n=12, quadrature_order=4, validation_n=40,
                      validation_order=5, tau=.1, learning_rate=.001, device="cpu")
        values.update(overrides)
        return training.RunConfig(**values)

    def test_short_training_changes_actual_network_and_saves_complete_artifacts(self):
        training = self.api()
        config = self.config()
        torch.manual_seed(config.seed)
        initial = CoordinateMLP(VIProblem("obstacle"), 8, 2).double().state_dict()
        output = self.root/"run"
        result = training.run_one(config, output)
        for name in ("config.json", "model.pt", "checkpoint.pt", "metrics.json", "history.json"):
            self.assertTrue((output/name).is_file(), name)
        saved = torch.load(output/"model.pt", map_location="cpu", weights_only=True)
        self.assertTrue(any(not torch.equal(saved[key], initial[key]) for key in initial))
        checkpoint = torch.load(output/"checkpoint.pt", map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["progress"]["adam_done"], 6)
        self.assertTrue(checkpoint["adam"]["state"])
        for key in saved:
            torch.testing.assert_close(saved[key], checkpoint["model"][key], rtol=0, atol=0)
        self.assertEqual(result["kind"], "obstacle")
        self.assertLess(result["boundary_max"], 1e-12)
        self.assertTrue(result["source_sha256"])

    def test_same_seed_replays_same_short_optimization(self):
        training = self.api()
        config = self.config(kind="l1")
        a, b = self.root/"a", self.root/"b"
        training.run_one(config, a)
        training.run_one(config, b)
        first = torch.load(a/"model.pt", map_location="cpu", weights_only=True)
        second = torch.load(b/"model.pt", map_location="cpu", weights_only=True)
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)

    def test_portable_reload_recomputes_fixed_network_metrics(self):
        training = self.api()
        output = self.root/"run"
        saved = training.run_one(self.config(kind="l1"), output)
        model, config = training.load_run(output, device="cpu")
        self.assertIsInstance(model, CoordinateMLP)
        self.assertEqual(config.kind, "l1")
        evaluated = training.evaluate_run(output, device="cpu")
        for key in ("l2_abs", "h1_semi_abs", "prox_residual_scaled_l2", "energy_gap", "boundary_max"):
            self.assertAlmostEqual(evaluated[key], saved[key], delta=1e-12)
        self.assertEqual(evaluated["config_id"], saved["config_id"])

    def test_loading_rejects_mutated_run_configuration(self):
        training = self.api()
        output = self.root/"run"
        training.run_one(self.config(), output)
        path = output/"config.json"
        config = json.loads(path.read_text())
        config["seed"] = 18
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaises(ValueError):
            training.load_run(output)

    def test_loading_rejects_changed_portable_weights(self):
        training = self.api()
        output = self.root/"run"
        training.run_one(self.config(), output)
        path = output/"model.pt"
        weights = torch.load(path, map_location="cpu", weights_only=True)
        weights[next(iter(weights))].view(-1)[0] += 1.
        torch.save(weights, path)
        with self.assertRaises(ValueError):
            training.load_run(output)

    def test_loading_rejects_unknown_source_identity(self):
        training = self.api()
        output = self.root/"run"
        training.run_one(self.config(), output)
        path = output/"checkpoint.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.assertTrue(checkpoint["source_sha256"])
        checkpoint["source_sha256"][next(iter(checkpoint["source_sha256"]))] = "0"*64
        torch.save(checkpoint, path)
        with self.assertRaises(ValueError):
            training.load_run(output)

    def test_positive_lbfgs_budget_runs_actual_optimizer(self):
        training = self.api()
        output = self.root/"run"
        result = training.run_one(self.config(adam_steps=2, lbfgs_steps=2), output)
        checkpoint = torch.load(output/"checkpoint.pt", map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["progress"]["lbfgs_done"], 2)
        self.assertTrue(checkpoint["lbfgs"]["state"])
        self.assertGreater(result["lbfgs_actual_iterations"], 0)

    def test_cli_trains_and_independently_evaluates_both_vi_kinds(self):
        self.api("cli")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(PAYLOAD), str(PAYLOAD/"src"), env.get("PYTHONPATH", "")])
        for kind in ("obstacle", "l1"):
            with self.subTest(kind=kind):
                config_path = self.root/(kind+".json")
                config_path.write_text(json.dumps(asdict(self.config(kind=kind, adam_steps=3))), encoding="utf-8")
                output = self.root/kind
                command = [sys.executable, "-B", "-m", "chapters.ch02_vi.cli", "train",
                           "--config", str(config_path), "--output", str(output), "--device", "cpu"]
                trained = subprocess.run(command, cwd=PAYLOAD, env=env, text=True,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
                self.assertEqual(trained.returncode, 0, trained.stdout)
                self.assertTrue((output/"model.pt").is_file())
                evaluated = subprocess.run(
                    [sys.executable, "-B", "-m", "chapters.ch02_vi.cli", "evaluate",
                     "--output", str(output), "--device", "cpu"], cwd=PAYLOAD, env=env,
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
                self.assertEqual(evaluated.returncode, 0, evaluated.stdout)
                record = json.loads(evaluated.stdout.strip().splitlines()[-1])
                self.assertEqual(record["kind"], kind)
                self.assertLess(record["boundary_max"], 1e-12)
                self.assertIn("prox_residual_scaled_l2", record)


if __name__ == "__main__":
    unittest.main()
