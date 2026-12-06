"""Scientific delivery regressions for refused retries and interrupted FEM saves."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuralpde_ch02 import cli
from neuralpde_ch02.training import run_one, save_json, environment


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("poisson_delivery_audit_repair", ROOT / "book_ch02_audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def file_bytes(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


class PoissonDeliveryRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.fixture = Path(cls.temporary.name) / "fixture"
        cls.fixture.mkdir()
        cls.config = dict(name="poisson-delivery-regression", seeds=[0], methods=["ritz"],
                          dtype="float64", learning_rate=.001, adam_steps=1, lbfgs_steps=1,
                          lbfgs_block=1, log_every=1, quadrature_order=4, validation_order=6,
                          problems={"1": dict(width=4, depth=1, train_n=4,
                                              validation_n=9, weak_validation_n=8)},
                          fem_levels={"1": [4, 8, 16]})
        save_json(cls.fixture / "suite_config.json", cls.config)
        save_json(cls.fixture / "environment.json", environment())
        with contextlib.redirect_stdout(io.StringIO()):
            for n in cls.config["fem_levels"]["1"]:
                cli.prepare_fem_reference(cls.fixture / "fem", 1, n)
            run_one(cls.config, 1, "ritz", 0, cls.fixture, "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.temporary_case = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_case.cleanup)
        self.root = Path(self.temporary_case.name)
        self.output = self.root / "results"
        shutil.copytree(self.fixture, self.output)
        self.run = self.output / "poisson1d_ritz_seed0"

    def invoke(self, config=None, *extra):
        config_path = self.root / "invoked-config.json"
        config_path.write_text(json.dumps(self.config if config is None else config), encoding="utf-8")
        argv = ["poisson", "--config", str(config_path), "--output", str(self.output),
                "--device", "cpu", "--dims", "1", *extra]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            cli.main()

    def check_audit(self):
        return audit.audit_experiment(self.output, dims=[1], formal=False)

    def test_valid_small_suite_is_independently_audited_without_writes(self):
        before = file_bytes(self.output)
        record = self.check_audit()
        self.assertTrue(record["passed"])
        self.assertEqual(record["neural_runs"], 1)
        self.assertEqual(record["fem_runs"], 3)
        self.assertEqual(file_bytes(self.output), before)
        for row in record["fem"][0]["physical_checks"]:
            self.assertLess(row["algebraic_residual_l2"], 1e-9)

    def test_normal_changed_config_retry_preserves_every_output_byte(self):
        changed = dict(self.config, learning_rate=.002)
        before = file_bytes(self.output)
        with patch.object(cli, "run_one") as train, patch.object(cli, "prepare_fem_reference") as fem, \
                self.assertRaisesRegex(ValueError, "different suite configuration"):
            self.invoke(changed)
        self.assertEqual(file_bytes(self.output), before)
        train.assert_not_called()
        fem.assert_not_called()
        self.assertTrue(self.check_audit()["passed"])

    def test_suite_config_mismatch_cannot_receive_a_false_pass(self):
        save_json(self.output / "suite_config.json", dict(self.config, learning_rate=.002))
        with self.assertRaisesRegex(ValueError, "Run configuration differs"):
            self.check_audit()

    def test_existing_run_identity_is_checked_before_cli_writes(self):
        path = self.run / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics["config_id"] = "another-experiment"
        save_json(path, metrics)
        before = file_bytes(self.output)
        with patch.object(cli, "run_one") as train, self.assertRaisesRegex(ValueError, "identity/metadata"):
            self.invoke()
        self.assertEqual(file_bytes(self.output), before)
        train.assert_not_called()
        with self.assertRaisesRegex(ValueError, "identity/metadata"):
            self.check_audit()

    def test_source_guard_remains_strict_for_cli_and_auditor(self):
        path = self.output / "environment.json"
        saved = json.loads(path.read_text())
        saved["source_sha256"] = {"different.py": "older"}
        save_json(path, saved)
        before = file_bytes(self.output)
        with self.assertRaisesRegex(ValueError, "Source changed"):
            self.invoke()
        with self.assertRaisesRegex(ValueError, "Source identity changed"):
            self.check_audit()
        self.assertEqual(file_bytes(self.output), before)

    def test_live_lock_refuses_writes_even_for_a_matching_configuration(self):
        (self.output / ".running.lock").write_text("12345\n", encoding="utf-8")
        before = file_bytes(self.output)
        with patch.object(cli, "run_one") as train, self.assertRaises(FileExistsError):
            self.invoke()
        self.assertEqual(file_bytes(self.output), before)
        train.assert_not_called()

    def test_unresolved_failure_record_prevents_pass(self):
        save_json(self.output / "failures.json", [dict(dim=1, method="ritz", seed=0, traceback="failed")])
        with self.assertRaisesRegex(ValueError, "Unresolved run failures"):
            self.check_audit()

    def test_compact_delivery_reports_and_returns_cached_metrics_without_training(self):
        (self.run / "checkpoint.pt").unlink()
        before = file_bytes(self.output)
        with patch("neuralpde_ch02.report.generate") as report, \
                patch("neuralpde_ch02.training.Objective", side_effect=AssertionError("compact run restarted")):
            self.invoke(None, "--report-only")
            self.invoke()
        self.assertEqual(report.call_count, 2)
        self.assertEqual(file_bytes(self.output), before)
        with self.assertRaisesRegex(ValueError, "Incomplete final run"):
            self.check_audit()

    def test_compact_delivery_still_requires_finite_portable_weights(self):
        (self.run / "checkpoint.pt").unlink()
        torch.save({"bad": torch.tensor([float("nan")])}, self.run / "model.pt")
        before = file_bytes(self.output)
        with patch("neuralpde_ch02.report.generate") as report, self.assertRaisesRegex(ValueError, "finite tensors"):
            self.invoke(None, "--report-only")
        report.assert_not_called()
        self.assertEqual(file_bytes(self.output), before)

    def test_missing_nonfinest_npz_is_rejected_then_independently_recovered(self):
        path = self.output / "fem/poisson1d_n4.npz"
        marker = path.with_suffix(".json")
        original_marker = marker.read_bytes()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "FEM evidence"):
            self.check_audit()
        before = file_bytes(self.output)
        with self.assertRaises(FileNotFoundError):
            self.invoke(None, "--report-only")
        self.assertEqual(file_bytes(self.output), before)
        cli.prepare_fem_reference(path.parent, 1, 4)
        self.assertEqual(marker.read_bytes(), original_marker)
        self.assertTrue(self.check_audit()["passed"])

    def test_corrupt_fem_field_cannot_be_accepted_or_silently_overwritten(self):
        path = self.output / "fem/poisson1d_n8.npz"
        with np.load(path, allow_pickle=False) as arrays:
            nodes, elements, values = (arrays[name].copy() for name in ("nodes", "elements", "values"))
        values[len(values) // 2] += .01
        np.savez(path, nodes=nodes, elements=elements, values=values)
        before = path.read_bytes()
        with self.assertRaises(AssertionError):
            self.check_audit()
        with self.assertRaises(AssertionError):
            cli.prepare_fem_reference(path.parent, 1, 8)
        self.assertEqual(path.read_bytes(), before)

    def test_saved_fem_geometry_is_physically_verified(self):
        path = self.output / "fem/poisson1d_n8.npz"
        with np.load(path, allow_pickle=False) as arrays:
            nodes, elements, values = (arrays[name].copy() for name in ("nodes", "elements", "values"))
        nodes[1, 0] += .001
        np.savez(path, nodes=nodes, elements=elements, values=values)
        with self.assertRaises(AssertionError):
            self.check_audit()

    def test_interruption_after_array_commit_recovers_missing_json(self):
        folder = self.root / "interrupted-fem"
        original_save = cli.save_json

        def interrupt_marker(path, data):
            if Path(path).name == "poisson1d_n8.json":
                raise RuntimeError("interrupted before FEM marker")
            return original_save(path, data)

        with patch.object(cli, "save_json", interrupt_marker), self.assertRaisesRegex(RuntimeError, "FEM marker"):
            cli.prepare_fem_reference(folder, 1, 8)
        self.assertTrue((folder / "poisson1d_n8.npz").is_file())
        self.assertFalse((folder / "poisson1d_n8.json").exists())
        self.assertFalse((folder / "poisson1d_n8.npz.tmp").exists())
        cli.prepare_fem_reference(folder, 1, 8)
        self.assertLess(cli.verify_fem_reference(folder, 1, 8)["algebraic_residual_l2"], 1e-9)

    def test_stale_history_is_not_certified_as_a_complete_delivery(self):
        history = json.loads((self.run / "history.json").read_text())
        save_json(self.run / "history.json", history[:-1])
        with self.assertRaisesRegex(ValueError, "JSON history differ"):
            self.check_audit()

    def test_reported_strong_residual_is_independently_recomputed(self):
        path = self.run / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics["strong_residual_l2"] += .01
        save_json(path, metrics)
        with self.assertRaises(AssertionError):
            self.check_audit()


if __name__ == "__main__":
    unittest.main()
