"""RAR device portability regressions; run only in the server test suite.

The metadata-only fixture below is explicitly synthetic, not CUDA execution
proof.  The separate real-CUDA tests exercise actual training and are skipped
only when torch.cuda.is_available() is false.
"""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from chapters.ch02_adaptive import solver as api


def tiny_config(**overrides):
    values = dict(seed=2, width=6, depth=1, initial_points=5,
                  candidate_points=17, points_per_refinement=2,
                  refinement_rounds=1, adam_steps_per_round=2,
                  lbfgs_steps=3, validation_points=65, device="cpu")
    values.update(overrides)
    return api.RunConfig(**values)


def run_snapshot(output):
    return {name: (output / name).read_bytes()
            for name in (*api.RUN_FILES, "artifact_identity.json")}


def synthetic_cuda_metadata(output, config):
    """Rebind only fixture metadata; do not present this as GPU-trained evidence."""
    data = asdict(config)
    config_id = hashlib.sha256(json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    (output / "config.json").write_text(json.dumps(data), encoding="utf-8")
    checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    checkpoint.update(config=data, config_id=config_id, training_device=config.device)
    torch.save(checkpoint, output / "checkpoint.pt")
    metrics_path = output / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["config_id"] = config_id
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    identity_path = output / "artifact_identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    identity.update(config_id=config_id,
                    config_sha256=hashlib.sha256((output / "config.json").read_bytes()).hexdigest(),
                    files={name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                           for name in api.RUN_FILES})
    identity_path.write_text(json.dumps(identity), encoding="utf-8")
    return config_id


class DevicePortabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_config_and_seeded_candidates_do_not_query_training_hardware(self):
        with patch.object(torch.cuda, "is_available", return_value=False) as available, \
                patch.object(torch.cuda, "device_count", side_effect=AssertionError("CUDA query")), \
                patch.object(torch.cuda, "current_device", side_effect=AssertionError("CUDA query")):
            for device in ("cuda", "cuda:7"):
                with self.subTest(device=device):
                    config = tiny_config(device=device)
                    original, identity = asdict(config), api._config_id(config)
                    self.assertEqual(config.device, device)
                    pool = api.candidate_pool(config, 1)
                    self.assertEqual(pool.device.type, "cpu")
                    torch.testing.assert_close(
                        pool, api.candidate_pool(replace(config, device="cpu"), 1), rtol=0, atol=0)
                    self.assertEqual(next(api.build_model(config).parameters()).device.type, "cpu")
                    self.assertEqual(asdict(config), original)
                    self.assertEqual(api._config_id(config), identity)
            available.assert_not_called()

    def test_invalid_or_unsupported_device_syntax_is_still_rejected(self):
        with patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA query")):
            for device in ("", "cuda:no", "cuda:-1", "mps", "meta", None):
                with self.subTest(device=device), self.assertRaises(ValueError):
                    tiny_config(device=device)

    def test_unavailable_cuda_is_rejected_only_when_explicitly_executed(self):
        config = tiny_config(device="cuda:0")
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(torch.cuda, "device_count", side_effect=AssertionError("CUDA query")):
            self.assertEqual(api.resolve_device("cpu").type, "cpu")
            with self.assertRaisesRegex(ValueError, "CUDA.*unavailable"):
                api.resolve_device(config.device)
            with self.assertRaisesRegex(ValueError, "CUDA.*unavailable"):
                api.candidate_pool(config, device=config.device)
            for name, operation in (("run", api.train), ("pair", api.paired_study)):
                output = Path(temp) / name
                with self.subTest(operation=name), self.assertRaisesRegex(ValueError, "CUDA.*unavailable"):
                    operation(config, output)
                self.assertFalse(output.exists(), "failed device validation must not start an artifact")

    def test_explicit_cuda_index_is_validated_at_execution_not_config_parse(self):
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1):
            config = tiny_config(device="cuda:1")
            self.assertEqual(config.device, "cuda:1")
            with self.assertRaisesRegex(ValueError, "CUDA device index.*unavailable"):
                api.resolve_device(config.device)
            self.assertEqual(api.resolve_device("cuda:0"), torch.device("cuda:0"))

    def test_synthetic_cuda_config_cpu_reload_keeps_all_persisted_identity(self):
        # CPU-generated weights/work are only a fixture for unavailable-CUDA
        # metadata parsing. Actual CUDA training is covered separately below.
        original = tiny_config()
        config = replace(original, device="cuda:7")
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "synthetic-cuda-metadata"
            api.train(original, output)
            config_id = synthetic_cuda_metadata(output, config)
            before = run_snapshot(output)
            with patch.object(torch.cuda, "is_available", return_value=False) as available, \
                    patch.object(torch.cuda, "device_count", side_effect=AssertionError("CUDA query")), \
                    patch.object(torch.cuda, "current_device", side_effect=AssertionError("CUDA query")):
                model, recovered = api.load_run(output, device="cpu")
                self.assertEqual(next(model.parameters()).device.type, "cpu")
                self.assertEqual(recovered, config)
                self.assertEqual(recovered.device, "cuda:7")
                self.assertEqual(api._config_id(recovered), config_id)
                evaluated = api.evaluate_run(output, device="cpu")
                self.assertEqual(evaluated["config_id"], config_id)
                self.assertTrue(evaluated["traceability_passed"])
                self.assertTrue(api.verify(output, device="cpu")["verified"])
                available.assert_not_called()
                with self.assertRaisesRegex(ValueError, "CUDA.*unavailable"):
                    api.load_run(output, device="cuda:0")
            self.assertEqual(run_snapshot(output), before)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_real_cuda_pair_can_be_loaded_evaluated_and_verified_without_cuda(self):
        config = tiny_config(device="cuda:0", validation_points=4097)
        original = asdict(config)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "actual-cuda-pair"
            # Wrap, do not replace, the real optimizer stages. Confirm that both
            # the model and training points actually execute on CUDA.
            with patch.object(api, "_optimize_stage", wraps=api._optimize_stage) as stages:
                study = api.paired_study(config, output)
            self.assertEqual(stages.call_count, 2 * (config.refinement_rounds + 1))
            for call in stages.call_args_list:
                self.assertEqual(next(call.args[0].parameters()).device.type, "cuda")
                self.assertEqual(call.args[2].device.type, "cuda")
            self.assertTrue(study["traceability_passed"])
            self.assertEqual(asdict(config), original)
            before = {arm: run_snapshot(output / arm) for arm in ("fixed", "rar")}
            root_before = {name: (output / name).read_bytes()
                           for name in ("study.json", "study_identity.json")}
            for arm in ("fixed", "rar"):
                checkpoint = torch.load(output / arm / "checkpoint.pt", map_location="cpu", weights_only=True)
                self.assertEqual(checkpoint["training_device"], "cuda:0")
                self.assertEqual(checkpoint["config"], asdict(replace(config, kind=arm)))
                state = torch.load(output / arm / "model.pt", map_location="cpu", weights_only=True)
                self.assertTrue(all(value.device.type == "cpu" for value in state.values()))
            with patch.object(torch.cuda, "is_available", return_value=False) as available, \
                    patch.object(torch.cuda, "device_count", side_effect=AssertionError("CUDA query")), \
                    patch.object(torch.cuda, "current_device", side_effect=AssertionError("CUDA query")):
                for arm in ("fixed", "rar"):
                    model, recovered = api.load_run(output / arm, device="cpu")
                    self.assertEqual(next(model.parameters()).device.type, "cpu")
                    self.assertEqual(recovered, replace(config, kind=arm))
                    self.assertEqual(api._config_id(recovered), study[arm]["config_id"])
                    self.assertTrue(api.evaluate_run(output / arm, device="cpu")["traceability_passed"])
                    self.assertTrue(api.verify(output / arm, device="cpu")["verified"])
                self.assertTrue(api.verify_study(output, device="cpu")["traceability_passed"])
                available.assert_not_called()
            self.assertEqual({arm: run_snapshot(output / arm) for arm in ("fixed", "rar")}, before)
            self.assertEqual({name: (output / name).read_bytes() for name in root_before}, root_before)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_real_cuda_reload_override_does_not_rewrite_cpu_training_config(self):
        config = tiny_config()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "cpu-training"
            report = api.train(config, output)
            before = run_snapshot(output)
            model, recovered = api.load_run(output, device="cuda:0")
            self.assertEqual(next(model.parameters()).device.type, "cuda")
            self.assertEqual(recovered, config)
            self.assertEqual(recovered.device, "cpu")
            self.assertEqual(api.evaluate_run(output, device="cuda:0")["config_id"], report["config_id"])
            self.assertEqual(run_snapshot(output), before)


if __name__ == "__main__":
    unittest.main()
