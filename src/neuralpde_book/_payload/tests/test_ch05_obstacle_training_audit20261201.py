"""Fresh-output, two-stage and checkpoint contracts for the obstacle demo."""
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch


class ObstacleTrainingTests(unittest.TestCase):
    def api(self):
        try:
            return importlib.import_module("chapters.ch05_obstacle.training")
        except ModuleNotFoundError as error:
            if error.name == "chapters.ch05_obstacle.training":
                self.fail("Missing two-stage obstacle-control training and checkpoint lifecycle")
            raise

    def test_real_two_stage_run_preserves_control_and_records_both_raw_states(self):
        training = self.api()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            config = training.Config(width=4, steps=4, batch=24, refine_steps=5, evaluation_n=16, seed=7)
            training.train(folder, config)
            first = training.load_run(folder, stage="stage1")
            second = training.load_run(folder, stage="stage2")
            torch.testing.assert_close(first["control"], second["control"], rtol=0, atol=0)
            self.assertFalse(torch.equal(first["state"], second["state"]))
            self.assertEqual(first["tracker"].shape, first["state"].shape)
            report = json.loads((folder / "metrics.json").read_text())
            self.assertIn("stage1", report)
            self.assertIn("stage2", report)
            for stage in ("stage1", "stage2"):
                for n in ("16", "32"):
                    self.assertIn("lower_reference_l2", report[stage][n])
                    self.assertIn("vi_residual_scaled_l2", report[stage][n])
                    self.assertIn("contact_mismatch", report[stage][n])
                    self.assertTrue(np.isfinite(report[stage][n]["upper_on_recovered_state"]))
            manifest = json.loads((folder / "manifest.json").read_text())
            self.assertFalse(manifest["formal_training_completed"])
            self.assertFalse(manifest["global_optimum_certified"])
            self.assertNotEqual(manifest["sampling"]["state_seed"], manifest["sampling"]["control_seed"])
            with self.assertRaises(FileExistsError):
                training.train(folder, config)

    def test_changed_checkpoint_is_rejected(self):
        training = self.api()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            training.train(folder, training.Config(width=3, steps=1, batch=12, refine_steps=2, evaluation_n=8))
            with (folder / "stage2.pt").open("ab") as handle:
                handle.write(b"changed-checkpoint")
            with self.assertRaisesRegex(ValueError, "(?i)(hash|identity|checkpoint)"):
                training.load_run(folder)

    def test_changed_or_missing_exported_evidence_is_rejected(self):
        """A successful verify must bind the arrays and history it distributes."""
        training = self.api()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            training.train(folder, training.Config(width=3, steps=1, batch=12, refine_steps=2, evaluation_n=8))
            for name in ("config.json", "history.json", "metrics.json", "stage1.pt", "stage2.pt",
                         "stage1-grid8.npz", "stage1-grid16.npz", "stage2-grid8.npz", "stage2-grid16.npz"):
                path = folder / name
                original = path.read_bytes()
                with self.subTest(name=name, change="corrupted"):
                    try:
                        path.write_bytes(original + b"corrupted-evidence")
                        with self.assertRaisesRegex(ValueError, "(?i)(hash|identity|artifact|evidence)"):
                            training.load_run(folder)
                    finally:
                        path.write_bytes(original)
                with self.subTest(name=name, change="missing"):
                    try:
                        path.unlink()
                        with self.assertRaisesRegex(ValueError, "(?i)(artifact|evidence)"):
                            training.load_run(folder)
                    finally:
                        path.write_bytes(original)
            training.load_run(folder, stage="stage1")
            training.load_run(folder, stage="stage2")

    def test_manifest_requires_complete_safe_artifact_set(self):
        """Dropping a required member or injecting a path must fail before loading."""
        training = self.api()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            training.train(folder, training.Config(width=3, steps=1, batch=12, refine_steps=2, evaluation_n=8))
            path = folder / "manifest.json"
            original = path.read_bytes()
            manifest = json.loads(original)
            artifacts = manifest.get("artifacts", {})
            invalid = (
                ("missing-map", None),
                ("empty-set", {}),
                ("missing-member", {key: value for key, value in artifacts.items() if key != "history.json"}),
                ("relative-path", dict(artifacts, **{"../outside.json": "0" * 64})),
                ("absolute-path", dict(artifacts, **{"/tmp/outside.json": "0" * 64})),
                ("windows-path", dict(artifacts, **{"..\\outside.json": "0" * 64})),
                ("unexpected-member", dict(artifacts, **{"extra.json": "0" * 64})),
            )
            try:
                for name, members in invalid:
                    with self.subTest(change=name):
                        path.write_text(json.dumps(dict(manifest, artifacts=members)), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "(?i)(artifact|evidence)"):
                            training.load_run(folder)
            finally:
                path.write_bytes(original)
            training.load_run(folder)

    def test_legacy_schema_is_rejected_without_rewriting_evidence(self):
        training = self.api()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            training.train(folder, training.Config(width=3, steps=1, batch=12, refine_steps=2, evaluation_n=8))
            path = folder / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["schema"] = "ch05-obstacle-s2foba-v1"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            before = {item.name: item.read_bytes() for item in folder.iterdir()}
            with self.assertRaisesRegex(ValueError, "(?i)(schema|legacy)"):
                training.load_run(folder)
            self.assertEqual(before, {item.name: item.read_bytes() for item in folder.iterdir()})


if __name__ == "__main__":
    unittest.main()
