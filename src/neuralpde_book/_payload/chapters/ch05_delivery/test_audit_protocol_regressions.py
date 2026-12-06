"""Regression tests for the 2026-12-01 protocol review.

The lifecycle gates are isolated because constructing 21 trained checkpoints is
not needed to exercise generation and cache acceptance. The sample generator,
on-disk cache files, assessment loop and output side effects remain real.
Run on the designated numerical server, not on the local review workstation.
"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import assessment, data, protocol


class HoldoutStreamRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, _ = data.make("train", 2, 8)
        cls.val, _ = data.make("val", 2, 8)

    def generated(self, root, stream):
        root.mkdir()
        (root / "SELECTION_FROZEN.json").write_text("{}", encoding="utf-8")
        frozen = {"test_protocol": {"count": 2, "grid": 8, "stream": stream}}

        def training_split(path, role):
            return (self.train if role == "train" else self.val), {}

        with patch.object(protocol, "verify_freeze", return_value=frozen), patch.object(
            protocol, "load_data", side_effect=training_split
        ):
            return protocol.generate_holdout(root)

    def test_changing_frozen_stream_changes_heldout_problems(self):
        """A declared new test stream must not silently reuse an older stream."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self.generated(root / "first", [20261028, 5051, 20261029])
            second = self.generated(root / "second", [20261028, 5051, 20261030])
            self.assertFalse(np.array_equal(first["coeff_f"], second["coeff_f"]))

    def test_same_frozen_stream_reproduces_heldout_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stream = [20261028, 5051, 20261029]
            first = self.generated(root / "first", stream)
            second = self.generated(root / "second", stream)
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])


class AssessmentCacheRegressionTests(unittest.TestCase):
    def run_with_cached_row(self, row):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "classical").mkdir()
            (root / "classical/summary.json").write_text("[]", encoding="utf-8")
            (root / "heldout").mkdir()
            (root / "heldout/test.npz").write_bytes(b"current-heldout-content")
            (root / "heldout/manifest.json").write_text("{}", encoding="utf-8")
            (root / "SELECTION_FROZEN.json").write_text("{}", encoding="utf-8")
            folder = root / "assessment/osnn_s0"
            folder.mkdir(parents=True)
            if callable(row):
                row = row(root)
            (folder / "metrics.json").write_text(json.dumps(row), encoding="utf-8")
            frozen = {
                "entries": [
                    {
                        "key": "osnn_s0",
                        "method": "osnn",
                        "seed": 0,
                        "sha256": "same-selected-checkpoint",
                        "selection_score": 1.0,
                        "checkpoint": str(root / "unused.pt"),
                    }
                ]
            }
            with patch.object(assessment, "verify_freeze", return_value=frozen), patch.object(
                assessment, "load_holdout", return_value={}
            ):
                rows = assessment.run(root, device="cpu", resume=True)
            summary = json.loads((root / "assessment/summary.json").read_text())
            self.assertTrue((root / "INDEPENDENT_ASSESSMENT_COMPLETE").exists())
            self.assertEqual(rows, summary["rows"])
            return rows

    def test_resume_rejects_legacy_cache_without_input_identity(self):
        """Checkpoint identity alone cannot bind a cache to its test data."""
        row = {
            "key": "osnn_s0", "method": "osnn", "seed": 0,
            "checkpoint_sha256": "same-selected-checkpoint",
        }
        with self.assertRaises(ValueError):
            self.run_with_cached_row(row)

    def test_resume_rejects_cache_from_a_different_assessment_context(self):
        row = {
            "key": "osnn_s0",
            "method": "osnn",
            "seed": 0,
            "checkpoint_sha256": "same-selected-checkpoint",
            "assessment_context": {
                "schema": "ch05-assessment-cache-v1",
                "selection_sha256": "another-freeze",
                "heldout_sha256": "another-heldout",
            },
        }
        with self.assertRaises(ValueError):
            self.run_with_cached_row(row)

    def test_resume_rejects_cache_for_another_registry_key(self):
        def row(root):
            return {
                "key": "admm_s0", "method": "osnn", "seed": 0,
                "checkpoint_sha256": "same-selected-checkpoint",
                "assessment_context": assessment.assessment_context(root),
            }
        with self.assertRaises(ValueError):
            self.run_with_cached_row(row)

    def test_resume_reuses_cache_when_all_input_identities_match(self):
        def row(root):
            return {
                "key": "osnn_s0", "method": "osnn", "seed": 0,
                "checkpoint_sha256": "same-selected-checkpoint",
                "assessment_context": assessment.assessment_context(root),
                "fixed": {"cached_metric_sentinel": 0.125},
            }
        # No checkpoint exists: successful completion proves the valid cache
        # was reused instead of loading/re-evaluating a model.
        rows = self.run_with_cached_row(row)
        self.assertEqual(rows[0]["fixed"]["cached_metric_sentinel"], 0.125)


if __name__ == "__main__":
    unittest.main()
