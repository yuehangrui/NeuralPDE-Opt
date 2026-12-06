"""Bind resumed assessment rows to the actual frozen inputs and evaluator.

The expensive trained registry and 128/256-mesh reference construction are
isolated. Cache files, input hashes, validation and completion writes are real.
All execution belongs on the designated review server.
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import assessment


class AssessmentCacheTests(unittest.TestCase):
    def run_cache(self, update=None, change_input=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "heldout").mkdir()
            (root / "heldout/problems.npz").write_bytes(b"first-heldout")
            (root / "heldout/manifest.json").write_text("{}", encoding="utf-8")
            (root / "SELECTION_FROZEN.json").write_text("{}", encoding="utf-8")
            entry = dict(key="kkt_neural_s0", method="kkt", seed=0, variant="neural",
                         kind="pinn", directory=str(root / "unused"),
                         checkpoint=str(root / "unused/best.pt"),
                         sha256="same-checkpoint", track="fixed_instance")
            row = {**entry, "fixed_instance": {"cached_sentinel": 0.125}}
            if hasattr(assessment, "assessment_context"):
                row["assessment_context"] = assessment.assessment_context(root)
            if update:
                update(row)
            folder = root / "assessment" / entry["key"]
            folder.mkdir(parents=True)
            (folder / "metrics.json").write_text(json.dumps(row), encoding="utf-8")
            if change_input:
                change_input(root)

            def tiny_reference(problem, n, order):
                return SimpleNamespace(n=n, report=lambda: {"mesh": n})

            with patch.object(assessment, "verify_freeze", return_value={"entries": [entry]}), \
                    patch.object(assessment, "load_holdout", return_value={}), \
                    patch.object(assessment, "Reference", side_effect=tiny_reference):
                rows = assessment.run(root, device="cpu", resume=True)
            self.assertTrue((root / "INDEPENDENT_ASSESSMENT_COMPLETE").is_file())
            saved = json.loads((root / "assessment/summary.json").read_text())
            self.assertEqual(saved["rows"], rows)
            return rows

    def test_legacy_cache_without_context_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_cache(lambda row: row.pop("assessment_context", None))

    def test_changed_heldout_data_manifest_and_selection_are_rejected(self):
        for name in ("heldout/problems.npz", "heldout/manifest.json", "SELECTION_FROZEN.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_cache(change_input=lambda root: (root / name).write_bytes(b"changed-input"))

    def test_wrong_registry_metadata_is_rejected(self):
        for name, value in (("key", "other"), ("method", "alm"), ("seed", 1),
                            ("variant", "head_selected"), ("track", "problem_family"),
                            ("sha256", "other-checkpoint")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_cache(lambda row: row.update({name: value}))

    def test_valid_cache_is_reused_without_loading_a_missing_checkpoint(self):
        rows = self.run_cache()
        self.assertEqual(rows[0]["fixed_instance"]["cached_sentinel"], 0.125)


if __name__ == "__main__":
    unittest.main()
