"""Retained inference must not turn source checks into an unconditional bypass."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import book_checkpoint_compat as compat


class RetainedCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.weight = self.root / "retained.pt"
        self.weight.write_bytes(b"known-retained-weight-bytes")
        self.support = self.root / "support.py"
        self.support.write_text("verified support source", encoding="utf-8")
        self.old = {"numerics.py": "old-training-source-hash"}
        self.current = {"numerics.py": "reviewed-current-source-hash"}
        self.contract = dict(
            schema="retained-inference-compatibility-v1",
            support_sources={"support.py": hashlib.sha256(self.support.read_bytes()).hexdigest()},
            profiles={"probe": dict(current_identity=self.current, retained=[dict(
                recorded_identity=self.old,
                checkpoint_sha256=[hashlib.sha256(self.weight.read_bytes()).hexdigest()],
            )])},
        )
        (self.root / "CHECKPOINT_COMPATIBILITY.json").write_text(json.dumps(self.contract))
        self.mock = patch.object(compat, "ROOT", self.root)
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.anchor = patch.object(compat, "COMPATIBILITY_SHA256", hashlib.sha256(
            (self.root / "CHECKPOINT_COMPATIBILITY.json").read_bytes()).hexdigest())
        self.anchor.start()
        self.addCleanup(self.anchor.stop)

    def test_new_exact_source_checkpoint_does_not_need_a_historical_profile(self):
        (self.root / "CHECKPOINT_COMPATIBILITY.json").unlink()
        self.assertEqual(compat.require_identity(self.current, self.current, "fresh", self.weight),
                         "exact-current-source")

    def test_exact_pinned_retained_model_is_accepted(self):
        self.assertEqual(compat.require_identity(self.old, self.current, "probe", self.weight),
                         "verified-retained-inference")

    def test_modified_weight_is_rejected(self):
        self.weight.write_bytes(self.weight.read_bytes() + b"mutation")
        with self.assertRaises(ValueError):
            compat.require_identity(self.old, self.current, "probe", self.weight)

    def test_changed_recorded_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            compat.require_identity({"numerics.py": "other"}, self.current, "probe", self.weight)

    def test_changed_current_source_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            compat.require_identity(self.old, {"numerics.py": "mutation"}, "probe", self.weight)

    def test_changed_compatibility_support_source_is_rejected(self):
        self.support.write_text("mutation")
        with self.assertRaises(ValueError):
            compat.require_identity(self.old, self.current, "probe", self.weight)

    def test_modified_profile_manifest_is_rejected(self):
        path = self.root / "CHECKPOINT_COMPATIBILITY.json"
        path.write_text(path.read_text() + " ")
        with self.assertRaises(ValueError):
            compat.require_identity(self.old, self.current, "probe", self.weight)

    def test_portable_paths_and_canonical_collisions(self):
        self.assertEqual(compat._canonical({"chapters\\file.py": "digest"}),
                         {"chapters/file.py": "digest"})
        with self.assertRaises(ValueError):
            compat._canonical({"chapters\\file.py": "a", "chapters/file.py": "b"})

    def test_unknown_profile_and_missing_identity_are_rejected(self):
        for old, profile in [(self.old, "unknown"), ({}, "probe"), (None, "probe")]:
            with self.subTest(old=old, profile=profile), self.assertRaises(ValueError):
                compat.require_identity(old, self.current, profile, self.weight)


if __name__ == "__main__":
    unittest.main()
