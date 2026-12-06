"""Obstacle CLI must preserve unrelated results and separate reporting from training."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from neuralpde_ch02 import obstacle_cli as cli


class ObstacleCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = {"name": "cli-guard-test"}
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        self.sources = {"obstacle_training.py": "source-digest"}

    def invoke(self, output, *arguments):
        argv = ["obstacle", "--config", str(self.config_path),
                "--output", str(output), *arguments]
        with patch.object(sys, "argv", argv), \
             patch.object(cli, "source_identity", return_value=self.sources), \
             patch.object(cli.torch, "set_num_threads"), \
             patch.object(cli.torch, "use_deterministic_algorithms"):
            cli.main()

    def test_unrelated_nonempty_output_is_untouched(self):
        output = self.root / "existing-scientific-results"
        output.mkdir()
        sentinel = output / "environment.json"
        sentinel.write_bytes(b"historical environment bytes")
        with patch.object(cli, "prepare_references") as prepare, \
             patch.object(cli, "run_obstacle") as train, \
             self.assertRaisesRegex(ValueError, "nonempty output directory"):
            self.invoke(output)
        self.assertEqual(sentinel.read_bytes(), b"historical environment bytes")
        self.assertEqual({p.name for p in output.iterdir()}, {"environment.json"})
        prepare.assert_not_called()
        train.assert_not_called()

    def test_source_workspace_and_descendants_are_rejected(self):
        source = Path(cli.__file__).resolve().parents[2]
        for output in [source, source / "obstacle-test-output-must-not-exist"]:
            with self.subTest(output=output), \
                 patch.object(cli, "prepare_references") as prepare, \
                 self.assertRaisesRegex(ValueError, "outside the immutable source workspace"):
                self.invoke(output)
            prepare.assert_not_called()
        self.assertFalse((source / "obstacle-test-output-must-not-exist").exists())

    def test_changed_configuration_or_source_cannot_resume(self):
        for kind in ["configuration", "source"]:
            output = self.root / kind
            output.mkdir()
            identity = {"config": self.config, "source_sha256": self.sources}
            if kind == "configuration":
                identity["config"] = {"name": "different-experiment"}
            else:
                identity["source_sha256"] = {"obstacle_training.py": "older-source"}
            marker = output / "EXPERIMENT.json"
            marker.write_text(json.dumps(identity), encoding="utf-8")
            before = marker.read_bytes()
            with self.subTest(kind=kind), \
                 patch.object(cli, "prepare_references") as prepare, \
                 patch.object(cli, "run_obstacle") as train, \
                 self.assertRaisesRegex(ValueError, "different configuration/source identity"):
                self.invoke(output)
            self.assertEqual(marker.read_bytes(), before)
            self.assertFalse((output / ".running.lock").exists())
            self.assertFalse((output / "environment.json").exists())
            prepare.assert_not_called()
            train.assert_not_called()

    def test_report_only_does_not_prepare_or_train(self):
        output = self.root / "declared-experiment"
        output.mkdir()
        (output / "EXPERIMENT.json").write_text(json.dumps(
            {"config": self.config, "source_sha256": self.sources}), encoding="utf-8")
        with patch.object(cli, "report") as report, \
             patch.object(cli, "prepare_references") as prepare, \
             patch.object(cli, "run_obstacle") as train:
            self.invoke(output, "--report-only")
        report.assert_called_once_with(output.resolve())
        prepare.assert_not_called()
        train.assert_not_called()
        self.assertFalse((output / "environment.json").exists())
        self.assertFalse((output / "RUN_STATUS.json").exists())


if __name__ == "__main__":
    unittest.main()
