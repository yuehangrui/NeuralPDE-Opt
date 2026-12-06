"""Server-only source-package launcher and exclusive-lock continuation tests."""

import contextlib
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


EXTENSION_ACTIONS = ("extension-plan", "extension-status", "extension-report",
                     "extension-train", "extension-verify")


class ContinuationPackageCliTests(unittest.TestCase):
    def test_real_source_package_help_exposes_all_extension_actions(self):
        package = importlib.import_module("neuralpde_book")
        source = Path(package.__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(source), os.environ.get("PYTHONPATH", ""))),
                   PYTHONDONTWRITEBYTECODE="1")
        process = subprocess.run([sys.executable, "-B", "-m", "neuralpde_book.cli", "--help"],
                                 env=env, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=30)
        self.assertEqual(process.returncode, 0, process.stdout)
        for action in EXTENSION_ACTIONS:
            self.assertIn(action, process.stdout)
        child = subprocess.run([sys.executable, "-B", "-m", "neuralpde_book.cli",
                                "extension-train", "--help"], env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        self.assertEqual(child.returncode, 0, child.stdout)
        for option in ("--workspace", "--extension-id", "--seed", "--extension-root"):
            self.assertIn(option, child.stdout)

    def test_package_parser_forwards_extension_id_seed_and_results_root(self):
        cli = importlib.import_module("neuralpde_book.cli")
        for action in EXTENSION_ACTIONS:
            with self.subTest(action=action):
                received = []

                def fake_run(workspace, arguments):
                    received.append((workspace, arguments))
                    return 0

                argv = ["neuralpde-book", action, "--workspace", "/independent/workspace",
                        "--extension-root", "results/fresh-extension-root"]
                expected = [action, "--extension-root", "results/fresh-extension-root"]
                if action in ("extension-train", "extension-verify"):
                    argv += ["--extension-id", "gpinn", "--seed", "2"]
                    expected += ["--extension-id", "gpinn", "--seed", "2"]
                with patch.object(sys, "argv", argv), patch.object(cli, "run", side_effect=fake_run), \
                     contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    try:
                        cli.main()
                    except SystemExit as exit_result:
                        self.assertEqual(exit_result.code, 0, "Source package parser rejected extension command")
                self.assertEqual(len(received), 1)
                workspace, actual = received[0]
                self.assertEqual(workspace, "/independent/workspace")
                self.assertEqual(actual[0], action)
                # Flag ordering is irrelevant; their native names and values are not.
                self.assertEqual(dict(zip(actual[1::2], actual[2::2])),
                                 dict(zip(expected[1::2], expected[2::2])))

    def minimal_workspace(self, root):
        root = Path(root)
        driver = b"raise RuntimeError('subprocess must be isolated in launcher contract')\n"
        (root / "book_driver.py").write_bytes(driver)
        manifest = {"files": {"book_driver.py": hashlib.sha256(driver).hexdigest()}}
        data = (json.dumps(manifest) + "\n").encode()
        (root / "PAYLOAD_MANIFEST.json").write_bytes(data)
        (root / "WORKSPACE.json").write_text(json.dumps({"payload_sha256": hashlib.sha256(data).hexdigest()}),
                                             encoding="utf-8")
        return root

    def test_extension_writers_hold_exclusive_lock_during_actual_launch_boundary(self):
        workspace = importlib.import_module("neuralpde_book.workspace")
        for action in ("extension-train", "extension-verify", "extension-report"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as temporary:
                root = self.minimal_workspace(temporary)
                observed = []

                def fake_call(command, **kwargs):
                    lock = root / ".book-running.lock"
                    observed.append((lock.exists(), json.loads(lock.read_text()) if lock.exists() else {}))
                    self.assertIn(str(root / "book_driver.py"), command)
                    driver_index = command.index(str(root / "book_driver.py"))
                    self.assertEqual(command[driver_index + 1], action)
                    return 0

                with patch.object(workspace.subprocess, "call", side_effect=fake_call):
                    self.assertEqual(workspace.run(root, [action]), 0)
                self.assertEqual(len(observed), 1)
                self.assertTrue(observed[0][0], "Extension writer launched without the workspace lock")
                self.assertEqual(observed[0][1].get("arguments"), [action])
                self.assertFalse((root / ".book-running.lock").exists())

    def test_existing_exclusive_lock_prevents_extension_writer_start(self):
        workspace = importlib.import_module("neuralpde_book.workspace")
        for action in ("extension-train", "extension-verify", "extension-report"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as temporary:
                root = self.minimal_workspace(temporary)
                lock = root / ".book-running.lock"
                original = '{"pid":123,"arguments":["other-active-task"]}'
                lock.write_text(original, encoding="utf-8")
                with patch.object(workspace.subprocess, "call", return_value=0) as child:
                    with self.assertRaises(FileExistsError):
                        workspace.run(root, [action])
                child.assert_not_called()
                self.assertEqual(lock.read_text(encoding="utf-8"), original)

    def test_extension_lock_is_removed_when_child_launch_raises(self):
        workspace = importlib.import_module("neuralpde_book.workspace")
        for action in ("extension-train", "extension-verify", "extension-report"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as temporary:
                root = self.minimal_workspace(temporary)
                observed = []

                def failed_launch(*args, **kwargs):
                    observed.append((root / ".book-running.lock").exists())
                    raise RuntimeError("controlled child-launch failure")

                with patch.object(workspace.subprocess, "call", side_effect=failed_launch):
                    with self.assertRaisesRegex(RuntimeError, "controlled child-launch failure"):
                        workspace.run(root, [action])
                self.assertEqual(observed, [True])
                self.assertFalse((root / ".book-running.lock").exists())

    def test_empty_extension_plan_status_do_not_import_or_launch_a_trainer(self):
        driver = importlib.import_module("book_driver")
        api = importlib.import_module("book_extensions")
        for action in ("extension-plan", "extension-status"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "empty-results"
                argv = ["book_driver.py", action, "--extension-root", str(root)]
                with patch.object(sys, "argv", argv), \
                     patch.object(api, "_run", side_effect=AssertionError("empty read-only action launched solver")), \
                     patch.object(api, "train_case", side_effect=AssertionError("read-only action started training")), \
                     contextlib.redirect_stdout(io.StringIO()) as output:
                    driver.main()
                result = json.loads(output.getvalue())
                self.assertIsInstance(result, dict)
                self.assertFalse(list(Path(temporary).rglob("*.pt")))
                if action == "extension-status":
                    self.assertFalse(result["all_verified"])
                    self.assertFalse(result["all_accuracy_targets_met"])


if __name__ == "__main__":
    unittest.main()
