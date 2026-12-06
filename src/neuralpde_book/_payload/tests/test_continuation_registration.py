"""Server-only RED contracts for the four unregistered continuation branches.

No numerical module is imported here.  The subprocess boundary is replaced only
when inspecting the official runner or the lifecycle cache.  Real mathematical
and training acceptance remains the responsibility of the specialist suites.
"""

import contextlib
import importlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


def _real_gate_from_path(relative):
    path=Path(__file__).resolve().parents[1]/relative
    spec=importlib.util.spec_from_file_location("real_gate_fixture",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SPECS = {
    "gpinn": {
        "module": "chapters.ch02_gpinn.cli",
        "section": "§2.3.2",
        "parameters": {
            "config": "chapters/ch02_gpinn/configs/representative.json",
            "method": "gpinn", "gamma_g": 0.1, "device": "cpu",
        },
        "artifacts": {"config.json", "model.pt", "checkpoint.pt", "history.json",
                      "collocation.json", "metrics.json", "artifact_identity.json"},
        "sources": ("chapters/ch02_gpinn/objective.py",
                    "chapters/ch02_gpinn/configs/representative.json"),
    },
    "strong-operator": {
        "module": "experiments.ch03_strong_operator.cli",
        "section": "§3.4.1",
        "parameters": {
            "config": "experiments/ch03_strong_operator/scientific_config.json", "device": "cuda",
        },
        # The native train command does NOT create evaluation.json.  The unified
        # lifecycle must create independent evaluation before native verify.
        "artifacts": {"run.json", "COMPLETE", "config.json", "checkpoint.pt", "history.json"},
        "sources": ("experiments/ch03_strong_operator/strong_operator.py",
                    "experiments/ch03_strong_operator/scientific_config.json"),
    },
    "temporal-fem-nn": {
        "module": "chapters.ch04_temporal.cli",
        "section": "§4.5.3",
        "parameters": {
            "config": "chapters/ch04_temporal/scientific_config.json", "epochs": 200,
            "learning_rate": 1.0, "optimizer": "bfgs-armijo",
        },
        # Native temporal train writes one checkpoint file, not a run directory
        # with generic model.pt/config.json siblings.
        "artifacts": {"checkpoint.pt"},
        "sources": ("chapters/ch04_temporal/temporal.py",
                    "chapters/ch04_temporal/scientific_config.json"),
    },
    "interface-control": {
        "module": "chapters.ch05_interface_control.cli",
        "section": "§5.3.2",
        "parameters": {
            "config": "chapters/ch05_interface_control/config.json", "steps": 3000,
            "width": 24, "learning_rate": 0.002, "points_per_side": 64, "device": "cpu",
        },
        "artifacts": {"checkpoint.pt", "report.json", "manifest.json"},
        "sources": ("chapters/ch05_interface_control/model.py",
                    "chapters/ch05_interface_control/config.json"),
    },
}


class ContinuationRegistrationTests(unittest.TestCase):
    def api(self):
        try:
            return importlib.import_module("book_extensions")
        except ModuleNotFoundError as error:
            if error.name != "book_extensions":
                raise
            self.fail("Missing unified book_extensions lifecycle in the source payload")

    def row(self, identifier):
        rows = [row for row in self.api().inventory() if row.get("id") == identifier]
        self.assertEqual(len(rows), 1, "Missing or duplicate continuation branch: " + identifier)
        return rows[0]

    def test_inventory_exposes_four_real_branches_with_explicit_frozen_parameters(self):
        for identifier, spec in SPECS.items():
            with self.subTest(branch=identifier):
                row = self.row(identifier)
                self.assertEqual(row["seeds"], [0, 1, 2] if identifier=="interface-control" else [0,1,2,3,4,5])
                self.assertEqual(row["module"], spec["module"])
                self.assertEqual(row["manuscript_section"], spec["section"])
                for key, expected in spec["parameters"].items():
                    self.assertEqual(row["parameters"].get(key), expected,
                                     identifier + " does not freeze " + key)
                required = set(row["required_artifacts"])
                self.assertTrue(spec["artifacts"].issubset(required),
                                identifier + " omits native required artifacts")
                self.assertTrue(all(isinstance(name, str) and name and
                                    not Path(name).is_absolute() and ".." not in Path(name).parts
                                    for name in required))
                self.assertIsInstance(row.get("metrics"), str)
                self.assertTrue(row["metrics"].endswith(".json"),
                                "Unified status needs a real JSON diagnostic artifact")

    def command(self, identifier, action, seed=2):
        row = self.row(identifier)
        output = Path("results") / "continuation-contract" / identifier / ("seed-" + str(seed))
        command = self.api()._command(row, seed, output, action)
        self.assertIsInstance(command, list)
        self.assertTrue(all(isinstance(item, str) for item in command))
        self.assertEqual(command[:2], ["-m", SPECS[identifier]["module"]])
        return command, output

    def option(self, command, name):
        self.assertIn(name, command, "Missing native CLI option: " + name)
        index = command.index(name)
        self.assertLess(index + 1, len(command))
        return command[index + 1]

    def test_train_commands_match_each_native_cli_and_seed(self):
        for identifier in SPECS:
            with self.subTest(branch=identifier):
                command, output = self.command(identifier, "train")
                self.assertEqual(command[2], "train")
                self.assertEqual(self.option(command, "--seed"), "2")
                if identifier != "interface-control":
                    self.assertEqual(self.option(command, "--config"),
                                     SPECS[identifier]["parameters"]["config"])
                if identifier == "gpinn":
                    self.assertEqual(self.option(command, "--method"), "gpinn")
                    self.assertEqual(float(self.option(command, "--gamma-g")), 0.1)
                    self.assertNotIn("--device", command)  # native train has no such flag
                if identifier == "strong-operator":
                    self.assertEqual(self.option(command, "--device"), "cuda")
                    self.assertNotIn("--run", command)
                if identifier == "temporal-fem-nn":
                    self.assertEqual(Path(self.option(command, "--output")), output / "checkpoint.pt")
                    self.assertEqual(self.option(command, "--epochs"), "200")
                    self.assertEqual(float(self.option(command, "--learning-rate")), 1.0)
                    self.assertEqual(self.option(command, "--optimizer"), "bfgs-armijo")
                    self.assertNotIn("--device", command)
                else:
                    self.assertEqual(Path(self.option(command, "--output")), output)
                if identifier == "interface-control":
                    for flag, expected in (("--steps", "3000"), ("--width", "24"),
                                           ("--points-per-side", "64"), ("--device", "cpu")):
                        self.assertEqual(self.option(command, flag), expected)
                    self.assertEqual(float(self.option(command, "--learning-rate")), 0.002)
                    self.assertNotIn("--config", command)  # native CLI reads its frozen config

    def test_verify_commands_use_native_checkpoint_run_or_output_flags(self):
        for identifier in SPECS:
            with self.subTest(branch=identifier):
                command, output = self.command(identifier, "verify")
                self.assertEqual(command[2], "verify")
                if identifier == "temporal-fem-nn":
                    self.assertEqual(Path(self.option(command, "--checkpoint")), output / "checkpoint.pt")
                    self.assertNotIn("--output", command)
                    self.assertNotIn("--device", command)
                elif identifier == "strong-operator":
                    self.assertEqual(Path(self.option(command, "--run")), output)
                    self.assertNotIn("--output", command)
                else:
                    self.assertEqual(Path(self.option(command, "--output")), output)

    def test_identity_success_does_not_default_to_scientific_accuracy_pass(self):
        # These are lifecycle-only positive flags.  None is numerical evidence.
        identity_only = {"verified": True, "passed": True, "accuracy_targets_met": True,
                         "status": "identity_verified", "scientific_acceptance": "pending",
                         "scientific_checks": {"reload_identity": True},
                         "gates": {"finite": True}, "traceability_gates": {"budget": True}}
        for identifier in SPECS:
            for report in ({}, identity_only):
                with self.subTest(branch=identifier, empty=not report):
                    checks = self.api()._science(self.row(identifier), report)
                    self.assertIsInstance(checks, dict)
                    self.assertTrue(checks, "Unvalidated science must expose its assessment state")
                    self.assertTrue(all(value is None or type(value) is bool for value in checks.values()))
                    accuracy = self.api()._accuracy_from_checks(checks)
                    self.assertIsNot(accuracy, True,
                                     identifier + " promoted lifecycle success to scientific acceptance")
                    if identifier != "interface-control":
                        self.assertIs(accuracy, False, "Required scientific measurements must fail closed when missing")

    def test_source_fingerprint_includes_every_new_branch_code_and_frozen_config(self):
        api = self.api()
        for identifier, spec in SPECS.items():
            with self.subTest(branch=identifier), tempfile.TemporaryDirectory() as temporary:
                row = self.row(identifier)
                payload = Path(temporary)
                for name in spec["sources"]:
                    path = payload / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("{}" if name.endswith(".json") else "# original source\n", encoding="utf-8")
                with patch.object(api, "ROOT", payload):
                    before = api._verification_source_identity(row)
                    self.assertTrue(set(spec["sources"]).issubset(before))
                    for name in spec["sources"]:
                        (payload / name).write_text("changed source/config\n", encoding="utf-8")
                        after = api._verification_source_identity(row)
                        self.assertNotEqual(before[name], after[name], name + " is not cache-bound")

    def test_cached_verification_rejects_changed_new_branch_source(self):
        api = self.api()
        acceptance = (Path(api.ROOT) / "book_extension_acceptance.json").read_text(encoding="utf-8")
        interface_config = (Path(api.ROOT) / SPECS["interface-control"]["parameters"]["config"]).read_bytes()
        for identifier, spec in SPECS.items():
            with self.subTest(branch=identifier), tempfile.TemporaryDirectory() as temporary:
                row = self.row(identifier)
                row["seeds"] = [0]
                payload = Path(temporary) / "payload"
                payload.mkdir()
                (payload / "book_extension_acceptance.json").write_text(acceptance, encoding="utf-8")
                source = payload / spec["sources"][0]
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text("# original verifier input\n", encoding="utf-8")
                if identifier == "interface-control":
                    config_path = payload / spec["parameters"]["config"]
                    config_path.parent.mkdir(parents=True, exist_ok=True)
                    config_path.write_bytes(interface_config)
                root = payload / "results"
                with patch.object(api, "ROOT", payload), patch.object(api, "inventory", return_value=[row]):
                    output = api._case_dir(root, identifier, 0)
                    output.mkdir(parents=True)
                    for name in set(row["required_artifacts"]) | {row["metrics"]}:
                        path = output / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text("{}", encoding="utf-8")
                    record = api._record_path(root, identifier, 0, "training")
                    record.parent.mkdir(parents=True)
                    record.write_text(json.dumps({"id": identifier, "seed": 0, "output": str(output),
                                                  "training_exit_code": 0, "training_log": "train.log"}),
                                      encoding="utf-8")
                    # Only the numerical subprocess and profile decoding are
                    # isolated; cache construction, hashing, science and reuse
                    # decisions are the real lifecycle implementation.
                    with patch.object(api, "_run", return_value=(0, "{}", "verify.log")), \
                         patch.object(api,"_gate_module",side_effect=lambda name: _real_gate_from_path(name)), \
                         patch.object(api, "_profile_mismatches", return_value=[]):
                        first = api.verify_case(root, identifier, 0)
                        self.assertTrue(first["verified"])
                        self.assertIs(first["accuracy_targets_met"],
                                      False)
                        same = api.summarize(root, revalidate=False)
                        self.assertTrue(same["all_verified"])
                        self.assertFalse(same["all_accuracy_targets_met"])
                        source.write_text("# changed verifier input\n", encoding="utf-8")
                        changed = api.summarize(root, revalidate=False)
                        self.assertFalse(changed["all_verified"])
                        self.assertFalse(changed["cases"][0]["verified"])

    def test_official_checks_launch_named_specialist_suites_with_real_framework(self):
        checks = importlib.import_module("book_checks")
        calls = []

        def fake_call(command, **kwargs):
            calls.append([str(item) for item in command])
            stream = kwargs.get("stdout")
            if hasattr(stream, "write"):
                # Support both runner parsers; no numerical tests run here.
                stream.write("Ran 1 test in 0.001s\n\nOK\n1 passed in 0.01s\n")
                stream.flush()
            return 0

        def fake_run(command, **kwargs):
            fake_call(command, **kwargs)
            return subprocess.CompletedProcess(command, 0,
                                               stdout="Ran 1 test in 0.001s\n\nOK\n1 passed in 0.01s\n")

        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)
            (payload / "PAYLOAD_MANIFEST.json").write_text('{"files":{}}', encoding="utf-8")
            with patch.object(checks, "ROOT", payload), \
                 patch.object(checks.subprocess, "call", side_effect=fake_call), \
                 patch.object(checks.subprocess, "run", side_effect=fake_run), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    checks.main([])
            self.assertEqual(result.exception.code, 0)
            summary = json.loads((payload / "verification" / "CHECKS.json").read_text())
        names = {item["suite"] for item in summary["suites"]}
        registered = summary["suite_inventory"]
        covered = {name for item in registered for name in item.get("covers", [])}
        expected = {"ch02_gpinn", "ch03_strong_operator", "ch04_temporal",
                    "ch05_interface_control", "ch05_interface", "ch05_obstacle"}
        self.assertTrue(expected.issubset(names | covered), "Official CHECKS omits specialist coverage")
        # Interface/obstacle TestCases are executed by the single root unittest
        # discovery, so requiring duplicate child suites would double count.
        for identifier in ("ch05_interface", "ch05_obstacle"):
            suite = next(item for item in registered if identifier in item.get("covers", []))
            self.assertEqual(suite["framework"], "unittest")
            self.assertEqual(suite["arguments"], ["discover", "-s", "tests", "-p", "test*.py", "-v"])
            self.assertTrue(any("unittest" in command and "discover" in command and "tests" in command for command in calls))
        for identifier in expected - {"ch05_interface", "ch05_obstacle"}:
            relevant = [command for command in calls if identifier in " ".join(command)]
            self.assertTrue(relevant, "No actual child command launches " + identifier)
            if identifier in {"ch03_strong_operator", "ch04_temporal"}:
                self.assertTrue(any("-m" in command and
                                    command[command.index("-m") + 1] == "pytest"
                                    for command in relevant),
                                identifier + " has pytest function tests; unittest discovery is insufficient")
        temporal = " ".join(" ".join(command) for command in calls if "ch04_temporal" in " ".join(command))
        self.assertTrue("test_temporal_numerics.py" in temporal or
                        ("chapters/ch04_temporal" in temporal and "test_temporal_static.py" not in temporal),
                        "Temporal specialist runner must include numerical, not only static, contracts")


if __name__ == "__main__":
    unittest.main()
