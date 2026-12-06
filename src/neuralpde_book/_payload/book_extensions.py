"""Unified inventory and lifecycle for manuscript completion extensions.

The historical 156-run program is deliberately kept separate.  This module
adds a reproducible registry and a fail-closed per-seed lifecycle for the new
representative branches; passing artifact verification is not a claim of
scientific accuracy.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parent
LEGACY_TRAINING_CONFIGURATIONS = 156
SCHEMA = "manuscript-extension-lifecycle-v2"
CACHE_SCHEMA = "manuscript-extension-verification-cache-fusion-v7"
CONTINUATION_BRANCHES = frozenset({"gpinn", "strong-operator", "temporal-fem-nn",
                                   "interface-control"})


def _row(identifier, section, seeds, parameters, module, train, verify, required,
         metrics="metrics.json", mode=None):
    return {
        "id": identifier,
        "manuscript_section": section,
        "seeds": list(seeds),
        "parameters": parameters,
        "module": module,
        "train": train,
        "verify": verify,
        "required_artifacts": list(required),
        "metrics": metrics,
        "mode": mode,
    }


_ROWS = [
    _row("vi-obstacle", "§2.5", (0, 1, 2), {"kind": "obstacle", "profile": "feasible-representative-v2"},
         "chapters.ch02_vi.cli", "vi", "vi", ("config.json", "checkpoint.pt", "model.pt", "history.json", "metrics.json")),
    _row("vi-l1", "§2.5", (0, 1, 2), {"kind": "l1", "profile": "feasible-representative-v2"},
         "chapters.ch02_vi.cli", "vi", "vi", ("config.json", "checkpoint.pt", "model.pt", "history.json", "metrics.json")),
    _row("state-admm", "§5.2.2", (0, 1, 2, 3, 4, 5),
         {"inner": "neural", "optimizer": "lbfgs", "profile": "retained-lbfgs-v1", "grid": 16,
          "beta": 1.0, "outer_steps": 20, "inner_steps": 40, "width": 16},
         "chapters.ch05_state_admm.cli", "state", "state", ("config.json", "run_manifest.json", "best.pt", "last.pt", "history.json", "fields.npz", "metrics.json")),
    _row("interface-soft", "§5.3", (0, 1, 2), {"formulation": "soft", "steps": 3000,
          "training_profile": "ch05-interface-adam1000-then-lbfgs-v1"},
         "chapters.ch05_interface.cli", "interface", "interface", ("checkpoint.pt", "report.json", "manifest.json"), "report.json"),
    _row("interface-hard", "§5.3", (0, 1, 2), {"formulation": "hard", "steps": 3000,
          "training_profile": "ch05-interface-adam1000-then-lbfgs-v1"},
         "chapters.ch05_interface.cli", "interface", "interface", ("checkpoint.pt", "report.json", "manifest.json"), "report.json"),
    _row("obstacle", "§5.4", (0, 1, 2), {"profile": "representative", "stages": 2},
         "chapters.ch05_obstacle.cli", "obstacle", "obstacle", ("manifest.json", "config.json", "history.json", "stage1.pt", "stage2.pt", "metrics.json", "stage1-grid64.npz", "stage1-grid128.npz", "stage2-grid64.npz", "stage2-grid128.npz")),
    _row("wan", "§2.4.2", (17, 29, 43), {"profile": "representative", "device": "cpu"},
         "chapters.ch02_wan.cli", "wan", "wan", ("config.json", "model.pt", "adversary.pt", "provenance.json", "metrics.json")),
    _row("xpinn", "§2.6.1", (0, 1, 2), {"mode": "xpinn", "profile": "representative"},
         "chapters.ch02_structured.cli", "structured", "structured", ("config.json", "model.pt", "checkpoint.pt", "history.json", "metrics.json")),
    _row("multiscale", "§2.6.1", (0, 1, 2), {"mode": "multiscale", "profile": "representative"},
         "chapters.ch02_structured.cli", "structured", "structured", ("config.json", "model.pt", "checkpoint.pt", "history.json", "metrics.json")),
    _row("mixed", "§2.6.1", (0, 1, 2), {"mode": "mixed", "profile": "representative"},
         "chapters.ch02_structured.cli", "structured", "structured", ("config.json", "model.pt", "checkpoint.pt", "history.json", "metrics.json")),
    _row("data-clean", "§2.6.3", (0, 1, 2), {"mode": "data", "observation_mode": "clean", "profile": "representative"},
         "chapters.ch02_structured.cli", "structured", "structured", ("config.json", "model.pt", "checkpoint.pt", "history.json", "metrics.json")),
    _row("data-noisy", "§2.6.3", (0, 1, 2), {"mode": "data", "observation_mode": "noisy", "noise_sigma": 0.01, "profile": "representative"},
         "chapters.ch02_structured.cli", "structured", "structured", ("config.json", "model.pt", "checkpoint.pt", "history.json", "metrics.json")),
    _row("sparse-control", "§5.2.1", (11, 29, 47), {"profile": "frozen-scientific", "train_n": 64, "eval_n": [96, 192], "iterations": 140},
         "chapters.ch05_sparse.cli", "sparse", "sparse", ("config.json", "model.pt", "fields.npz", "report.json", "manifest.json"), "report.json"),
    _row("adaptive-sampling", "§2.3.2", (0, 1, 2, 3, 4, 5), {"profile": "paired-representative", "kind": "rar"},
         "chapters.ch02_adaptive.cli", "adaptive", "adaptive",
         ("study.json", "study_identity.json", "fixed/metrics.json", "fixed/artifact_identity.json",
          "rar/metrics.json", "rar/collocation.json", "rar/artifact_identity.json"), "study.json"),
    _row("gpinn", "§2.3.2", (0, 1, 2, 3, 4, 5),
         {"config": "chapters/ch02_gpinn/configs/representative.json", "method": "gpinn",
          "gamma_g": 0.1, "device": "cpu"},
         "chapters.ch02_gpinn.cli", "gpinn", "gpinn",
         ("config.json", "model.pt", "checkpoint.pt", "history.json", "collocation.json",
          "metrics.json", "artifact_identity.json")),
    _row("strong-operator", "§3.4.1", (0, 1, 2, 3, 4, 5),
         {"config": "experiments/ch03_strong_operator/scientific_config.json", "device": "cuda"},
         "experiments.ch03_strong_operator.cli", "strong-operator", "strong-operator",
         ("run.json", "COMPLETE", "config.json", "checkpoint.pt", "history.json",
          "evaluation.json", "verification.json"), "evaluation.json"),
    _row("temporal-fem-nn", "§4.5.3", (0, 1, 2, 3, 4, 5),
         {"config": "chapters/ch04_temporal/scientific_config.json", "epochs": 200,
          "learning_rate": 1.0, "optimizer": "bfgs-armijo"},
         "chapters.ch04_temporal.cli", "temporal-fem-nn", "temporal-fem-nn",
         ("checkpoint.pt", "diagnostics.json"), "diagnostics.json"),
    _row("interface-control", "§5.3.2", (0, 1, 2),
         {"config": "chapters/ch05_interface_control/config.json", "steps": 3000,
          "width": 24, "learning_rate": 0.002, "points_per_side": 64, "device": "cpu"},
         "chapters.ch05_interface_control.cli", "interface-control", "interface-control",
         ("checkpoint.pt", "report.json", "manifest.json"), "report.json"),
]


def inventory():
    """Return stable, JSON-compatible method metadata without importing solvers."""
    return json.loads(json.dumps(_ROWS))


def plan(output="results/book_extensions"):
    cases = [{"id": row["id"], "seeds": row["seeds"],
              "outputs": {str(seed): (Path(output) / row["id"] / ("seed-" + str(seed))).as_posix()
                          for seed in row["seeds"]},
              "parameters": row["parameters"]} for row in inventory()]
    new_configurations = sum(len(row["seeds"]) for row in inventory())
    return {"schema": SCHEMA, "legacy_training_configurations": LEGACY_TRAINING_CONFIGURATIONS,
            "new_training_configurations": new_configurations, "methods": len(_ROWS), "cases": cases}


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _case_dir(root, identifier, seed):
    path = Path(root)
    # Lifecycle commands are normally launched from the payload root, but
    # callers may pass a relative results root from another working directory.
    # Anchor it exactly like the bookkeeping directory so train/verify/status
    # inspect the same immutable case artifacts.
    if not path.is_absolute():
        path = ROOT / path
    return path / identifier / ("seed-" + str(seed))


def _record_dir(root):
    """Keep lifecycle bookkeeping outside strict solver artifact directories."""
    path = Path(root)
    return ROOT / path if not path.is_absolute() else path


def _record_path(root, identifier, seed, stage):
    return _record_dir(root) / ".book_extensions" / stage / identifier / ("seed-" + str(seed) + ".json")


def _command(row, seed, output, action):
    module = row["module"]
    if action == "train":
        if row["train"] == "vi":
            return ["-m", module, "train", "--config", "chapters/ch02_vi/configs/representative.json",
                    "--kind", row["parameters"]["kind"], "--seed", str(seed), "--device", "cpu", "--output", str(output)]
        if row["train"] == "state":
            parameters = row["parameters"]
            return ["-m", module, "run", "--inner", "neural",
                    "--grid", str(parameters["grid"]), "--beta", str(parameters["beta"]),
                    "--outer-steps", str(parameters["outer_steps"]),
                    "--inner-steps", str(parameters["inner_steps"]),
                    "--width", str(parameters["width"]),
                    "--seed", str(seed), "--device", "cpu", "--out", str(output)]
        if row["train"] == "interface":
            return ["-m", module, "train", "--formulation", row["parameters"]["formulation"],
                    "--steps", str(row["parameters"]["steps"]), "--width", "16", "--seed", str(seed),
                    "--device", "cpu", "--output", str(output)]
        if row["train"] == "obstacle":
            return ["-m", module, "train", "--seed", str(seed), "--steps", "500", "--refine-steps", "200",
                    "--evaluation-n", "64", "--device", "cpu", "--output", str(output)]
        if row["train"] == "wan":
            return ["-m", module, "train", "--config", "chapters/ch02_wan/configs/representative.json",
                    "--seed", str(seed), "--output", str(output)]
        if row["train"] == "structured":
            config = "chapters/ch02_structured/configs/representative.json"
            command = ["-m", module, "train", "--config", config, "--mode", row["parameters"]["mode"],
                       "--seed", str(seed), "--device", "cpu"]
            if row["id"] in ("data-clean", "data-noisy"):
                command += ["--observation-mode", row["parameters"]["observation_mode"]]
            command += ["--output", str(output)]
            return command
        if row["train"] == "sparse":
            return ["-m", module, "train", "--seed", str(seed), "--train-n", "64", "--eval-n", "96", "192",
                    "--iterations", "140", "--width", "16", "--device", "cpu", "--output", str(output)]
        if row["train"] == "adaptive":
            return ["-m", module, "study", "--config", "chapters/ch02_adaptive/configs/representative.json",
                    "--seed", str(seed), "--output", str(output)]
        if row["train"] == "gpinn":
            return ["-m", module, "train", "--config", row["parameters"]["config"],
                    "--method", row["parameters"]["method"], "--gamma-g", str(row["parameters"]["gamma_g"]),
                    "--seed", str(seed), "--output", str(output)]
        if row["train"] == "strong-operator":
            return ["-m", module, "train", "--config", row["parameters"]["config"],
                    "--seed", str(seed), "--device", row["parameters"]["device"], "--output", str(output)]
        if row["train"] == "temporal-fem-nn":
            return ["-m", module, "train", "--config", row["parameters"]["config"],
                    "--epochs", str(row["parameters"]["epochs"]),
                    "--learning-rate", str(row["parameters"]["learning_rate"]),
                    "--optimizer", row["parameters"]["optimizer"],
                    "--seed", str(seed), "--output", str(output / "checkpoint.pt")]
        if row["train"] == "interface-control":
            return ["-m", module, "train", "--steps", str(row["parameters"]["steps"]),
                    "--width", str(row["parameters"]["width"]),
                    "--learning-rate", str(row["parameters"]["learning_rate"]),
                    "--points-per-side", str(row["parameters"]["points_per_side"]),
                    "--seed", str(seed), "--device", row["parameters"]["device"], "--output", str(output)]
    if row["verify"] in CONTINUATION_BRANCHES:
        if action not in ("evaluate", "verify", "assess"):
            raise ValueError("unsupported lifecycle action: " + action)
        if row["verify"] == "temporal-fem-nn":
            return ["-m", module, action, "--checkpoint", str(output / "checkpoint.pt")]
        if row["verify"] == "strong-operator":
            return ["-m", module, action, "--run", str(output), "--device", row["parameters"]["device"]]
        return ["-m", module, action, "--output", str(output), "--device", row["parameters"]["device"]]
    if row["verify"] == "vi":
        return ["-m", module, "evaluate", "--output", str(output), "--device", "cpu"]
    if row["verify"] == "state":
        return ["-m", module, "verify", str(output)]
    if row["verify"] == "interface":
        return ["-m", module, "evaluate", "--formulation", row["parameters"]["formulation"],
                "--output", str(output)]
    if row["verify"] == "obstacle":
        return ["-m", module, "verify", "--output", str(output), "--device", "cpu"]
    if row["verify"] == "wan":
        return ["-m", module, "evaluate", "--output", str(output)]
    if row["verify"] == "structured":
        return ["-m", module, "evaluate", "--output", str(output), "--device", "cpu"]
    if row["verify"] == "sparse":
        return ["-m", module, "verify", "--output", str(output), "--device", "cpu"]
    if row["verify"] == "adaptive":
        return ["-m", module, "study-verify", "--output", str(output), "--device", "cpu"]
    raise ValueError("unsupported lifecycle adapter: " + row["id"])


def _run(command, name, cwd=ROOT):
    log_dir = Path(cwd) / "logs" / "book_extensions"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / (name + "-" + uuid.uuid4().hex + ".log")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(cwd), str(Path(cwd) / "src")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    def text(value):
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""

    # Reserve an immutable log before launching.  TimeoutExpired may contain
    # bytes even with text=True; preserve partial diagnostics before reraising.
    with log.open("x", encoding="utf-8") as audit:
        try:
            process = subprocess.run([sys.executable, "-B", *command], cwd=cwd, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, timeout=7200)
        except BaseException as error:
            audit.write("STDOUT\n" + text(getattr(error, "stdout", None)) +
                        "\nSTDERR\n" + text(getattr(error, "stderr", None)) +
                        "\nPROCESS_ERROR\n" + repr(error) + "\n")
            raise
        # Keep machine-readable stdout separate from warnings and diagnostics.
        audit.write("STDOUT\n" + process.stdout + "\nSTDERR\n" + process.stderr)
    return process.returncode, process.stdout, str(log.relative_to(cwd))


def _metrics(row, case_dir):
    filename = row["metrics"]
    path = case_dir / filename
    if not path.is_file():
        return None
    return _read(path)


def _training_record(root, row, seed, output):
    """Read and validate the immutable training hand-off before verification.

    The record is deliberately checked at the adapter boundary.  A successful
    verifier invocation must never turn a record for another branch, seed, or
    output directory into a valid case.
    """
    path = _record_path(root, row["id"], seed, "training")
    if not path.is_file():
        return None, ["missing lifecycle record"]
    try:
        record = _read(path)
    except (OSError, ValueError, TypeError):
        return None, ["malformed lifecycle record"]
    if not isinstance(record, dict):
        return None, ["malformed lifecycle record"]
    invalid = []
    if record.get("id") != row["id"]:
        invalid.append("training.id")
    if record.get("seed") != seed:
        invalid.append("training.seed")
    if record.get("training_exit_code") != 0:
        invalid.append("training.training_exit_code")
    recorded_output = record.get("output")
    if not isinstance(recorded_output, str) or not recorded_output:
        invalid.append("training.output")
    else:
        try:
            if Path(recorded_output).resolve() != Path(output).resolve():
                invalid.append("training.output")
        except OSError:
            invalid.append("training.output")
    if not isinstance(record.get("training_log"), str) or not record["training_log"]:
        invalid.append("training.training_log")
    return (record if not invalid else None), invalid


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verification_source_paths(row):
    """Return all payload source/config inputs that affect a cached gate.

    The complete payload source set is deliberately used here.  A dependency
    such as a shared PDE metric helper can change verifier semantics without
    changing the row's CLI module, so a narrow module-only fingerprint would
    permit stale scientific results.
    """
    paths = [("book_extensions.py", Path(__file__))]
    runtime_directories = {"data", "development", "logs", "reports", "results",
                           "verification", ".book_extensions"}
    cache_directories = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git"}
    runtime_files = {"PAYLOAD_MANIFEST.json", "CURRENT_TASK.json", "WORKSPACE.json"}
    if ROOT.is_dir():
        for directory, directories, names in os.walk(ROOT, followlinks=False):
            folder = Path(directory)
            relative = folder.relative_to(ROOT)
            directories[:] = [name for name in directories
                              if name not in cache_directories
                              and (relative.parts or name not in runtime_directories)]
            for name in sorted(names):
                if (not name.endswith((".py", ".json"))
                        or (not relative.parts and name in runtime_files)):
                    continue
                path = folder / name
                paths.append((path.relative_to(ROOT).as_posix(), path))
    unique = {}
    for name, path in paths:
        try:
            unique[name] = path.resolve()
        except OSError:
            continue
    return sorted(unique.items())


def _verification_public_result(record):
    return {key: record[key] for key in
            ("id", "seed", "verified", "accuracy_targets_met", "science_checks", "metrics_path")}


def _verification_source_identity(row):
    return {name: _sha256(path) for name, path in _verification_source_paths(row)
            if path.is_file() and not path.is_symlink()}


def _artifact_identity(output, required):
    """Bind the entire case tree, in addition to required-artifact validation.

    A native manifest's own bytes do not establish that the files it lists
    have stayed unchanged. Complete membership/hashes invalidate cached status
    after a checkpoint, history, field array, or an optional export changes.
    Lifecycle ledgers and logs live outside this strict native case directory.
    """
    identity = {}
    root = Path(output).resolve()
    try:
        for name in required:
            path = Path(output) / name
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                return None, ["unsafe or missing verification artifact"]
        for folder, children, files in os.walk(root, followlinks=False):
            directory = Path(folder)
            if any((directory / name).is_symlink() for name in children):
                return None, ["unsafe case directory"]
            for name in files:
                path = directory / name
                if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                    return None, ["unsafe case artifact"]
                identity[path.relative_to(root).as_posix()] = _sha256(path)
    except (OSError, ValueError):
        return None, ["unable to hash verification artifact"]
    return identity, []


def _cached_verification(root, row, seed, output, artifact_identity,
                         source_identity, training_record_sha256):
    """Return a previously written verification record, fail-closed."""
    path = _record_path(root, row["id"], seed, "verification")
    if not path.is_file():
        return None, ["missing cached verification record"]
    try:
        record = _read(path)
    except (OSError, ValueError, TypeError):
        return None, ["malformed cached verification record"]
    if not isinstance(record, dict):
        return None, ["malformed cached verification record"]
    invalid = []
    if record.get("cache_schema") != CACHE_SCHEMA:
        invalid.append("verification.cache_schema")
    if record.get("id") != row["id"]:
        invalid.append("verification.id")
    if record.get("seed") != seed:
        invalid.append("verification.seed")
    if record.get("verified") is not True:
        invalid.append("verification.verified")
    if record.get("accuracy_targets_met") is not None and not isinstance(record.get("accuracy_targets_met"), bool):
        invalid.append("verification.accuracy_targets_met")
    checks = record.get("science_checks")
    try:
        expected_accuracy = _accuracy_from_checks(checks)
    except ValueError:
        invalid.append("verification.science_checks")
    else:
        if record.get("accuracy_targets_met") is not expected_accuracy:
            invalid.append("verification.accuracy_targets_met_consistency")
    if record.get("artifact_sha256") != artifact_identity:
        invalid.append("verification.artifact_sha256")
    if record.get("source_sha256") != source_identity:
        invalid.append("verification.source_sha256")
    if record.get("training_record_sha256") != training_record_sha256:
        invalid.append("verification.training_record_sha256")
    evaluation = record.get("evaluation")
    if not isinstance(evaluation, dict) or not _all_finite(evaluation):
        invalid.append("verification.evaluation")
    else:
        try:
            profile_report = _metrics(row, output) if row["id"] in ("interface-soft", "interface-hard") else evaluation
            # Exact artifact and source hashes above bind checkpoint metadata
            # to fresh verification. Cached status never imports torch.
            mismatches = _profile_mismatches(row, seed, output, profile_report,
                                             load_checkpoint=False)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError, ZeroDivisionError):
            mismatches = ["unreadable frozen profile"]
        if mismatches:
            invalid.append("verification.profile")
        expected_checks = _science(row, evaluation)
        if checks != expected_checks:
            invalid.append("verification.science_checks_consistency")
        expected_accuracy = _accuracy_from_checks(expected_checks)
        if record.get("accuracy_targets_met") is not expected_accuracy:
            invalid.append("verification.accuracy_targets_met_consistency")
    metrics_path = record.get("metrics_path")
    expected_metrics = (Path(output) / row["metrics"]).resolve()
    if not isinstance(metrics_path, str):
        invalid.append("verification.metrics_path")
    else:
        try:
            candidate = Path(metrics_path)
            if not candidate.is_absolute():
                candidate = ROOT / candidate
            if candidate.resolve() != expected_metrics:
                invalid.append("verification.metrics_path")
        except OSError:
            invalid.append("verification.metrics_path")
    return (_verification_public_result(record) if not invalid else None), invalid


def _metrics_reference(output, filename):
    """Use a stable payload-relative path when possible, absolute otherwise."""
    path = (Path(output) / filename).resolve()
    try:
        return path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _artifact_issues(output, required):
    """Reject missing, symlinked, or output-escaping required artifacts."""
    output = Path(output)
    issues = []
    if output.is_symlink():
        return ["symlink output directory"]
    try:
        anchor = output.resolve()
    except OSError:
        return ["unresolvable output directory"]
    for name in required:
        path = output / name
        if path.is_symlink():
            issues.append("symlink artifact: " + name)
            continue
        if not path.is_file():
            issues.append(name)
            continue
        try:
            if not path.resolve().is_relative_to(anchor):
                issues.append("escaping artifact: " + name)
        except OSError:
            issues.append("unresolvable artifact: " + name)
    return issues


def _all_finite(value):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return value == value and value not in (float("inf"), float("-inf"))
    if isinstance(value, list):
        return all(_all_finite(item) for item in value)
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    return False


def _diagnostics_match(saved, fresh):
    """Compare fixed-model reports without treating booleans as numeric norms."""
    if isinstance(saved, dict) and isinstance(fresh, dict):
        return set(saved) == set(fresh) and all(
            _diagnostics_match(saved[key], fresh[key]) for key in saved)
    if isinstance(saved, list) and isinstance(fresh, list):
        return len(saved) == len(fresh) and all(
            _diagnostics_match(left, right) for left, right in zip(saved, fresh))
    if type(saved) in (int, float) and type(fresh) in (int, float):
        return math.isclose(saved, fresh, rel_tol=1e-10, abs_tol=1e-12)
    return type(saved) is type(fresh) and saved == fresh


def _profile_mismatches(row, seed, output, report, *, load_checkpoint=True):
    """Fail closed if a valid artifact came from a non-frozen study profile."""
    identifier = row["id"]
    if identifier in CONTINUATION_BRANCHES:
        parameters = row["parameters"]
        frozen = _read(ROOT / parameters["config"])

        def compare(expected, actual, prefix):
            if not isinstance(actual, dict):
                return [prefix.rstrip(".")]
            return [prefix + key for key, value in expected.items() if actual.get(key) != value] + \
                   [prefix + "unexpected:" + key for key in actual if key not in expected]

        if identifier == "gpinn":
            expected = dict(frozen, method=parameters["method"], gamma_g=parameters["gamma_g"],
                            seed=seed, device=parameters["device"])
            mismatches = compare(expected, _read(output / "config.json"), "config.")
            history = _read(output / "history.json")
            if (not isinstance(history, list) or len(history) != expected["adam_steps"]
                    or any(not isinstance(item, dict) or item.get("step") != index
                           for index, item in enumerate(history, start=1))):
                mismatches.append("history.optimizer_steps")
            return mismatches
        if identifier == "strong-operator":
            actual = _read(output / "config.json")
            manifest = _read(output / "run.json")
            mismatches = compare(frozen, actual, "config.")
            mismatches += compare(frozen, manifest.get("config"), "run.config.")
            steps_per_epoch = (frozen["train_inputs"] + frozen["batch_size"] - 1) // frozen["batch_size"]
            refinement_steps = frozen.get("refinement", {}).get("steps", 0)
            for key, value in (("seed", seed), ("epochs_completed", frozen["epochs"]),
                               ("optimizer_steps", frozen["epochs"] * steps_per_epoch + refinement_steps),
                               ("refinement_steps_completed", refinement_steps)):
                if manifest.get(key) != value:
                    mismatches.append("run." + key)
            if manifest.get("runtime", {}).get("device") != parameters["device"]:
                mismatches.append("run.runtime.device")
            history = _read(output / "history.json")
            if (not isinstance(history, list) or len(history) != frozen["epochs"] + refinement_steps
                    or any(not isinstance(item, dict) or item.get("epoch") != index
                           or item.get("optimizer_steps") != min(index,frozen["epochs"]) * steps_per_epoch + max(0,index-frozen["epochs"])
                           for index, item in enumerate(history, start=1))):
                mismatches.append("history.optimizer_steps")
            return mismatches

        checkpoint = None
        if load_checkpoint:
            # Only fresh verification decodes the actual native checkpoint.
            # Inventory, plan, and cached status remain solver-import free.
            import torch
            try:
                checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
            except (OSError, ValueError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError):
                return ["checkpoint cannot be decoded"]
            if not isinstance(checkpoint, dict):
                return ["checkpoint metadata"]
        if identifier == "temporal-fem-nn":
            config_keys = ("n_elements", "time_steps", "t_final", "theta", "hidden_width",
                           "hidden_depth", "newton_iterations", "newton_tolerance",
                           "quadrature_order", "dtype")
            expected = {key: frozen[key] for key in config_keys}
            evaluation_config = {key: expected[key] for key in
                                 ("n_elements", "time_steps", "quadrature_order", "theta")}
            evaluation = report.get("evaluation", {})
            mismatches = compare(evaluation_config, evaluation.get("evaluation_config"), "evaluation.config.")
            if evaluation.get("states_shape") != [expected["time_steps"] + 1, expected["n_elements"] - 1]:
                mismatches.append("evaluation.states_shape")
            if checkpoint is not None:
                mismatches += compare(expected, checkpoint.get("config"), "checkpoint.config.")
                training = checkpoint.get("training", {})
                for key, value in (("seed", seed), ("epochs", parameters["epochs"]),
                                   ("learning_rate", parameters["learning_rate"]),
                                   ("optimizer",parameters["optimizer"])):
                    if training.get(key) != value:
                        mismatches.append("checkpoint.training." + key)
                history = training.get("loss_history")
                iterations=training.get("iterations")
                if (type(iterations) is not int or not 0<=iterations<=parameters["epochs"]
                        or training.get("max_iterations")!=parameters["epochs"]
                        or not isinstance(history,list) or len(history)!=iterations+1
                        or not _all_finite(history)):
                    mismatches.append("checkpoint.training.loss_history")
                gradients=training.get("gradient_norm_history")
                steps=training.get("step_history")
                if (not isinstance(gradients,list) or len(gradients)!=len(history or [])
                        or not _all_finite(gradients) or not isinstance(steps,list)
                        or len(steps)!=iterations or not _all_finite(steps)):
                    mismatches.append("checkpoint.training.optimizer_ledger")
                assessment=report.get("assessment",{})
                if assessment.get("identity",{}).get("checkpoint_sha256")!=_sha256(output/"checkpoint.pt"):
                    mismatches.append("assessment.checkpoint_sha256")
                source_hash = checkpoint.get("source_identity", {}).get("tree_sha256")
                if evaluation.get("source_tree_sha256") != source_hash:
                    mismatches.append("evaluation.source_tree_sha256")
                verification = report.get("verification", {})
                if verification.get("source_tree_sha256") != source_hash:
                    mismatches.append("verification.source_tree_sha256")
                if verification.get("observations_sha256") != checkpoint.get("observations_sha256"):
                    mismatches.append("verification.observations_sha256")
            return mismatches
        saved = _read(output / "report.json")
        mismatches = []
        for key, value in (("seed", seed), ("steps", parameters["steps"]),
                           ("device", parameters["device"]), ("budget_completed", True),
                           ("problem", frozen["problem"]),
                           ("config_hash", _sha256(ROOT / parameters["config"]))):
            if saved.get(key) != value:
                mismatches.append("report." + key)
        if checkpoint is not None:
            for key, value in (("seed", seed), ("steps", parameters["steps"]),
                               ("width", parameters["width"]),
                               ("learning_rate", parameters["learning_rate"]),
                               ("points_per_side", parameters["points_per_side"]),
                               ("problem", frozen["problem"]),
                               ("config_hash", _sha256(ROOT / parameters["config"]))):
                if checkpoint.get(key) != value:
                    mismatches.append("checkpoint." + key)
        return mismatches
    if identifier.startswith("vi-"):
        expected = _read(ROOT / "chapters/ch02_vi/configs/representative.json")
        expected.update(kind=row["parameters"]["kind"], seed=seed, device="cpu")
        actual = _read(output / "config.json")
        mismatches = [key for key, value in expected.items() if actual.get(key) != value] + \
                     ["unexpected:" + key for key in actual if key not in expected]
        if not mismatches:
            # Deliberately run on cached checks too (load_checkpoint=False).
            # Native reload validates history, its byte binding and actual
            # optimizer counters, without updating or evaluating the network.
            try:
                from chapters.ch02_vi.training import load_run
                _, native_config = load_run(output, device="cpu")
                if native_config.kind != expected["kind"] or native_config.seed != seed:
                    mismatches.append("vi.native_configuration")
            except (ImportError, OSError, ValueError, TypeError, RuntimeError, KeyError,
                    AttributeError, ZeroDivisionError, EOFError, pickle.UnpicklingError):
                mismatches.append("vi.native_completion_unreadable")
        return mismatches
    if identifier == "wan":
        expected = _read(ROOT / "chapters/ch02_wan/configs/representative.json")
        expected["seed"] = seed
        actual = _read(output / "config.json")
        return [key for key, value in expected.items() if actual.get(key) != value] + \
               ["unexpected:" + key for key in actual if key not in expected]
    if identifier in ("xpinn", "multiscale", "mixed", "data-clean", "data-noisy"):
        expected = _read(ROOT / "chapters/ch02_structured/configs/representative.json")
        expected.update(mode=row["parameters"]["mode"], seed=seed, device="cpu")
        if identifier in ("data-clean", "data-noisy"):
            expected["observation_mode"] = row["parameters"]["observation_mode"]
        actual = _read(output / "config.json")
        mismatches = [key for key, value in expected.items() if actual.get(key) != value] + \
                     ["unexpected:" + key for key in actual if key not in expected]
        if not mismatches:
            # Verification includes the journal/counter checks even when the
            # numerical report is cached. No accuracy claim is made here.
            try:
                from chapters.ch02_structured.solver import verify_run
                native = verify_run(output, device="cpu")
                if (not isinstance(native, dict) or native.get("integrity_passed") is not True
                        or native.get("training_budget_verified") is not True
                        or native.get("mode") != expected["mode"] or native.get("seed") != seed):
                    mismatches.append("structured.native_completion")
            except (ImportError, OSError, ValueError, TypeError, RuntimeError, KeyError,
                    AttributeError, ZeroDivisionError, EOFError, pickle.UnpicklingError):
                mismatches.append("structured.native_completion_unreadable")
        return mismatches
    if identifier == "adaptive-sampling":
        expected = _read(ROOT / "chapters/ch02_adaptive/configs/representative.json")
        expected.pop("seeds", None)
        expected.update(seed=seed, kind="rar", device="cpu", dtype="float64")
        actual = _read(output / "study.json").get("config", {})
        return [key for key, value in expected.items() if actual.get(key) != value] + \
               ["unexpected:" + key for key in actual if key not in expected]
    if identifier == "sparse-control":
        actual = _read(output / "config.json")
        expected = {"seed": seed, "train_n": 64, "eval_n": [96, 192],
                    "iterations": 140, "width": 16,
                    "problem": {"alpha": 0.012, "rho": 0.007,
                                "lower": -0.7, "upper": 0.9}}
        return [key for key, value in expected.items() if actual.get(key) != value] + \
               ["unexpected:" + key for key in actual if key not in expected]
    if identifier in ("interface-soft", "interface-hard"):
        expected_steps = row["parameters"]["steps"]
        runtime = report.get("runtime", {})
        mismatches = []
        if runtime.get("seed") != seed:
            mismatches.append("runtime.seed")
        if runtime.get("device") != "cpu":
            mismatches.append("runtime.device")
        if report.get("formulation") != row["parameters"]["formulation"]:
            mismatches.append("formulation")
        if report.get("requested_optimizer_steps") != expected_steps:
            mismatches.append("requested_optimizer_steps")
        expected_profile = row["parameters"]["training_profile"]
        schedule = report.get("optimizer_schedule", {})
        if report.get("training_profile") != expected_profile or schedule.get("profile") != expected_profile:
            mismatches.append("training_profile")
        expected_adam = min(expected_steps, 1000)
        expected_lbfgs = expected_steps - expected_adam
        for key, value in (("adam_max_steps", expected_adam), ("adam_steps", expected_adam),
                           ("lbfgs_max_iterations", expected_lbfgs),
                           ("lbfgs_tolerance_grad", 1e-10), ("lbfgs_tolerance_change", 1e-14)):
            if schedule.get(key) != value:
                mismatches.append("optimizer_schedule." + key)
        actual_lbfgs = schedule.get("lbfgs_iterations")
        if type(actual_lbfgs) is not int or not 0 <= actual_lbfgs <= expected_lbfgs:
            mismatches.append("optimizer_schedule.lbfgs_iterations")
        elif report.get("optimizer_steps") != expected_adam + actual_lbfgs:
            mismatches.append("optimizer_steps")
        return mismatches
    if identifier == "state-admm":
        parameters = row["parameters"]
        expected = {
            "inner": "neural", "grid": parameters["grid"], "alpha": 0.001, "cap": 0.2,
            "source": 0.0, "beta": parameters["beta"], "outer_steps": parameters["outer_steps"],
            "inner_steps": parameters["inner_steps"], "tolerance": 1e-6, "inner_tolerance": 1e-7,
            "width": parameters["width"], "depth": 2, "seed": seed, "learning_rate": 1.0, "device": "cpu",
        }
        actual = report.get("config", {})
        mismatches = []
        for key, value in expected.items():
            if actual.get(key) != value:
                mismatches.append("config." + key)
        mismatches.extend("config.unexpected:" + key for key in actual if key not in expected)
        return mismatches
    if identifier == "obstacle":
        manifest = _read(output / "manifest.json")
        config = manifest.get("config", {})
        mismatches = []
        for key, value in (("seed", seed), ("steps", 500), ("refine_steps", 200),
                           ("evaluation_n", 64), ("device", "cpu")):
            if config.get(key) != value:
                mismatches.append("config." + key)
        return mismatches
    return ["unrecognized profile"]


def _accuracy_from_checks(checks):
    """Reduce explicit numerical checks without turning unknown into failure.

    None means not assessed.  A measured failed check dominates an unknown one;
    otherwise every required check must be True before accuracy can be passed.
    Integers/strings must never be accepted as JSON boolean gate evidence.
    """
    if not isinstance(checks, dict) or any(
            value is not None and type(value) is not bool for value in checks.values()):
        raise ValueError("science checks must be a mapping of booleans or null")
    if any(value is False for value in checks.values()):
        return False
    if not checks or any(value is None for value in checks.values()):
        return None
    return True


def _bounded_metric(value, limit, *, strict=False, nonnegative=True):
    """Fail closed on missing, nonnumeric, nonfinite, or impossible norm data."""
    return (type(value) in (int, float) and value == value
            and value not in (float("inf"), float("-inf"))
            and (not nonnegative or value >= 0)
            and (value < limit if strict else value <= limit))


def _gate_module(relative_path):
    """Load numerical gate arithmetic without importing a solver package."""
    import importlib.util
    path=ROOT / relative_path
    spec=importlib.util.spec_from_file_location("_extension_accuracy_gate",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _science(row, report):
    """Apply frozen numerical gates, keeping unassessed accuracy unknown."""
    identifier = row["id"]
    if identifier == "gpinn":
        metrics=report.get("accuracy",{}).get("metrics") if isinstance(report.get("accuracy",{}),dict) else None
        return _gate_module("chapters/ch02_gpinn/accuracy.py").assess_accuracy(metrics)["criteria"]
    if identifier == "strong-operator":
        evaluation=report.get("evaluation",report)
        accuracy=evaluation.get("accuracy") if isinstance(evaluation,dict) else None
        return _gate_module("experiments/ch03_strong_operator/scientific.py").accuracy_checks(accuracy)
    if identifier == "temporal-fem-nn":
        assessment=report.get("assessment",{})
        accuracy=assessment.get("accuracy") if isinstance(assessment,dict) else None
        return _gate_module("chapters/ch04_temporal/gates.py").accuracy_checks(accuracy)
    if identifier == "interface-control":
        limits = _read(ROOT / "chapters/ch05_interface_control/config.json")["evaluation"]
        evaluations = report.get("evaluations")
        protocol = (isinstance(evaluations, list)
                    and len(evaluations) == len(limits["points_per_side"])
                    and all(isinstance(item, dict) for item in evaluations)
                    and [item.get("points_per_side") for item in evaluations]
                    == limits["points_per_side"])

        def strict_group(names, limit):
            return bool(protocol and all(
                type(item.get(name)) in (int, float)
                and 0 <= item[name] < limit
                for item in evaluations for name in names))

        return {
            "independent_evaluation_protocol": bool(protocol),
            "bulk_rms": strict_group(("state_minus_rms", "state_plus_rms",
                                      "adjoint_minus_rms", "adjoint_plus_rms"),
                                     limits["bulk_rms_max"]),
            "controlled_state_flux": strict_group(("controlled_state_flux_jump_error",),
                                                  limits["controlled_flux_jump_abs_max"]),
            "adjoint_flux": strict_group(("adjoint_flux_jump_error",),
                                         limits["adjoint_flux_jump_abs_max"]),
            "boundary_value_trace": strict_group(("state_boundary_max", "adjoint_boundary_max",
                                                   "state_value_jump_error", "adjoint_value_jump_error"),
                                                  limits["boundary_and_value_trace_abs_max"]),
            "state_adjoint_control_l2": strict_group(("state_l2_error", "adjoint_l2_error", "control_l2_error"),
                                                      limits["state_adjoint_control_l2_max"]),
            "control_variational_inequality": strict_group(("control_variational_violation",),
                                                           limits["control_variational_violation_max"]),
        }
    if identifier.startswith("vi-"):
        kind = row["parameters"]["kind"]
        gate = _read(ROOT / "book_extension_acceptance.json")["vi"]
        checks = {
            "relative_l2": _bounded_metric(report.get("l2_rel"), gate["l2_relative_max"]),
            "relative_h1_seminorm": _bounded_metric(report.get("h1_semi_rel"), gate["h1_seminorm_relative_max"]),
            "scaled_proximal_residual": _bounded_metric(report.get("prox_residual_scaled_l2"), gate["scaled_proximal_residual_l2_max"]),
            "boundary": _bounded_metric(report.get("boundary_max"), gate["boundary_violation_max"]),
            "quadrature_l2_change": _bounded_metric(report.get("quadrature_l2_relative_change"), gate["quadrature_l2_relative_change_max"]),
        }
        if kind == "obstacle":
            checks["obstacle_primal_violation"] = _bounded_metric(report.get("primal_violation_max"), gate["obstacle_primal_violation_max"])
        return checks
    if identifier == "state-admm":
        limits = _read(ROOT / "book_extension_acceptance.json")["state_admm"]
        evaluation = report.get("evaluation", {})
        refined = report.get("refined_fixed_control", {})
        reference = report.get("reference", {})
        def bounded(value, limit):
            return _bounded_metric(value, limit)
        checks = {
            "outer_primal": bounded(report.get("selected_residuals", {}).get("primal_l2"), limits["outer_primal_l2_max"]),
            "outer_dual": bounded(report.get("selected_residuals", {}).get("dual_l2"), limits["outer_dual_l2_max"]),
            "raw_state_feasibility": bounded(evaluation.get("raw_state_violation"), limits["raw_state_violation_max"]),
            "refined_recovered_state_feasibility": bounded(refined.get("recovered_state_violation"), limits["refined_recovered_state_violation_max"]),
            "reference_relative_control": bounded(reference.get("control_relative_l2", evaluation.get("control_relative_l2")), limits["reference_relative_control_l2_max"]),
            "reference_excess_cost": _bounded_metric(reference.get("normalized_excess_cost", evaluation.get("normalized_excess_cost")), limits["reference_normalized_excess_cost_max"], nonnegative=False),
            "inner_optimality": bounded(report.get("selected_residuals",{}).get("inner_control_residual_l2"),1e-7),
            "selected_converged":report.get("converged") is True,
            "final_iterate_converged":report.get("final_iterate_converged") is True,
        }
        return checks
    if identifier in ("interface-soft", "interface-hard"):
        limits = _read(ROOT / "book_extension_acceptance.json")["interface"]
        metrics = report.get("evaluation", report)
        finite = _all_finite(metrics)
        def strict_group(names, limit):
            return finite and all(_bounded_metric(metrics.get(name), limit, strict=True) for name in names)
        return {
            "all_finite": finite,
            "bulk_rms": strict_group(("state_minus_rms", "state_plus_rms",
                                       "adjoint_minus_rms", "adjoint_plus_rms"), limits["bulk_rms_max"]),
            "boundary_value_flux": strict_group(("state_boundary_max", "adjoint_boundary_max",
                                                  "state_value_jump_error", "adjoint_value_jump_error",
                                                  "state_flux_jump_error", "adjoint_flux_jump_error"), limits["boundary_value_flux_error_max"]),
            "state_adjoint_control_l2": strict_group(("state_l2_error", "adjoint_l2_error",
                                                       "control_l2_error"), limits["state_adjoint_control_l2_max"]),
        }
    if identifier == "obstacle":
        acceptance = _read(ROOT / "book_extension_acceptance.json")["obstacle_control"]
        stages = report.get("stage2", {})
        checks = {}
        for intervals in acceptance["evaluation_intervals"]:
            row_metrics = stages.get(str(intervals), {})
            checks[f"stage2_state_error_{intervals}"] = _bounded_metric(row_metrics.get("lower_reference_l2"), acceptance["stage2_lower_state_l2_max"])
            checks[f"stage2_scaled_vi_{intervals}"] = _bounded_metric(row_metrics.get("vi_residual_scaled_l2"), acceptance["stage2_scaled_vi_residual_l2_max"])
            checks[f"stage2_obstacle_violation_{intervals}"] = _bounded_metric(row_metrics.get("primal_violation", row_metrics.get("obstacle_violation")), acceptance["stage2_obstacle_violation_max"])
        refinement = report.get("refinement", {})
        before, after = refinement.get("energy_before"), refinement.get("energy_after")
        checks["stage2_energy_nonincreasing"] = (
            _bounded_metric(before, float("inf"), nonnegative=False)
            and _bounded_metric(after, float("inf"), nonnegative=False)
            and after <= before)
        checks["stage2_control_unchanged"] = report.get("stage2_control_unchanged") is True
        return checks
    if identifier == "wan":
        return dict(report.get("scientific_checks", {}))
    if identifier in ("xpinn", "multiscale", "mixed", "data-clean", "data-noisy"):
        return dict(report.get("gates", {}))
    if identifier == "sparse-control":
        return {"frozen_scientific_acceptance": report.get("passed") is True}
    if identifier == "adaptive-sampling":
        checks = dict(report.get("traceability_gates", {}))
        checks["traceability_present"]=bool(checks)
        module=_gate_module("chapters/ch02_gpinn/accuracy.py")
        for arm in ("fixed","rar"):
            item=report.get(arm,{})
            accuracy=item.get("accuracy",{}) if isinstance(item,dict) else {}
            metrics=accuracy.get("metrics") if isinstance(accuracy,dict) else None
            checks.update({arm+":"+key:value for key,value in module.assess_accuracy(metrics)["criteria"].items()})
        return checks
    return {}


def _continuation_diagnostics(row, seed, output, prepare=False):
    """Capture real native diagnostics; never synthesize numerical results."""
    identifier = row["id"]
    actions = ["verify"]
    if identifier == "temporal-fem-nn" or (identifier == "strong-operator" and prepare):
        actions.insert(0, "evaluate")
    if identifier == "temporal-fem-nn":
        actions.append("assess")
    reports = {}
    for action in actions:
        code, text, log = _run(_command(row, seed, output, action),
                               f"{'prepare' if prepare else 'verify'}-{action}-{identifier}-seed-{seed}")
        try:
            current = json.loads(text)
        except (TypeError, ValueError):
            return None, {"invalid": ["native " + action + " output is not JSON"],
                          "verification_log": log}
        if not isinstance(current, dict) or not _all_finite(current):
            return None, {"invalid": ["native " + action + " diagnostic is malformed or nonfinite"],
                          "verification_log": log}
        measured_failure=(identifier=="gpinn" and code==2
                          and current.get("verified") is True
                          and current.get("accuracy",{}).get("passed") is False)
        measured_failure=measured_failure or (action=="assess" and code==1
                          and isinstance(current.get("accuracy"),dict)
                          and current["accuracy"].get("passed") is False)
        measured_failure=measured_failure or (identifier=="strong-operator" and code==2
                          and ((action=="verify" and current.get("status")=="identity_verified"
                                and current.get("scientific_acceptance")=="failed")
                               or (action=="evaluate" and isinstance(current.get("accuracy"),dict)
                                   and current["accuracy"].get("passed") is False)))
        if code and not measured_failure:
            return None, {"verification_exit_code": code, "verification_log": log,
                          "invalid": ["native " + action + " failed"]}
        reports[action] = current
    if identifier == "temporal-fem-nn":
        report = {"evaluation": reports["evaluate"], "verification": reports["verify"],
                  "assessment": reports["assess"]}
        _write(output / row["metrics"], report)
        return report, None
    if identifier == "strong-operator":
        try:
            evaluation = _metrics(row, output)
        except (OSError, ValueError, TypeError):
            evaluation = None
        if not isinstance(evaluation, dict) or not _all_finite(evaluation):
            return None, {"invalid": ["native independent evaluation report missing or malformed"]}
        _write(output / "verification.json", reports["verify"])
        return {"evaluation": evaluation, "verification": reports["verify"]}, None
    return reports["verify"], None


def train_case(root, identifier, seed):
    """Run one branch's declared CLI into an exclusive, named seed directory."""
    row = next((item for item in inventory() if item["id"] == identifier), None)
    if row is None or seed not in row["seeds"]:
        raise ValueError("unknown extension case or undeclared seed")
    output = _case_dir(root, identifier, seed)
    if not output.is_absolute():
        output = ROOT / output
    if output.exists():
        raise FileExistsError("extension outputs are immutable; choose a new results root")
    output.parent.mkdir(parents=True, exist_ok=True)
    code, text, log = _run(_command(row, seed, output, "train"), f"train-{identifier}-seed-{seed}")
    if code:
        raise RuntimeError(f"training failed for {identifier} seed {seed}; see {log}")
    if identifier in ("strong-operator", "temporal-fem-nn"):
        _, invalid = _continuation_diagnostics(row, seed, output, prepare=True)
        if invalid:
            raise RuntimeError(f"independent post-training diagnostics failed for {identifier} seed {seed}: {invalid}")
    if identifier in CONTINUATION_BRANCHES:
        missing = _artifact_issues(output, row["required_artifacts"])
        if missing:
            raise RuntimeError(f"training artifacts missing or unsafe for {identifier} seed {seed}: {missing}")
    result = {"id": identifier, "seed": seed, "output": output.as_posix(),
              "training_exit_code": code, "training_log": log}
    _write(_record_path(root, identifier, seed, "training"), result)
    return result


def _verify_case(root, row, seed, execute=True):
    output = _case_dir(root, row["id"], seed)
    missing = _artifact_issues(output, row["required_artifacts"])
    if missing:
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None, "missing_artifacts": missing}
    training_record, training_invalid = _training_record(root, row, seed, output)
    if training_invalid:
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None, "invalid": training_invalid}
    artifact_identity, identity_invalid = _artifact_identity(output, row["required_artifacts"])
    if identity_invalid:
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None, "invalid": identity_invalid}
    source_identity = _verification_source_identity(row)
    training_record_sha256 = _sha256(_record_path(root, row["id"], seed, "training"))
    if not execute:
        cached, cached_invalid = _cached_verification(
            root, row, seed, output, artifact_identity, source_identity,
            training_record_sha256)
        if cached_invalid:
            return {"id": row["id"], "seed": seed, "verified": False,
                    "accuracy_targets_met": None, "invalid": cached_invalid}
        return cached
    report = None
    if execute:
        if row["id"] in CONTINUATION_BRANCHES:
            report, invalid = _continuation_diagnostics(row, seed, output)
            if invalid:
                return {"id": row["id"], "seed": seed, "verified": False,
                        "accuracy_targets_met": None, **invalid}
        else:
            code, text, log = _run(_command(row, seed, output, "verify"),
                                   f"verify-{row['id']}-seed-{seed}")
            fresh_branches = {"vi-obstacle", "vi-l1", "wan", "xpinn", "multiscale",
                              "mixed", "data-clean", "data-noisy", "interface-soft", "interface-hard"}
            if row["id"] in fresh_branches:
                try:
                    report = json.loads(text)
                except (TypeError, ValueError):
                    return {"id": row["id"], "seed": seed, "verified": False,
                            "accuracy_targets_met": None,
                            "invalid": ["native verification output is not JSON"],
                            "verification_exit_code": code, "verification_log": log}
                # WAN's native exit 2 means intact/reloaded artifacts with a
                # measured failed science gate. It is not a loader failure.
                measured_failure = False
                if row["id"] == "wan" and isinstance(report, dict) and code == 2:
                    try:
                        measured_failure = (report.get("scientific_pass") is False
                                            and _accuracy_from_checks(report.get("scientific_checks")) is False)
                    except ValueError:
                        pass
                if code and not measured_failure:
                    return {"id": row["id"], "seed": seed, "verified": False,
                            "accuracy_targets_met": None, "verification_exit_code": code,
                            "verification_log": log}
                if row["id"] not in ("interface-soft", "interface-hard"):
                    try:
                        saved_report = _metrics(row, output)
                    except (OSError, ValueError, TypeError):
                        saved_report = None
                    if not _diagnostics_match(saved_report, report):
                        return {"id": row["id"], "seed": seed, "verified": False,
                                "accuracy_targets_met": None,
                                "invalid": ["saved metrics differ from fresh reloaded evaluation"],
                                "verification_log": log}
            elif row["id"] == "adaptive-sampling" and code in (0,2):
                # Native study-verify reloads both arms; exit 2 reports an
                # actual numerical failure while retaining artifact integrity.
                try:
                    report=json.loads(text)
                except (TypeError,ValueError):
                    report=None
                if not isinstance(report,dict) or not _all_finite(report):
                    return {"id":row["id"],"seed":seed,"verified":False,
                            "accuracy_targets_met":None,"invalid":["invalid adaptive verification report"]}
                if code==2 and _accuracy_from_checks(_science(row,report)) is not False:
                    return {"id":row["id"],"seed":seed,"verified":False,
                            "accuracy_targets_met":None,"invalid":["inconsistent adaptive failure status"]}
            elif code:
                return {"id": row["id"], "seed": seed, "verified": False,
                        "accuracy_targets_met": None, "verification_exit_code": code,
                        "verification_log": log}
            else:
                report = _metrics(row, output)
    if not isinstance(report, dict):
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None, "invalid": ["metrics report missing or malformed"]}
    if not _all_finite(report):
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None, "invalid": ["nonfinite diagnostic values"]}
    profile_report = _metrics(row, output) if row["id"] in ("interface-soft", "interface-hard") else report
    if not isinstance(profile_report, dict):
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None, "invalid": ["saved metrics report missing or malformed"]}
    try:
        mismatches = _profile_mismatches(row, seed, output, profile_report)
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError, ZeroDivisionError):
        mismatches = ["unreadable frozen profile"]
    if mismatches:
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None, "invalid": ["frozen profile mismatch: " + ", ".join(mismatches)]}
    if row["id"] == "obstacle":
        report["refinement"] = _read(output / "manifest.json").get("refinement", {})
        report["stage2_control_unchanged"] = _read(output / "manifest.json").get("stage2_control_unchanged")
    checks = _science(row, report)
    accuracy = _accuracy_from_checks(checks)
    post_verify_issues = _artifact_issues(output, row["required_artifacts"])
    if post_verify_issues:
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None,
                "invalid": ["verification changed artifact integrity: " + ", ".join(post_verify_issues)]}
    artifact_identity, identity_invalid = _artifact_identity(output, row["required_artifacts"])
    if identity_invalid:
        return {"id": row["id"], "seed": seed, "verified": False,
                "accuracy_targets_met": None, "invalid": identity_invalid}
    record = {"cache_schema": CACHE_SCHEMA, "id": row["id"], "seed": seed,
              "verified": True, "accuracy_targets_met": accuracy,
              "science_checks": checks, "metrics_path": _metrics_reference(output, row["metrics"]),
              "artifact_sha256": artifact_identity,
              "source_sha256": source_identity,
              "training_record_sha256": training_record_sha256,
              "evaluation": report}
    _write(_record_path(root, row["id"], seed, "verification"), record)
    return _verification_public_result(record)


def verify_case(root, identifier, seed):
    row = next((item for item in inventory() if item["id"] == identifier), None)
    if row is None or seed not in row["seeds"]:
        raise ValueError("unknown extension case or undeclared seed")
    return _verify_case(root, row, seed, execute=True)


def summarize(root, revalidate=False):
    """Return explicit missing/invalid/verified/scientific status for all rows."""
    cases, missing, invalid = [], [], []
    for row in inventory():
        for seed in row["seeds"]:
            case_dir = _case_dir(root, row["id"], seed)
            if not case_dir.exists():
                missing.append({"id": row["id"], "seed": seed})
                cases.append({"id": row["id"], "seed": seed, "verified": False,
                              "accuracy_targets_met": None})
                continue
            current = _verify_case(root, row, seed, execute=revalidate)
            if not current.get("verified"):
                invalid.append({"id": row["id"], "seed": seed,
                                "details": current.get("invalid", current.get("missing_artifacts", []))})
            cases.append(current)
    all_verified = not missing and not invalid and len(cases) == sum(len(row["seeds"]) for row in inventory())
    accuracy_known = all_verified and all(case.get("accuracy_targets_met") is not None for case in cases)
    all_accuracy = (all_verified and accuracy_known and all(case.get("accuracy_targets_met") is True for case in cases))
    missing_keys = {(item["id"], item["seed"]) for item in missing}
    acceptance_counts = dict(passed=0, failed=0, pending=0, missing=0, invalid=0)
    for case in cases:
        if (case["id"], case["seed"]) in missing_keys:
            state = "missing"
        elif case.get("verified") is not True:
            state = "invalid"
        elif case.get("accuracy_targets_met") is True:
            state = "passed"
        elif case.get("accuracy_targets_met") is False:
            state = "failed"
        else:
            state = "pending"
        case["acceptance_status"] = state
        acceptance_counts[state] += 1
    return {"schema": SCHEMA, "legacy_training_configurations": LEGACY_TRAINING_CONFIGURATIONS,
            "expected_cases": len(cases), "cases": cases, "missing": missing, "invalid": invalid,
            "all_verified": all_verified, "all_accuracy_targets_met": all_accuracy,
            "accuracy_status_complete": accuracy_known, "acceptance_counts": acceptance_counts}


def status(root, revalidate=True):
    return summarize(root, revalidate=revalidate)


def write_report(root, require_complete=False, destination=None):
    result = summarize(root, revalidate=True)
    if require_complete and (not result["all_verified"] or not result["all_accuracy_targets_met"]):
        raise ValueError("extension report is incomplete: missing, invalid, or scientifically unaccepted branches")
    if destination is None:
        target = _record_dir(root) / "BOOK_EXTENSIONS.json"
    else:
        target = Path(destination)
        if not target.is_absolute():
            target = ROOT / target
    _write(target, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "status", "train", "verify", "report"))
    parser.add_argument("--output", default="results/book_extensions")
    parser.add_argument("--id", choices=[row["id"] for row in _ROWS])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "plan":
        result = plan(args.output)
    elif args.action == "status":
        result = status(args.output, revalidate=True)
    elif args.action == "report":
        result = write_report(args.output, require_complete=args.require_complete)
    elif args.action == "train":
        if args.id is None or args.seed is None:
            parser.error("train requires --id and --seed")
        result = train_case(args.output, args.id, args.seed)
    else:
        if args.id is None or args.seed is None:
            parser.error("verify requires --id and --seed")
        result = verify_case(args.output, args.id, args.seed)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    if result.get("verified") is True and result.get("accuracy_targets_met") is False:
        return 2
    return 0 if result.get("verified", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
