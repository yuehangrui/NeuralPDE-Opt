"""Explicit Poisson runs with read-only preflight and committed FEM evidence."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import traceback
import numpy as np
import torch
from book_checkpoint_io import load_checkpoint as load_data_checkpoint
from .training import run_one, save_json, environment, validate_portable_model
from .problems import Poisson
from .fem import solve
from .metrics import error_metrics
from .paths import output_directory
from .validation import validate_training

RUN_NAME = re.compile(r"poisson([12])d_(pinn|ritz|vpinn)_seed(\d+)")
METHODS = ("pinn", "ritz", "vpinn")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(values, name, allowed=None):
    _require(isinstance(values, (list, tuple)) and bool(values), name + " must be nonempty")
    _require(len(values) == len(set(values)), "Duplicate " + name)
    if allowed is not None:
        _require(all(value in allowed for value in values), "Invalid " + name)
    return list(values)


def validate_suite_config(config, dims=(1, 2), methods=None, seeds=None):
    """Validate all selected work before creating or altering an output."""
    dims = _unique(dims, "dimensions", (1, 2))
    declared_methods = _unique(config["methods"], "configured methods", METHODS)
    declared_seeds = _unique(config["seeds"], "configured seeds")
    methods = _unique(declared_methods if methods is None else methods, "methods", METHODS)
    seeds = _unique(declared_seeds if seeds is None else seeds, "seeds")
    _require(all(type(seed) is int and 0 <= seed < 2**32 for seed in declared_seeds + seeds),
             "Seeds must be integers from 0 through 2**32-1")
    for dim in dims:
        validate_training(config, dim)
        _require("weak_validation_n" in config["problems"][str(dim)], "Poisson requires weak_validation_n")
        levels = config["fem_levels"][str(dim)]
        _require(isinstance(levels, list) and len(levels) >= 2
                 and all(type(n) is int and n >= 2 for n in levels) and levels == sorted(set(levels)),
                 "FEM levels need at least two distinct increasing integers >= 2")
    return dims, methods, seeds


def run_signature(config, dim, method, seed):
    # Preserve the original four signature keys and hashing convention.
    signature = dict(config=config, dim=dim, method=method, seed=seed)
    ident = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    return signature, ident


def verify_run_identity(folder, config, dim, method, seed, require_complete=False):
    """Reject incompatible runs before suite metadata can be overwritten."""
    folder = Path(folder)
    signature, ident = run_signature(config, dim, method, seed)
    paths = {name: folder / name for name in ("config.json", "metrics.json", "checkpoint.pt")}
    if not any(path.exists() for path in paths.values()) and not require_complete:
        _require(not any(folder.iterdir()), "Unidentified nonempty run directory: " + str(folder))
        return None, None
    _require(paths["config.json"].is_file() and _read(paths["config.json"]) == signature,
             "Run configuration differs from requested suite: " + folder.name)
    checkpoint = None
    if paths["checkpoint.pt"].exists():
        checkpoint = load_data_checkpoint(paths["checkpoint.pt"], map_location="cpu")
        progress = checkpoint["progress"]
        _require(progress["config_id"] == ident, "Checkpoint configuration identity differs: " + folder.name)
        for key, limit in (("adam_done", config["adam_steps"]), ("lbfgs_done", config["lbfgs_steps"])):
            _require(type(progress[key]) is int and 0 <= progress[key] <= limit, "Invalid checkpoint budget: " + folder.name)
    metrics = None
    if paths["metrics.json"].exists():
        metrics = _read(paths["metrics.json"])
        pc = config["problems"][str(dim)]
        expected = dict(config_id=ident, dim=dim, method=method, seed=seed, problem=f"poisson{dim}d",
                        width=pc["width"], depth=pc["depth"], dtype=config.get("dtype", "float64"),
                        validation_n=pc["validation_n"], validation_order=config["validation_order"])
        _require(all(metrics.get(key) == value for key, value in expected.items()), "Run metric identity/metadata differs: " + folder.name)
        if checkpoint is not None:
            _require(checkpoint["progress"]["adam_done"] == config["adam_steps"]
                     and checkpoint["progress"]["lbfgs_done"] == config["lbfgs_steps"],
                     "Completed run has incomplete checkpoint budget: " + folder.name)
        if not require_complete:
            # Compact deliveries support inference/reporting and cached return,
            # but cannot certify optimizer budgets or resume their trajectory.
            validate_portable_model(folder)
    if require_complete:
        _require(metrics is not None and checkpoint is not None and (folder / "model.pt").is_file()
                 and (folder / "history.json").is_file(), "Incomplete final run: " + folder.name)
    return metrics, checkpoint


def _preflight_output(output, config, current_env):
    if not output.exists():
        return
    suite, env_file = output / "suite_config.json", output / "environment.json"
    entries = {path.name for path in output.iterdir()}
    if suite.exists():
        _require(_read(suite) == config, "Existing output has different suite configuration; use a new output directory")
        _require(env_file.is_file(), "Existing suite lacks its source environment identity")
    elif entries - {".running.lock"}:
        # Recover a crash after the first environment commit, without adopting
        # an unidentified directory of scientific results.
        _require(env_file.is_file() and entries <= {
            "environment.json", "environment.json.tmp", "suite_config.json.tmp", ".running.lock"},
            "Refusing nonempty output without a suite configuration identity")
    if env_file.exists():
        _require(_read(env_file)["source_sha256"] == current_env["source_sha256"],
                 "Source changed since this experiment began; use a new output directory")
    for folder in output.glob("poisson*"):
        if not folder.is_dir():
            continue
        match = RUN_NAME.fullmatch(folder.name)
        _require(match is not None, "Unrecognized Poisson run directory: " + folder.name)
        dim, method, seed = int(match[1]), match[2], int(match[3])
        validate_training(config, dim)
        verify_run_identity(folder, config, dim, method, seed)


@contextmanager
def output_lock(output):
    lock = Path(output) / ".running.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()


def _atomic_npz(path, mesh, values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, nodes=mesh.nodes, elements=mesh.elements, values=values)
    os.replace(temporary, path)


def verify_fem_reference(folder, dim, n, recorded=None, resolved=None):
    """Verify actual P1 arrays, physical equations and every reported error."""
    folder = Path(folder)
    problem = Poisson(dim)
    mesh, independently_solved, fresh = solve(problem, n) if resolved is None else resolved
    path = folder / f"poisson{dim}d_n{n}.npz"
    if recorded is None:
        recorded = _read(path.with_suffix(".json"))
    with np.load(path, allow_pickle=False) as arrays:
        _require(set(arrays.files) == {"nodes", "elements", "values"}, "Invalid FEM array inventory: " + path.name)
        np.testing.assert_array_equal(arrays["nodes"], mesh.nodes)
        np.testing.assert_array_equal(arrays["elements"], mesh.elements)
        values = np.asarray(arrays["values"]).copy()
    _require(values.shape == independently_solved.shape and np.isfinite(values).all(), "Invalid FEM nodal field: " + path.name)
    np.testing.assert_allclose(values, independently_solved, rtol=1e-10, atol=1e-12)
    matrix, load = mesh.stiffness(), mesh.load(problem, 6)
    residual = float(np.linalg.norm((matrix @ values - load)[mesh.interior]))
    boundary = np.setdiff1d(np.arange(len(mesh.nodes)), mesh.interior)
    boundary_error = float(np.max(np.abs(values[boundary] - problem.lifting(mesh.nodes[boundary])[:, 0])))
    _require(math.isfinite(residual) and residual <= 1e-9 and boundary_error <= 1e-12,
             "FEM field fails physical residual/boundary check: " + path.name)
    x, weights, phi = mesh.quadrature(8)
    element_values = values[mesh.elements]
    y = np.einsum("qa,ea->eq", phi, element_values)[..., None]
    gradient = np.einsum("ea,ead->ed", element_values, mesh.gradients)
    gradient = np.broadcast_to(gradient[:, None, :], x.shape)
    measured = error_metrics(problem, x, weights[..., None], y, gradient)
    measured.update(algebraic_residual_l2=residual, boundary_max=boundary_error)
    metadata = dict(problem=problem.name, dim=dim, method="fem", n=n, dofs=len(mesh.interior))
    _require(all(recorded.get(key) == value for key, value in metadata.items()), "FEM metadata differs: " + path.name)
    for key, value in measured.items():
        _require(math.isfinite(recorded[key]), "Nonfinite FEM diagnostic: " + key)
        np.testing.assert_allclose(recorded[key], value, rtol=1e-9, atol=1e-12, err_msg=key)
    _require(math.isfinite(recorded["solve_seconds"]) and recorded["solve_seconds"] >= 0, "Invalid FEM timing")
    return dict(n=n, npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                saved_vs_resolved_max=float(np.max(np.abs(values - independently_solved))),
                algebraic_residual_l2=residual, boundary_max=boundary_error, measured=measured)


def prepare_fem_reference(folder, dim, n):
    """Commit arrays before JSON; recover either interrupted half safely."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    path = folder / f"poisson{dim}d_n{n}.npz"
    marker = path.with_suffix(".json")
    resolved = solve(Poisson(dim), n)
    mesh, values, row = resolved
    if path.exists():
        # A bad existing array is an error, never silently overwritten.
        verify_fem_reference(folder, dim, n, _read(marker) if marker.exists() else row, resolved)
    else:
        if marker.exists():
            old = _read(marker)
            for key, value in row.items():
                if key != "solve_seconds":
                    if isinstance(value, (float, int)):
                        _require(math.isfinite(old[key]), "Nonfinite saved FEM diagnostic: " + key)
                        np.testing.assert_allclose(old[key], value, rtol=1e-9, atol=1e-12)
                    else:
                        _require(old[key] == value, "Saved FEM identity differs: " + key)
        _atomic_npz(path, mesh, values)
    if not marker.exists():
        save_json(marker, row)
    verify_fem_reference(folder, dim, n, resolved=resolved)
    return _read(marker)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dims", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    config = _read(args.config)
    dims, methods, seeds = validate_suite_config(config, args.dims, args.methods, args.seeds)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = output_directory(args.output)
    current_env = environment()
    _preflight_output(output, config, current_env)
    if args.report_only:
        _require((output / "suite_config.json").is_file(), "Report requires an identified existing suite")
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        _preflight_output(output, config, current_env)
        if not args.report_only:
            if not (output / "environment.json").exists():
                save_json(output / "environment.json", current_env)
            if not (output / "suite_config.json").exists():
                save_json(output / "suite_config.json", config)
            for dim in dims:
                for n in config["fem_levels"][str(dim)]:
                    row = prepare_fem_reference(output / "fem", dim, n)
                    print(f"FEM {dim}D n={n} L2={row['l2_rel']:.3e} H1={row['h1_semi_rel']:.3e}", flush=True)
            prior_errors = _read(output / "failures.json") if (output / "failures.json").exists() else []
            attempted = {(dim, method, seed) for dim in dims for method in methods for seed in seeds}
            errors = [row for row in prior_errors if (row["dim"], row["method"], row["seed"]) not in attempted]
            for dim in dims:
                for seed in seeds:
                    for method in methods:
                        try:
                            run_one(config, dim, method, seed, output, args.device)
                        except Exception:
                            text = traceback.format_exc()
                            print(text, flush=True)
                            errors.append(dict(dim=dim, seed=seed, method=method, traceback=text))
                            save_json(output / "failures.json", errors)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
            if errors:
                save_json(output / "failures.json", errors)
                raise RuntimeError(f"{len(errors)} unresolved runs; see failures.json. Completed runs are retained.")
            if (output / "failures.json").exists():
                (output / "failures.json").unlink()
        elif (output / "failures.json").exists():
            _require(not _read(output / "failures.json"), "Unresolved run failures prevent a completed report")
        if args.report_only:
            for dim in dims:
                for n in config["fem_levels"][str(dim)]:
                    verify_fem_reference(output / "fem", dim, n)
        from .report import generate
        generate(output)


if __name__ == "__main__":
    main()
