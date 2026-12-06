"""Independently audit Poisson protocol identities, final models and P1 fields."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from neuralpde_ch02.cli import RUN_NAME, validate_suite_config, verify_run_identity, verify_fem_reference
from neuralpde_ch02.mesh import make_mesh
from neuralpde_ch02.models import CoordinateMLP
from neuralpde_ch02.problems import Poisson
from neuralpde_ch02.metrics import evaluate
from neuralpde_ch02.objectives import Objective
from neuralpde_ch02.training import environment, save_json

ROOT = Path(__file__).resolve().parent


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _verify_history(folder, checkpoint, metrics, config):
    progress = checkpoint["progress"]
    history = _read(folder / "history.json")
    _require(history == progress["history"], "Checkpoint and JSON history differ: " + folder.name)
    expected = [("initial", 0, 0)]
    for end in range(config["log_every"], config["adam_steps"] + config["log_every"], config["log_every"]):
        expected.append(("adam", min(end, config["adam_steps"]), 0))
    for end in range(config["lbfgs_block"], config["lbfgs_steps"] + config["lbfgs_block"], config["lbfgs_block"]):
        expected.append(("lbfgs", config["adam_steps"], min(end, config["lbfgs_steps"])))
    _require([(row["stage"], row["adam_step"], row["lbfgs_budget"]) for row in history] == expected,
             "Incomplete or duplicated history schedule: " + folder.name)
    for row in history:
        _require(all(math.isfinite(row[key]) for key in
                     ("loss", "l2_rel", "h1_semi_rel", "training_seconds", "objective_evaluations"))
                 and min(row["l2_rel"], row["h1_semi_rel"], row["training_seconds"], row["objective_evaluations"]) >= 0,
                 "Invalid history diagnostic: " + folder.name)
    for key in ("training_seconds", "objective_evaluations"):
        values = [row[key] for row in history]
        _require(values == sorted(values) and values[-1] == progress[key] == metrics[key],
                 "History/final counter differs: " + key)
    adam = checkpoint["adam"]
    adam_ids = [key for group in adam["param_groups"] for key in group["params"]]
    _require(len(adam_ids) == len(checkpoint["model"]), "Adam parameter inventory differs")
    expected_state = set(adam_ids) if config["adam_steps"] else set()
    _require(set(adam["state"]) == expected_state, "Adam state inventory differs")
    _require(all(float(adam["state"][key]["step"]) == config["adam_steps"] for key in expected_state), "Adam step counters differ")
    lbfgs = checkpoint["lbfgs"]
    lbfgs_ids = [key for group in lbfgs["param_groups"] for key in group["params"]]
    _require(lbfgs_ids == adam_ids, "Optimizer parameter inventories differ")
    state = lbfgs["state"].get(lbfgs_ids[0], {})
    iterations, evaluations = int(state.get("n_iter", 0)), int(state.get("func_evals", 0))
    _require(0 <= iterations <= config["lbfgs_steps"] and iterations == metrics["lbfgs_actual_iterations"], "Actual L-BFGS counter differs")
    _require(progress["objective_evaluations"] == config["adam_steps"] + evaluations, "Objective/closure evaluation counter differs")
    return len(history)


def audit_experiment(output, dims=(1, 2), formal=True):
    """Return a read-only audit; formal=True retains the 18-run book contract."""
    output = Path(output).resolve()
    _require(not (output / ".running.lock").exists(), "Poisson suite is still locked")
    config = _read(output / "suite_config.json")
    dims, methods, seeds = validate_suite_config(config, dims)
    if formal:
        _require(set(dims) == {1, 2} and set(methods) == {"pinn", "ritz", "vpinn"}
                 and seeds == [0, 1, 2], "Formal Poisson audit requires the fixed 18-run inventory")
    _require(_read(output / "environment.json")["source_sha256"] == environment()["source_sha256"], "Source identity changed")
    if (output / "failures.json").exists():
        _require(not _read(output / "failures.json"), "Unresolved run failures prevent a passed audit")
    expected = {f"poisson{dim}d_{method}_seed{seed}": (dim, method, seed)
                for dim in dims for method in methods for seed in seeds}
    folders = {path.name: path for path in output.glob("poisson*") if path.is_dir()}
    _require(set(folders) == set(expected) and all(RUN_NAME.fullmatch(name) for name in folders), "Missing, extra or unidentified Poisson neural runs")
    checks = []
    torch.set_num_threads(2)
    for name, (dim, method, seed) in sorted(expected.items()):
        folder = folders[name]
        metrics, checkpoint = verify_run_identity(folder, config, dim, method, seed, require_complete=True)
        pc, problem = config["problems"][str(dim)], Poisson(dim)
        dtype = getattr(torch, config.get("dtype", "float64"))
        model = CoordinateMLP(problem, pc["width"], pc["depth"]).to(dtype=dtype)
        weights = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        _require(set(weights) == set(checkpoint["model"]) == set(model.state_dict()), "Final model tensor inventory differs")
        for key, expected_tensor in model.state_dict().items():
            value, saved = weights[key], checkpoint["model"][key].cpu()
            _require(value.dtype == saved.dtype == dtype and value.shape == expected_tensor.shape
                     and torch.isfinite(value).all().item() and torch.isfinite(saved).all().item()
                     and torch.equal(value, saved), "Final checkpoint/model mismatch: " + key)
        model.load_state_dict(weights)
        _require(metrics["n_params"] == sum(parameter.numel() for parameter in model.parameters()), "Parameter count differs")
        history_records = _verify_history(folder, checkpoint, metrics, config)
        measured = evaluate(model, problem, pc["validation_n"], config["validation_order"], weak_n=pc["weak_validation_n"])
        refined = evaluate(model, problem, pc["validation_n"] + 1, config["validation_order"] + 1, strong=False)
        measured["quadrature_l2_relative_change"] = abs(refined["l2_rel"] - measured["l2_rel"]) / max(measured["l2_rel"], 1e-15)
        measured["quadrature_h1_relative_change"] = abs(refined["h1_semi_rel"] - measured["h1_semi_rel"]) / max(measured["h1_semi_rel"], 1e-15)
        rtol, atol = (1e-7, 1e-12) if dtype == torch.float64 else (2e-6, 1e-9)
        deltas = {}
        for key, value in measured.items():
            if isinstance(value, (float, int)):
                _require(math.isfinite(value) and math.isfinite(metrics[key]), "Nonfinite reloaded diagnostic: " + key)
                np.testing.assert_allclose(value, metrics[key], rtol=rtol, atol=atol, err_msg=key)
                deltas[key] = abs(value - metrics[key])
        objective = Objective(problem, make_mesh(dim, pc["train_n"]), config["quadrature_order"], method, "cpu", dtype)
        final_loss = float(objective(model).detach())
        _require(math.isfinite(final_loss) and math.isfinite(metrics["final_training_loss"]), "Nonfinite final objective")
        np.testing.assert_allclose(final_loss, metrics["final_training_loss"], rtol=rtol, atol=atol)
        _require(measured["boundary_max"] <= 1e-12 and measured["energy_identity_defect"] <= 1e-7, "Physical identity failed: " + name)
        _require(max(measured["quadrature_l2_relative_change"], measured["quadrature_h1_relative_change"]) <= 1e-3, "Unresolved quadrature: " + name)
        checks.append(dict(name=name, reload_passed=True, final_iterate=True, signature_verified=True,
                           history_records=history_records, reload_deltas=deltas))
    fem = []
    expected_fem = {f"poisson{dim}d_n{n}{suffix}" for dim in dims
                    for n in config["fem_levels"][str(dim)] for suffix in (".json", ".npz")}
    actual_fem = {path.name for path in (output / "fem").glob("poisson*") if path.is_file() and path.suffix in (".json", ".npz")}
    _require(actual_fem == expected_fem, "Missing or extra FEM evidence files")
    for dim in dims:
        levels = config["fem_levels"][str(dim)]
        physical = [verify_fem_reference(output / "fem", dim, n) for n in levels]
        a, b = physical[-2:]
        ratio = b["n"] / a["n"]
        orders = {key: math.log(a["measured"][key] / b["measured"][key]) / math.log(ratio)
                  for key in ("l2_abs", "h1_semi_abs")}
        _require(all(math.isfinite(value) for value in orders.values()) and orders["l2_abs"] >= 1.8
                 and orders["h1_semi_abs"] >= .9, "FEM convergence failure")
        fem.append(dict(dim=dim, grids=len(levels), orders=orders, physical_checks=physical))
    _require(_read(output / "environment.json")["source_sha256"] == environment()["source_sha256"], "Source changed during audit")
    return dict(passed=True, neural_runs=len(checks), fem_runs=sum(len(row["physical_checks"]) for row in fem),
                formal_inventory=bool(formal), audited_dimensions=dims, checks=checks, fem=fem,
                files={str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(output.rglob("*")) if path.is_file() and path.name != "DELIVERY_AUDIT.json"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "results/ch02/full"))
    parser.add_argument("--dims", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument("--allow-partial", action="store_true", help="Audit a complete configured small suite instead of the fixed 18-run book suite")
    parser.add_argument('--verify', action='store_true', help='Independently recheck an existing ledger without rewriting it')
    args = parser.parse_args()
    previous = _read(Path(args.output) / 'DELIVERY_AUDIT.json') if args.verify else None
    record = audit_experiment(args.output, args.dims, formal=not args.allow_partial)
    if args.verify:
        _require(previous.get('passed') is True and previous.get('files') == record['files'], 'Existing audit ledger or frozen output identity differs')
        _require(previous.get('neural_runs') == record['neural_runs'] and previous.get('fem_runs') == record['fem_runs'], 'Existing audit inventory differs')
    else:
        save_json(Path(args.output) / 'DELIVERY_AUDIT.json', record)
    print("CH02_AUDIT_PASSED", record["neural_runs"], flush=True)


if __name__ == "__main__":
    main()
