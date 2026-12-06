"""Fresh runs, source-bound inference checkpoints and post-selection assessment.

No optimizer/RNG resume is provided: checkpoints are for inference only. Source
or schema changes fail closed rather than silently reusing stale assessments.
"""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from chapters.ch05.reference import Grid
from chapters.ch05_delivery.metrics import prolong
from .algorithm import solve, inner_diagnostics, _converged
from .models import CoordinateState
from .problem import Config
from .reference import reference


SCHEMA = "ch05-state-admm-inference-v2"
NEURAL_OPTIMIZER = "lbfgs_strong_wolfe"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    chapters = Path(__file__).resolve().parent.parent
    relative = [
        "ch05_state_admm/" + name for name in (
            "__init__.py", "problem.py", "algorithm.py", "models.py",
            "reference.py", "training.py", "cli.py",
        )
    ] + ["ch05/reference.py", "ch05/problem.py", "ch05_delivery/reference.py", "ch05_delivery/metrics.py"]
    return dict(schema=SCHEMA, files={name: _sha256(chapters / name) for name in relative})


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _checkpoint(config, result, snapshot, identity):
    return dict(
        schema=SCHEMA, source_identity=identity, config=asdict(config),
        solver_kind=result["solver_kind"], model_state=snapshot["model_state"],
        inner_optimizer=NEURAL_OPTIMIZER if config.inner == "neural" else "classical_spectral_exact",
        fields={key: torch.as_tensor(value.copy(), dtype=torch.float64) for key, value in snapshot["fields"].items()},
        outer_input={key: torch.as_tensor(value.copy(), dtype=torch.float64) for key, value in snapshot["outer_input"].items()},
        selected_outer_step=snapshot["selected_outer_step"],
        selection_score=snapshot["selection_score"], exact_resume_supported=False,
        purpose="inference only; optimizer/RNG state is deliberately not a resume contract",
    )


def load(path, device=None):
    """Load trusted local inference output and reject stale source/schema state."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema") != SCHEMA:
        raise ValueError("incompatible state-ADMM checkpoint schema; start a fresh run")
    if checkpoint.get("source_identity") != source_identity():
        raise ValueError("state-ADMM source identity changed; start a fresh run, do not resume old assessment")
    if checkpoint.get("exact_resume_supported") is not False:
        raise ValueError("checkpoint does not declare inference-only semantics")
    config = Config(**checkpoint["config"]).validate()
    expected_kind = "classical_exact" if config.inner == "exact" else "neural_coordinate_fd"
    if checkpoint.get("solver_kind") != expected_kind:
        raise ValueError("checkpoint inner solver kind is inconsistent")
    expected_optimizer = NEURAL_OPTIMIZER if config.inner == "neural" else "classical_spectral_exact"
    if checkpoint.get("inner_optimizer") != expected_optimizer:
        raise ValueError("checkpoint inner optimizer is inconsistent with retained L-BFGS contract")
    fields = checkpoint.get("fields")
    if not isinstance(fields, dict) or set(fields) != {"y", "u", "z", "multiplier"}:
        raise ValueError("checkpoint field schema is inconsistent")
    outer_input = checkpoint.get("outer_input")
    if not isinstance(outer_input, dict) or set(outer_input) != {"y", "multiplier"}:
        raise ValueError("checkpoint outer input schema is inconsistent")
    for value in (*fields.values(), *outer_input.values()):
        if (not torch.is_tensor(value) or value.dtype != torch.float64
                or tuple(value.shape) != (config.grid - 1,) * 2
                or not bool(torch.isfinite(value).all())):
            raise ValueError("invalid checkpoint field")
    if (type(checkpoint.get("selected_outer_step")) is not int
            or not 1 <= checkpoint["selected_outer_step"] <= config.outer_steps
            or isinstance(checkpoint.get("selection_score"), bool)
            or not isinstance(checkpoint.get("selection_score"), (int, float))
            or not math.isfinite(checkpoint["selection_score"])):
        raise ValueError("invalid checkpoint selection record")
    if config.inner == "exact":
        if checkpoint.get("model_state") is not None:
            raise ValueError("classical checkpoint unexpectedly contains a neural model")
        return None, config, checkpoint
    target = "cpu" if device is None else device
    if not isinstance(target, str) or not (
        target == "cpu" or target == "cuda" or (target.startswith("cuda:") and target[5:].isdigit())
    ):
        raise ValueError("invalid inference device")
    if target.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("requested inference CUDA is unavailable")
    model = CoordinateState(config.width, config.depth)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if any(not bool(torch.isfinite(value).all()) for value in model.parameters()):
        raise ValueError("nonfinite checkpoint parameters")
    model = model.to(target).eval()
    return model, config, checkpoint


def _predict(model, grid):
    parameter = next(model.parameters())
    with torch.no_grad():
        points = torch.as_tensor(grid.points.reshape(-1, 2), dtype=parameter.dtype, device=parameter.device)
        return model(points).cpu().numpy().reshape(grid.n - 1, grid.n - 1)


def evaluate(config, fields, model=None):
    """Assess a frozen selected output; reference values never feed selection."""
    grid, problem = Grid(config.grid), config.problem()
    f, yd = problem.fields(grid.points)
    y, u, multiplier = (np.asarray(fields[key]) for key in ("y", "u", "multiplier"))
    y_recovered = grid.solve(u + f)
    truth, reference_report = reference(problem, config.grid)
    raw_objective = float(0.5 * grid.norm(y - yd) ** 2 + 0.5 * problem.alpha * grid.norm(u) ** 2)
    recovered_objective = float(0.5 * grid.norm(y_recovered - yd) ** 2 + 0.5 * problem.alpha * grid.norm(u) ** 2)
    reference_control_norm = float(grid.norm(truth["u"]))
    if not np.isfinite(reference_control_norm) or reference_control_norm <= 0.0:
        control_relative_l2 = None
    else:
        control_relative_l2 = float(grid.norm(u - truth["u"]) / reference_control_norm)
    forcing_norm = float(grid.norm(f))
    baseline_objective = float(0.5 * grid.norm(yd) ** 2
                               + 0.5 * problem.alpha * forcing_norm ** 2)
    reference_objective = float(reference_report["objective"])
    reference_cost_improvement = baseline_objective - reference_objective
    objective_gap = recovered_objective - reference_objective
    if (not np.isfinite(reference_cost_improvement)
            or reference_cost_improvement <= 0.0):
        normalized_excess_cost = None
    else:
        normalized_excess_cost = float(objective_gap / reference_cost_improvement)
    metrics = dict(
        raw_state_violation=float(np.maximum(y - problem.cap, 0).max()),
        recovered_state_violation=float(np.maximum(y_recovered - problem.cap, 0).max()),
        state_recovery_gap_l2=float(grid.norm(y - y_recovered)),
        raw_state_equation_residual_l2=float(grid.norm(grid.apply(y) - u - f)),
        recovered_state_equation_residual_l2=float(grid.norm(grid.apply(y_recovered) - u - f)),
        raw_objective=raw_objective, recovered_objective=recovered_objective,
        reference_objective=reference_objective,
        objective_gap=objective_gap,
        reference_control_l2=reference_control_norm,
        control_relative_l2=control_relative_l2,
        baseline_objective=baseline_objective,
        reference_cost_improvement=reference_cost_improvement,
        normalized_excess_cost=normalized_excess_cost,
        raw_state_error_l2=float(grid.norm(y - truth["y"])),
        recovered_state_error_l2=float(grid.norm(y_recovered - truth["y"])),
        control_error_l2=float(grid.norm(u - truth["u"])),
        multiplier_dual_violation=float(np.maximum(-multiplier, 0).max()),
        recovered_stationarity_l2=float(grid.norm(y_recovered - yd + problem.alpha * grid.apply(u) + multiplier)),
        recovered_complementarity_inf=float(np.abs(multiplier * (y_recovered - problem.cap)).max()),
        assessment_semantics="fixed selected control; independent FD state recovery and sparse constrained-state QP",
    )
    # A fixed coarse-grid control is edge-extended/interpolated, without a
    # control boundary condition. This is an evaluation grid, not retraining.
    fine = Grid(2 * config.grid)
    fine_u = prolong(u, fine.n)
    fine_f, fine_yd = problem.fields(fine.points)
    fine_recovered = fine.solve(fine_u + fine_f)
    refinement = dict(
        grid=fine.n, control_transfer="bilinear interpolation with edge extension",
        recovered_state_violation=float(np.maximum(fine_recovered - problem.cap, 0).max()),
        recovered_objective=float(0.5 * fine.norm(fine_recovered - fine_yd) ** 2 + 0.5 * problem.alpha * fine.norm(fine_u) ** 2),
        definition="fixed coarse control on a refined FD recovery grid; not a continuous feasibility certificate",
    )
    if model is not None:
        fine_raw = _predict(model, fine)
        refinement.update(
            raw_state_violation=float(np.maximum(fine_raw - problem.cap, 0).max()),
            state_recovery_gap_l2=float(fine.norm(fine_raw - fine_recovered)),
            raw_state_equation_residual_l2=float(fine.norm(fine.apply(fine_raw) - fine_u - fine_f)),
        )
    return metrics, reference_report, refinement, y_recovered


def run(config, out):
    config.validate()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    identity = source_identity()
    _write_json(out / "config.json", asdict(config))
    result = solve(config)
    _write_json(out / "history.json", result["history"])
    torch.save(_checkpoint(config, result, result, identity), out / "best.pt")
    torch.save(_checkpoint(config, result, result["last"], identity), out / "last.pt")
    # Every assessment is made from the inference-loaded best checkpoint.
    model, restored, checkpoint = load(out / "best.pt")
    fields = {key: value.numpy() for key, value in checkpoint["fields"].items()}
    if model is not None:
        reloaded = _predict(model, Grid(config.grid))
        if not np.allclose(reloaded, fields["y"], rtol=1e-12, atol=1e-13):
            raise RuntimeError("saved neural state differs from inference reload")
    metrics, reference_report, refinement, y_recovered = evaluate(restored, fields, model)
    np.savez_compressed(out / "fields.npz", **fields, y_recovered=y_recovered)
    selected = result["history"][result["selected_outer_step"] - 1]
    report = dict(
        schema=SCHEMA, source_identity=identity, config=asdict(config),
        solver_kind=result["solver_kind"], selected_outer_step=result["selected_outer_step"],
        inner_optimizer=NEURAL_OPTIMIZER if config.inner == "neural" else "classical_spectral_exact",
        selection_rule="first iterate satisfying outer and inner tolerances; otherwise minimum Euclidean residual norm, earliest tie",
        selection_score=result["selection_score"], selected_residuals={key: selected[key] for key in (
            "primal_l2", "dual_l2", "inner_gradient_l2", "inner_control_residual_l2"
        )},
        converged=result["converged"], final_iterate_converged=result["final_iterate_converged"],
        formal_convergence_claim=False, exact_resume_supported=False,
        formulation="coordinate neural state with FD control elimination" if model is not None else "classical spectral exact-inner state ADMM",
        evaluation=metrics, reference=reference_report, refined_fixed_control=refinement,
    )
    _write_json(out / "metrics.json", report)
    artifacts = ("config.json", "history.json", "best.pt", "last.pt", "fields.npz", "metrics.json")
    _write_json(out / "run_manifest.json", dict(
        schema=SCHEMA, complete=True, source_identity=identity,
        artifacts={name: _sha256(out / name) for name in artifacts},
    ))
    return report


def _assert_replay(saved, fresh, location):
    """Compare semantic evidence, not just an editable file's checksum."""
    if location == "metrics.reference.seconds":
        # Wall time is recorded evidence, not a deterministic scientific value.
        if (isinstance(saved, bool) or not isinstance(saved, (int, float))
                or not math.isfinite(saved) or saved < 0):
            raise ValueError("invalid state-ADMM reference runtime")
        return
    if isinstance(fresh, list):
        if not isinstance(saved, list) or len(saved) != len(fresh):
            raise ValueError("state-ADMM replay list mismatch: " + location)
        for index, (left, right) in enumerate(zip(saved, fresh)):
            _assert_replay(left, right, location + "." + str(index))
    elif isinstance(fresh, dict):
        if not isinstance(saved, dict) or set(saved) != set(fresh):
            raise ValueError("state-ADMM replay schema mismatch: " + location)
        for key, value in fresh.items():
            _assert_replay(saved[key], value, location + "." + key)
    elif isinstance(fresh, (int, float)) and not isinstance(fresh, bool):
        if (isinstance(saved, bool) or not isinstance(saved, (int, float))
                or not math.isfinite(saved)
                or not math.isclose(saved, fresh, rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError("state-ADMM fresh evaluation differs: " + location)
    elif saved != fresh:
        raise ValueError("state-ADMM replay mismatch: " + location)


def _replay_snapshot(config, checkpoint, row):
    grid, problem = Grid(config.grid), config.problem()
    fields = {key: value.numpy() for key, value in checkpoint["fields"].items()}
    old = {key: value.numpy() for key, value in checkpoint["outer_input"].items()}
    y, u, z, multiplier = (fields[key] for key in ("y", "u", "z", "multiplier"))
    expected_z = np.minimum(old["y"] + old["multiplier"] / config.beta, problem.cap)
    if not np.allclose(z, expected_z, rtol=1e-12, atol=1e-13):
        raise ValueError("state-ADMM saved z-first projection differs")
    expected_multiplier = old["multiplier"] + config.beta * (y - z)
    if not np.allclose(multiplier, expected_multiplier, rtol=1e-12, atol=1e-13):
        raise ValueError("state-ADMM saved multiplier update differs")
    f, _ = problem.fields(grid.points)
    if not np.allclose(u, grid.apply(y) - f, rtol=1e-12, atol=1e-12):
        raise ValueError("state-ADMM saved FD control elimination differs")
    fresh = inner_diagnostics(grid, problem, y, u, z, old["multiplier"], config.beta)
    fresh.update(primal_l2=float(grid.norm(y - z)),
                 dual_l2=float(config.beta * grid.norm(y - old["y"])))
    for key, value in fresh.items():
        _assert_replay(row.get(key), value, "history." + key)
    score = math.sqrt(sum(fresh[key] ** 2 for key in (
        "primal_l2", "dual_l2", "inner_control_residual_l2"
    )))
    _assert_replay(checkpoint["selection_score"], score, "checkpoint.selection_score")
    _assert_replay(row.get("selection_score"), score, "history.selection_score")
    return fresh


def _validate_history_row(config, row):
    """Validate recorded work without claiming to replay intermediate training."""
    expected_kind = "classical_exact" if config.inner == "exact" else "neural_coordinate_fd"
    if row.get("solver_kind") != expected_kind:
        raise ValueError("invalid state-ADMM history solver kind")
    iterations, evaluations = row.get("optimizer_iterations"), row.get("function_evaluations")
    if (type(iterations) is not int or not 0 <= iterations <= config.inner_steps
            or type(evaluations) is not int or evaluations < 0):
        raise ValueError("invalid state-ADMM history optimizer work")
    movement = row.get("parameter_movement_l2")
    if (isinstance(movement, bool) or not isinstance(movement, (int, float))
            or not math.isfinite(movement) or movement < 0):
        raise ValueError("invalid state-ADMM history parameter movement")
    if config.inner == "exact":
        if iterations != 0 or evaluations != 0 or movement != 0:
            raise ValueError("classical state-ADMM history contains neural optimizer work")
    elif evaluations < max(1, iterations):
        # L-BFGS records closure calls separately from its internal iterations;
        # a normal early return is not a full-budget convergence certificate.
        raise ValueError("invalid state-ADMM history closure evaluations")
    for key in ("primal_l2", "dual_l2", "inner_gradient_l2", "inner_control_residual_l2", "selection_score"):
        value = row.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError("invalid state-ADMM residual history: " + key)
    # exact_inner exposes a fixed 1e-9 diagnostic, while NeuralInner uses the
    # configured inner tolerance; preserve both existing solver semantics.
    threshold = 1e-9 if config.inner == "exact" else config.inner_tolerance
    expected_converged = row["inner_control_residual_l2"] <= threshold
    if row.get("inner_converged") is not expected_converged:
        raise ValueError("invalid state-ADMM history inner convergence flag")


def _validate_lbfgs_progress(config, row):
    """Check the retained L-BFGS work fields without inventing iterate replay.

    Optimizer states are not an exact-resume contract. Counts and residual
    diagnostics are checked here; snapshots below independently replay the
    outer equations and selected-state numerical assessments.
    """
    if config.inner != "neural":
        raise ValueError("L-BFGS work validator requires a neural inner solve")
    # This merge expressly excludes the incoming alternative optimizer and
    # cannot accept its differently defined trial/Jacobian work ledger.
    unsupported = {"optimizer_method", "optimizer_progress", "jacobian_evaluations",
                   "rejected_trial_steps", "damping_initial", "damping_final",
                   "objective_before", "objective_after", "inner_stop_reason"}
    if unsupported.intersection(row):
        raise ValueError("unsupported state-ADMM optimizer progress; retained L-BFGS fields required")
    iterations, evaluations = row["optimizer_iterations"], row["function_evaluations"]
    if (type(iterations) is not int or not 0 <= iterations <= config.inner_steps
            or type(evaluations) is not int or evaluations < max(1, iterations)):
        raise ValueError("invalid state-ADMM L-BFGS optimizer work counts")


def verify(out):
    """Reload and independently recompute fields, ADMM residuals and all metrics."""
    out = Path(out)
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    expected_files = {"config.json", "history.json", "best.pt", "last.pt", "fields.npz", "metrics.json"}
    if manifest.get("schema") != SCHEMA or manifest.get("complete") is not True or manifest.get("source_identity") != source_identity():
        raise ValueError("stale or incomplete run manifest; start a fresh run")
    if set(manifest.get("artifacts", {})) != expected_files:
        raise ValueError("run artifact schema mismatch")
    for name, digest in manifest["artifacts"].items():
        if _sha256(out / name) != digest:
            raise ValueError("run artifact hash mismatch: " + name)
    model, config, checkpoint = load(out / "best.pt")
    last_model, last_config, last = load(out / "last.pt")
    if last_config != config:
        raise ValueError("state-ADMM checkpoint configurations differ")
    if json.loads((out / "config.json").read_text(encoding="utf-8")) != asdict(config):
        raise ValueError("run and checkpoint configurations differ")
    fields = {key: value.numpy() for key, value in checkpoint["fields"].items()}
    with np.load(out / "fields.npz", allow_pickle=False) as stored:
        if set(stored.files) != set(fields) | {"y_recovered"}:
            raise ValueError("run field schema mismatch")
        for key, value in fields.items():
            np.testing.assert_array_equal(stored[key], value)
        f, _ = config.problem().fields(Grid(config.grid).points)
        np.testing.assert_allclose(stored["y_recovered"], Grid(config.grid).solve(fields["u"] + f), rtol=1e-12, atol=1e-13)
    if model is not None:
        np.testing.assert_allclose(_predict(model, Grid(config.grid)), fields["y"], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(_predict(last_model, Grid(config.grid)), last["fields"]["y"].numpy(), rtol=1e-12, atol=1e-13)
    history = json.loads((out / "history.json").read_text(encoding="utf-8"))
    if (not isinstance(history, list) or not history or len(history) > config.outer_steps
            or any(not isinstance(row, dict) or type(row.get("outer_step")) is not int
                   or row["outer_step"] != i for i, row in enumerate(history, 1))
            or last["selected_outer_step"] != len(history)):
        raise ValueError("invalid state-ADMM outer history")
    for row in history:
        _validate_history_row(config, row)
        if config.inner == "neural":
            _validate_lbfgs_progress(config, row)
        residuals = [row[key] for key in ("primal_l2", "dual_l2", "inner_control_residual_l2")]
        _assert_replay(row["selection_score"], math.sqrt(sum(v*v for v in residuals)), "history.selection_score")
    if any(_converged(config, row) for row in history[:-1]):
        raise ValueError("state-ADMM history continues after declared convergence")
    selected_index = min(range(len(history)), key=lambda i: (
        not _converged(config, history[i]), history[i]["selection_score"]
    ))
    if checkpoint["selected_outer_step"] != selected_index + 1:
        raise ValueError("state-ADMM checkpoint does not match residual-only selection")
    selected = _replay_snapshot(config, checkpoint, history[selected_index])
    final = _replay_snapshot(config, last, history[-1])
    metrics, reference_report, refinement, _ = evaluate(config, fields, model)
    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    for key, value in dict(schema=SCHEMA, source_identity=source_identity(), config=asdict(config),
                           solver_kind=checkpoint["solver_kind"],
                           inner_optimizer=checkpoint["inner_optimizer"],
                           selected_outer_step=selected_index + 1,
                           selection_score=checkpoint["selection_score"],
                           selected_residuals=selected, evaluation=metrics,
                           reference=reference_report, refined_fixed_control=refinement,
                           converged=_converged(config, selected),
                           final_iterate_converged=_converged(config, final),
                           formal_convergence_claim=False, exact_resume_supported=False).items():
        _assert_replay(report.get(key), value, "metrics." + key)
    return dict(verified=True, schema=SCHEMA, solver_kind=checkpoint["solver_kind"], exact_resume_supported=False)
