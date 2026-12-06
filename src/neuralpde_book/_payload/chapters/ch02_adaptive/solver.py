"""Independent accumulating residual-adaptive sampling example for Book §2.3.2.

This is a narrow RAR-style teaching implementation.  Manufactured solution
values are used only for the final independent diagnostics; training and point
selection see only the prescribed Poisson source and current network residual.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from neuralpde_ch02.models import CoordinateMLP
from neuralpde_ch02.problems import Poisson
from chapters.ch02_gpinn.accuracy import evaluate_accuracy


PAYLOAD = Path(__file__).resolve().parents[2]
SCHEMA = "ch02-adaptive-v1"
# Artifact layout is unchanged; this explicitly versions the execution method.
# The old single-call L-BFGS cap did not enforce equal actual n_iter counts.
OPTIMIZER_PROTOCOL = "fixed-internal-lbfgs-iterations-v2"
RUN_FILES = ("config.json", "model.pt", "checkpoint.pt", "history.json",
             "metrics.json", "collocation.json")


@dataclass(frozen=True)
class RunConfig:
    kind: str = "rar"
    seed: int = 0
    width: int = 32
    depth: int = 3
    initial_points: int = 64
    candidate_points: int = 1025
    points_per_refinement: int = 16
    refinement_rounds: int = 4
    adam_steps_per_round: int = 500
    lbfgs_steps: int = 50
    learning_rate: float = 1e-3
    validation_points: int = 4097
    device: str = "cpu"
    dtype: str = "float64"

    def __post_init__(self):
        if self.kind not in ("fixed", "rar"):
            raise ValueError("kind must be 'fixed' or 'rar'")
        for name, minimum in (("seed", 0), ("width", 1), ("depth", 1),
                              ("initial_points", 2), ("candidate_points", 2),
                              ("points_per_refinement", 1), ("refinement_rounds", 0),
                              ("adam_steps_per_round", 0), ("lbfgs_steps", 0),
                              ("validation_points", 3)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(name + " must be an integer >= " + str(minimum))
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if self.dtype != "float64":
            raise ValueError("the adaptive example uses float64")
        # A persisted training device is part of the immutable configuration,
        # not a demand that evaluation has that hardware. Check syntax here.
        _device_spec(self.device)


def _device_spec(device):
    """Check device syntax without requiring the persisted training hardware."""
    try:
        result = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("invalid device") from error
    if result.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    return result


def resolve_device(device):
    """Validate hardware only for the device explicitly used by this operation."""
    result = _device_spec(device)
    if result.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if result.index is not None and result.index >= torch.cuda.device_count():
            raise ValueError("requested CUDA device index is unavailable")
    return result


def build_model(config):
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    with torch.random.fork_rng(devices=[]):
        # Initialization is on CPU even when the saved configuration names CUDA.
        # Do not seed or initialize CUDA merely to reconstruct a model on CPU.
        torch.random.default_generator.manual_seed(config.seed)
        return CoordinateMLP(Poisson(1), config.width, config.depth).to(dtype=torch.float64)


def _seed_for(seed, round_index, salt):
    return int((seed * 1000003 + (round_index + 1) * 9176 + salt) % (2**31 - 1))


def _unique_interior(count, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.rand((count * 3, 1), generator=generator, dtype=torch.float64)
    selected = []
    seen = set()
    for value in values[:, 0].tolist():
        if value <= 0.0 or value >= 1.0 or value in seen:
            continue
        selected.append(value)
        seen.add(value)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError("deterministic sampler could not produce unique interior points")
    return torch.tensor(selected, dtype=torch.float64).reshape(-1, 1).sort(dim=0).values


def candidate_pool(config, round_index=0, *, device="cpu"):
    """Generate seeded candidates on an explicit device, CPU by default.

    Coordinates do not depend on the training device.  In particular, artifact
    verification must not allocate on a persisted CUDA device during CPU reload.
    """
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 0:
        raise ValueError("round_index must be a nonnegative integer")
    target = resolve_device(device)
    pool = _unique_interior(config.candidate_points,
                            _seed_for(config.seed, round_index, 0xC0FFEE))
    return pool.to(target)


def select_new_points(pool, residual_abs, existing, count):
    """Select highest absolute residual, coordinate-ascending for exact ties."""
    if pool.ndim != 2 or pool.shape[1] != 1 or residual_abs.numel() != len(pool):
        raise ValueError("pool and residual shapes must agree and be scalar-coordinate arrays")
    if existing.ndim != 2 or existing.shape[1] != 1:
        raise ValueError("existing must be a scalar-coordinate array")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if not all(bool(torch.isfinite(value).all()) for value in (pool, residual_abs, existing)):
        raise ValueError("selection coordinates and residual scores must be finite")
    if bool((residual_abs < 0).any()) or bool(((pool <= 0) | (pool >= 1)).any()):
        raise ValueError("use nonnegative scores and open-interval candidate points")
    if len(torch.unique(pool, dim=0)) != len(pool):
        raise ValueError("candidate pool must not contain duplicate coordinates")
    pool_cpu = pool.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    residual_cpu = residual_abs.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    existing_values = existing.detach().to(device="cpu", dtype=torch.float64).reshape(-1).tolist()
    excluded = set(existing_values)
    rows = [(float(residual_cpu[index]), float(value))
            for index, value in enumerate(pool_cpu.tolist()) if float(value) not in excluded]
    rows.sort(key=lambda item: (-item[0], item[1]))
    selected = [coordinate for _, coordinate in rows[:count]]
    return torch.tensor(selected, dtype=pool.dtype, device=pool.device).reshape(-1, 1)


def append_refinements(initial, additions):
    """Return initial and cumulative collocation sets; never replace old points."""
    if initial.ndim != 2 or initial.shape[1] != 1:
        raise ValueError("initial must have shape (N,1)")
    current = initial.detach().clone()
    if torch.unique(current, dim=0).shape[0] != len(current):
        raise ValueError("initial collocation points contain duplicates")
    history = [current.clone()]
    for addition in additions:
        if addition.ndim != 2 or addition.shape[1] != 1:
            raise ValueError("each refinement must have shape (N,1)")
        if addition.device != current.device or addition.dtype != current.dtype:
            addition = addition.to(device=current.device, dtype=current.dtype)
        combined = torch.cat((current, addition), dim=0)
        if torch.unique(combined, dim=0).shape[0] != len(combined):
            raise ValueError("refinement repeats an existing or newly selected point")
        current = combined
        history.append(current.clone())
    return history


def training_schedule(config):
    """Report equal per-arm optimizer budgets and reference-free selection."""
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    stages = config.refinement_rounds + 1
    return {"training_stages": stages,
            "optimizer_steps": stages * (config.adam_steps_per_round + config.lbfgs_steps),
            "refinement_events": config.refinement_rounds if config.kind == "rar" else 0,
            "selection_uses_reference": False}


def source_identity():
    names = ("chapters/ch02_adaptive/solver.py", "chapters/ch02_adaptive/cli.py",
             "chapters/ch02_gpinn/__init__.py", "chapters/ch02_gpinn/accuracy.py",
             "chapters/ch02_gpinn/accuracy_profile.json",
             "chapters/ch02_adaptive/provenance.json",
             "chapters/ch02_adaptive/configs/representative.json",
             "src/neuralpde_ch02/models.py", "src/neuralpde_ch02/problems.py")
    return {name: _sha(PAYLOAD / name) for name in names}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _config_id(config):
    value = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def _residual(model, points, source, create_graph):
    x = points.detach().clone().requires_grad_(True)
    y = model(x)
    first = torch.autograd.grad(y.sum(), x, create_graph=True, retain_graph=True)[0]
    second = torch.autograd.grad(first.sum(), x, create_graph=create_graph,
                                 retain_graph=create_graph)[0]
    forcing = source.source(x) if isinstance(source, Poisson) else source(x)
    return -second - forcing


def _residual_values(model, points):
    with torch.enable_grad():
        residual = _residual(model, points, Poisson(1), create_graph=False)
    return residual.detach()


def _fixed_lbfgs_iterations(optimizer, closure, model, iterations):
    """Execute exactly the requested *internal* L-BFGS iterations or fail closed.

    ``n_iter`` is PyTorch's direction/iteration counter, not a count of line
    search evaluations or guaranteed weight changes.  A function-evaluation
    limit can interrupt a call, so refill the remaining iterations explicitly.
    A zero-gradient exit making no internal progress cannot be called a step.
    The per-call ledger preserves these distinctions rather than padding counts.
    """
    first = next(model.parameters())
    initial = int(optimizer.state.get(first, {}).get("n_iter", 0))
    calls = []
    while int(optimizer.state.get(first, {}).get("n_iter", 0))-initial < iterations:
        before = int(optimizer.state.get(first, {}).get("n_iter", 0))
        before_evaluations = int(optimizer.state.get(first, {}).get("func_evals", 0))
        remaining = iterations-(before-initial)
        optimizer.param_groups[0]["max_iter"] = remaining
        optimizer.param_groups[0]["max_eval"] = max(3*remaining, 3)
        saved = [parameter.detach().clone() for parameter in model.parameters()]
        observed_evaluations = 0

        def counted_closure():
            nonlocal observed_evaluations
            observed_evaluations += 1
            return closure()

        optimizer.step(counted_closure)
        actual = int(optimizer.state.get(first, {}).get("n_iter", 0))-before
        evaluations = int(optimizer.state.get(first, {}).get("func_evals", 0))-before_evaluations
        if actual <= 0 or actual > remaining:
            raise RuntimeError("fixed L-BFGS protocol cannot complete actual iterations; "
                               "zero internal progress or invalid optimizer counter")
        if evaluations <= 0 or evaluations != observed_evaluations:
            raise RuntimeError("L-BFGS function-evaluation counter disagrees with actual closure work")
        calls.append({"requested_iterations": remaining, "actual_iterations": actual,
                      "closure_evaluations": evaluations,
                      "parameters_changed": any(not torch.equal(old, parameter.detach())
                                                for old, parameter in zip(saved, model.parameters())),
                      "returned_before_iteration_cap": actual < remaining})
    return calls


def _lbfgs_ledger_matches(calls, iterations, closures):
    """Check the per-call refill protocol, not just potentially cancelling sums."""
    if not isinstance(calls, list) or type(closures) is not int or closures < 0:
        return False
    remaining, total_evaluations = iterations, 0
    fields = {"requested_iterations", "actual_iterations", "closure_evaluations",
              "parameters_changed", "returned_before_iteration_cap"}
    for call in calls:
        if not isinstance(call, dict) or set(call) != fields:
            return False
        requested, actual = call["requested_iterations"], call["actual_iterations"]
        evaluations = call["closure_evaluations"]
        if type(requested) is not int or requested != remaining or requested <= 0 or \
                type(actual) is not int or not 0 < actual <= requested or \
                type(evaluations) is not int or evaluations <= 0 or \
                type(call["parameters_changed"]) is not bool or \
                type(call["returned_before_iteration_cap"]) is not bool or \
                call["returned_before_iteration_cap"] != (actual < requested):
            return False
        remaining -= actual
        total_evaluations += evaluations
    return remaining == 0 and total_evaluations == closures


def _optimize_stage(model, config, points):
    device = next(model.parameters()).device
    points = points.to(device=device, dtype=torch.float64)
    adam_steps = 0
    losses = []
    if config.adam_steps_per_round:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        for _ in range(config.adam_steps_per_round):
            optimizer.zero_grad(set_to_none=True)
            residual = _residual(model, points, Poisson(1), create_graph=True)
            loss = residual.square().mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite adaptive PINN training loss")
            loss.backward()
            optimizer.step()
            adam_steps += 1
            losses.append(float(loss.detach().cpu()))
    lbfgs_steps, closure_evaluations, lbfgs_calls = 0, 0, []
    if config.lbfgs_steps:
        optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0,
                                      max_iter=config.lbfgs_steps,
                                      max_eval=3 * config.lbfgs_steps,
                                      # This is a fixed-iteration comparison, not
                                      # an accuracy-based stopping protocol.
                                      tolerance_grad=0.0,
                                      tolerance_change=0.0,
                                      history_size=50,
                                      line_search_fn="strong_wolfe")

        def closure():
            nonlocal closure_evaluations
            closure_evaluations += 1
            optimizer.zero_grad(set_to_none=True)
            residual = _residual(model, points, Poisson(1), create_graph=True)
            loss = residual.square().mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite adaptive L-BFGS loss")
            loss.backward()
            return loss

        lbfgs_calls = _fixed_lbfgs_iterations(optimizer, closure, model, config.lbfgs_steps)
        lbfgs_steps = int(optimizer.state[next(model.parameters())].get("n_iter", 0))
        if lbfgs_steps != config.lbfgs_steps or not _lbfgs_ledger_matches(
                lbfgs_calls, lbfgs_steps, closure_evaluations):
            raise RuntimeError("L-BFGS iteration ledger disagrees with actual closure work")
    # One diagnostic forward/coordinate-derivative evaluation, no parameter
    # backward and no optimizer step. It is accounted separately from closures.
    final_loss = float(_residual(model, points, Poisson(1), create_graph=False)
                       .square().mean().detach().cpu())
    if not math.isfinite(final_loss):
        raise FloatingPointError("nonfinite final adaptive stage loss")
    losses.append(final_loss)
    return {"adam_steps": adam_steps, "lbfgs_iterations": lbfgs_steps,
            "optimizer_protocol": OPTIMIZER_PROTOCOL,
            "lbfgs_calls": lbfgs_calls,
            "lbfgs_closure_evaluations": closure_evaluations,
            "diagnostic_objective_evaluations": 1,
            "training_objective_evaluations": adam_steps+closure_evaluations,
            "training_residual_point_evaluations": len(points)*(adam_steps+closure_evaluations),
            "optimizer_budget": config.adam_steps_per_round + config.lbfgs_steps,
            "final_loss": final_loss, "loss_trace": losses}


def _collocation_record(history, selections):
    rows = [{"stage": index, "points": points.detach().cpu().reshape(-1).tolist()}
            for index, points in enumerate(history)]
    return {"schema": SCHEMA, "history": rows, "selections": selections}


def _train_model(config):
    device = resolve_device(config.device)
    model = build_model(config).to(device=device, dtype=torch.float64)
    initial = _unique_interior(config.initial_points, _seed_for(config.seed, 0, 0x1A17)).to(device)
    current = initial.clone()
    # Record the collocation set used by each optimizer stage.  Fixed runs
    # still execute the same number of stages as RAR, so their history must
    # contain one entry per stage as well.  Recording at stage entry also
    # handles an explicitly exhausted candidate pool without dropping a
    # stage from the artifact ledger.
    collocation_history = []
    stages = []
    selections = []
    # Refine after each of the first R stages; the final stage trains on every
    # accumulated point so the last selected points are never left unused.
    for stage in range(config.refinement_rounds + 1):
        collocation_history.append(current.clone())
        stage_result = _optimize_stage(model, config, current)
        stage_result.update(stage=stage, training_points=len(current))
        stages.append(stage_result)
        if config.kind == "rar" and stage < config.refinement_rounds:
            pool = candidate_pool(config, round_index=stage, device=device)
            scores = _residual_values(model, pool).abs()
            additions = select_new_points(pool, scores, current,
                                          config.points_per_refinement)
            if not len(additions):
                selections.append({"round": stage + 1, "pool_size": len(pool),
                                   "selected": [], "pool_exhausted": True})
                continue
            selected_residuals = _residual_values(model, additions).abs().detach().cpu().reshape(-1)
            selections.append({"round": stage + 1, "pool_size": len(pool),
                               "selected": [{"x": float(x), "residual_abs": float(r)}
                                            for x, r in zip(additions.detach().cpu().reshape(-1).tolist(),
                                                            selected_residuals.tolist())],
                               "pool_exhausted": len(additions) < config.points_per_refinement})
            current = torch.cat((current, additions), dim=0)
            if torch.unique(current, dim=0).shape[0] != len(current):
                raise RuntimeError("adaptive collocation history is not duplicate-free")
    return model, stages, collocation_history, selections


def _evaluate_model(model, config, config_id, sources, history, selections,
                    collocation_history):
    device = next(model.parameters()).device
    problem = Poisson(1)
    x = torch.linspace(0.0, 1.0, config.validation_points,
                       dtype=torch.float64, device=device).reshape(-1, 1).requires_grad_(True)
    with torch.enable_grad():
        prediction = model(x)
        derivative = torch.autograd.grad(prediction.sum(), x, create_graph=False,
                                         retain_graph=False)[0]
        residual = _residual(model, x, problem, create_graph=False)
    exact = problem.exact(x).detach()
    exact_gradient = problem.gradient(x).detach()
    # Physical composite trapezoidal integration on the independent uniform
    # grid. Endpoints have half weight; this is not the enriched empirical loss.
    weights = torch.full_like(x, 1.0/(config.validation_points-1))
    weights[[0, -1]] *= 0.5
    l2 = torch.sqrt((weights*(prediction.detach()-exact).square()).sum())
    h1 = torch.sqrt((weights*(derivative.detach()-exact_gradient).square()).sum())
    exact_l2 = torch.sqrt((weights*exact.square()).sum())
    exact_h1 = torch.sqrt((weights*exact_gradient.square()).sum())
    residual_rms = torch.sqrt((weights*residual.detach().square()).sum())
    boundary = problem.boundary_points()
    boundary_x = torch.as_tensor(boundary, dtype=torch.float64, device=device)
    with torch.no_grad():
        boundary_error = float((model(boundary_x) - problem.lifting(boundary_x)).abs().max().cpu())
    values = [l2, h1, exact_l2, exact_h1, residual_rms]
    if not all(bool(torch.isfinite(value)) for value in values):
        raise ValueError("nonfinite adaptive independent evaluation")
    relative_l2 = float((l2 / exact_l2).cpu())
    relative_h1 = float((h1 / exact_h1).cpu())
    history_points = [item.detach().cpu().reshape(-1).tolist()
                      for item in collocation_history]
    # Each ledger row is a stage snapshot.  RAR snapshots intentionally repeat
    # all previously selected coordinates; only duplicates *within* a stage
    # are invalid.  The reloaded verifier separately checks the RAR prefix
    # relation and fixed-arm invariance across stages.
    duplicate_free = all(len(row) == len(set(row)) for row in history_points)
    if config.kind == "fixed" and history_points:
        duplicate_free = duplicate_free and all(
            row == history_points[0] for row in history_points[1:])
    requested_budget = sum(stage["optimizer_budget"] for stage in history)
    actual_steps = sum(stage["adam_steps"] + stage["lbfgs_iterations"] for stage in history)
    complete_rounds = len(selections) == (config.refinement_rounds if config.kind == "rar" else 0)
    additions_recorded = all(item["pool_exhausted"] or
                             len(item["selected"]) == config.points_per_refinement
                             for item in selections)
    validation_coordinates = set(x.detach().cpu().reshape(-1).tolist())
    disjoint = all(validation_coordinates.isdisjoint(row) for row in history_points)
    if config.kind == "rar":
        disjoint = disjoint and all(validation_coordinates.isdisjoint(
            candidate_pool(config, round_index=index).cpu().reshape(-1).tolist())
            for index in range(config.refinement_rounds))
    independent = config.validation_points > config.candidate_points and disjoint
    accuracy_excluded = [item.detach().cpu().reshape(-1) for item in collocation_history]
    if config.kind == "rar":
        accuracy_excluded.extend(candidate_pool(config, round_index=index).cpu().reshape(-1)
                                 for index in range(config.refinement_rounds))
    accuracy = evaluate_accuracy(model, torch.cat(accuracy_excluded))
    traceability = {
        "finite_metrics": True,
        "independent_evaluation": independent,
        "reference_not_used_for_training": True,
        "reference_not_used_for_selection": True,
        "duplicate_free_collocation_history": duplicate_free,
        "complete_refinement_history": complete_rounds,
        "configured_points_added_or_pool_exhausted": additions_recorded,
        "equal_budget_optimizer_schedule": requested_budget == training_schedule(config)["optimizer_steps"]
                                           and actual_steps == requested_budget,
        "reloaded_model_evaluation": True,
    }
    return {
        "schema": SCHEMA, "kind": config.kind, "seed": config.seed,
        "config_id": config_id, "source_sha256": sources,
        "l2_relative": relative_l2, "h1_seminorm_relative": relative_h1,
        "independent_residual_rms": float(residual_rms.cpu()),
        "boundary_max": boundary_error,
        "validation_points": config.validation_points,
        "candidate_pool_size": config.candidate_points,
        "training_points": len(history_points[-1]),
        "optimizer_steps": actual_steps,
        "optimizer_step_budget": requested_budget,
        "optimizer_protocol": OPTIMIZER_PROTOCOL,
        "lbfgs_closure_evaluations": sum(stage["lbfgs_closure_evaluations"] for stage in history),
        "training_objective_evaluations": sum(stage["training_objective_evaluations"] for stage in history),
        "training_residual_point_evaluations": sum(stage["training_residual_point_evaluations"] for stage in history),
        "diagnostic_residual_point_evaluations": sum(stage["training_points"] for stage in history),
        "selection_residual_point_evaluations": sum(item["pool_size"]+len(item["selected"])
                                                    for item in selections),
        "reference_used_for_training": False,
        "reference_used_for_selection": False,
        "independent_evaluation": independent,
        "training_measure": "unweighted empirical measure on current enriched collocation set",
        "accuracy": accuracy,
        "evaluation_rule": "independent physical composite trapezoidal rule on [0,1]",
        "collocation_history": [{"stage": index, "point_count": len(points)}
                                for index, points in enumerate(history_points)],
        "selected_points": selections,
        "traceability_gates": traceability,
        "traceability_passed": all(traceability.values()),
        "scope": "one manufactured 1-D Poisson instance; no universal accuracy or speed claim",
    }


def _write_run(config, output):
    # Fail before creating artifacts if the requested *training* device cannot
    # run.  Never replace config.device with a CPU evaluation override.
    device = resolve_device(config.device)
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("adaptive output must be new or empty: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    sources = source_identity()
    config_data = asdict(config)
    config_id = _config_id(config)
    _write_json(output / "config.json", config_data)
    model, stages, history, selections = _train_model(config)
    model.eval()
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    torch.save(state, output / "model.pt")
    torch.save({"schema": SCHEMA, "config_id": config_id, "config": config_data,
                "source_sha256": sources, "model_sha256": _sha(output / "model.pt"),
                "training_stages": len(stages), "optimizer_protocol": OPTIMIZER_PROTOCOL,
                "optimizer_steps": sum(s["adam_steps"]+s["lbfgs_iterations"] for s in stages),
                "training_device": str(device), "dtype": "float64"}, output / "checkpoint.pt")
    _write_json(output / "history.json", stages)
    _write_json(output / "collocation.json", _collocation_record(history, selections))
    report = _evaluate_model(model, config, config_id, sources, stages, selections, history)
    _write_json(output / "metrics.json", report)
    files = {name: _sha(output / name) for name in RUN_FILES}
    _write_json(output / "artifact_identity.json", {
        "schema": SCHEMA, "config_sha256": _sha(output / "config.json"),
        "source_sha256": sources, "config_id": config_id, "files": files,
    })
    return evaluate_run(output, device=str(device))


def _load_checked(output, device="cpu"):
    output = Path(output).resolve()
    identity_path = output / "artifact_identity.json"
    if not identity_path.is_file():
        raise ValueError("adaptive artifact identity is missing")
    try:
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        config_bytes = (output / "config.json").read_bytes()
        config = RunConfig(**json.loads(config_bytes.decode("utf-8")))
        checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
        state = torch.load(output / "model.pt", map_location="cpu", weights_only=True)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, RuntimeError,
            EOFError, ValueError) as error:
        raise ValueError("invalid adaptive artifacts") from error
    expected_files = set(RUN_FILES)
    if identity.get("schema") != SCHEMA or set(identity.get("files", {})) != expected_files:
        raise ValueError("adaptive artifact schema mismatch")
    if identity.get("config_sha256") != hashlib.sha256(config_bytes).hexdigest():
        raise ValueError("adaptive configuration identity changed")
    if identity.get("source_sha256") != source_identity():
        raise ValueError("adaptive source identity changed")
    if identity.get("config_id") != _config_id(config):
        raise ValueError("adaptive configuration id changed")
    for name, digest in identity["files"].items():
        if not (output / name).is_file() or _sha(output / name) != digest:
            raise ValueError("adaptive artifact identity changed: " + name)
    if checkpoint.get("schema") != SCHEMA or checkpoint.get("config_id") != identity["config_id"] or \
            checkpoint.get("config") != asdict(config) or \
            checkpoint.get("optimizer_protocol") != OPTIMIZER_PROTOCOL or \
            checkpoint.get("training_stages") != config.refinement_rounds+1 or \
            checkpoint.get("optimizer_steps") != training_schedule(config)["optimizer_steps"]:
        raise ValueError("adaptive checkpoint identity or execution protocol mismatch")
    if checkpoint.get("source_sha256") != source_identity() or checkpoint.get("model_sha256") != _sha(output / "model.pt"):
        raise ValueError("adaptive checkpoint source or model identity changed")
    model = build_model(config)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError("adaptive weights do not match the configured model") from error
    if any(not bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
        raise ValueError("adaptive model contains nonfinite weights")
    model.to(resolve_device(device)).eval()
    return model, config, identity


def _reports_match(saved, actual):
    if isinstance(saved, bool) or isinstance(actual, bool):
        return type(saved) is bool and type(actual) is bool and saved == actual
    if isinstance(saved, dict) and isinstance(actual, dict):
        return set(saved) == set(actual) and all(_reports_match(saved[key], actual[key]) for key in saved)
    if isinstance(saved, list) and isinstance(actual, list):
        return len(saved) == len(actual) and all(_reports_match(left, right)
                                                 for left, right in zip(saved, actual))
    if isinstance(saved, (int, float)) and not isinstance(saved, bool) and \
            isinstance(actual, (int, float)) and not isinstance(actual, bool):
        return math.isclose(saved, actual, rel_tol=1e-10, abs_tol=1e-12)
    return saved == actual


def load_run(output, device="cpu"):
    model, config, _ = _load_checked(output, device)
    return model, config


def evaluate_run(output, device="cpu"):
    model, config, identity = _load_checked(output, device)
    history = json.loads((Path(output) / "history.json").read_text(encoding="utf-8"))
    collocation = json.loads((Path(output) / "collocation.json").read_text(encoding="utf-8"))
    if collocation.get("schema") != SCHEMA or len(collocation.get("history", [])) != len(history):
        raise ValueError("adaptive collocation history is incomplete")
    sets = [torch.tensor(item["points"], dtype=torch.float64).reshape(-1, 1)
            for item in collocation["history"]]
    if len(sets) != config.refinement_rounds+1 or \
            any(not bool(torch.isfinite(item).all()) or bool(((item <= 0) | (item >= 1)).any())
                or torch.unique(item, dim=0).shape[0] != len(item) for item in sets):
        raise ValueError("adaptive collocation history is incomplete, nonfinite or duplicated")
    for index, (stage, points) in enumerate(zip(history, sets)):
        expected = {"stage": index, "training_points": len(points),
                    "adam_steps": config.adam_steps_per_round,
                    "lbfgs_iterations": config.lbfgs_steps,
                    "optimizer_budget": config.adam_steps_per_round+config.lbfgs_steps,
                    "optimizer_protocol": OPTIMIZER_PROTOCOL,
                    "diagnostic_objective_evaluations": 1}
        if any(type(stage.get(key)) is not type(value) or stage.get(key) != value
               for key, value in expected.items()):
            raise ValueError("adaptive optimizer history disagrees with the execution protocol")
        calls = stage.get("lbfgs_calls")
        closures = stage.get("lbfgs_closure_evaluations")
        if not _lbfgs_ledger_matches(calls, config.lbfgs_steps, closures) or \
                type(stage.get("training_objective_evaluations")) is not int or \
                type(stage.get("training_residual_point_evaluations")) is not int or \
                stage.get("training_objective_evaluations") != config.adam_steps_per_round+closures or \
                stage.get("training_residual_point_evaluations") != len(points)*(config.adam_steps_per_round+closures):
            raise ValueError("adaptive work ledger is inconsistent")
    if any(len(sets[index + 1]) < len(sets[index]) or
           not torch.equal(sets[index + 1][:len(sets[index])], sets[index])
           for index in range(len(sets) - 1)):
        raise ValueError("adaptive collocation history does not accumulate")
    initial = _unique_interior(config.initial_points, _seed_for(config.seed, 0, 0x1A17))
    if not torch.equal(sets[0], initial):
        raise ValueError("adaptive initial collocation set disagrees with seeded sampler")
    selections = collocation.get("selections", [])
    if config.kind == "fixed":
        if selections or any(not torch.equal(points, initial) for points in sets):
            raise ValueError("fixed control unexpectedly changed collocation points")
    else:
        if len(selections) != config.refinement_rounds:
            raise ValueError("adaptive refinement selection ledger is incomplete")
        for index, selection in enumerate(selections):
            rows = selection.get("selected", [])
            chosen = [row["x"] for row in rows]
            added = sets[index+1][len(sets[index]):].reshape(-1).tolist()
            pool = set(candidate_pool(config, index).cpu().reshape(-1).tolist())
            available = pool-set(sets[index].reshape(-1).tolist())
            expected_count = min(config.points_per_refinement, len(available))
            if selection.get("round") != index+1 or selection.get("pool_size") != len(pool) or \
                    chosen != added or len(chosen) != expected_count or \
                    not set(chosen).issubset(available) or \
                    selection.get("pool_exhausted") != (expected_count < config.points_per_refinement) or \
                    any(not math.isfinite(row["residual_abs"]) or row["residual_abs"] < 0 for row in rows):
                raise ValueError("adaptive selections do not match appended seeded-pool points")
    report = _evaluate_model(model, config, identity["config_id"],
                             identity["source_sha256"], history, selections, sets)
    cached = json.loads((Path(output) / "metrics.json").read_text(encoding="utf-8"))
    if not _reports_match(cached, report):
        raise ValueError("adaptive cached metrics do not match independent reloaded evaluation")
    return report


def train(config, output):
    """Train one fixed or RAR arm, save it, and independently reload/evaluate."""
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    torch.set_num_threads(1)
    return _write_run(config, output)


def _paired_traceability_gates(config, output, fixed, rar):
    """Derive the unchanged paired gates from checked arms, never stored flags."""
    fixed_cfg = RunConfig(**json.loads((output / "fixed/config.json").read_text(encoding="utf-8")))
    rar_cfg = RunConfig(**json.loads((output / "rar/config.json").read_text(encoding="utf-8")))
    budget_equal = training_schedule(fixed_cfg)["optimizer_steps"] == training_schedule(rar_cfg)["optimizer_steps"]
    fixed_points = fixed["training_points"]
    rar_points = rar["training_points"]
    expected_points = config.initial_points + config.refinement_rounds * config.points_per_refinement
    selections = rar.get("selected_points", [])
    exhaustion_ok = (
        len(selections) == config.refinement_rounds
        and rar_points <= expected_points
        and rar_points >= config.initial_points
        and all(
            len(item.get("selected", [])) == config.points_per_refinement
            or (item.get("pool_exhausted") is True
                and len(item.get("selected", [])) < config.points_per_refinement)
            for item in selections
        )
    )
    return dict(
        finite_metrics=all(math.isfinite(fixed[key]) and math.isfinite(rar[key])
                           for key in ("l2_relative", "h1_seminorm_relative", "independent_residual_rms")),
        equal_total_optimizer_steps=fixed["optimizer_steps"] == rar["optimizer_steps"],
        equal_configured_optimizer_budget=budget_equal and fixed["optimizer_step_budget"] == rar["optimizer_step_budget"],
        complete_duplicate_free_collocation_history=(fixed["traceability_passed"] and rar["traceability_passed"]),
        configured_refinement_points_appended=(rar_points == expected_points or exhaustion_ok),
        independent_4097_point_evaluation=(fixed["validation_points"] == 4097 and rar["validation_points"] == 4097),
        saved_reloaded_metrics_present=all((output / arm / "metrics.json").is_file()
                                           for arm in ("fixed", "rar")),
        reference_not_used_for_training_or_selection=True,
    )


def paired_study(config, output):
    """Run same-seed fixed and RAR arms with equal optimizer-step budgets."""
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    resolve_device(config.device)
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("adaptive study output must be new or empty: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    fixed = train(replace(config, kind="fixed"), output / "fixed")
    rar = train(replace(config, kind="rar"), output / "rar")
    traceability = _paired_traceability_gates(config, output, fixed, rar)
    study = {
        "schema": SCHEMA, "seed": config.seed, "config": asdict(config),
        "fixed": fixed, "rar": rar, "paired_l2_relative": {
            "fixed": fixed["l2_relative"], "rar": rar["l2_relative"]},
        "paired_h1_seminorm_relative": {
            "fixed": fixed["h1_seminorm_relative"], "rar": rar["h1_seminorm_relative"]},
        "traceability_gates": traceability,
        "traceability_passed": all(traceability.values()),
        "accuracy_or_superiority_claim": False,
    }
    _write_json(output / "study.json", study)
    _write_json(output / "study_identity.json", {
        "schema": SCHEMA, "study_sha256": _sha(output / "study.json"),
        "source_sha256": source_identity(),
        "arms": {arm: _sha(output / arm / "artifact_identity.json") for arm in ("fixed", "rar")},
    })
    return study


def verify_study(output, device="cpu"):
    output = Path(output).resolve()
    try:
        identity = json.loads((output / "study_identity.json").read_text(encoding="utf-8"))
        study = json.loads((output / "study.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("adaptive paired-study identity is missing or unreadable") from error
    if identity.get("schema") != SCHEMA or study.get("schema") != SCHEMA or \
            identity.get("study_sha256") != _sha(output / "study.json"):
        raise ValueError("adaptive paired-study result identity changed")
    if identity.get("source_sha256") != source_identity():
        raise ValueError("adaptive paired-study source identity changed")
    expected_arms = {arm: _sha(output / arm / "artifact_identity.json") for arm in ("fixed", "rar")}
    if identity.get("arms") != expected_arms:
        raise ValueError("adaptive paired-study arm identity changed")
    fixed = evaluate_run(output / "fixed", device=device)
    rar = evaluate_run(output / "rar", device=device)
    _, fixed_config = load_run(output / "fixed", device=device)
    _, rar_config = load_run(output / "rar", device=device)
    expected_base = RunConfig(**study.get("config", {}))
    if fixed_config != replace(expected_base, kind="fixed") or \
            rar_config != replace(expected_base, kind="rar"):
        raise ValueError("adaptive paired-study arm configurations disagree")
    if fixed["seed"] != rar["seed"] or fixed["seed"] != study.get("seed"):
        raise ValueError("adaptive paired-study seeds disagree")
    if fixed["optimizer_steps"] != rar["optimizer_steps"]:
        raise ValueError("adaptive paired-study budgets differ")
    traceability = _paired_traceability_gates(expected_base, output, fixed, rar)
    if not _reports_match(study.get("traceability_gates"), traceability) or \
            study.get("traceability_passed") is not all(traceability.values()) or \
            study.get("accuracy_or_superiority_claim") is not False:
        raise ValueError("adaptive paired-study traceability does not match checked arms")
    if not all(traceability.values()):
        raise ValueError("adaptive paired-study traceability gates failed")
    if not _reports_match(study.get("fixed"), fixed) or \
            not _reports_match(study.get("rar"), rar) or \
            not _reports_match(study.get("paired_l2_relative"),
                               {"fixed": fixed["l2_relative"], "rar": rar["l2_relative"]}) or \
            not _reports_match(study.get("paired_h1_seminorm_relative"),
                               {"fixed": fixed["h1_seminorm_relative"], "rar": rar["h1_seminorm_relative"]}):
        raise ValueError("adaptive paired-study metrics do not match reloaded models")
    return study


def verify(output, device="cpu"):
    report = evaluate_run(output, device=device)
    report["verified"] = True
    return report
