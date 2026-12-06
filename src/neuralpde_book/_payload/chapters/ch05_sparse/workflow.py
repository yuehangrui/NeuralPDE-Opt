"""Train, reload and independently assess one sparse elliptic control field.

Training sees prescribed f and yd and its own differentiable Green operator.
The classical optimizer and SciPy PDE recovery appear only in evaluation.
Checkpoints are inference artifacts, not exact optimizer/RNG resume files.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import scipy
import torch
from torch import nn

from .problem import Problem
from .reference import Grid


SCHEMA = "ch05-sparse-control-inference-v1"
STUDY_SEEDS = (11, 29, 47)
# Frozen before the first numerical training run; never inferred from results.
ACCEPTANCE = dict(
    relative_control_l2_max=0.03,
    relative_state_l2_max=0.02,
    proximal_residual_l2_max=0.025,
    normalized_excess_cost_max=0.005,
    normalized_excess_cost_min=-1e-8,
    set_disagreement_fraction_max=0.04,
    reference_region_fraction_min=0.035,
    bound_violation_max=1e-12,
    reference_proximal_residual_l2_max=1e-9,
)
MEMBERS = {"config.json", "model.pt", "fields.npz", "report.json"}
VERIFY_RTOL = 1e-8
VERIFY_ATOL = 1e-10
FROZEN_TRAIN_N = 64
FROZEN_EVAL_N = (96, 192)
FROZEN_ITERATIONS = 140
FROZEN_WIDTH = 16


@dataclass(frozen=True)
class Config:
    seed: int = 11
    train_n: int = 64
    eval_n: tuple = (96, 192)
    iterations: int = 140
    width: int = 16
    problem: Problem = field(default_factory=Problem)

    def __post_init__(self):
        if isinstance(self.problem, dict):
            object.__setattr__(self, "problem", Problem(**self.problem))
        if isinstance(self.eval_n, list):
            object.__setattr__(self, "eval_n", tuple(self.eval_n))
        self.validate()

    def validate(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 63:
            raise ValueError("seed must be an integer in [0,2**63)")
        if type(self.train_n) is not int or self.train_n < 8:
            raise ValueError("train_n must be an integer >=8")
        if (not isinstance(self.eval_n, tuple) or not self.eval_n
                or any(type(n) is not int or n <= self.train_n for n in self.eval_n)
                or tuple(sorted(set(self.eval_n))) != self.eval_n):
            raise ValueError("eval_n must contain distinct increasing grids finer than train_n")
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if type(self.width) is not int or not 4 <= self.width <= 256:
            raise ValueError("width must be an integer from 4 to 256")
        if not isinstance(self.problem, Problem):
            raise ValueError("problem must be a sparse-control Problem")
        return self


def _config_dict(config):
    value = asdict(config)
    value["eval_n"] = list(config.eval_n)
    return value


class SineAdjoint(nn.Module):
    """Trainable frequencies, phases and readout with exact endpoint zeros."""

    def __init__(self, width):
        super().__init__()
        self.hidden = nn.Linear(1, width, dtype=torch.float64)
        self.readout = nn.Linear(width, 1, bias=False, dtype=torch.float64)

    def forward(self, x):
        shape = x.shape
        column = x.reshape(-1, 1)
        value = torch.sin(self.hidden(column))
        at_zero = torch.sin(self.hidden.bias)
        at_one = torch.sin(self.hidden.weight[:, 0] + self.hidden.bias)
        corrected = value - (1 - column) * at_zero - column * at_one
        return self.readout(corrected).reshape(shape)


def _device_spec(device):
    """Validate and normalize the explicitly selected CPU/CUDA device."""
    try:
        target = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("device must be 'cpu', 'cuda', or a CUDA index") from error
    if target.type not in {"cpu", "cuda"}:
        raise ValueError("only CPU and CUDA devices are supported")
    if target.type == "cpu" and target.index is not None:
        raise ValueError("CPU device must not specify an index")
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if target.index is not None and target.index >= torch.cuda.device_count():
            raise ValueError("requested CUDA device index is unavailable")
    return target


def _runtime_record(device):
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        scipy=str(scipy.__version__),
        device=str(device),
    )


def build_model(config, device="cpu"):
    """Build the seeded initial model without changing the caller's RNG state."""
    config.validate()
    device = _device_spec(device)
    with torch.random.fork_rng(devices=[]):
        # Seed only the CPU generator used to initialize this CPU module before
        # transfer; leave unrelated CUDA/global RNG streams untouched.
        torch.random.default_generator.manual_seed(config.seed)
        model = SineAdjoint(config.width)
        with torch.no_grad():
            frequencies = math.pi * torch.arange(1, config.width + 1, dtype=torch.float64)
            model.hidden.weight[:, 0].copy_(frequencies + 0.04 * torch.randn(config.width, dtype=torch.float64))
            model.hidden.bias.copy_(0.04 * torch.randn(config.width, dtype=torch.float64))
            model.readout.weight.copy_(0.025 * torch.randn(1, config.width, dtype=torch.float64))
    return model.to(device)


def _training_objects(config, device="cpu"):
    device = _device_spec(device)
    x = torch.arange(1, config.train_n, dtype=torch.float64, device=device) / config.train_n
    # This is exactly the inverse discrete Dirichlet Laplacian, assembled from
    # the closed-form 1D Green kernel. No SciPy reference object enters training.
    left = torch.minimum(x[:, None], x[None, :])
    right = torch.maximum(x[:, None], x[None, :])
    green = left * (1 - right) / config.train_n
    source, target = config.problem.data(x)
    return x, green, source, target


def _loss(model, config, objects):
    x, green, source, target = objects
    q = model(x)
    control = config.problem.scaled_control(q)
    recovered_q = green @ (green @ (control + source) - target) / config.problem.alpha
    return torch.mean((q - recovered_q) ** 2)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    chapters = Path(__file__).resolve().parent.parent
    names = ["ch05_sparse/" + name for name in (
        "__init__.py", "problem.py", "reference.py", "workflow.py", "cli.py",
        "README.md", "provenance.json",
    )] + ["ch05/problem.py"]
    return {name: _sha256(chapters / name) for name in names}


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read artifact JSON: {Path(path).name}") from error


def _checked_manifest(out):
    out = Path(out)
    manifest = _read_json(out / "manifest.json")
    if (not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA
            or manifest.get("complete") is not True
            or manifest.get("sources") != source_identity()):
        raise ValueError("stale/incomplete sparse-control source manifest; start a fresh run")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != MEMBERS:
        raise ValueError("sparse-control artifact members do not match schema")
    for name in sorted(MEMBERS):
        try:
            matches = _sha256(out / name) == artifacts[name]
        except OSError as error:
            raise ValueError("missing sparse-control artifact: " + name) from error
        if not matches:
            raise ValueError("sparse-control artifact hash mismatch: " + name)
    return manifest


def _load_checked(out, manifest, device="cpu"):
    device = _device_spec(device)
    raw = _read_json(Path(out) / "config.json")
    try:
        config = Config(**raw)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid sparse-control artifact configuration") from error
    if raw != _config_dict(config):
        raise ValueError("sparse-control config schema mismatch")
    try:
        checkpoint = torch.load(Path(out) / "model.pt", map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("cannot load sparse-control inference checkpoint") from error
    if (not isinstance(checkpoint, dict) or checkpoint.get("schema") != SCHEMA
            or checkpoint.get("sources") != manifest["sources"]
            or checkpoint.get("config") != raw
            or checkpoint.get("exact_resume_supported") is not False):
        raise ValueError("sparse-control checkpoint contract mismatch")
    model = build_model(config, device=device)
    try:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    except (KeyError, TypeError, RuntimeError) as error:
        raise ValueError("invalid sparse-control model state") from error
    if any(not bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
        raise ValueError("nonfinite sparse-control model parameters")
    model.eval()
    training = checkpoint.get("training")
    if (not isinstance(training, dict) or not isinstance(training.get("loss_history"), list)
            or not training["loss_history"]
            or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in training["loss_history"])
            or type(training.get("optimizer_iterations")) is not int
            or training["optimizer_iterations"] < 0
            or not isinstance(training.get("runtime"), dict)
            or set(training["runtime"]) != {"python", "torch", "numpy", "scipy", "device"}
            or any(not isinstance(value, str) or not value for value in training["runtime"].values())):
        raise ValueError("invalid sparse-control optimization record")
    return model, config, training


def load(out, device="cpu"):
    """Load a source-bound inference model onto an explicitly selected device."""
    manifest = _checked_manifest(out)
    model, config, _ = _load_checked(out, manifest, device=device)
    return model, config


def _training_summary(model, config, record):
    device = next(model.parameters()).device
    objects = _training_objects(config, device=device)
    initial = build_model(config, device=device)
    with torch.no_grad():
        initial_loss = float(_loss(initial, config, objects))
        final_loss = float(_loss(model, config, objects))
        hidden_change = float(torch.linalg.vector_norm(model.hidden.weight - initial.hidden.weight))
        phase_change = float(torch.linalg.vector_norm(model.hidden.bias - initial.hidden.bias))
    if not all(math.isfinite(value) for value in (initial_loss, final_loss, hidden_change, phase_change)):
        raise ValueError("nonfinite sparse-control training diagnostics")
    return dict(
        method="L-BFGS strong-Wolfe; all sine hidden frequencies/phases and readout trainable",
        loss="mean squared reduced scaled-adjoint integral residual",
        initial_loss=initial_loss, final_loss=final_loss,
        hidden_weight_change_l2=hidden_change, hidden_bias_change_l2=phase_change,
        closure_evaluations=len(record["loss_history"]),
        optimizer_iterations=record["optimizer_iterations"],
        loss_history=record["loss_history"],
        reference_labels_used=False, training_grid=config.train_n,
        dtype="float64", device=record["runtime"]["device"],
        runtime=dict(record["runtime"]),
    )


def _region_masks(control, problem):
    # Fixed tolerance serves only to identify saturated/zero sets in diagnostics.
    return dict(zero=np.abs(control) <= 1e-10,
                lower=np.abs(control - problem.lower) <= 1e-10,
                upper=np.abs(control - problem.upper) <= 1e-10)


def _objective_gap_metrics(grid, control, reference_cost):
    """Normalize by resolvable savings over a genuinely feasible baseline.

    A one-sided box need not contain zero.  The projection of zero is always
    feasible, but it can itself be optimal, in which case a savings-normalized
    error is undefined.  Report that fact instead of inventing a denominator.
    """
    cost = grid.cost(control)
    baseline = np.clip(np.zeros_like(control), grid.problem.lower, grid.problem.upper)
    baseline_cost = grid.cost(baseline)
    if not all(math.isfinite(value) for value in (cost, baseline_cost, reference_cost)):
        raise ValueError("objective comparison requires finite costs")
    improvement = baseline_cost - reference_cost
    roundoff = 64 * np.finfo(np.float64).eps * max(abs(baseline_cost), abs(reference_cost))
    if improvement < -roundoff:
        raise ValueError("classical reference is worse than the feasible projected-zero baseline")
    defined = improvement > roundoff
    zero_feasible = grid.problem.lower <= 0 <= grid.problem.upper
    return dict(
        objective=cost, reference_objective=reference_cost,
        feasible_baseline_kind="projection of zero onto the control box",
        feasible_baseline_objective=baseline_cost,
        reference_improvement_over_baseline=improvement,
        objective_normalization_status=("defined" if defined else "undefined_zero_reference_improvement"),
        objective_normalization_roundoff_tolerance=roundoff,
        # Keep the legacy fields truthful for the original sign-changing box.
        feasible_zero_objective=baseline_cost if zero_feasible else None,
        reference_improvement_over_zero=improvement if zero_feasible else None,
        excess_cost=cost - reference_cost,
        normalized_excess_cost=(cost - reference_cost) / improvement if defined else None,
    )


def _grid_assessment(model, config, n):
    grid = Grid(n, config.problem)
    device = next(model.parameters()).device
    with torch.no_grad():
        q = model(torch.as_tensor(grid.x, dtype=torch.float64, device=device)).cpu().numpy()
    control = config.problem.scaled_control(q)
    state, adjoint = grid.recover(control)
    truth = grid.reference()
    reference_cost = truth["cost"]
    objective_metrics = _objective_gap_metrics(grid, control, reference_cost)
    state_norm, control_norm = grid.norm(truth["state"]), grid.norm(truth["control"])
    state_error = grid.norm(state - truth["state"])
    control_error = grid.norm(control - truth["control"])
    metrics = dict(
        n=n, h=grid.h,
        relative_control_l2=control_error / control_norm if control_norm > 0 else None,
        relative_state_l2=state_error / state_norm if state_norm > 0 else None,
        control_error_l2=control_error,
        state_error_l2=state_error,
        proximal_residual_l2=grid.proximal_residual(control, adjoint),
        **objective_metrics,
        zero_fraction=float(np.mean(control == 0)),
        control_l1=float(grid.h * np.sum(np.abs(control))),
        bound_violation=float(np.maximum(np.maximum(config.problem.lower - control,
                                                     control - config.problem.upper), 0).max()),
        recovered_state_equation_residual_l2=grid.norm(grid.apply(state) - control - grid.source),
        recovered_adjoint_equation_residual_l2=grid.norm(grid.apply(adjoint) - state + grid.target),
        physical_adjoint_recovery_gap_l2=grid.norm(config.problem.alpha * q - adjoint),
        reference_proximal_residual_l2=truth["proximal_residual_l2"],
        reference_iterations=truth["iterations"],
        reference_tolerance=truth["tolerance"],
    )
    predicted_sets = _region_masks(control, config.problem)
    reference_sets = _region_masks(truth["control"], config.problem)
    for name in ("zero", "lower", "upper"):
        metrics[name + "_disagreement_fraction"] = float(np.mean(predicted_sets[name] != reference_sets[name]))
        metrics["reference_" + name + "_fraction"] = float(np.mean(reference_sets[name]))
    gates = dict(
        reference_control_nonzero=control_norm > 0,
        reference_state_nonzero=state_norm > 0,
        objective_normalization_defined=metrics["normalized_excess_cost"] is not None,
        relative_control_l2=(metrics["relative_control_l2"] is not None
                             and metrics["relative_control_l2"] <= ACCEPTANCE["relative_control_l2_max"]),
        relative_state_l2=(metrics["relative_state_l2"] is not None
                           and metrics["relative_state_l2"] <= ACCEPTANCE["relative_state_l2_max"]),
        proximal_residual_l2=metrics["proximal_residual_l2"] <= ACCEPTANCE["proximal_residual_l2_max"],
        excess_cost_upper=(metrics["normalized_excess_cost"] is not None
                           and metrics["normalized_excess_cost"] <= ACCEPTANCE["normalized_excess_cost_max"]),
        excess_cost_lower=(metrics["normalized_excess_cost"] is not None
                           and metrics["normalized_excess_cost"] >= ACCEPTANCE["normalized_excess_cost_min"]),
        feasible_box=metrics["bound_violation"] <= ACCEPTANCE["bound_violation_max"],
        reference_stationarity=truth["proximal_residual_l2"] <= ACCEPTANCE["reference_proximal_residual_l2_max"],
    )
    for name in ("zero", "lower", "upper"):
        gates[name + "_set_disagreement"] = metrics[name + "_disagreement_fraction"] <= ACCEPTANCE["set_disagreement_fraction_max"]
        gates[name + "_reference_region"] = metrics["reference_" + name + "_fraction"] >= ACCEPTANCE["reference_region_fraction_min"]
    metrics["gates"], metrics["passed"] = gates, all(gates.values())
    fields = dict(x=grid.x, source=grid.source, target=grid.target,
                  network_scaled_adjoint=q, control=control, state=state, adjoint=adjoint,
                  reference_control=truth["control"], reference_state=truth["state"],
                  reference_adjoint=truth["adjoint"])
    return metrics, {f"n{n}_{name}": value for name, value in fields.items()}


def _assess(model, config, record):
    grids, fields = [], {}
    for n in config.eval_n:
        metrics, current = _grid_assessment(model, config, n)
        grids.append(metrics)
        fields.update(current)
    report = dict(
        schema=SCHEMA, config=_config_dict(config), sources=source_identity(),
        formulation="single-instance neural scaled adjoint; reduced FD Green integral residual",
        assessment="independent SciPy banded state/physical-adjoint recovery and per-grid classical optimum",
        exact_resume_supported=False, acceptance=dict(ACCEPTANCE),
        training=_training_summary(model, config, record), grids=grids,
        passed=all(result["passed"] for result in grids),
        scope="one prescribed PDE instance across fresh meshes; no data-generalization claim",
    )
    return report, fields


def train(out, config=None, device="cpu"):
    """Train from scratch in a fresh directory and verify the saved inference run."""
    config = Config() if config is None else config
    config.validate()
    device = _device_spec(device)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    sources = source_identity()
    model = build_model(config, device=device)
    objects = _training_objects(config, device=device)
    history = []
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=config.iterations,
                                max_eval=2 * config.iterations, history_size=50,
                                tolerance_grad=1e-12, tolerance_change=1e-15,
                                line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(model, config, objects)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite sparse-control integral residual")
        loss.backward()
        history.append(float(loss.detach()))
        return loss

    optimizer.step(closure)
    record = dict(
        loss_history=history,
        optimizer_iterations=int(optimizer.state[next(model.parameters())]["n_iter"]),
        runtime=_runtime_record(device),
    )
    model.eval()
    report, fields = _assess(model, config, record)
    _write_json(out / "config.json", _config_dict(config))
    portable_state = {name: value.detach().cpu().clone()
                      for name, value in model.state_dict().items()}
    torch.save(dict(schema=SCHEMA, config=_config_dict(config), sources=sources,
                    model_state=portable_state, training=record,
                    exact_resume_supported=False), out / "model.pt")
    np.savez_compressed(out / "fields.npz", **fields)
    _write_json(out / "report.json", report)
    _write_json(out / "manifest.json", dict(schema=SCHEMA, complete=True, sources=sources,
                                           artifacts={name: _sha256(out / name) for name in sorted(MEMBERS)}))
    return verify(out, device=device)


def _assert_close_report(saved, actual, location="report"):
    """Compare inference reports across CPU/CUDA at the declared replay tolerance."""
    if isinstance(saved, dict) and isinstance(actual, dict):
        if set(saved) != set(actual):
            raise ValueError(f"sparse-control {location} schema mismatch")
        for name in saved:
            _assert_close_report(saved[name], actual[name], f"{location}.{name}")
        return
    if isinstance(saved, list) and isinstance(actual, list):
        if len(saved) != len(actual):
            raise ValueError(f"sparse-control {location} length mismatch")
        for index, (left, right) in enumerate(zip(saved, actual)):
            _assert_close_report(left, right, f"{location}[{index}]")
        return
    if (isinstance(saved, (int, float)) and not isinstance(saved, bool)
            and isinstance(actual, (int, float)) and not isinstance(actual, bool)):
        if not math.isclose(saved, actual, rel_tol=VERIFY_RTOL, abs_tol=VERIFY_ATOL):
            raise ValueError(f"sparse-control {location} differs beyond replay tolerance")
        return
    if saved != actual:
        raise ValueError(f"sparse-control {location} mismatch")


def verify(out, device="cpu"):
    """Reload onto the requested device and recompute fields, references and gates."""
    device = _device_spec(device)
    out = Path(out)
    manifest = _checked_manifest(out)
    model, config, record = _load_checked(out, manifest, device=device)
    report, fields = _assess(model, config, record)
    saved = _read_json(out / "report.json")
    _assert_close_report(saved, report)
    try:
        with np.load(out / "fields.npz", allow_pickle=False) as archive:
            if set(archive.files) != set(fields):
                raise ValueError("sparse-control field archive schema mismatch")
            for name, value in fields.items():
                if not np.allclose(archive[name], value, rtol=VERIFY_RTOL, atol=VERIFY_ATOL):
                    raise ValueError("sparse-control reloaded field mismatch: " + name)
    except (OSError, KeyError) as error:
        raise ValueError("cannot read sparse-control field archive") from error
    return report


def study(out, config=None):
    """Run fixed seeds and label only the frozen CPU configuration as acceptance."""
    config = Config() if config is None else config
    config.validate()
    device = _device_spec("cpu")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    frozen = (
        config.train_n == FROZEN_TRAIN_N
        and config.eval_n == FROZEN_EVAL_N
        and config.iterations == FROZEN_ITERATIONS
        and config.width == FROZEN_WIDTH
        and config.problem == Problem()
    )
    runs = []
    for seed in STUDY_SEEDS:
        settings = _config_dict(config)
        settings["seed"] = seed
        try:
            # The study is deliberately CPU-only and calls the public train
            # API in its two-argument form, preserving compatibility with
            # lightweight test doubles and keeping device selection explicit
            # at the study boundary.
            current = train(out / f"seed-{seed}", Config(**settings))
        except Exception as error:
            runs.append(dict(seed=seed, directory=f"seed-{seed}", passed=False,
                             error_type=type(error).__name__, error_message=str(error),
                             grids=[]))
            continue
        runs.append(dict(seed=seed, directory=f"seed-{seed}", passed=current["passed"],
                         manifest_sha256=_sha256(out / f"seed-{seed}" / "manifest.json"),
                         training=current["training"], grids=current["grids"]))
    configured_gates_passed = all(run["passed"] for run in runs)
    acceptance_passed = frozen and configured_gates_passed
    result = dict(schema=SCHEMA, seeds=list(STUDY_SEEDS), acceptance=dict(ACCEPTANCE),
                  sources=source_identity(), runs=runs,
                  study_kind="frozen_scientific" if frozen else "custom",
                  configured_gates_passed=configured_gates_passed,
                  acceptance_passed=acceptance_passed,
                  passed=acceptance_passed,
                  configuration=dict(train_n=config.train_n, eval_n=list(config.eval_n),
                                     iterations=config.iterations, width=config.width,
                                     problem=asdict(config.problem), training_device=str(device)),
                  rule="acceptance_passed is reserved for the frozen default CPU configuration and all gates")
    _write_json(out / "study.json", result)
    return result
