"""Fresh-output training and independently reloaded evaluation."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .model import InterfaceControlNet, kkt_residuals
from .problem import InterfaceControlProblem
from .reference import exact_reference


SCHEMA = "ch05-interface-control-v1"
SOURCE_FILES = ("problem.py", "reference.py", "model.py", "training.py", "cli.py")


def load_config():
    """Load the frozen, module-local problem, training, and acceptance config."""
    path = Path(__file__).resolve().parent / "config.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != "ch05-interface-control-config-v1":
        raise ValueError("unknown interface-control config schema")
    return value


def config_hash():
    """Return the digest of the exact configuration bytes used by this run."""
    return _hash(Path(__file__).resolve().parent / "config.json")


def problem_from_config(config=None):
    config = load_config() if config is None else config
    return InterfaceControlProblem(**config["problem"])


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    base = Path(__file__).resolve().parent
    result = {name: _hash(base / name) for name in SOURCE_FILES}
    result["config.json"] = _hash(base / "config.json")
    return result


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _points(problem, count, device, offset):
    if type(count) is not int or count < 4:
        raise ValueError("at least four interior points per side are required")
    unit = (torch.arange(count, dtype=torch.float64, device=device) + offset) / count
    return problem.interface * unit[:, None], problem.interface + problem.right_length * unit[:, None]


def _desired(problem, points, side):
    """Evaluate prescribed data without consulting the assessment reference."""
    return problem.desired_state(points.detach(), side).reshape_as(points)


def _configured_evaluations(model, problem, config=None):
    config = load_config() if config is None else config
    points = config["evaluation"]["points_per_side"]
    if not isinstance(points, list) or not points or any(type(n) is not int or n < 4 for n in points):
        raise ValueError("configured evaluation points_per_side must be positive counts")
    return [
        evaluate_interface_control(model, problem, points_per_side=count)
        for count in points
    ]


def _accuracy_targets_met(evaluations, config):
    gates = config["evaluation"]
    max_bulk = max(
        item[name + "_rms"]
        for item in evaluations
        for name in ("state_minus", "state_plus", "adjoint_minus", "adjoint_plus")
    )
    max_controlled_flux = max(item["controlled_state_flux_jump_error"] for item in evaluations)
    max_adjoint_flux = max(item["adjoint_flux_jump_error"] for item in evaluations)
    max_trace = max(
        item[name]
        for item in evaluations
        for name in (
            "state_boundary_max", "adjoint_boundary_max",
            "state_value_jump_error", "adjoint_value_jump_error",
        )
    )
    max_l2 = max(
        item[name]
        for item in evaluations
        for name in ("state_l2_error", "adjoint_l2_error", "control_l2_error")
    )
    max_violation = max(item["control_variational_violation"] for item in evaluations)
    return (
        max_bulk < gates["bulk_rms_max"]
        and max_controlled_flux < gates["controlled_flux_jump_abs_max"]
        and max_adjoint_flux < gates["adjoint_flux_jump_abs_max"]
        and max_trace < gates["boundary_and_value_trace_abs_max"]
        and max_l2 < gates["state_adjoint_control_l2_max"]
        and max_violation < gates["control_variational_violation_max"]
    )


def evaluate_interface_control(model, problem, points_per_side=None):
    """Fresh offset-grid KKT diagnostics and analytic manufactured errors."""
    if points_per_side is None:
        points_per_side = load_config()["evaluation"]["points_per_side"][0]
    if model.problem != problem:
        raise ValueError("evaluation problem differs from the checkpoint problem")
    device = next(model.parameters()).device
    xm, xp = _points(problem, points_per_side, device, 0.371)
    yd_m, yd_p = _desired(problem, xm, "minus"), _desired(problem, xp, "plus")
    model.eval()
    with torch.enable_grad():
        raw = kkt_residuals(model, problem, xm, xp, yd_m, yd_p)
    result = {
        name + "_rms": float(raw[name].detach().square().mean().sqrt())
        for name in ("state_minus", "state_plus", "adjoint_minus", "adjoint_plus")
    }
    for name in ("controlled_state_flux_jump", "adjoint_flux_jump", "control_projection"):
        result[name + "_error"] = float(raw[name].detach().abs().max())

    xi = problem.interface
    zero, one = xm.new_tensor([[0.0]]), xp.new_tensor([[1.0]])
    left, right = model.fields(zero, "minus"), model.fields(one, "plus")
    at_minus, at_plus = model.fields(xm.new_tensor([[xi]]), "minus"), model.fields(xp.new_tensor([[xi]]), "plus")
    result["state_boundary_max"] = max(
        float((left["state"] - problem.boundary_left).abs().max()),
        float((right["state"] - problem.boundary_right).abs().max()),
    )
    result["state_value_jump_error"] = float(
        (at_plus["state"] - at_minus["state"] - problem.value_jump).abs().max()
    )
    result["adjoint_boundary_max"] = max(
        float(left["adjoint"].abs().max()), float(right["adjoint"].abs().max())
    )
    result["adjoint_value_jump_error"] = float(
        (at_plus["adjoint"] - at_minus["adjoint"]).abs().max()
    )

    exact = exact_reference(problem)
    errors = {"state": 0.0, "adjoint": 0.0}
    with torch.no_grad():
        for side, points, length in (
            ("minus", xm, problem.interface),
            ("plus", xp, problem.right_length),
        ):
            got = model.fields(points, side)
            ref = exact["evaluate"](points.detach().cpu().numpy().reshape(-1), side)
            for field in errors:
                target = torch.as_tensor(ref[field], dtype=points.dtype, device=device).reshape_as(points)
                errors[field] += length * float((got[field] - target).square().mean())
    result["state_l2_error"] = math.sqrt(errors["state"])
    result["adjoint_l2_error"] = math.sqrt(errors["adjoint"])
    result["control"] = float(model.adjoint_trace.detach().cpu().clamp(
        min=problem.alpha * problem.lower, max=problem.alpha * problem.upper
    ) / problem.alpha)
    result["control_l2_error"] = abs(result["control"] - exact["control"])
    gradient = problem.alpha * result["control"] - float(model.adjoint_trace.detach().cpu())
    vi_products = (gradient * (problem.lower - result["control"]),
                   gradient * (problem.upper - result["control"]))
    result["control_variational_violation"] = max(0.0, -min(vi_products))
    result.update(
        points_per_side=points_per_side,
        quadrature="offset composite midpoint on each subdomain; interface traces evaluated separately",
        control_measure="0-dimensional Hausdorff measure of the single interface point is one",
    )
    numeric = [value for value in result.values() if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if not all(math.isfinite(value) for value in numeric):
        raise FloatingPointError("nonfinite independent interface-control evaluation")
    return result


def train_interface_control(
    problem, output, *, steps=None, width=None, seed=None, learning_rate=None,
    points_per_side=None, device="cpu",
):
    config = load_config()
    model_config = config["model"]
    identity = source_identity()
    frozen_config_hash = config_hash()
    if problem != problem_from_config(config):
        raise ValueError("problem differs from the frozen interface-control config")
    steps = model_config["steps"] if steps is None else steps
    width = model_config["width"] if width is None else width
    seed = model_config["seeds"][0] if seed is None else seed
    learning_rate = model_config["learning_rate"] if learning_rate is None else learning_rate
    points_per_side = model_config["collocation_points_per_side"] if points_per_side is None else points_per_side
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(width) is not int or width < 2:
        raise ValueError("width must be an integer >= 2")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a uint32 integer")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not isinstance(device, str) or not (device == "cpu" or device == "cuda" or (device.startswith("cuda:") and device[5:].isdigit())):
        raise ValueError("device must be cpu, cuda, or cuda:index")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("requested CUDA device is unavailable")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = InterfaceControlNet(problem, width=width, seed=seed).to(device)
    xm, xp = _points(problem, points_per_side, device, 0.5)
    # The desired state is part of the declared problem data. It is generated
    # once for this manufactured case, then held fixed during all optimizer
    # steps; exact state/adjoint fields are never supplied to the neural heads.
    yd_m, yd_p = _desired(problem, xm, "minus"), _desired(problem, xp, "plus")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    initial = {name: [p.detach().cpu().clone() for p in module.parameters()]
               for name, module in (("state_minus", model.state_minus), ("state_plus", model.state_plus),
                                    ("adjoint_minus", model.adjoint_minus), ("adjoint_plus", model.adjoint_plus))}
    history = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        residuals = kkt_residuals(model, problem, xm, xp, yd_m, yd_p)
        loss = sum(residuals[name].square().mean() for name in (
            "state_minus", "state_plus", "adjoint_minus", "adjoint_plus",
            "controlled_state_flux_jump", "adjoint_flux_jump",
        ))
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite interface-control KKT loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            history.append({"step": step, "loss_before_update": float(loss.detach().cpu())})

    evaluations = _configured_evaluations(model, problem, config)
    changed = {
        name: any(not torch.equal(old, new.detach().cpu())
                  for old, new in zip(initial[name], module.parameters()))
        for name, module in (("state_minus", model.state_minus), ("state_plus", model.state_plus),
                             ("adjoint_minus", model.adjoint_minus), ("adjoint_plus", model.adjoint_plus))
    }
    accuracy = _accuracy_targets_met(evaluations, config)
    checkpoint = {
        "schema": SCHEMA,
        "source_identity": identity,
        "config_hash": frozen_config_hash,
        "problem": asdict(problem),
        "width": width,
        "seed": seed,
        "steps": steps,
        "learning_rate": learning_rate,
        "points_per_side": points_per_side,
        "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "exact_resume_supported": False,
        "purpose": "inference reload; optimizer/RNG resume is not declared",
    }
    torch.save(checkpoint, output / "checkpoint.pt")
    report = {
        "schema": SCHEMA,
        "source_identity": identity,
        "config_hash": frozen_config_hash,
        "problem": asdict(problem),
        "seed": seed,
        "device": device,
        "steps": steps,
        "budget_completed": True,
        "parameters_changed": changed,
        "accuracy_targets_met": bool(accuracy),
        "formal_convergence_claim": False,
        "evaluations": evaluations,
        "history": history,
        "elapsed_seconds": time.perf_counter() - start,
        "scope": "1-D single-point interface-control representative; no general geometry claim",
    }
    _write_json(output / "report.json", report)
    _write_json(output / "manifest.json", {
        "schema": SCHEMA,
        "artifacts": {name: _hash(output / name) for name in ("checkpoint.pt", "report.json")},
    })
    return report


def load_model(output, *, device="cpu"):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or set(manifest.get("artifacts", {})) != {"checkpoint.pt", "report.json"}:
        raise ValueError("invalid interface-control manifest")
    for name, digest in manifest["artifacts"].items():
        if _hash(output / name) != digest:
            raise ValueError("interface-control artifact hash mismatch: " + name)
    checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema") != SCHEMA:
        raise ValueError("unknown interface-control checkpoint schema")
    if checkpoint.get("source_identity") != source_identity():
        raise ValueError("interface-control source identity changed; start a fresh run")
    if checkpoint.get("config_hash") != config_hash():
        raise ValueError("interface-control config digest mismatch")
    if checkpoint.get("exact_resume_supported") is not False:
        raise ValueError("checkpoint is not declared inference-only")
    problem = InterfaceControlProblem(**checkpoint["problem"])
    model = InterfaceControlNet(problem, width=checkpoint["width"], seed=checkpoint["seed"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if any(not bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
        raise ValueError("nonfinite interface-control model parameters")
    model = model.to(device).eval()
    return model, problem, checkpoint


def verify(output):
    model, problem, checkpoint = load_model(output)
    report = json.loads((Path(output) / "report.json").read_text(encoding="utf-8"))
    if (
        report.get("source_identity") != source_identity()
        or report.get("config_hash") != config_hash()
        or report.get("config_hash") != checkpoint.get("config_hash")
        or report.get("problem") != asdict(problem)
    ):
        raise ValueError("interface-control report identity mismatch")

    fresh = _configured_evaluations(model, problem)
    stored_evaluations = report.get("evaluations")
    if not isinstance(stored_evaluations, list) or len(stored_evaluations) != len(fresh):
        raise ValueError("interface-control evaluation protocol differs")
    for fresh_item, stored_item in zip(fresh, stored_evaluations):
        if not isinstance(stored_item, dict) or set(stored_item) != set(fresh_item):
            raise ValueError("interface-control evaluation record schema differs")
        for name, value in fresh_item.items():
            stored = stored_item.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if (isinstance(stored, bool) or not isinstance(stored, (int, float))
                        or not math.isfinite(stored)
                        or not math.isclose(float(value), float(stored), rel_tol=1e-12, abs_tol=1e-14)):
                    raise ValueError("interface-control fresh evaluation differs: " + name)
            elif stored != value:
                raise ValueError("interface-control evaluation protocol differs: " + name)
    accuracy = bool(_accuracy_targets_met(fresh, load_config()))
    if report.get("accuracy_targets_met") is not accuracy:
        raise ValueError("interface-control accuracy flag differs from fresh configured gates")
    return {
        "verified": True,
        "source_identity": checkpoint["source_identity"],
        "config_hash": checkpoint["config_hash"],
        "accuracy_targets_met": accuracy,
        "evaluations": fresh,
    }
