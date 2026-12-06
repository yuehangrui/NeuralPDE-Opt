"""Independent manufactured-solution and discrete-operator acceptance.

The profile is declared in scientific_protocol.json before fresh training.
This evaluator never fits parameters, labels the closure during training, or
selects a checkpoint from held-out errors.  A passed profile is deliberately
limited to its manufactured cases, not identification of a general closure.
"""

from __future__ import annotations

from dataclasses import asdict, fields, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .temporal import TemporalConfig, TemporalHybrid, _source_identity


ROOT = Path(__file__).resolve().parent


def protocol() -> dict:
    return json.loads((ROOT / "scientific_protocol.json").read_text(encoding="utf-8"))


def training_config() -> TemporalConfig:
    raw = json.loads((ROOT / "scientific_config.json").read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(TemporalConfig)}
    return TemporalConfig(**{k: v for k, v in raw.items() if k in allowed}).validate()


def _finite_report(report: dict) -> dict:
    # NaN comparisons must never turn an invalid scientific result into a pass.
    json.dumps(report, allow_nan=False)
    return report


def _assessment_identity() -> dict:
    names = ("scientific.py", "gates.py", "scientific_protocol.json", "scientific_config.json")
    return {
        "temporal_source": _source_identity(),
        "assessment_files": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names
        },
    }


def _reference(x: torch.Tensor, times: torch.Tensor, amplitude: float, decay_rate: float):
    return amplitude * torch.exp(-decay_rate * times[:, None]) * torch.sin(math.pi * x[None, :])


def trajectory_metrics(
    model: TemporalHybrid, states: torch.Tensor, *, amplitude: float, decay_rate: float,
    norm_quadrature_order: int = 9,
) -> dict:
    """P1 spatial integral with trapezoidal integration over the time levels.

    The analytical reference is evaluated between mesh nodes.  Independent
    local interpolation and quadrature are used here, not the solver's load
    or interpolation helpers.  This detects spatial interpolation error even
    when all state degrees of freedom equal their analytical nodal values.
    """
    expected = (model.config.time_steps + 1, model.config.n_elements - 1)
    if tuple(states.shape) != expected or not bool(torch.isfinite(states).all()):
        raise ValueError(f"states must be finite with shape {expected}")
    if (not math.isfinite(amplitude) or amplitude <= 0 or
            not math.isfinite(decay_rate) or decay_rate < 0):
        raise ValueError("manufactured amplitude and decay rate must be finite and admissible")
    if type(norm_quadrature_order) is not int or norm_quadrature_order < 1:
        raise ValueError("norm quadrature order must be a positive integer")
    nodes, weights = np.polynomial.legendre.leggauss(norm_quadrature_order)
    xi = torch.as_tensor((nodes + 1.0) / 2.0, dtype=model.dtype)
    h = 1.0 / model.config.n_elements
    spatial_weights = torch.as_tensor(weights * h / 2.0, dtype=model.dtype)
    x = h * (torch.arange(model.config.n_elements, dtype=model.dtype)[:, None] + xi)
    padded = torch.nn.functional.pad(states, (1, 1))
    values = padded[:, :-1, None] * (1.0 - xi) + padded[:, 1:, None] * xi
    exact = amplitude * torch.exp(-decay_rate * model.times[:, None, None]) * torch.sin(math.pi * x)
    squared_error = ((values - exact).square() * spatial_weights).sum(dim=(1, 2))
    squared_reference = (exact.square() * spatial_weights).sum(dim=(1, 2))
    error_integral = torch.trapezoid(squared_error, model.times)
    reference_integral = torch.trapezoid(squared_reference, model.times)
    closure_values = torch.stack([
        model.closure(value, t, x=x).detach() for value, t in zip(values, model.times)
    ])
    closure_squared = (closure_values.square() * spatial_weights).sum(dim=(1, 2))
    closure_integral = torch.trapezoid(closure_squared, model.times)
    result = {
        "space_time_relative_l2": float(torch.sqrt(error_integral / reference_integral)),
        "terminal_relative_l2": float(torch.sqrt(squared_error[-1] / squared_reference[-1])),
        "space_time_l2_error": float(torch.sqrt(error_integral)),
        "terminal_l2_error": float(torch.sqrt(squared_error[-1])),
        "closure_rms": float(torch.sqrt(closure_integral / model.config.t_final)),
        "norm_spatial_quadrature_order": norm_quadrature_order,
        "norm_time_rule": "trapezoidal on all evaluation time levels",
    }
    return _finite_report(result)


def assess_checkpoint(path: str | Path) -> dict:
    """Evaluate one final checkpoint under the predeclared independent profile."""
    path = Path(path)
    source = TemporalHybrid.load_checkpoint(path)
    plan = protocol()
    training = source._checkpoint_record["training"]
    expected_training = plan["training"]
    if (source.config != training_config() or
            training.get("epochs") != expected_training["epochs"] or
            training.get("learning_rate") != expected_training["learning_rate"] or
            type(training.get("seed")) is not int or
            training["seed"] not in expected_training["seeds"]):
        raise ValueError("checkpoint training protocol does not match the declared scientific profile")
    expected_observations = _reference(source.mesh.x, source.times, 1.0, 1.0)
    if not torch.equal(source._checkpoint_record["observations"], expected_observations):
        raise ValueError("checkpoint observations differ from the declared training observations")
    reload_report = source.verify_checkpoint()
    if not reload_report["passed"]:
        raise ValueError("checkpoint reload evidence does not reproduce")
    parameters = source.net.pack().detach().clone()
    fresh_training=source.discrete_adjoint(parameters,expected_observations)
    training_measurements={
        "loss":float(fresh_training["loss"]),
        "gradient_norm":float(torch.linalg.vector_norm(fresh_training["gradient"])),
        "optimizer":training.get("optimizer"),"iterations":training.get("iterations"),
        "max_iterations":training.get("max_iterations"),"seed":training.get("seed"),
    }
    evaluation = plan["evaluation"]
    config = replace(source.config, **{
        key: evaluation[key] for key in ("n_elements", "time_steps", "quadrature_order")
    }).validate()
    if (config.n_elements <= source.config.n_elements or
            config.time_steps <= source.config.time_steps or
            config.quadrature_order <= source.config.quadrature_order):
        raise ValueError("evaluation protocol is not independently refined")
    metrics = {}
    case_passed = {}
    criteria = plan["criteria"]
    for case in plan["cases"]:
        amplitude, rate = case["amplitude"], case["decay_rate"]

        def forcing(x, t, amplitude=amplitude, rate=rate):
            return amplitude * (math.pi**2 - rate) * torch.sin(math.pi * x) * torch.exp(-rate * t)

        model = TemporalHybrid(config, forcing=forcing)
        model._set_parameters(parameters)
        initial = amplitude * torch.sin(math.pi * model.mesh.x)
        states = model.forward(initial=initial)
        values = trajectory_metrics(
            model, states, amplitude=amplitude, decay_rate=rate,
            norm_quadrature_order=evaluation["norm_quadrature_order"],
        )
        residuals = [float(torch.linalg.vector_norm(model.residual(
            states[index + 1], states[index], model.times[index + 1], model.times[index], parameters,
        ))) for index in range(config.time_steps)]
        values["step_residual_norm_max"] = max(residuals)
        values["held_out"] = case["held_out"]
        metrics[case["name"]] = values
        case_passed[case["name"]] = bool(
            values["space_time_relative_l2"] <= criteria["space_time_relative_l2_max"] and
            values["terminal_relative_l2"] <= criteria["terminal_relative_l2_max"] and
            values["closure_rms"] <= criteria["closure_rms_max"] and
            values["step_residual_norm_max"] <= criteria["step_residual_norm_max"]
        )
    identity = _assessment_identity()
    identity["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    identity["training_observations_sha256"] = source._checkpoint_record["observations_sha256"]
    accuracy={"profile":plan["profile"],"metrics":metrics,"criteria":criteria,
              "training":training_measurements,"case_passed":case_passed,
              "scope":plan["interpretation"]}
    from .gates import accuracy_checks
    accuracy["checks"]=accuracy_checks(accuracy)
    accuracy["passed"]=all(accuracy["checks"].values())
    return _finite_report({
        "accuracy": {
            **accuracy,
        },
        "identity": identity,
        "independence": {
            "training_config": asdict(source.config), "evaluation_config": asdict(config),
            "held_out_cases": sum(case["held_out"] for case in plan["cases"]),
            "analytical_reference": "A * sin(pi*x) * exp(-decay_rate*t)",
            "parameters_frozen": True, "training_uses_closure_labels": False,
            "norm_uses_solver_assembly": False,
        },
        "reload": reload_report,
    })


def _orders(errors: list[float]) -> list[float]:
    return [math.log(coarse / fine, 2) for coarse, fine in zip(errors[:-1], errors[1:])]


def _relative_error(value: torch.Tensor, reference: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(reference)
    if float(denominator) <= torch.finfo(reference.dtype).eps:
        raise ValueError("independent reference norm is too small")
    return float(torch.linalg.vector_norm(value - reference) / denominator)


def _linear_model(config: TemporalConfig, beta: float = 0.0) -> TemporalHybrid:
    model = TemporalHybrid(config, forcing=lambda x, t: torch.zeros_like(x))
    model.closure = lambda y, t, theta=None, x=None: beta * y
    return model


def operator_assessment() -> dict:
    """Check the assembled operators independently of trained checkpoints.

    On the uniform P1 grid, the first sine mode has generalized eigenvalue
    6*(1-cos(pi*h))/(h*h*(2+cos(pi*h))).  Its exact scalar recurrence and
    exponential semidiscrete evolution do not call the production residual.
    """
    plan = protocol()
    criteria = plan["operator_criteria"]
    base = TemporalConfig(n_elements=4, time_steps=4, t_final=0.1,
                          hidden_width=2, hidden_depth=1, newton_tolerance=1e-12,
                          quadrature_order=7)
    recurrence_errors = []
    for stage in (0.0, 0.35, 0.5, 1.0):
        for beta in (0.0, -0.7):
            model = _linear_model(replace(base, theta=stage), beta)
            states = model.forward()
            h = 1.0 / model.config.n_elements
            eigenvalue = 6.0 * (1.0 - math.cos(math.pi * h)) / (h*h*(2.0 + math.cos(math.pi*h)))
            z = model.config.dt * (eigenvalue - beta)
            amplification = (1.0 - (1.0 - stage) * z) / (1.0 + stage * z)
            powers = torch.arange(model.config.time_steps + 1, dtype=model.dtype)
            reference = amplification**powers[:, None] * torch.sin(math.pi * model.mesh.x)
            recurrence_errors.append(float((states - reference).abs().max()))
    time_errors = {}
    for name, stage in (("crank_nicolson", 0.5), ("backward_euler", 1.0)):
        errors = []
        for count in (8, 16, 32):
            model = _linear_model(replace(base, theta=stage, time_steps=count))
            states = model.forward()
            h = 1.0 / model.config.n_elements
            eigenvalue = 6.0 * (1.0 - math.cos(math.pi*h)) / (h*h*(2.0 + math.cos(math.pi*h)))
            exact = torch.sin(math.pi * model.mesh.x) * math.exp(-eigenvalue * model.config.t_final)
            errors.append(_relative_error(states[-1], exact))
        time_errors[name] = errors
    spatial_errors = []
    for count in (8, 16, 32):
        config = replace(base, n_elements=count, time_steps=1, t_final=1.0)
        model = TemporalHybrid(config, forcing=lambda x, t: math.pi**2 * torch.sin(math.pi*x))
        model._set_parameters(torch.zeros_like(model.net.pack()))
        values = trajectory_metrics(model, model.forward(), amplitude=1.0, decay_rate=0.0)
        spatial_errors.append(values["terminal_l2_error"])
    gradient_model = TemporalHybrid(replace(base, n_elements=5, theta=0.35))
    parameters = torch.linspace(-0.4, 0.6, gradient_model.net.pack().numel(), dtype=gradient_model.dtype)
    gradient_model._set_parameters(parameters)
    adjoint = gradient_model.discrete_adjoint(parameters)["gradient"]
    finite_difference = gradient_model.finite_difference_gradient(parameters, epsilon=1e-5)
    gradient_error = _relative_error(adjoint, finite_difference)
    direction = torch.cos(torch.arange(1, parameters.numel()+1, dtype=gradient_model.dtype))
    direction = direction / torch.linalg.vector_norm(direction)
    initial_loss = gradient_model.trajectory_loss(gradient_model.forward(parameters))
    directional_derivative = torch.dot(adjoint, direction)
    remainders = []
    for step in (0.02, 0.01, 0.005, 0.0025):
        loss = gradient_model.trajectory_loss(gradient_model.forward(parameters + step * direction))
        remainders.append(float(abs(loss - initial_loss - step * directional_derivative)))
    quadrature_results = []
    for order in (3, 5, 7):
        model = TemporalHybrid(replace(gradient_model.config, quadrature_order=order))
        model._set_parameters(parameters)
        quadrature_results.append(model.discrete_adjoint())
    quadrature_state_errors = [_relative_error(result["states"], quadrature_results[-1]["states"])
                               for result in quadrature_results[:-1]]
    quadrature_gradient_errors = [_relative_error(result["gradient"], quadrature_results[-1]["gradient"])
                                  for result in quadrature_results[:-1]]
    metrics = {
        "linear_recurrence_max_abs": max(recurrence_errors),
        "linear_recurrence_cases": len(recurrence_errors),
        "crank_nicolson_errors": time_errors["crank_nicolson"],
        "crank_nicolson_orders": _orders(time_errors["crank_nicolson"]),
        "backward_euler_errors": time_errors["backward_euler"],
        "backward_euler_orders": _orders(time_errors["backward_euler"]),
        "spatial_l2_errors": spatial_errors, "spatial_l2_orders": _orders(spatial_errors),
        "gradient_relative_l2": gradient_error, "gradient_checked_parameters": parameters.numel(),
        "gradient_reference_norm": float(torch.linalg.vector_norm(finite_difference)),
        "taylor_remainders": remainders, "taylor_orders": _orders(remainders),
        "quadrature_orders": [3, 5, 7],
        "quadrature_production_order": plan["operator_quadrature"]["production_order"],
        "quadrature_state_relative_l2": quadrature_state_errors,
        "quadrature_gradient_relative_l2": quadrature_gradient_errors,
        "coarse_q3_gradient_meets_production_threshold": (
            quadrature_gradient_errors[0] <= criteria["quadrature_gradient_relative_l2_max"]
        ),
    }
    checks = {
        "linear_recurrence": metrics["linear_recurrence_max_abs"] <= criteria["linear_recurrence_max_abs"],
        "crank_nicolson": min(metrics["crank_nicolson_orders"]) >= criteria["crank_nicolson_order_min"],
        "backward_euler": min(metrics["backward_euler_orders"]) >= criteria["backward_euler_order_min"],
        "spatial_l2": min(metrics["spatial_l2_orders"]) >= criteria["spatial_l2_order_min"],
        "gradient": gradient_error <= criteria["gradient_relative_l2_max"],
        "taylor": min(metrics["taylor_orders"]) >= criteria["taylor_order_min"],
        "quadrature_state": quadrature_state_errors[1] <= criteria["quadrature_state_relative_l2_max"],
        "quadrature_gradient": quadrature_gradient_errors[1] <= criteria["quadrature_gradient_relative_l2_max"],
    }
    return _finite_report({
        "operator_correctness": {
            "profile": plan["profile"], "metrics": metrics, "criteria": criteria,
            "checks": checks, "passed": all(checks.values()),
        },
        "identity": _assessment_identity(),
    })
