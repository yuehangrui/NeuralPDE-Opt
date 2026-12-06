"""Recompute cached temporal verdicts using only the Python standard library.

Load this file directly with importlib.util.spec_from_file_location when the
numeric package has not been imported.  Saved booleans and saved convergence
orders are never used as acceptance evidence.
"""

import json
import math
from pathlib import Path


def _protocol():
    return json.loads(Path(__file__).with_name("scientific_protocol.json").read_text(encoding="utf-8"))


def _number(value, *, positive=False):
    return (type(value) in (int, float) and math.isfinite(value) and
            (value > 0 if positive else value >= 0))


def _finite_tree(value):
    if isinstance(value, dict):
        return all(_finite_tree(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite_tree(item) for item in value)
    if type(value) in (int, float):
        return math.isfinite(value)
    return value is None or type(value) in (str, bool)


def accuracy_checks(accuracy) -> dict[str, bool]:
    """Return independent boolean checks; malformed evidence returns False.

    The caller accepts iff this result is nonempty and all values are True.
    Identity and file freshness are enforced separately by the caller.
    """
    try:
        if not isinstance(accuracy, dict):
            return {"schema": False}
        plan = _protocol()
        metrics = accuracy.get("metrics")
        if not isinstance(metrics, dict):
            return {"metrics_schema": False}
        checks = {
            "profile": accuracy.get("profile") == plan["profile"],
            "declared_criteria": accuracy.get("criteria") == plan["criteria"],
            "case_names": set(metrics) == {case["name"] for case in plan["cases"]},
            "finite_metrics": _finite_tree(metrics),
        }
        training=accuracy.get("training",{})
        expected=plan["training"]
        if not isinstance(training,dict):
            training={}
        iterations=training.get("iterations")
        checks["training_optimizer"]=training.get("optimizer")==expected["optimizer"]
        checks["training_budget"]=(type(iterations) is int and 0<=iterations<=expected["epochs"]
                                   and training.get("max_iterations")==expected["epochs"])
        checks["training_seed"]=(type(training.get("seed")) is int
                                 and training["seed"] in expected["seeds"])
        checks["training_loss"]=_number(training.get("loss")) and training["loss"]<=expected["loss_tolerance"]
        checks["training_gradient"]=_number(training.get("gradient_norm")) and training["gradient_norm"]<=expected["gradient_tolerance"]
        names = ("space_time_relative_l2", "terminal_relative_l2", "closure_rms",
                 "step_residual_norm_max")
        for case in plan["cases"]:
            prefix = case["name"]
            values = metrics.get(prefix)
            if not isinstance(values, dict):
                checks[prefix + ":schema"] = False
                continue
            checks[prefix + ":held_out"] = values.get("held_out") is case["held_out"]
            for name in names:
                value = values.get(name)
                threshold = name if name.endswith("_max") else name + "_max"
                checks[prefix + ":" + name] = bool(
                    _number(value) and value <= plan["criteria"][threshold]
                )
        return checks
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return {"valid_evidence": False}


def _observed_orders_pass(errors, minimum, count):
    if not isinstance(errors, list) or len(errors) != count or not all(
        _number(value, positive=True) for value in errors
    ):
        return False
    return all(math.log(a / b, 2) >= minimum for a, b in zip(errors[:-1], errors[1:]))


def operator_checks(evidence) -> dict[str, bool]:
    """Recompute the operator gate, including orders from the raw errors."""
    try:
        if not isinstance(evidence, dict) or not isinstance(evidence.get("metrics"), dict):
            return {"schema": False}
        plan = _protocol()
        bounds = plan["operator_criteria"]
        metrics = evidence["metrics"]
        checks = {
            "profile": evidence.get("profile") == plan["profile"],
            "declared_criteria": evidence.get("criteria") == bounds,
            "finite_metrics": _finite_tree(metrics),
            "linear_recurrence": _number(metrics.get("linear_recurrence_max_abs")) and
                metrics["linear_recurrence_max_abs"] <= bounds["linear_recurrence_max_abs"],
            "linear_recurrence_cases": metrics.get("linear_recurrence_cases") == 8,
            "gradient": _number(metrics.get("gradient_relative_l2")) and
                metrics["gradient_relative_l2"] <= bounds["gradient_relative_l2_max"],
            "gradient_reference_nonzero": _number(metrics.get("gradient_reference_norm"), positive=True),
            "full_gradient_checked": metrics.get("gradient_checked_parameters") == 11,
            "quadrature_orders": metrics.get("quadrature_orders") == [3, 5, 7],
            "quadrature_production_order": metrics.get("quadrature_production_order") ==
                plan["operator_quadrature"]["production_order"],
        }
        for name, field, bound, count in (
            ("crank_nicolson", "crank_nicolson_errors", "crank_nicolson_order_min", 3),
            ("backward_euler", "backward_euler_errors", "backward_euler_order_min", 3),
            ("spatial_l2", "spatial_l2_errors", "spatial_l2_order_min", 3),
            ("taylor", "taylor_remainders", "taylor_order_min", 4),
        ):
            checks[name] = _observed_orders_pass(metrics.get(field), bounds[bound], count)
        for name in ("state", "gradient"):
            values = metrics.get("quadrature_" + name + "_relative_l2")
            checks["quadrature_" + name] = bool(
                isinstance(values, list) and len(values) == 2 and
                all(_number(value) for value in values) and
                values[1] <= bounds["quadrature_" + name + "_relative_l2_max"]
            )
        return checks
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return {"valid_evidence": False}
