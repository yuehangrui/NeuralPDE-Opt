"""Cache aggregation recomputes scientific verdicts without numeric imports."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent


def _gates():
    path = ROOT / "gates.py"
    assert path.is_file(), "stdlib-only temporal gate verifier is missing"
    specification = importlib.util.spec_from_file_location("temporal_stdlib_gates", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _accuracy():
    plan = json.loads((ROOT / "scientific_protocol.json").read_text(encoding="utf-8"))
    return {
        "profile": plan["profile"], "criteria": plan["criteria"], "passed": False,
        "training": {"loss": 1e-10, "gradient_norm": 1e-8, "optimizer": "bfgs-armijo",
                     "iterations": 12, "max_iterations": 200, "seed": 3},
        "metrics": {case["name"]: {
            "space_time_relative_l2": 0.01, "terminal_relative_l2": 0.01,
            "closure_rms": 0.01, "step_residual_norm_max": 1e-12,
            "held_out": case["held_out"],
        } for case in plan["cases"]},
    }


def test_cached_verdict_is_recomputed_from_norms_not_saved_boolean():
    accuracy = _accuracy()
    checks = _gates().accuracy_checks(accuracy)
    assert checks and all(checks.values())
    accuracy["passed"] = True
    accuracy["metrics"]["low_amplitude_fast_decay"]["terminal_relative_l2"] = 0.5
    assert not all(_gates().accuracy_checks(accuracy).values())


@pytest.mark.parametrize("mutation", ["nonfinite", "missing_case", "weakened_threshold", "wrong_profile", "wrong_held_out"])
def test_cached_accuracy_fails_closed_on_invalid_scientific_evidence(mutation):
    accuracy = _accuracy()
    if mutation == "nonfinite":
        accuracy["metrics"]["training_input_refined"]["closure_rms"] = float("nan")
    elif mutation == "missing_case":
        del accuracy["metrics"]["high_amplitude_slow_decay"]
    elif mutation == "weakened_threshold":
        accuracy["criteria"]["terminal_relative_l2_max"] = 0.2
    elif mutation == "wrong_profile":
        accuracy["profile"] = "other-profile"
    else:
        accuracy["metrics"]["low_amplitude_fast_decay"]["held_out"] = False
    assert not all(_gates().accuracy_checks(accuracy).values())


def test_gate_module_executes_without_importing_numpy_or_torch(monkeypatch):
    import builtins
    original = builtins.__import__

    def no_numeric_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "numpy", "scipy"}:
            pytest.fail(f"cache gate imported numerical runtime {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_numeric_import)
    assert all(_gates().accuracy_checks(_accuracy()).values())


def test_operator_cache_recomputes_gradient_and_orders_from_numeric_evidence():
    gates = _gates()
    plan = json.loads((ROOT / "scientific_protocol.json").read_text(encoding="utf-8"))
    metrics = {
        "linear_recurrence_max_abs": 1e-12, "linear_recurrence_cases": 8,
        "crank_nicolson_errors": [0.016, 0.004, 0.001],
        "backward_euler_errors": [0.04, 0.02, 0.01],
        "spatial_l2_errors": [0.016, 0.004, 0.001],
        "gradient_relative_l2": 1e-8, "gradient_reference_norm": 0.01,
        "gradient_checked_parameters": 11,
        "taylor_remainders": [0.016, 0.004, 0.001, 0.00025],
        "quadrature_orders": [3, 5, 7], "quadrature_production_order": 5,
        "quadrature_state_relative_l2": [1e-6, 1e-10],
        "quadrature_gradient_relative_l2": [1e-4, 1e-10],
    }
    evidence = {"profile": plan["profile"], "criteria": plan["operator_criteria"],
                "metrics": metrics, "passed": False}
    assert all(gates.operator_checks(evidence).values())
    bad = copy.deepcopy(evidence)
    bad["passed"] = True
    bad["metrics"]["crank_nicolson_errors"] = [0.016, 0.012, 0.01]
    bad["metrics"]["crank_nicolson_orders"] = [2.0, 2.0]
    assert not all(gates.operator_checks(bad).values())


@pytest.mark.parametrize("field,value", [("loss", 1e-5), ("gradient_norm", 1e-4),
                                        ("iterations", 201), ("optimizer", "gradient-descent")])
def test_cached_prediction_pass_does_not_hide_unconverged_or_wrong_training(field, value):
    accuracy = _accuracy()
    accuracy["training"][field] = value
    accuracy["passed"] = True
    assert not all(_gates().accuracy_checks(accuracy).values())


@pytest.mark.parametrize("value", [None, [], {}, {"metrics": None}, {"metrics": {}}])
def test_malformed_cached_evidence_returns_false_without_raising(value):
    checks = _gates().accuracy_checks(value)
    assert checks and not all(checks.values())
