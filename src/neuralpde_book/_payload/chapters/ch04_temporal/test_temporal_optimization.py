"""Training termination uses only the training objective and its adjoint."""

import importlib
import importlib.util
import math

import pytest
import torch

from .temporal import TemporalConfig, TemporalHybrid


def _optimizer():
    name = __package__ + ".optimization"
    assert importlib.util.find_spec(name) is not None, "converged temporal training is missing"
    return importlib.import_module(name).train_bfgs


def _model():
    return TemporalHybrid(TemporalConfig(n_elements=3, time_steps=2, hidden_width=2,
                                        hidden_depth=1, newton_tolerance=1e-11))


def test_bfgs_actual_objective_decreases_and_reports_recomputed_adjoint_gradient():
    model = _model()
    result = _optimizer()(model, max_iterations=8, initial_step=1.0, seed=3)
    actual = model.discrete_adjoint()
    assert result["iterations"] > 0
    assert result["loss_history"][-1] < result["loss_history"][0]
    assert all(b <= a for a, b in zip(result["loss_history"][:-1], result["loss_history"][1:]))
    assert result["final_loss"] == pytest.approx(actual["loss"], rel=1e-12)
    assert result["final_gradient_norm"] == pytest.approx(float(torch.linalg.vector_norm(actual["gradient"])), rel=1e-12)
    for step in result["step_history"]:
        assert step["directional_derivative"] < 0
        assert step["new_loss"] <= step["old_loss"] + 1e-4 * step["step_length"] * step["directional_derivative"]


def test_armijo_backtracking_rejects_an_excessive_initial_step():
    result = _optimizer()(_model(), max_iterations=2, initial_step=1e6, seed=3)
    assert result["iterations"] > 0
    assert result["step_history"][0]["line_search_evaluations"] > 1
    assert result["loss_history"][-1] < result["loss_history"][0]


def test_training_budget_does_not_report_convergence_when_gradient_target_fails():
    result = _optimizer()(_model(), max_iterations=1, seed=3,
                          loss_tolerance=1.0, gradient_tolerance=1e-30)
    assert result["iterations"] == 1
    assert result["final_loss"] < 1.0
    assert result["final_gradient_norm"] > 1e-30
    assert not result["converged"]
    assert result["stop_reason"] == "iteration_budget"


def test_training_budget_does_not_report_convergence_when_loss_target_fails():
    result = _optimizer()(_model(), max_iterations=1, seed=3,
                          loss_tolerance=1e-30, gradient_tolerance=1.0)
    assert result["final_gradient_norm"] < 1.0
    assert result["final_loss"] > 1e-30
    assert not result["converged"]


def test_training_stops_without_update_when_both_training_targets_are_met():
    result = _optimizer()(_model(), max_iterations=3, seed=3,
                          loss_tolerance=1.0, gradient_tolerance=1.0)
    assert result["converged"]
    assert result["iterations"] == 0
    assert result["stop_reason"] == "training_targets"


def test_bfgs_reset_and_training_are_reproducible_for_the_declared_seed():
    first, second = _model(), _model()
    a = _optimizer()(first, max_iterations=3, seed=4)
    b = _optimizer()(second, max_iterations=3, seed=4)
    torch.testing.assert_close(first.net.pack(), second.net.pack(), rtol=0, atol=0)
    assert a["loss_history"] == b["loss_history"]
