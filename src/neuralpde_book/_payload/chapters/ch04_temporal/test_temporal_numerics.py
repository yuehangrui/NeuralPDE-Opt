"""Numerical contracts for the stage-consistent temporal hybrid solver.

These tests are intended for the designated numerical server.  They are added
as executable gates but are not run during the source-only repair turn.
"""

import torch
import pytest

from .temporal import TemporalConfig, TemporalHybrid


def _small_config(**changes):
    values = dict(
        n_elements=3,
        time_steps=2,
        t_final=1.0,
        theta=0.35,
        hidden_width=2,
        hidden_depth=1,
        newton_iterations=20,
        newton_tolerance=1e-11,
        quadrature_order=3,
        dtype="float64",
    )
    values.update(changes)
    return TemporalConfig(**values)


def test_nonlinear_closure_is_evaluated_once_at_theta_stage_state_and_time():
    zero_source = lambda x, t: torch.zeros_like(x)
    problem = TemporalHybrid(_small_config(), forcing=zero_source)
    calls = []

    def nonlinear_closure(y, t, theta=None, x=None):
        calls.append((y.detach().clone(), torch.as_tensor(t).detach().clone(), x.detach().clone()))
        return y.square() + t

    problem.closure = nonlinear_closure
    y_old = torch.tensor([0.2, -0.1], dtype=problem.dtype)
    y_new = torch.tensor([0.8, 0.5], dtype=problem.dtype)
    t_old = torch.tensor(0.1, dtype=problem.dtype)
    t_new = torch.tensor(0.9, dtype=problem.dtype)
    theta_time = problem.config.theta
    y_stage = (1.0 - theta_time) * y_old + theta_time * y_new
    t_stage = (1.0 - theta_time) * t_old + theta_time * t_new
    yq_stage = problem._interpolate_to_quadrature(y_stage)

    residual = problem.residual(y_new, y_old, t_new, t_old)
    expected = (
        problem.mesh.mass @ ((y_new - y_old) / (t_new - t_old))
        + problem.mesh.stiffness @ y_stage
        - problem._assemble_quadrature_load(yq_stage.square() + t_stage)
    )
    torch.testing.assert_close(residual, expected, rtol=1e-12, atol=1e-12)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0][0], yq_stage)
    torch.testing.assert_close(calls[0][1], t_stage)
    torch.testing.assert_close(calls[0][2], problem.quadrature_x)

    endpoint_average = (
        theta_time
        * (problem._interpolate_to_quadrature(y_new).square() + t_new)
        + (1.0 - theta_time)
        * (problem._interpolate_to_quadrature(y_old).square() + t_old)
    )
    old_endpoint_residual = (
        problem.mesh.mass @ ((y_new - y_old) / (t_new - t_old))
        + problem.mesh.stiffness @ y_stage
        - problem._assemble_quadrature_load(endpoint_average)
    )
    assert not torch.allclose(residual, old_endpoint_residual, rtol=1e-8, atol=1e-10)


def test_frozen_gauss_rule_integrates_constant_p1_load_exactly():
    problem = TemporalHybrid(_small_config(quadrature_order=2), forcing=lambda x, t: torch.zeros_like(x))
    constant = torch.full_like(problem.quadrature_x, 2.5)
    load = problem._assemble_quadrature_load(constant)
    expected = torch.full_like(problem.mesh.x, 2.5 * problem.mesh.h)
    torch.testing.assert_close(load, expected, rtol=1e-12, atol=1e-12)


def test_discrete_adjoint_gradient_matches_selected_central_differences():
    problem = TemporalHybrid(
        _small_config(n_elements=2, time_steps=2, hidden_width=1, quadrature_order=2)
    )
    observations = problem.exact_trajectory()
    check = problem.gradient_check(
        observations=observations,
        epsilon=1e-5,
        indices=(0, 1, 3),
    )
    assert check["checked_parameters"] == 3
    assert check["max_absolute_error"] < 5e-4


def test_checkpoint_reload_recomputes_trajectory_and_adjoint_gradient(tmp_path):
    problem = TemporalHybrid(_small_config(n_elements=2, time_steps=1, quadrature_order=2))
    observations = problem.exact_trajectory()
    training = problem.train(observations, epochs=1, learning_rate=1e-5, seed=7)
    checkpoint = tmp_path / "temporal.pt"
    problem.save_checkpoint(checkpoint, observations, training=training)
    report = TemporalHybrid.verify_saved_checkpoint(checkpoint)
    assert report["passed"]
    assert report["trajectory_match"]
    assert report["gradient_match"]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_forward_rejects_non_finite_parameters_and_initial_state_before_advancing(bad_value):
    problem = TemporalHybrid(_small_config(n_elements=2, time_steps=1))

    def unexpected_step(*args, **kwargs):
        raise AssertionError("non-finite inputs must be rejected before the time step")

    problem._step = unexpected_step
    bad_parameters = torch.full_like(problem.net.pack(), bad_value)
    with pytest.raises(ValueError, match="finite"):
        problem.forward(theta=bad_parameters)

    bad_initial = torch.full_like(problem.mesh.x, bad_value)
    with pytest.raises(ValueError, match="finite"):
        problem.forward(initial=bad_initial)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_newton_rejects_non_finite_residual_before_jacobian(bad_value, monkeypatch):
    problem = TemporalHybrid(_small_config(n_elements=2, time_steps=1))
    problem.closure = lambda y, t, theta=None, x=None: torch.full_like(y, bad_value)

    def unexpected_jacobian(*args, **kwargs):
        pytest.fail("a non-finite residual must fail before Jacobian assembly")

    monkeypatch.setattr(torch.autograd.functional, "jacobian", unexpected_jacobian)
    y_old = torch.zeros_like(problem.mesh.x)
    with pytest.raises(ValueError, match="finite"):
        problem._step(y_old, problem.times[0], problem.times[1], problem.net.pack())


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_loss_and_adjoint_reject_non_finite_observations_before_solving(bad_value):
    problem = TemporalHybrid(_small_config(n_elements=2, time_steps=1))
    states = problem.exact_trajectory()
    observations = states.clone()
    observations[1, 0] = bad_value

    with pytest.raises(ValueError, match="finite"):
        problem.trajectory_loss(states, observations)

    def unexpected_forward(*args, **kwargs):
        raise AssertionError("invalid observations must be rejected before the PDE solve")

    problem.forward = unexpected_forward
    with pytest.raises(ValueError, match="finite"):
        problem.discrete_adjoint(observations=observations)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_checkpoint_verification_rejects_non_finite_saved_loss_before_recomputing(bad_value):
    problem = TemporalHybrid(_small_config(n_elements=2, time_steps=1))
    observations = problem.exact_trajectory()
    problem._checkpoint_record = {
        "observations": observations,
        "observations_sha256": "not-used-before-failure",
        "expected_trajectory": observations.clone(),
        "expected_gradient": torch.zeros_like(problem.net.pack()),
        "expected_loss": bad_value,
        "source_identity": {"tree_sha256": "not-used-before-failure"},
    }

    def unexpected_adjoint(*args, **kwargs):
        raise AssertionError("non-finite saved evidence must fail before recomputing")

    problem.discrete_adjoint = unexpected_adjoint
    with pytest.raises(ValueError, match="finite"):
        problem.verify_checkpoint()
