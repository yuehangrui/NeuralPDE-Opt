"""Training-only inverse BFGS with an Armijo line search.

The objective and gradient come exclusively from the supplied observations
and the discrete adjoint.  Assessment cases and closure labels are never read.
"""

from __future__ import annotations

import math

import torch

from .temporal import TemporalHybrid, _require_finite


def train_bfgs(
    model: TemporalHybrid, observations=None, *, max_iterations: int = 200,
    initial_step: float = 1.0, seed: int = 0, loss_tolerance: float = 1e-9,
    gradient_tolerance: float = 1e-7, max_backtracks: int = 20,
) -> dict:
    """Fit until both training targets pass, or report an unmet budget.

    `epochs` in the returned record is the requested iteration budget for
    compatibility with the CLI; `iterations` is the actual accepted count.
    A budget or failed line search still returns finite diagnostics and the
    last accepted parameters, with `converged=False`.
    """
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if type(max_backtracks) is not int or max_backtracks < 1:
        raise ValueError("max_backtracks must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    for name, value in (("initial_step", initial_step), ("loss_tolerance", loss_tolerance),
                        ("gradient_tolerance", gradient_tolerance)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    target = model._observations(observations)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for layer in model.net.layers:
            layer.reset_parameters()
    parameters = model.net.pack().detach().clone()
    identity = torch.eye(parameters.numel(), dtype=model.dtype)
    inverse_hessian = identity.clone()
    current = model.discrete_adjoint(parameters, target)
    losses = [float(current["loss"])]
    gradient_norms = [float(torch.linalg.vector_norm(current["gradient"]))]
    steps = []
    stop_reason = "iteration_budget"
    armijo = 1e-4
    for _ in range(max_iterations):
        gradient = current["gradient"].detach()
        if losses[-1] <= loss_tolerance and gradient_norms[-1] <= gradient_tolerance:
            stop_reason = "training_targets"
            break
        direction = -(inverse_hessian @ gradient)
        directional_derivative = float(torch.dot(gradient, direction))
        if (not bool(torch.isfinite(direction).all()) or
                not math.isfinite(directional_derivative) or directional_derivative >= 0):
            inverse_hessian = identity.clone()
            direction = -gradient
            directional_derivative = -float(torch.dot(gradient, gradient))
        step_length = initial_step
        accepted = False
        for trial in range(max_backtracks):
            candidate = parameters + step_length * direction
            try:
                candidate_loss = float(model.trajectory_loss(model.forward(candidate), target))
            except (RuntimeError, ValueError):
                candidate_loss = math.inf
            if math.isfinite(candidate_loss) and candidate_loss <= (
                losses[-1] + armijo * step_length * directional_derivative
            ):
                accepted = True
                break
            step_length *= 0.5
        if not accepted:
            stop_reason = "line_search_failed"
            break
        updated = model.discrete_adjoint(candidate, target)
        parameter_step = candidate - parameters
        gradient_change = updated["gradient"].detach() - gradient
        curvature = float(torch.dot(parameter_step, gradient_change))
        curvature_scale = float(torch.linalg.vector_norm(parameter_step) *
                                torch.linalg.vector_norm(gradient_change))
        curvature_update = curvature > 1e-12 * curvature_scale and curvature > 0
        if curvature_update:
            rho = 1.0 / curvature
            factor = identity - rho * torch.outer(parameter_step, gradient_change)
            inverse_hessian = (factor @ inverse_hessian @ factor.T +
                               rho * torch.outer(parameter_step, parameter_step))
            inverse_hessian = 0.5 * (inverse_hessian + inverse_hessian.T)
            if not bool(torch.isfinite(inverse_hessian).all()):
                inverse_hessian = identity.clone()
                curvature_update = False
        steps.append({
            "old_loss": losses[-1], "new_loss": float(updated["loss"]),
            "step_length": float(step_length),
            "directional_derivative": directional_derivative,
            "line_search_evaluations": trial + 1,
            "parameter_step_norm": float(torch.linalg.vector_norm(parameter_step)),
            "bfgs_curvature_update": curvature_update,
        })
        parameters = candidate.detach()
        current = updated
        losses.append(float(current["loss"]))
        gradient_norms.append(float(torch.linalg.vector_norm(current["gradient"])))
    converged = losses[-1] <= loss_tolerance and gradient_norms[-1] <= gradient_tolerance
    if converged:
        stop_reason = "training_targets"
    _require_finite(parameters, "trained BFGS parameters")
    model._set_parameters(parameters)
    return {
        "optimizer": "bfgs-armijo", "seed": seed, "epochs": max_iterations,
        "max_iterations": max_iterations, "iterations": len(steps),
        "learning_rate": float(initial_step), "loss_tolerance": float(loss_tolerance),
        "gradient_tolerance": float(gradient_tolerance), "max_backtracks": max_backtracks,
        "armijo_constant": armijo, "backtrack_factor": 0.5,
        "loss_history": losses, "gradient_norm_history": gradient_norms,
        "step_history": steps, "final_loss": losses[-1],
        "final_gradient_norm": gradient_norms[-1],
        "final_step_residual_norms": current["step_residual_norms"],
        "converged": bool(converged), "stop_reason": stop_reason,
    }
