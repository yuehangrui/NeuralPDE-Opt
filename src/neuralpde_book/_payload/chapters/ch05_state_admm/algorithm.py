"""Z-first state splitting with unscaled multiplier; Eq. (5.28).

Both inner implementations use the declared FD state space, u=A_h y-f.
The exact spectral smooth block is a classical baseline, never a neural solve.
"""

import math
import numpy as np
from scipy.fft import dstn, idstn
from chapters.ch05.reference import Grid


def inner_diagnostics(grid, problem, y, u, z, multiplier, beta):
    _, yd = problem.fields(grid.points)
    state_gradient = y - yd + problem.alpha * grid.apply(u) + multiplier + beta * (y - z)
    control_gradient = problem.alpha * u + grid.solve(y - yd + multiplier + beta * (y - z))
    return dict(
        inner_gradient_l2=float(grid.norm(state_gradient)),
        inner_control_residual_l2=float(grid.norm(control_gradient)),
    )


def exact_inner(grid, problem, z, multiplier, beta):
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("positive finite beta required")
    z, multiplier = grid.check(z), grid.check(multiplier)
    f, yd = problem.fields(grid.points)
    rhs = yd + problem.alpha * grid.apply(f) - multiplier + beta * z
    y = idstn(
        dstn(rhs, type=1, norm="ortho")
        / (1 + beta + problem.alpha * grid.eigenvalues**2),
        type=1, norm="ortho",
    )
    u = grid.apply(y) - f
    diagnostics = inner_diagnostics(grid, problem, y, u, z, multiplier, beta)
    return dict(
        y=y, u=u, solver_kind="classical_exact", **diagnostics,
        inner_converged=diagnostics["inner_control_residual_l2"] <= 1e-9,
        optimizer_iterations=0, function_evaluations=0, parameter_movement_l2=0.0,
    )


def outer_step(grid, problem, beta, old_y, old_multiplier, inner_solver):
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("positive finite beta required")
    old_y, old_multiplier = grid.check(old_y), grid.check(old_multiplier)
    # State projection is FIRST, using the state returned by the previous solve.
    z = np.minimum(old_y + old_multiplier / beta, problem.cap)
    result = dict(inner_solver(z.copy(), old_multiplier.copy()))
    y, u = grid.check(result["y"]), grid.check(result["u"])
    if y.shape != old_y.shape or u.shape != old_y.shape:
        raise ValueError("inner field shape mismatch")
    multiplier = old_multiplier + beta * (y - z)
    result.update(
        y=y, u=u, z=z, multiplier=multiplier,
        # Persist the actual input iterate so a checkpoint can replay the
        # z-first projection, multiplier sign, and state-difference dual norm.
        previous_y=old_y.copy(), previous_multiplier=old_multiplier.copy(),
        primal_l2=float(grid.norm(y - z)),
        # Eq. (5.28) has the z block first; this is NOT beta*||z_new-z_old||.
        dual_l2=float(beta * grid.norm(y - old_y)),
    )
    return result


def _snapshot(step, net, index, score):
    return dict(
        fields={key: np.array(step[key], copy=True) for key in ("y", "u", "z", "multiplier")},
        outer_input={key: np.array(step["previous_" + key], copy=True) for key in ("y", "multiplier")},
        model_state=None if net is None else {
            key: value.detach().cpu().clone() for key, value in net.state_dict().items()
        },
        selected_outer_step=index,
        selection_score=score,
    )


def _converged(config, step):
    """Respect the separately declared outer and smooth-block tolerances."""
    return (step["primal_l2"] <= config.tolerance
            and step["dual_l2"] <= config.tolerance
            and step["inner_control_residual_l2"] <= config.inner_tolerance)


def solve(config):
    """Train/select with residuals only; no reference optimum is accessed here."""
    config.validate()
    grid, problem = Grid(config.grid), config.problem()
    net = None
    if config.inner == "exact":
        inner = lambda z, multiplier: exact_inner(grid, problem, z, multiplier, config.beta)
        solver_kind = "classical_exact"
    else:
        from .models import NeuralInner
        inner = NeuralInner(
            grid, problem, config.beta, config.width, config.depth,
            config.inner_steps, config.seed, config.learning_rate,
            config.inner_tolerance, config.device,
        )
        net, solver_kind = inner.net, "neural_coordinate_fd"
    y = np.zeros((config.grid - 1,) * 2)
    multiplier = np.zeros_like(y)
    history, best, converged = [], None, False
    for index in range(1, config.outer_steps + 1):
        step = outer_step(grid, problem, config.beta, y, multiplier, inner)
        score = math.sqrt(sum(step[key] ** 2 for key in (
            "primal_l2", "dual_l2", "inner_control_residual_l2"
        )))
        if not math.isfinite(score):
            raise FloatingPointError("nonfinite ADMM diagnostics")
        row = {key: value for key, value in step.items() if not isinstance(value, np.ndarray)}
        row.update(outer_step=index, selection_score=score)
        history.append(row)
        converged = _converged(config, step)
        # The loop stops on this iterate's separately scaled tolerances. A
        # smaller unscaled norm from an earlier, unconverged iterate must not
        # discard the result that actually met the stopping contract.
        if converged or best is None or score < best["selection_score"]:
            best = _snapshot(step, net, index, score)
        y, multiplier = step["y"], step["multiplier"]
        if converged:
            break
    last = _snapshot(step, net, index, score)
    # If the budget expires, the residual minimum remains diagnostic evidence
    # and is checked against the same three explicit tolerances.
    selected = history[best["selected_outer_step"] - 1]
    selected_converged = _converged(config, selected)
    return dict(
        **best, last=last, history=history, converged=selected_converged,
        final_iterate_converged=converged, solver_kind=solver_kind,
        formal_convergence_claim=False, exact_resume_supported=False,
    )
