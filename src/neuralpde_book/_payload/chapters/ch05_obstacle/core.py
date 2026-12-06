"""Book (5.47), (5.50)--(5.57): neural obstacle control on the unit interval.

The Moreau tracker lives in state-network parameter space. The independent
finite-difference obstacle reference is used for evaluation only. No assertion
of neural global convergence or globally optimal upper-level control is made.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import torch


def _positive(**values):
    for name, value in values.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(name + " must be finite and positive")


@dataclass(frozen=True)
class ObstacleProblem:
    sigma: float = .01
    lower: float = -2.
    upper: float = 2.

    def __post_init__(self):
        _positive(sigma=self.sigma)
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (self.lower, self.upper)) or self.lower >= self.upper):
            raise ValueError("finite ordered control bounds are required")

    @staticmethod
    def source(x):
        return 3 * (torch.sin(2 * math.pi * x) if isinstance(x, torch.Tensor) else np.sin(2 * np.pi * x))

    @staticmethod
    def target(x):
        return .05 * (torch.sin(math.pi * x) if isinstance(x, torch.Tensor) else np.sin(np.pi * x))


def initial_parameters(width=12, seed=0, device="cpu"):
    if type(width) is not int or width < 1 or type(seed) is not int or seed < 0:
        raise ValueError("positive integer width and nonnegative integer seed required")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    state = torch.randn(3 * width + 1, dtype=torch.float64, generator=generator) * .2
    control = torch.randn(3 * width + 1, dtype=torch.float64, generator=generator) * .2
    state[-1], control[-1] = .4, 0.
    return state.to(device), control.to(device)


def _network(parameters, x):
    if parameters.ndim != 1 or (len(parameters) - 1) % 3 or len(parameters) < 4:
        raise ValueError("invalid flattened single-hidden-layer network parameters")
    if x.ndim != 2 or x.shape[1] != 1:
        raise ValueError("coordinates must have shape [N,1]")
    width = (len(parameters) - 1) // 3
    weight, bias, output = parameters[:width], parameters[width:2*width], parameters[2*width:3*width]
    return (torch.tanh(x * weight + bias) * output).sum(1, keepdim=True) + parameters[-1]


def state_field(parameters, x):
    """Admissibility only: y>=0 and y(0)=y(1)=0; not obstacle equilibrium."""
    return x * (1-x) * _network(parameters, x).square()


def control_field(parameters, x, problem):
    return torch.clamp(_network(parameters, x), problem.lower, problem.upper)


def upper_objective(state, control, batch, problem):
    y, u = state_field(state, batch), control_field(control, batch, problem)
    return (.5 * (y - problem.target(batch)).square() + .5 * problem.sigma * u.square()).mean()


def lower_energy(state, control, batch, problem):
    """Uniform-sampling energy on a unit-length domain, without reference labels."""
    x = batch.detach().clone().requires_grad_(True)
    y = state_field(state, x)
    derivative, = torch.autograd.grad(y.sum(), x, create_graph=True)
    return (.5 * derivative.square() - (problem.source(x) + control_field(control, x, problem)) * y).mean()


def _gradient(function, state, control, batch, variable):
    value = function(state, control, batch)
    if value.numel() != 1 or not bool(torch.isfinite(value)):
        raise FloatingPointError("non-finite or nonscalar S2-FOBA objective")
    gradient, = torch.autograd.grad(value, variable, allow_unused=True)
    gradient = torch.zeros_like(variable) if gradient is None else gradient
    if not bool(torch.isfinite(gradient).all()):
        raise FloatingPointError("non-finite S2-FOBA gradient")
    return gradient.detach()


def s2foba_step(state, control, tracker, batch_y, batch_u, upper, lower, *,
                 gamma, penalty, eta, step_y, step_u):
    """One sequential (5.57) step, with a separate caller-supplied control batch.

    Evaluation points: state gradients use old (state,control), tracker uses
    old (tracker,control), and control gradients use NEW state and NEW tracker.
    Detached outputs implement first-order updates without differentiating
    through the optimizer or solving a Hessian system.
    """
    _positive(gamma=gamma, penalty=penalty, eta=eta, step_y=step_y, step_u=step_u)
    if state.shape != tracker.shape or state.numel() == 0 or control.numel() == 0:
        raise ValueError("state/tracker shapes must agree and parameters must be nonempty")
    if not all(bool(torch.isfinite(t).all()) for t in (state, control, tracker)):
        raise ValueError("finite parameters required")
    y, u, z = [p.detach().clone().requires_grad_(True) for p in (state, control, tracker)]
    jy = _gradient(upper, y, u, batch_y, y)
    ey = _gradient(lower, y, u, batch_y, y)
    ez = _gradient(lower, z, u, batch_y, z)
    z_new = (z - eta * (ez + (z-y) / gamma)).detach()
    y_new = (y - step_y * (jy / penalty + ey - (y-z_new) / gamma)).detach()
    y_eval, z_eval = y_new.clone().requires_grad_(True), z_new.clone().requires_grad_(True)
    ju = _gradient(upper, y_eval, u, batch_u, u)
    eu = _gradient(lower, y_eval, u, batch_u, u)
    euz = _gradient(lower, z_eval, u, batch_u, u)
    u_new = (u - step_u * (ju / penalty + eu - euz)).detach()
    if not all(bool(torch.isfinite(p).all()) for p in (y_new, u_new, z_new)):
        raise FloatingPointError("non-finite S2-FOBA update")
    return dict(state=y_new, control=u_new, tracker=z_new)


def refine_fixed_control(state, control, batch, problem, steps=100, lr=.1):
    """Stage 2: lower-energy training only; the learned control stays unchanged."""
    _positive(lr=lr)
    if type(steps) is not int or steps < 1:
        raise ValueError("positive integer refinement steps required")
    y = torch.nn.Parameter(state.detach().clone())
    fixed_control = control.detach().clone()
    optimizer = torch.optim.LBFGS([y], lr=lr, max_iter=steps, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-10, tolerance_change=1e-14)
    before = float(lower_energy(y, fixed_control, batch, problem).detach())
    closure_evaluations = 0

    def closure():
        nonlocal closure_evaluations
        closure_evaluations += 1
        optimizer.zero_grad()
        loss = lower_energy(y, fixed_control, batch, problem)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite fixed-control energy")
        loss.backward()
        return loss

    optimizer.step(closure)
    after = float(lower_energy(y, fixed_control, batch, problem).detach())
    if not math.isfinite(after) or after > before + 1e-12:
        raise RuntimeError("fixed-control refinement failed to reduce its declared energy")
    native = optimizer.state.get(y, {})
    progress = dict(protocol="obstacle-fixed-control-lbfgs-work-v1",
                    requested_iteration_cap=steps,
                    actual_iterations=int(native.get("n_iter", 0)),
                    closure_evaluations=closure_evaluations,
                    native_function_evaluations=int(native.get("func_evals", 0)))
    return dict(state=y.detach().clone(), control=fixed_control,
                energy_before=before, energy_after=after, optimizer_progress=progress)


def obstacle_reference(control, problem, n=64, tol=1e-10, max_iter=300):
    """Independent FD lower-obstacle QP, h*I mass and zero Dirichlet endpoints.

    Reaction = A_h y - f - u is nonnegative. This is a lower-level equilibrium
    reference for a FIXED control, not a globally optimal obstacle control.
    """
    _positive(tol=tol)
    if type(n) is not int or n < 4 or type(max_iter) is not int or max_iter < 1:
        raise ValueError("integer grid>=4 and positive max_iter required")
    control = np.asarray(control, dtype=np.float64)
    if control.shape != (n-1,) or not np.isfinite(control).all():
        raise ValueError("control must be a finite interior field of shape (n-1,)")
    x = np.arange(1, n, dtype=float) / n
    matrix = diags([-np.ones(n-2), 2*np.ones(n-1), -np.ones(n-2)], [-1, 0, 1], format="csr") * n**2
    load = problem.source(x) + control
    y = np.maximum(spsolve(matrix, load), 0.)
    reaction = matrix @ y - load
    seen = set()
    converged = False
    for iteration in range(1, max_iter+1):
        active = reaction - 2*n**2 * y > 0
        key = active.tobytes()
        if key in seen:
            raise RuntimeError("lower-obstacle active-set cycle before KKT convergence")
        seen.add(key)
        free = ~active
        y = np.zeros(n-1)
        if np.any(free):
            y[free] = spsolve(matrix[free][:, free], load[free])
        reaction = matrix @ y - load
        # Retain actual reaction on free nodes as an independent residual.
        primal = float(np.maximum(-y, 0).max())
        dual = float(np.maximum(-reaction, 0).max())
        stationarity = float(np.abs(reaction[free]).max()) if np.any(free) else 0.
        complementarity = float(np.abs(y*reaction).max())
        if max(primal, dual, stationarity, complementarity) <= tol:
            converged = True
            break
    if not converged:
        raise RuntimeError("lower-obstacle reference did not reach KKT tolerance")
    return dict(x=x, y=y, reaction=reaction, converged=True, iterations=iteration,
                primal_violation=primal, dual_violation=dual, stationarity_inf=stationarity,
                complementarity_inf=complementarity,
                energy=float((.5*y @ (matrix @ y) - load @ y) / n))
