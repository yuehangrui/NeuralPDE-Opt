"""Two-sided neural KKT fields with a shared adjoint trace parameter."""

import torch
from torch import nn


def _mlp(width):
    return nn.Sequential(
        nn.Linear(1, width, dtype=torch.float64), nn.Tanh(),
        nn.Linear(width, width, dtype=torch.float64), nn.Tanh(),
        nn.Linear(width, 1, dtype=torch.float64),
    )


class InterfaceControlNet(nn.Module):
    """Hard external/value traces and one learned, shared adjoint trace.

    In one spatial dimension Gamma is a point, so the trace control is one
    scalar.  The KKT projection is ``u=P_[lower,upper](p(xi)/alpha)`` as in
    the manuscript's adjoint convention.
    """

    def __init__(self, problem, width=24, seed=0):
        super().__init__()
        if type(width) is not int or width < 2:
            raise ValueError("width must be an integer >= 2")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be a uint32 integer")
        self.problem, self.width, self.seed = problem, width, seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.state_minus = _mlp(width)
            self.state_plus = _mlp(width)
            self.adjoint_minus = _mlp(width)
            self.adjoint_plus = _mlp(width)
            self.state_trace_minus = nn.Parameter(torch.zeros((), dtype=torch.float64))
            self.adjoint_trace = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def _validate_points(self, x, side):
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != 1 or x.numel() == 0:
            raise ValueError("points must be a nonempty [N,1] tensor")
        if x.dtype != torch.float64 or not bool(torch.isfinite(x).all()):
            raise ValueError("points must be finite float64 coordinates")
        lo, hi = (0.0, self.problem.interface) if side == "minus" else (self.problem.interface, 1.0)
        if side not in ("minus", "plus") or bool(((x < lo) | (x > hi)).any()):
            raise ValueError("points lie outside the requested closed subdomain")

    def fields(self, x, side):
        self._validate_points(x, side)
        problem = self.problem
        xi, length = problem.interface, problem.right_length
        if side == "minus":
            fraction = x / xi
            state_base = problem.boundary_left * (1.0 - fraction) + self.state_trace_minus * fraction
            bubble = x * (xi - x)
            normalized = 2.0 * x - 1.0
            state = state_base + bubble * self.state_minus(normalized)
            adjoint = self.adjoint_trace * fraction + bubble * self.adjoint_minus(normalized)
        else:
            fraction = (x - xi) / length
            trace_plus = self.state_trace_minus + problem.value_jump
            state_base = trace_plus * (1.0 - fraction) + problem.boundary_right * fraction
            bubble = (x - xi) * (1.0 - x)
            normalized = 2.0 * x - 1.0
            state = state_base + bubble * self.state_plus(normalized)
            adjoint = self.adjoint_trace * (1.0 - fraction) + bubble * self.adjoint_plus(normalized)
        control = torch.clamp(
            self.adjoint_trace / problem.alpha, min=problem.lower, max=problem.upper
        ).expand_as(x)
        return {"state": state, "adjoint": adjoint, "control": control}


def _derivative(value, x):
    return torch.autograd.grad(value.sum(), x, create_graph=True)[0]


def kkt_residuals(model, problem, x_minus, x_plus, desired_minus=None, desired_plus=None):
    """Bulk equations plus state controlled-flux and adjoint-flux jumps."""
    result = {}
    targets = {"minus": desired_minus, "plus": desired_plus}
    for side, points in (("minus", x_minus), ("plus", x_plus)):
        model._validate_points(points, side)
        lo, hi = (0.0, problem.interface) if side == "minus" else (problem.interface, 1.0)
        if bool(((points <= lo) | (points >= hi)).any()):
            raise ValueError("bulk points must be strictly inside each subdomain")
        x = points.detach().clone().requires_grad_(True)
        fields = model.fields(x, side)
        state_dxx = _derivative(_derivative(fields["state"], x), x)
        adjoint_dxx = _derivative(_derivative(fields["adjoint"], x), x)
        result["state_" + side] = -problem.beta(side) * state_dxx - problem.forcing(side)
        # Only fixed public problem data enter the KKT loss. In particular,
        # even the fallback path must not call the independent reference.
        yd = targets[side]
        if yd is None:
            yd = problem.desired_state(x.detach(), side)
        yd = torch.as_tensor(yd, dtype=x.dtype, device=x.device).reshape_as(x)
        result["adjoint_" + side] = -problem.beta(side) * adjoint_dxx - fields["state"] + yd

    xi = problem.interface
    xm = x_minus.new_tensor([[xi]], requires_grad=True)
    xp = x_plus.new_tensor([[xi]], requires_grad=True)
    minus = model.fields(xm, "minus")
    plus = model.fields(xp, "plus")
    dym = _derivative(minus["state"], xm)
    dyp = _derivative(plus["state"], xp)
    dpm = _derivative(minus["adjoint"], xm)
    dpp = _derivative(plus["adjoint"], xp)
    expected_state_flux = problem.flux_jump + minus["control"]
    result["controlled_state_flux_jump"] = (
        problem.beta_plus * dyp - problem.beta_minus * dym - expected_state_flux
    )
    result["adjoint_flux_jump"] = problem.beta_plus * dpp - problem.beta_minus * dpm
    result["control_projection"] = minus["control"] - torch.clamp(
        model.adjoint_trace / problem.alpha, min=problem.lower, max=problem.upper
    )
    return result
