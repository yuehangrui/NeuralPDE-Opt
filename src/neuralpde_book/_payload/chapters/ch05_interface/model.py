"""Actual soft/hard neural KKT fields; book (5.35)--(5.44).

Both interface traces use the same normal +1.  Hard boundary/value constraints
do not enforce either flux jump; flux residuals remain in the training loss.
"""

import torch
from torch import nn


def _network(width):
    return nn.Sequential(nn.Linear(2, width, dtype=torch.float64), nn.Tanh(),
                         nn.Linear(width, width, dtype=torch.float64), nn.Tanh(),
                         nn.Linear(width, 1, dtype=torch.float64))


class InterfaceNet(nn.Module):
    def __init__(self, problem, formulation="hard", width=16, seed=0):
        super().__init__()
        if formulation not in ("soft", "hard"):
            raise ValueError("Unknown interface formulation")
        if type(width) is not int or width < 2 or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Invalid network width or seed")
        self.problem, self.formulation, self.width, self.seed = problem, formulation, width, seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.state_net = _network(width)
            self.adjoint_net = _network(width)

    def fields(self, x, side):
        problem = self.problem
        problem.validate_points(x, side)
        parameter = next(self.parameters())
        if x.dtype != parameter.dtype or x.device != parameter.device:
            raise ValueError("Coordinates must match model dtype/device")
        if self.formulation == "soft":
            marker = torch.full_like(x, -1. if side == "minus" else 1.)
            inputs = torch.cat((2*x-1, marker), dim=1)
            state, adjoint = self.state_net(inputs), self.adjoint_net(inputs)
        else:
            xi = problem.interface
            phi = xi-x if side == "minus" else torch.zeros_like(x)
            inputs = torch.cat((2*x-1, phi), dim=1)
            h = x*(1-x)
            lifting = (problem.boundary_left*(1-x/xi) if side == "minus" else
                       problem.value_jump*(1-x)/(1-xi)+problem.boundary_right*(x-xi)/(1-xi))
            state = lifting+h*self.state_net(inputs)
            adjoint = h*self.adjoint_net(inputs)
        control = (-adjoint/problem.alpha).clamp(problem.lower, problem.upper)
        return {"state": state, "adjoint": adjoint, "control": control}


def _derivative(value, x):
    return torch.autograd.grad(value.sum(), x, create_graph=True)[0]


def optimality_residuals(model, problem, x_minus, x_plus):
    result = {}
    for side, points in (("minus", x_minus), ("plus", x_plus)):
        problem.validate_points(points, side)
        low, high = (0., problem.interface) if side == "minus" else (problem.interface, 1.)
        if bool(((points <= low) | (points >= high)).any()):
            raise ValueError("Bulk collocation points must be strictly inside each subdomain")
        x = points.detach().clone().requires_grad_(True)
        fields = model.fields(x, side)
        state_dxx = _derivative(_derivative(fields["state"], x), x)
        adjoint_dxx = _derivative(_derivative(fields["adjoint"], x), x)
        result["state_"+side] = -problem.beta(side)*state_dxx-fields["control"]-problem.forcing(x, side)
        result["adjoint_"+side] = -problem.beta(side)*adjoint_dxx-fields["state"]+problem.desired_state(x, side)
    zero, one = x_minus.new_tensor([[0.]]), x_minus.new_tensor([[1.]])
    left, right = model.fields(zero, "minus"), model.fields(one, "plus")
    result["boundary_state"] = torch.cat((left["state"]-problem.boundary_left,
                                          right["state"]-problem.boundary_right))
    result["boundary_adjoint"] = torch.cat((left["adjoint"], right["adjoint"]))
    xm = x_minus.new_tensor([[problem.interface]], requires_grad=True)
    xp = x_plus.new_tensor([[problem.interface]], requires_grad=True)
    minus, plus = model.fields(xm, "minus"), model.fields(xp, "plus")
    result["value_jump_state"] = plus["state"]-minus["state"]-problem.value_jump
    result["value_jump_adjoint"] = plus["adjoint"]-minus["adjoint"]
    result["flux_jump_state"] = (problem.beta_plus*_derivative(plus["state"], xp)
                                 -problem.beta_minus*_derivative(minus["state"], xm)-problem.flux_jump)
    result["flux_jump_adjoint"] = (problem.beta_plus*_derivative(plus["adjoint"], xp)
                                   -problem.beta_minus*_derivative(minus["adjoint"], xm))
    return result
