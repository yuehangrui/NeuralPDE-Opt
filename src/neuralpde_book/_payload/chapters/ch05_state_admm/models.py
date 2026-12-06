"""Coordinate state network and genuine finite-budget neural smooth solves.

Spatial derivatives in this representative are FD actions on sampled network
values. This is a discrete state-space method, not a continuous-residual PINN.
"""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .algorithm import inner_diagnostics


class CoordinateState(nn.Module):
    def __init__(self, width=16, depth=2):
        super().__init__()
        if type(width) is not int or width < 2 or type(depth) is not int or depth < 1:
            raise ValueError("width>=2 and depth>=1 required")
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        self.net = nn.Sequential(*layers, nn.Linear(width, 1)).double()

    def forward(self, x):
        weight = 16 * x[:, 0] * (1 - x[:, 0]) * x[:, 1] * (1 - x[:, 1])
        return weight * self.net(2 * x - 1)[:, 0]


def torch_apply(y, n):
    padded = F.pad(y, (1, 1, 1, 1))
    return n * n * (
        4 * y - padded[:-2, 1:-1] - padded[2:, 1:-1]
        - padded[1:-1, :-2] - padded[1:-1, 2:]
    )


def neural_objective(net, grid, problem, z, multiplier, beta):
    parameter = next(net.parameters())
    tensor = lambda value: torch.as_tensor(value, dtype=parameter.dtype, device=parameter.device)
    y = net(tensor(grid.points.reshape(-1, 2))).reshape(grid.n - 1, grid.n - 1)
    f, yd = map(tensor, problem.fields(grid.points))
    u = torch_apply(y, grid.n) - f
    gap = y - tensor(z)
    return (
        0.5 * (y - yd).square() + 0.5 * problem.alpha * u.square()
        + tensor(multiplier) * gap + 0.5 * beta * gap.square()
    ).sum() * grid.h**2


class NeuralInner:
    def __init__(
        self, grid, problem, beta, width=16, depth=2, steps=40, seed=0,
        learning_rate=1.0, tolerance=1e-7, device="cpu",
    ):
        if type(steps) is not int or steps < 1 or type(seed) is not int or seed < 0:
            raise ValueError("positive step budget and nonnegative seed required")
        if any(not math.isfinite(value) or value <= 0 for value in (beta, learning_rate, tolerance)):
            raise ValueError("invalid inner penalty, step or tolerance")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("requested CUDA is unavailable")
        torch.manual_seed(seed)
        self.grid, self.problem, self.beta = grid, problem, beta
        self.steps, self.learning_rate, self.tolerance = steps, learning_rate, tolerance
        self.net = CoordinateState(width, depth).to(device)

    def __call__(self, z, multiplier):
        before = [parameter.detach().clone() for parameter in self.net.parameters()]
        optimizer = torch.optim.LBFGS(
            self.net.parameters(), lr=self.learning_rate, max_iter=self.steps,
            history_size=40, line_search_fn="strong_wolfe",
            tolerance_grad=1e-12, tolerance_change=1e-15,
        )

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = neural_objective(self.net, self.grid, self.problem, z, multiplier, self.beta)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite neural smooth objective")
            loss.backward()
            gradients = [parameter.grad for parameter in self.net.parameters()]
            if any(gradient is None or not bool(torch.isfinite(gradient).all()) for gradient in gradients):
                raise FloatingPointError("invalid neural smooth gradient")
            return loss

        optimizer.step(closure)
        if any(not bool(torch.isfinite(parameter).all()) for parameter in self.net.parameters()):
            raise FloatingPointError("nonfinite neural parameters")
        parameter = next(self.net.parameters())
        with torch.no_grad():
            x = torch.as_tensor(self.grid.points.reshape(-1, 2), dtype=torch.float64, device=parameter.device)
            y = self.net(x).cpu().numpy().reshape(self.grid.n - 1, self.grid.n - 1)
        f, _ = self.problem.fields(self.grid.points)
        u = self.grid.apply(y) - f
        diagnostics = inner_diagnostics(self.grid, self.problem, y, u, z, multiplier, self.beta)
        state = optimizer.state[next(self.net.parameters())]
        movement = sum(float((parameter.detach() - old).square().sum()) for old, parameter in zip(before, self.net.parameters()))
        return dict(
            y=y, u=u, solver_kind="neural_coordinate_fd", **diagnostics,
            inner_converged=diagnostics["inner_control_residual_l2"] <= self.tolerance,
            optimizer_iterations=int(state.get("n_iter", 0)),
            function_evaluations=int(state.get("func_evals", 0)),
            parameter_movement_l2=math.sqrt(movement),
        )
