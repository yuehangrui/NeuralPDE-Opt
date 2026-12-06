"""Book 2.2.2 and 2.3.2: y_theta(x) = G(x) + D(x) N_theta(2x-1).

G lifts the Dirichlet data g; D vanishes on the boundary. The input rescaling
belongs to the network, while derivatives are taken in physical coordinates x.
Adapted from ocpde_dl/pinn/func_net.py; architecture and initialization retained.
"""
import torch
from torch import nn


def _gradient_result(y, x):
    """Return a spatial derivative and whether its zero graph needed repair."""
    if not x.requires_grad:
        raise ValueError('Spatial coordinates must require gradients')
    # Keep the ordinary nonlinear autograd path unchanged. Constant fields or
    # derivatives may have no spatial graph; their derivative is zero, while
    # the zero-valued connection to y retains trainable constant parameters.
    if not y.requires_grad:
        return x * 0 + y.sum() * 0, True
    derivative = torch.autograd.grad(
        y, x, torch.ones_like(y), create_graph=True, allow_unused=True,
    )[0]
    if derivative is None:
        return x * 0 + y.sum() * 0, True
    if not derivative.requires_grad:
        return derivative + x * 0 + y.sum() * 0, True
    return derivative, False


def gradient(y, x):
    """Spatial gradient of a pointwise scalar field: (N, 1) -> (N, dim).

    The batch samples must be independent, as in CoordinateMLP. This computes
    derivatives with respect to x, not parameter gradients with respect to theta.
    Constant spatial derivatives keep a zero-valued parameter connection.
    """
    return _gradient_result(y, x)[0]


def laplacian(y, x):
    """Return Delta y with shape (N, 1); retain the graph for training."""
    grad_y, repaired = _gradient_result(y, x)
    terms = []
    for i in range(x.shape[1]):
        second, constant = _gradient_result(grad_y[:, i:i+1], x)
        repaired = repaired or constant
        terms.append(second[:, i:i+1])
    result = sum(terms)
    # A constant offset can disappear from the first derivative entirely.
    # Preserve its zero parameter derivative only on the degenerate path.
    return result + y.sum() * 0 if repaired else result


class CoordinateMLP(nn.Module):
    """Boundary-compatible solution model; ``net`` is the unconstrained MLP.

    The existing ``net.*`` state-dict keys are retained so frozen model weights
    can be loaded without conversion. ``model(x)`` returns y_theta, not N_theta.
    """

    def __init__(self, problem, width, depth):
        super().__init__()
        self.problem = problem
        layers = []
        input_width = problem.dim
        for _ in range(depth):
            layers.extend((nn.Linear(input_width, width), nn.Tanh()))
            input_width = width
        layers.append(nn.Linear(input_width, 1))
        self.net = nn.Sequential(*layers)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        """Physical coordinates x -> neural solution y_theta, shape (N, 1)."""
        return self.problem.lifting(x) + self.problem.boundary_factor(x)*self.net(2*x-1)
