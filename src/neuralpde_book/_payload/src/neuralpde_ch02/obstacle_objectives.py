"""Strong pointwise Prox-PINN obstacle residual (not an H1-metric prox).

Gao et al., arXiv:2505.14430, Section 3 Case 1. For q=-Delta y-f,
zero residual is equivalent to gap>=0, q>=0, gap*q=0 a.e.
"""
import math
import torch
from .mesh import make_mesh
from .models import laplacian


def projected_residual(y, q, psi, tau):
    """(y-max(psi,y-tau*q))/tau, evaluated without cancellation."""
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    return torch.minimum((y-psi)/tau, q)


class ObstacleObjective:
    def __init__(self, problem, n, order, tau, device="cpu", dtype=torch.float64):
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        self.tau = tau
        self.problem = problem
        x, weights, _ = make_mesh(problem.dim, n).quadrature(order)
        self.x = torch.as_tensor(x.reshape(-1, problem.dim), device=device, dtype=dtype)
        self.weights = torch.as_tensor(weights.reshape(-1, 1), device=device, dtype=dtype)
        self.f = problem.source(self.x).detach()
        self.psi = problem.obstacle(self.x).detach()

    def __call__(self, model):
        x = self.x.detach().requires_grad_(True)
        y = model(x)
        q = -laplacian(y, x)-self.f
        residual = projected_residual(y, q, self.psi, self.tau)
        return (self.weights*residual.square()).sum()
