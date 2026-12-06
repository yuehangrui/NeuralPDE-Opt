"""Strong-form PINN and gPINN losses on a fixed one-dimensional rule.

The gPINN penalty differentiates the strong PDE residual with respect to the
physical coordinate. Source terms are evaluated on the graph-bearing input so
their coordinate derivative is included in ``d residual / dx``.
"""
import math
from typing import NamedTuple

import numpy as np
import torch

from neuralpde_ch02.models import gradient, laplacian


class ObjectiveTerms(NamedTuple):
    """Separate scalar contributions to the strong-form objective."""

    total_loss: torch.Tensor
    pinn_loss: torch.Tensor
    residual_gradient_loss: torch.Tensor


class GPINNObjective:
    """Evaluate ``integral(r**2 + gamma_g * (dr/dx)**2)`` in 1-D.

    ``points`` and ``weights`` are fixed physical-coordinate quadrature arrays
    with shape ``(N, 1)``. Setting ``gamma_g=0`` skips the extra derivative and
    returns exactly the vanilla PINN loss.
    """

    def __init__(self, problem, points, weights, gamma_g):
        if getattr(problem, "dim", None) != 1:
            raise ValueError("the gPINN representative supports only 1-D problems")
        if not torch.is_tensor(points) or points.ndim != 2 or points.shape[1] != 1:
            raise ValueError("points must be a tensor with shape (N, 1)")
        if not torch.is_tensor(weights) or weights.shape != points.shape:
            raise ValueError("weights must match points with shape (N, 1)")
        if not points.is_floating_point() or weights.dtype != points.dtype:
            raise ValueError("points and weights must share a floating-point dtype")
        if points.device != weights.device or len(points) == 0:
            raise ValueError("points and weights must share a device and be nonempty")
        if not bool(torch.isfinite(points).all()) or not bool(torch.isfinite(weights).all()):
            raise ValueError("points and weights must be finite")
        if bool(((points <= 0.0) | (points >= 1.0)).any()):
            raise ValueError("collocation points must lie in the open interval (0, 1)")
        if bool((weights <= 0).any()):
            raise ValueError("quadrature weights must be positive")
        if isinstance(gamma_g, bool) or not isinstance(gamma_g, (int, float)) or \
                not math.isfinite(float(gamma_g)) or gamma_g < 0:
            raise ValueError("gamma_g must be finite and nonnegative")
        self.problem = problem
        self.points = points.detach().clone()
        self.weights = weights.detach().clone()
        self.gamma_g = float(gamma_g)

    def residual_components(self, model):
        """Return ``(r, dr/dx)`` with the full spatial derivative graph."""
        x = self.points.detach().clone().requires_grad_(True)
        y = model(x)
        if y.shape != x.shape:
            raise ValueError("model must return one scalar per coordinate")
        # Do not detach the source: its coordinate derivative belongs in dr/dx.
        residual = -laplacian(y, x) - self.problem.source(x)
        residual_gradient = gradient(residual, x)
        return residual, residual_gradient

    def components(self, model):
        """Return the total, vanilla residual and gPINN-gradient losses."""
        x = self.points.detach().clone().requires_grad_(True)
        y = model(x)
        if y.shape != x.shape:
            raise ValueError("model must return one scalar per coordinate")
        residual = -laplacian(y, x) - self.problem.source(x)
        pinn_loss = (self.weights * residual.square()).sum()
        if self.gamma_g == 0.0:
            # This gives an exact PINN reduction, including its parameter graph.
            gradient_loss = pinn_loss.new_zeros(())
            total_loss = pinn_loss
        else:
            residual_gradient = gradient(residual, x)
            gradient_loss = (self.weights * residual_gradient.square()).sum()
            total_loss = pinn_loss + self.gamma_g * gradient_loss
        return ObjectiveTerms(total_loss, pinn_loss, gradient_loss)

    def __call__(self, model):
        return self.components(model).total_loss


def quadrature_rule(order, dtype=torch.float64, device="cpu"):
    """Return Gauss-Legendre coordinates and physical weights on (0, 1)."""
    if isinstance(order, bool) or not isinstance(order, int) or order < 2:
        raise ValueError("quadrature order must be an integer >= 2")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    points = torch.as_tensor(((nodes + 1.0) / 2.0)[:, None], dtype=dtype, device=device)
    physical_weights = torch.as_tensor((weights / 2.0)[:, None], dtype=dtype, device=device)
    return points, physical_weights
