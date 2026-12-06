"""Lower-obstacle Poisson benchmarks on the unit interval and square.

The sign convention is y >= psi, q = -Delta y - f >= 0 and (y-psi)q = 0.
Only f, psi and the Dirichlet data enter training. The 1D exact solution and
reaction are independent diagnostics. The 2D case uses a converged obstacle
FEM reference rather than claiming an analytic solution.
"""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ObstaclePoisson:
    """-Delta y >= -1, y >= psi, with homogeneous Dirichlet boundary data.

    For dim=1, psi=-1/32 gives the exact contact interval [1/4, 3/4].
    For dim=2, psi=-0.05 gives a nontrivial contact set in the unit square.
    """

    dim: int

    def __post_init__(self):
        if self.dim not in (1, 2):
            raise ValueError("ObstaclePoisson supports dimensions 1 and 2")

    @property
    def name(self):
        return f"obstacle{self.dim}d"

    @property
    def obstacle_level(self):
        return -1.0 / 32 if self.dim == 1 else -0.05

    @property
    def contact_interval(self):
        """Analytic contact interval; only defined in one dimension."""
        self._require_exact()
        return (0.25, 0.75)

    def obstacle(self, x):
        """Lower obstacle psi(x), shape (..., 1), in NumPy or Torch."""
        return x[..., :1] * 0 + self.obstacle_level

    def source(self, x):
        """Constant forcing f=-1, shape (..., 1)."""
        return x[..., :1] * 0 - 1

    def lifting(self, x):
        """Zero Dirichlet lifting G, compatible with the obstacle."""
        return x[..., :1] * 0

    def boundary_factor(self, x):
        """Product of 4*x_i*(1-x_i), vanishing exactly at the boundary."""
        factors = 4 * x * (1 - x)
        if isinstance(x, torch.Tensor):
            result = factors[..., :1]
            for axis in range(1, self.dim):
                result = result * factors[..., axis:axis+1]
            return result
        return np.prod(factors, axis=-1, keepdims=True)

    def boundary_points(self, n=101):
        """Independent boundary evaluation points (not training labels)."""
        if self.dim == 1:
            return np.array([[0.0], [1.0]])
        if n < 2:
            raise ValueError("At least two points per edge are required")
        t = np.linspace(0, 1, n)
        return np.concatenate([
            np.stack((t, t * 0), -1),
            np.stack((t, t * 0 + 1), -1),
            np.stack((t * 0, t), -1),
            np.stack((t * 0 + 1, t), -1),
        ])

    def _require_exact(self):
        if self.dim != 1:
            raise NotImplementedError("The 2D obstacle benchmark requires a FEM reference")

    def exact(self, x):
        """C1 exact 1D solution, with piecewise classical second derivative.

        Values of a classical second derivative at the two free boundaries
        are not part of the pointwise verification contract.
        """
        self._require_exact()
        coordinate = x[..., :1]
        positive = torch.relu if isinstance(x, torch.Tensor) else lambda a: np.maximum(a, 0)
        return self.obstacle(x) + 0.5 * positive(0.25 - coordinate) ** 2 + 0.5 * positive(coordinate - 0.75) ** 2

    def gradient(self, x):
        """Exact 1D spatial derivative, continuous at the free boundaries."""
        self._require_exact()
        coordinate = x[..., :1]
        positive = torch.relu if isinstance(x, torch.Tensor) else lambda a: np.maximum(a, 0)
        return -positive(0.25 - coordinate) + positive(coordinate - 0.75)

    def reaction(self, x):
        """Exact q=-Delta y-f a.e.; interface values are conventional only."""
        self._require_exact()
        coordinate = x[..., :1]
        contact = (coordinate > 0.25) & (coordinate < 0.75)
        if isinstance(x, torch.Tensor):
            return contact.to(dtype=x.dtype)
        return contact.astype(float)
