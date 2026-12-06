"""Sparse *control* cost for a prescribed, non-manufactured elliptic problem.

The physical adjoint is p; the neural field used by workflow is q=p/alpha.
No optimal state, control or adjoint is supplied by this problem definition.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch

from ..ch05.problem import prox_l1_box


@dataclass(frozen=True)
class Problem:
    alpha: float = 0.012
    rho: float = 0.007
    lower: float = -0.7
    upper: float = 0.9

    def __post_init__(self):
        values = (self.alpha, self.rho, self.lower, self.upper)
        if any(isinstance(value, bool) or not math.isfinite(value) for value in values):
            raise ValueError("problem parameters must be finite real numbers")
        if self.alpha <= 0 or self.rho < 0 or self.lower > self.upper:
            raise ValueError("require alpha>0, rho>=0, and lower<=upper")

    def data(self, x):
        """Return the prescribed source f and desired state yd at coordinates x."""
        if isinstance(x, torch.Tensor):
            sin, cos = torch.sin, torch.cos
        else:
            x = np.asarray(x, dtype=np.float64)
            sin, cos = np.sin, np.cos
        source = 0.6 + 0.25 * cos(3 * math.pi * x)
        target = 0.9 * sin(2 * math.pi * x) + 0.10 * sin(math.pi * x)
        return source, target

    def control(self, physical_adjoint):
        """Physical-adjoint convention: u=prox(-p/alpha, rho/alpha)."""
        return prox_l1_box(-physical_adjoint / self.alpha, self.rho / self.alpha,
                           self.lower, self.upper)

    def scaled_control(self, scaled_adjoint):
        """Recover a feasible control from the neural q=p/alpha field."""
        return prox_l1_box(-scaled_adjoint, self.rho / self.alpha,
                           self.lower, self.upper)
