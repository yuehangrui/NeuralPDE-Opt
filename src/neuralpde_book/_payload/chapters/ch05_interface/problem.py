"""Public manufactured f/yd for book (5.31)--(5.34), with fixed normal +1.

The manufactured state and adjoint are piecewise quadratic.  Training receives
only their induced source and desired state, never solution labels.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class InterfaceProblem:
    interface: float = .5
    beta_minus: float = 1.
    beta_plus: float = 4.
    value_jump: float = .3
    flux_jump: float = 1.2
    alpha: float = .1
    lower: float = -.15
    upper: float = .15
    boundary_left: float = 0.
    boundary_right: float = 0.

    def __post_init__(self):
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in self.__dict__.values()):
            raise ValueError("Interface data must be finite real scalars")
        if not 0 < self.interface < 1:
            raise ValueError("The interface must be strictly inside (0,1)")
        if min(self.beta_minus, self.beta_plus, self.alpha) <= 0:
            raise ValueError("Positive diffusion and control cost are required")
        if not self.lower < self.upper:
            raise ValueError("Control bounds must be strictly ordered")

    def beta(self, side):
        if side not in ("minus", "plus"):
            raise ValueError("side must be 'minus' or 'plus'")
        return self.beta_minus if side == "minus" else self.beta_plus

    def validate_points(self, x, side):
        self.beta(side)
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != 1 or not len(x):
            raise ValueError("Expected a nonempty [N,1] point tensor")
        if x.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(x).all()):
            raise ValueError("Points must be finite floating-point coordinates")
        low, high = (0., self.interface) if side == "minus" else (self.interface, 1.)
        if bool(((x < low) | (x > high)).any()):
            raise ValueError("Points lie outside the requested closed subdomain")

    def _coefficients(self, adjoint=False):
        # Closed-form elimination of four boundary/jump equations.  The
        # independent NumPy reference instead solves the four-by-four system.
        xi, bm, bp = self.interface, self.beta_minus, self.beta_plus
        dm, dp = (-.2, .3) if adjoint else (-2., -5.6)
        left, right = (0., 0.) if adjoint else (self.boundary_left, self.boundary_right)
        g0, g1 = (0., 0.) if adjoint else (self.value_jump, self.flux_jump)
        c = g0 - right + left + .5*dp - .5*(dp-dm)*xi*xi
        d = g1 - (bp*dp-bm*dm)*xi
        ap = (c-xi*d/bm) / (xi-1-xi*bp/bm)
        am = (bp*ap-d)/bm
        return {"minus": (.5*dm, am, left), "plus": (.5*dp, ap, right-.5*dp-ap)}

    def _manufactured(self, x, side, adjoint=False):
        self.validate_points(x, side)
        quadratic, linear, constant = self._coefficients(adjoint)[side]
        return quadratic*x*x + linear*x + constant

    def forcing(self, x, side):
        """Known f in -beta*y''=u+f; no solution labels enter the loss."""
        adjoint = self._manufactured(x, side, adjoint=True)
        control = (-adjoint/self.alpha).clamp(self.lower, self.upper)
        curvature = -2. if side == "minus" else -5.6
        return -self.beta(side)*curvature-control

    def desired_state(self, x, side):
        state = self._manufactured(x, side)
        curvature = -.2 if side == "minus" else .3
        return state+self.beta(side)*curvature
