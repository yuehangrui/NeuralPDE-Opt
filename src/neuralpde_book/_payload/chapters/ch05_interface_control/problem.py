"""Public manufactured data for the §5.3.2 interface-control extension.

The control variant is the unnumbered paragraph on printed pp. 110--111;
Eq. (5.45) defines the interface feature phi, not an interface control law.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class InterfaceControlProblem:
    """One-dimensional interface problem with scalar trace control.

    The interface is a point in 1-D.  Its L2(Gamma) control is represented by
    one scalar, with the 0-dimensional Hausdorff measure normalized to one.
    The state equation uses ``-beta*y'' = f`` on each open subdomain and
    ``[beta*y'] = flux_jump + u`` at the interface.
    """

    interface: float = 0.5
    beta_minus: float = 1.0
    beta_plus: float = 4.0
    value_jump: float = 0.3
    flux_jump: float = 1.2
    alpha: float = 0.1
    lower: float = -0.15
    upper: float = 0.15
    boundary_left: float = 0.0
    boundary_right: float = 0.0
    state_curvature_minus: float = -1.0
    state_curvature_plus: float = -2.8
    adjoint_curvature_minus: float = -0.01
    adjoint_curvature_plus: float = -0.02

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if not 0.0 < self.interface < 1.0:
            raise ValueError("interface must lie strictly inside (0, 1)")
        if self.beta_minus <= 0.0 or self.beta_plus <= 0.0 or self.alpha <= 0.0:
            raise ValueError("diffusion coefficients and alpha must be positive")
        if not self.lower < self.upper:
            raise ValueError("control bounds must be strictly ordered")

    @property
    def right_length(self):
        return 1.0 - self.interface

    def beta(self, side):
        if side == "minus":
            return self.beta_minus
        if side == "plus":
            return self.beta_plus
        raise ValueError("side must be 'minus' or 'plus'")

    def curvature(self, side, *, adjoint=False):
        if side not in ("minus", "plus"):
            raise ValueError("side must be 'minus' or 'plus'")
        if adjoint:
            return self.adjoint_curvature_minus if side == "minus" else self.adjoint_curvature_plus
        return self.state_curvature_minus if side == "minus" else self.state_curvature_plus

    def forcing(self, side):
        """Piecewise constant f=-beta*y''; the control is interface-only."""
        return -2.0 * self.beta(side) * self.curvature(side)

    def desired_state(self, x, side):
        """Prescribed manufactured y_d, without importing the assessment oracle.

        The public curvature parameters define this fixed data polynomial.
        Training receives only y_d and f, never a target state/adjoint tensor.
        NumPy arrays and Torch tensors both support the arithmetic below.
        """
        beta = self.beta(side)  # Validate the side before selecting curvatures.
        xi, length = self.interface, self.right_length
        bm, bp = self.beta_minus, self.beta_plus
        pm = self.curvature("minus", adjoint=True)
        pp = self.curvature("plus", adjoint=True)
        # Manufacture a consistent data set, then forget its state/adjoint.
        trace_p = -(bp * pp * length + bm * pm * xi) / (bp / length + bm / xi)
        trace_u = min(self.upper, max(self.lower, trace_p / self.alpha))
        am, ap = self.curvature("minus"), self.curvature("plus")
        # Eliminate the two state slopes from the endpoint/jump equations.
        trace_y = (
            bp * (self.boundary_right - self.value_jump - ap * length**2) / length
            + bm * self.boundary_left / xi - bm * am * xi
            - self.flux_jump - trace_u
        ) / (bp / length + bm / xi)
        if side == "minus":
            slope = (trace_y - self.boundary_left - am * xi**2) / xi
            state_data = self.boundary_left + slope * x + am * x*x
        else:
            slope = (self.boundary_right - trace_y - self.value_jump - ap * length**2) / length
            offset = x - xi
            state_data = trace_y + self.value_jump + slope * offset + ap * offset*offset
        return state_data + 2.0 * beta * self.curvature(side, adjoint=True)

