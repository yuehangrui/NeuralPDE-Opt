"""Representative strong-form proximal residuals for book Section 2.5.

The pointwise L2 proximal operators below are applied to the strong inclusion
``-y'' - f + partial R(y) contains 0``.  They are not an implementation of a
general H1-metric proximal map or of the regularized-gap minimax method.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from neuralpde_ch02.models import CoordinateMLP, laplacian


def _nonnegative(value, name, *, positive=False):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(name+" must be a finite scalar") from error
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(name+(" must be positive and finite" if positive else " must be nonnegative and finite"))
    return value


def _finite_tensor(value, name):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise ValueError(name+" must be a floating-point tensor")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(name+" must contain finite values")


def _positive_part(value):
    return value.clamp_min(0) if isinstance(value, torch.Tensor) else np.maximum(value, 0)


@dataclass(frozen=True)
class VIProblem:
    """One-dimensional obstacle or L1 manufactured boundary-value problem.

    The reference solution is C1 and piecewise quadratic, with a dead core on
    [.3,.7] and boundary value .09.  With alpha=2 the L1 source is zero.  For
    other nonnegative alpha the source is adjusted to retain the same reference
    field; source evaluation never calls the exact solution.
    """

    kind: str
    alpha: float = 2.

    def __post_init__(self):
        if self.kind not in ("obstacle", "l1"):
            raise ValueError("kind must be obstacle or l1")
        object.__setattr__(self, "alpha", _nonnegative(self.alpha, "alpha"))

    @property
    def dim(self):
        return 1

    @property
    def name(self):
        return "vi1d_"+self.kind

    def exact(self, x):
        return _positive_part(abs(x-.5)-.2)**2

    def gradient(self, x):
        sign = torch.sign(x-.5) if isinstance(x, torch.Tensor) else np.sign(x-.5)
        return 2*sign*_positive_part(abs(x-.5)-.2)

    def exact_laplacian(self, x):
        outside = abs(x-.5) > .2
        return 2*outside.to(x.dtype) if isinstance(x, torch.Tensor) else 2*outside.astype(float)

    def source(self, x):
        if self.kind == "obstacle":
            return x*0-2
        outside = abs(x-.5) > .2
        outside = outside.to(x.dtype) if isinstance(x, torch.Tensor) else outside.astype(float)
        return (self.alpha-2)*outside

    def obstacle(self, x):
        return x*0

    def lifting(self, x):
        return x*0+.09

    def boundary_factor(self, x):
        return 4*x*(1-x)

    def boundary_points(self, n=None):
        return np.array([[0.], [1.]])


class NonnegativeVIField(CoordinateMLP):
    """Hard-feasible square ansatz for these nonnegative representative states.

    ``y=(sqrt(g)+D*N_theta)^2`` uses only the boundary data and lower bound,
    never the exact field, its contact set or its derivatives.  Unlike clipping,
    squaring preserves a smooth second-coordinate-derivative training graph.
    For the L1 instances with alpha>=1, f>=-alpha everywhere, so truncating
    a candidate's negative part to zero cannot increase the convex energy (and
    preserves its positive boundary data). Its unique minimizer is nonnegative.
    This restriction is not asserted for arbitrary sign-changing L1 data.
    """

    def __init__(self, problem, width, depth):
        if not isinstance(problem, VIProblem) or (problem.kind == "l1" and problem.alpha < 1):
            raise ValueError("nonnegative square ansatz is certified only for these obstacle or alpha>=1 L1 data")
        super().__init__(problem, width, depth)

    def forward(self, x):
        root = self.problem.lifting(x).sqrt()+self.problem.boundary_factor(x)*self.net(2*x-1)
        return root.square()


def project_obstacle(z, lower=0.):
    """Pointwise projection onto the lower obstacle; preserve dtype/device."""
    _finite_tensor(z, "z")
    lower = torch.as_tensor(lower, dtype=z.dtype, device=z.device)
    if not bool(torch.isfinite(lower).all()):
        raise ValueError("obstacle must contain finite values")
    return torch.maximum(z, lower)


def soft_threshold(z, threshold):
    """prox_(threshold*abs)(z), including both signs and threshold endpoints."""
    _finite_tensor(z, "z")
    threshold = _nonnegative(threshold, "threshold")
    return z.sign()*(z.abs()-threshold).clamp_min(0)


def normalized_proximal_residual(y, operator_minus_source, *, kind, tau, alpha=2., obstacle=0.):
    """Return ``[y-prox(y-tau*q)]/tau`` without subtractive cancellation.

    For the obstacle this is ``min((y-psi)/tau, q)``. For scalar L1 it is
    ``clip(y/tau, q-alpha, q+alpha)``. Computing an unscaled difference first
    can incorrectly return zero when ``tau*q`` is below machine resolution.
    """
    tau = _nonnegative(tau, "tau", positive=True)
    _finite_tensor(y, "y")
    _finite_tensor(operator_minus_source, "operator_minus_source")
    if y.shape != operator_minus_source.shape:
        raise ValueError("field and operator must have matching shapes")
    if y.dtype != operator_minus_source.dtype or y.device != operator_minus_source.device:
        raise ValueError("field and operator must share dtype and device")
    scale = torch.as_tensor(tau, dtype=y.dtype, device=y.device)
    if not bool(torch.isfinite(scale)) or not bool(scale > 0):
        raise ValueError("tau must be representable and positive in the field dtype")
    if kind == "obstacle":
        lower = torch.as_tensor(obstacle, dtype=y.dtype, device=y.device)
        if not bool(torch.isfinite(lower).all()):
            raise ValueError("obstacle must contain finite values")
        try:
            lower = torch.broadcast_to(lower, y.shape)
        except RuntimeError as error:
            raise ValueError("obstacle must broadcast to the field shape") from error
        result = torch.minimum((y-lower)/scale, operator_minus_source)
    elif kind == "l1":
        alpha = _nonnegative(alpha, "alpha")
        threshold = torch.as_tensor(alpha, dtype=y.dtype, device=y.device)
        if not bool(torch.isfinite(threshold)):
            raise ValueError("alpha must be representable in the field dtype")
        result = torch.minimum(torch.maximum(y/scale, operator_minus_source-threshold),
                               operator_minus_source+threshold)
    else:
        raise ValueError("kind must be obstacle or l1")
    if not bool(torch.isfinite(result).all()):
        raise ValueError("normalized proximal residual is not finite in the field dtype")
    return result


def proximal_residual(y, operator_minus_source, *, kind, tau, alpha=2., obstacle=0.):
    """Unscaled ``y-prox(y-tau*q)``; objectives use the normalized API directly."""
    tau = _nonnegative(tau, "tau", positive=True)
    return tau*normalized_proximal_residual(y, operator_minus_source, kind=kind,
                                          tau=tau, alpha=alpha, obstacle=obstacle)


class ProximalObjective:
    """Physical quadrature of |r_tau(y_theta)/tau|^2, using no exact labels."""

    def __init__(self, problem, x, weights, tau=.1):
        self.problem = problem
        self.tau = _nonnegative(tau, "tau", positive=True)
        _finite_tensor(x, "x")
        _finite_tensor(weights, "weights")
        if x.ndim != 2 or x.shape[1] != 1 or x.shape != weights.shape or len(x) == 0:
            raise ValueError("points and weights must have matching nonempty (N,1) shapes")
        if x.dtype != weights.dtype or x.device != weights.device:
            raise ValueError("points and weights must share dtype and device")
        if not bool((weights > 0).all()):
            raise ValueError("physical quadrature weights must be positive")
        self.x = x.detach().clone()
        self.weights = weights.detach().clone()
        self.source = problem.source(self.x).detach()

    def __call__(self, model):
        x = self.x.detach().requires_grad_(True)
        y = model(x)
        if y.shape != x.shape:
            raise ValueError("model must return a scalar field with shape (N,1)")
        q = -laplacian(y, x)-self.source
        residual = normalized_proximal_residual(y, q, kind=self.problem.kind, tau=self.tau,
                                                alpha=self.problem.alpha, obstacle=self.problem.obstacle(x))
        return (self.weights*residual.square()).sum()
