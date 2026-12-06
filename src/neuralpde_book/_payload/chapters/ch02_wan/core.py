"""Normalized H1 weak game with nonlinear RBF tests and a projected head.

Only the Poisson forcing and the boundary lift enter this module.  In particular,
the optimization routines never request a reference solution or derivative.
"""
import math

import torch
from torch import nn

from neuralpde_ch02.problems import Poisson


class RBFAdversary(nn.Module):
    """v(x)=4*x*(1-x)*sum_j head_j*exp(-[width_j*(x-centre_j)]**2).

    Centres and log-widths are nonlinear trainable parameters.  The unrestricted
    linear head has an exact best response in the numerically resolved span.
    """

    def __init__(self, width):
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError("test width must be a positive integer")
        self.centres = nn.Parameter(torch.linspace(.08, .92, width)
                                    + .025*torch.randn(width))
        self.log_widths = nn.Parameter(torch.full((width,), math.log(4.))
                                       + .12*torch.randn(width))
        self.head = nn.Parameter(torch.randn(width), requires_grad=False)

    def features(self, x):
        displacement = x-self.centres[None, :]
        gaussian = torch.exp(-(displacement*self.log_widths.exp()[None, :])**2)
        return 4*x*(1-x)*gaussian

    def feature_derivatives(self, x):
        displacement = x-self.centres[None, :]
        precision = self.log_widths.exp()[None, :]**2
        gaussian = torch.exp(-precision*displacement**2)
        return (4*(1-2*x)-8*x*(1-x)*precision*displacement)*gaussian

    def forward(self, x):
        return self.features(x) @ self.head[:, None]

    def hidden_parameters(self):
        return (self.centres, self.log_widths)


def _rule(points, weights):
    if not isinstance(points, torch.Tensor) or not isinstance(weights, torch.Tensor):
        raise TypeError("quadrature points and weights must be tensors")
    if points.ndim != 2 or points.shape[1] != 1 or weights.numel() != points.shape[0]:
        raise ValueError("use interval points (N,1) and one weight per point")
    if points.shape[0] < 2 or not points.is_floating_point():
        raise ValueError("at least two floating point quadrature points are required")
    weights = weights.reshape(-1, 1).to(dtype=points.dtype, device=points.device)
    if not bool(torch.isfinite(points).all() and torch.isfinite(weights).all()):
        raise ValueError("quadrature must be finite")
    if not bool((weights > 0).all()):
        raise ValueError("quadrature weights must be positive")
    return points, weights


def field_derivative(field, points, *, create_graph=True):
    """Evaluate a scalar pointwise field and its physical first derivative."""
    x = points.detach().clone().requires_grad_(True)
    values = field(x)
    if values.shape != x.shape:
        raise ValueError("an interval field must return shape (N,1)")
    if values.requires_grad:
        derivative = torch.autograd.grad(values, x, torch.ones_like(values),
                                         create_graph=create_graph, allow_unused=True)[0]
        if derivative is None:
            derivative = torch.zeros_like(x)
    else:
        derivative = torch.zeros_like(x)
    return values, derivative


def weak_quotient(trial, test, points, weights, epsilon=0.):
    """(integral(u'v'-fv))**2 / (integral(v'**2)+epsilon).

    The default is the homogeneous energy quotient, with no regularization or
    penalty hidden in its denominator.  A zero energy test is inadmissible unless
    the caller explicitly supplies a positive epsilon.
    """
    points, weights = _rule(points, weights)
    if isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    _, du = field_derivative(trial, points)
    v, dv = field_derivative(test, points)
    residual = (weights*(du*dv-Poisson(1).source(points)*v)).sum()
    energy = (weights*dv.square()).sum()
    if not bool(torch.isfinite(energy)) or (epsilon == 0 and float(energy.detach()) <= 0):
        raise ValueError("the test direction must have positive finite H1 energy")
    return residual.square()/(energy+epsilon)


def _test_span(adversary, points, weights):
    """SVD of the weighted derivative matrix, without squaring its condition."""
    phi = adversary.features(points).detach()
    derivative = adversary.feature_derivatives(points).detach()
    matrix = weights.sqrt()*derivative
    _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    # A numerical rank decision, not a ridge term in the mathematical quotient.
    cutoff = torch.finfo(points.dtype).eps*max(matrix.shape)*singular[0]
    keep = singular > cutoff
    if not bool(keep.any()):
        raise ValueError("the RBF test span has no nonzero energy direction")
    return phi, derivative, singular[keep], vh[keep, :]


def _residual_vector(trial, points, weights, phi, derivative, *, create_graph=True):
    _, du = field_derivative(trial, points, create_graph=create_graph)
    return (derivative.T @ (weights*du)-phi.T @ (weights*Poisson(1).source(points))).reshape(-1)


def _reduced_value(trial, points, weights, span):
    phi, derivative, singular, vh = span
    residual = _residual_vector(trial, points, weights, phi, derivative)
    whitened = (vh @ residual)/singular
    return whitened.square().sum()


def refresh_head(trial, adversary, points, weights):
    """Globally maximize the linear-head quotient and give its test unit energy."""
    points, weights = _rule(points, weights)
    phi, derivative, singular, vh = _test_span(adversary, points, weights)
    residual = _residual_vector(trial, points, weights, phi, derivative,
                                create_graph=False).detach()
    coordinates = (vh @ residual)/singular
    norm = torch.linalg.vector_norm(coordinates)
    if float(norm) > 0:
        head = vh.T @ (coordinates/singular/norm)
    else:
        head = vh[0]/singular[0]
    # Normalize using the actual derivative matrix, including cancellation error.
    energy_norm = torch.linalg.vector_norm(weights.sqrt()*(derivative @ head[:, None]))
    if not bool(torch.isfinite(head).all()) or float(energy_norm) <= 0:
        raise FloatingPointError("nonfinite or zero best-response test")
    with torch.no_grad():
        adversary.head.copy_(head/energy_norm)
    return float(weak_quotient(trial, adversary, points, weights).detach())


def ascent_step(trial, adversary, points, weights, rate=.03, max_backtracks=20):
    """Safeguarded hidden-feature ascent, refreshing the exact head each trial.

    The envelope gradient holds the current optimal output head fixed.  A
    backtracking trial is retained only if its newly optimized quotient grows.
    Neither values nor gradients of any trial parameter are updated here.
    """
    points, weights = _rule(points, weights)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("ascent rate must be positive and finite")
    initial = float(weak_quotient(trial, adversary, points, weights).detach())
    baseline = refresh_head(trial, adversary, points, weights)
    hidden = adversary.hidden_parameters()
    saved = [parameter.detach().clone() for parameter in hidden]
    saved_head = adversary.head.detach().clone()
    loss = weak_quotient(trial, adversary, points, weights)
    gradients = torch.autograd.grad(loss, hidden)
    norm = torch.sqrt(sum(gradient.square().sum() for gradient in gradients))
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError("nonfinite adversarial envelope gradient")
    # Avoid an excessive move when a nearly degenerate span amplifies a gradient.
    gradients = [gradient/max(float(norm), 1.) for gradient in gradients]
    accepted, attempts, after = False, 0, baseline
    for attempt in range(max_backtracks):
        attempts = attempt+1
        step = rate*(.5**attempt)
        with torch.no_grad():
            for parameter, old, gradient in zip(hidden, saved, gradients):
                parameter.copy_(old+step*gradient)
            adversary.centres.clamp_(-.5, 1.5)
            adversary.log_widths.clamp_(math.log(.5), math.log(40.))
        candidate = refresh_head(trial, adversary, points, weights)
        if math.isfinite(candidate) and candidate > baseline:
            accepted, after = True, candidate
            break
    if not accepted:
        with torch.no_grad():
            for parameter, old in zip(hidden, saved):
                parameter.copy_(old)
            adversary.head.copy_(saved_head)
    return dict(before=initial, after=after, change=after-initial,
                hidden_gradient_norm=float(norm), hidden_accepted=accepted,
                backtracking_trials=attempts, head_responses=attempts+1)


def descent_step(trial, adversary, points, weights, iterations=20):
    """L-BFGS descent on the reduced quotient at fixed nonlinear test features.

    A temporary best-response head is eliminated by variable projection.  The
    saved adversary (including its head) remains completely unchanged.
    """
    points, weights = _rule(points, weights)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("descent iterations must be a positive integer")
    span = _test_span(adversary, points, weights)
    before = float(_reduced_value(trial, points, weights, span).detach())
    saved = {key: value.detach().clone() for key, value in trial.state_dict().items()}
    optimizer = torch.optim.LBFGS(trial.parameters(), lr=1., max_iter=iterations,
                                  max_eval=3*iterations, history_size=50,
                                  tolerance_grad=1e-12, tolerance_change=1e-15,
                                  line_search_fn="strong_wolfe")
    evaluations = 0

    def closure():
        nonlocal evaluations
        optimizer.zero_grad(set_to_none=True)
        value = _reduced_value(trial, points, weights, span)
        if not bool(torch.isfinite(value)):
            raise FloatingPointError("nonfinite primal WAN objective")
        value.backward()
        if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
               for parameter in trial.parameters()):
            raise FloatingPointError("nonfinite primal WAN gradient")
        evaluations += 1
        return value

    optimizer.step(closure)
    after = float(_reduced_value(trial, points, weights, span).detach())
    accepted = math.isfinite(after) and after <= before
    if not accepted:
        trial.load_state_dict(saved)
        after = before
    first = next(trial.parameters())
    return dict(before=before, after=after, change=after-before, accepted=accepted,
                iterations=int(optimizer.state.get(first, {}).get("n_iter", 0)),
                objective_evaluations=evaluations)
