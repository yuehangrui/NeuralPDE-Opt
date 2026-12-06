"""Fixed-network VI diagnostics on independent physical quadrature.

Energy growth is an inequality for these VIs.  The Poisson energy-gap equality
is deliberately not used as an acceptance identity.
"""
import math

import numpy as np
import torch

from neuralpde_ch02.mesh import make_mesh
from neuralpde_ch02.models import gradient, laplacian

from .core import _nonnegative, normalized_proximal_residual


def evaluate_vi(model, problem, n=200, order=6, tau=.1, batch=4096):
    """Measure errors, proximal/KKT residuals and energy without updating model.

    n counts intervals, not samples.  The reference field is used only here,
    never by ProximalObjective.  Contact endpoints are not special quadrature
    inputs: an independently chosen grid can resolve or cross them normally.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer >=2")
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError("batch must be a positive integer")
    tau = _nonnegative(tau, "tau", positive=True)
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    dtype = parameter.dtype if parameter is not None else torch.float64
    mesh = make_mesh(1, n)
    points, weights, _ = mesh.quadrature(order)
    points, weights = points.reshape(-1, 1), weights.reshape(-1, 1)
    fields, derivatives, operators, residuals = [], [], [], []
    with torch.enable_grad():
        for start in range(0, len(points), batch):
            x = torch.as_tensor(points[start:start+batch], dtype=dtype, device=device).requires_grad_(True)
            y = model(x)
            if y.shape != x.shape:
                raise ValueError("model must return a scalar field with shape (N,1)")
            dy = gradient(y, x)
            q = -laplacian(y, x)-problem.source(x)
            r = normalized_proximal_residual(y, q, kind=problem.kind, tau=tau,
                                             alpha=problem.alpha, obstacle=problem.obstacle(x))
            for collection, value in ((fields, y), (derivatives, dy), (operators, q), (residuals, r)):
                collection.append(value.detach().cpu().numpy())
    y, dy, q, residual = (np.concatenate(values) for values in (fields, derivatives, operators, residuals))
    if not all(np.isfinite(value).all() for value in (y, dy, q, residual)):
        raise ValueError("nonfinite VI field or derivatives")
    exact, exact_dy, source = problem.exact(points), problem.gradient(points), problem.source(points)

    def squared_norm(value):
        return float(np.sum(weights*value**2))

    l2_squared = squared_norm(y-exact)
    h1_squared = squared_norm(dy-exact_dy)
    density = .5*dy**2-source*y
    exact_density = .5*exact_dy**2-source*exact
    if problem.kind == "l1":
        density = density+problem.alpha*np.abs(y)
        exact_density = exact_density+problem.alpha*np.abs(exact)
    energy = float(np.sum(weights*density))
    exact_energy = float(np.sum(weights*exact_density))
    boundary = torch.as_tensor(problem.boundary_points(), dtype=dtype, device=device)
    with torch.no_grad():
        boundary_max = float((model(boundary)-problem.lifting(boundary)).abs().max().cpu())
    result = dict(
        kind=problem.kind, validation_n=n, validation_order=order, tau=tau,
        l2_abs=math.sqrt(l2_squared),
        l2_rel=math.sqrt(l2_squared)/max(math.sqrt(squared_norm(exact)), 1e-14),
        h1_semi_abs=math.sqrt(h1_squared),
        h1_semi_rel=math.sqrt(h1_squared)/max(math.sqrt(squared_norm(exact_dy)), 1e-14),
        boundary_max=boundary_max,
        prox_residual_scaled_l2=math.sqrt(squared_norm(residual)),
        prox_residual_scaled_max=float(np.max(np.abs(residual))),
        energy=energy, exact_energy=exact_energy, energy_gap=energy-exact_energy,
        energy_growth_slack=energy-exact_energy-.5*h1_squared,
    )
    if problem.kind == "obstacle":
        clearance = y-problem.obstacle(points)
        result.update(
            primal_violation_max=float(np.maximum(-clearance, 0).max()),
            primal_violation_l2=math.sqrt(squared_norm(np.minimum(clearance, 0))),
            dual_violation_l2=math.sqrt(squared_norm(np.minimum(q, 0))),
            complementarity_l1=float(np.sum(weights*np.abs(clearance*q))),
        )
    if not all(math.isfinite(value) for value in result.values() if isinstance(value, (int, float))):
        raise ValueError("nonfinite VI diagnostic")
    return result
