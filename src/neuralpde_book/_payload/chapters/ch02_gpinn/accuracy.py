"""Prospective Poisson accuracy checks independent of either training objective.

The reference formulas and finite-difference solve are deliberately independent
of neuralpde_ch02.problems. No result from here enters training or selection.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

PROFILE_PATH = Path(__file__).with_name("accuracy_profile.json")


def _profile():
    raw = PROFILE_PATH.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=8)
def _rule(order):
    import numpy as np
    points, weights = np.polynomial.legendre.leggauss(order)
    return (points+1)/2, weights/2


def minimum_coordinate_distance(left, right):
    """Nearest coordinate distance, including rounded near-duplicates."""
    import numpy as np
    import torch
    if isinstance(left, torch.Tensor):
        left = left.detach().cpu().numpy()
    if isinstance(right, torch.Tensor):
        right = right.detach().cpu().numpy()
    left, right = np.asarray(left).ravel(), np.asarray(right).ravel()
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return 0.
    if not len(left) or not len(right):
        return 1.
    right = np.sort(right)
    insert = np.searchsorted(right, left)
    lower = right[np.clip(insert-1, 0, len(right)-1)]
    upper = right[np.clip(insert, 0, len(right)-1)]
    return float(np.minimum(abs(left-lower), abs(left-upper)).min())


def _derivative(value, x, *, create_graph):
    import torch
    if not value.requires_grad:
        return torch.zeros_like(x)
    derivative = torch.autograd.grad(value.sum(), x, create_graph=create_graph,
                                     retain_graph=True, allow_unused=True)[0]
    return torch.zeros_like(x) if derivative is None else derivative


def _location(model):
    import torch
    parameter = next(model.parameters(), None) if isinstance(model, torch.nn.Module) else None
    if parameter is None:
        return torch.device("cpu"), torch.float64
    return parameter.device, parameter.dtype


def _physical_integrals(model, order):
    import numpy as np
    import torch
    device, dtype = _location(model)
    nodes, weights = _rule(order)
    with torch.enable_grad():
        x = torch.tensor(nodes[:, None], device=device, dtype=dtype, requires_grad=True)
        values = model(x)
        if values.shape != x.shape:
            raise ValueError("Poisson accuracy requires one scalar per coordinate")
        first = _derivative(values, x, create_graph=True)
        second = _derivative(first, x, create_graph=False)
        prediction = values.detach().cpu().numpy().ravel()
        derivative = first.detach().cpu().numpy().ravel()
        residual = -second.detach().cpu().numpy().ravel()-math.pi**2*np.sin(math.pi*nodes)
    exact = nodes+np.sin(math.pi*nodes)
    exact_derivative = 1+math.pi*np.cos(math.pi*nodes)
    l2 = float(np.sqrt(np.dot(weights, (prediction-exact)**2)))
    h1 = float(np.sqrt(np.dot(weights, (derivative-exact_derivative)**2)))
    residual_l2 = float(np.sqrt(np.dot(weights, residual**2)))
    return dict(l2_abs=l2, h1_seminorm_abs=h1, strong_residual_l2=residual_l2,
                l2_relative=l2/math.sqrt(5/6+2/math.pi),
                h1_seminorm_relative=h1/math.sqrt(1+math.pi**2/2),
                strong_residual_relative=residual_l2/(math.pi**2/math.sqrt(2)))


@lru_cache(maxsize=8)
def finite_difference_reference(cells):
    """Thomas solve of -u''=f with u(0)=0, u(1)=1; no exact-state API."""
    import numpy as np
    if type(cells) is not int or cells < 4:
        raise ValueError("cells must be an integer at least four")
    x = np.linspace(0., 1., cells+1)
    rhs = math.pi**2*np.sin(math.pi*x[1:-1])/cells**2
    rhs[-1] += 1.
    diagonal = np.full(cells-1, 2.)
    for index in range(1, cells-1):
        multiplier = -1/diagonal[index-1]
        diagonal[index] += multiplier
        rhs[index] -= multiplier*rhs[index-1]
    state = np.empty(cells+1)
    state[0], state[-1] = 0., 1.
    state[-2] = rhs[-1]/diagonal[-1]
    for index in range(cells-3, -1, -1):
        state[index+1] = (rhs[index]+state[index+2])/diagonal[index]
    x.setflags(write=False)
    state.setflags(write=False)
    return x, state


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    return isinstance(value, (str, bool))


def assess_accuracy(metrics):
    """Fail closed on missing/nonfinite metrics and apply the frozen profile."""
    if not isinstance(metrics, dict):
        metrics = {}
    profile, digest = _profile()
    thresholds = profile["thresholds"]

    def bounded(key, limit):
        value = metrics.get(key)
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= limit

    orders = metrics.get("fd_convergence_orders", [])
    distance = metrics.get("minimum_validation_distance", 0.)
    stability = all(bounded(key, thresholds["stability_absolute_slack"])
                    for key in ("l2_stability_violation", "h1_stability_violation"))
    criteria = {
        "profile_identity": metrics.get("profile_sha256") == digest,
        "finite_metrics": bool(metrics) and _finite(metrics),
        "independent_evaluation": type(distance) in (int, float) and math.isfinite(distance)
                                  and distance > thresholds["minimum_point_distance"],
        "l2_relative": bounded("l2_relative", thresholds["l2_relative"]),
        "h1_seminorm_relative": bounded("h1_seminorm_relative", thresholds["h1_seminorm_relative"]),
        "strong_residual_relative": bounded("strong_residual_relative", thresholds["strong_residual_relative"]),
        "boundary": bounded("boundary_max", thresholds["boundary_max"]),
        "quadrature_refinement": bounded("refinement_delta_max", thresholds["refinement_delta_max"]),
        "finite_difference_reference": bounded("fd_reference_l2_relative", thresholds["fd_reference_l2_relative"]),
        "finite_difference_agreement": bounded("fd_model_l2_relative", thresholds["fd_model_l2_relative"]),
        "finite_difference_convergence": isinstance(orders, list) and len(orders) == 2 and all(
            type(order) in (int, float) and math.isfinite(order)
            and thresholds["fd_convergence_order_min"] <= order <= thresholds["fd_convergence_order_max"]
            for order in orders),
        "poisson_stability": stability,
    }
    return {"profile": profile["profile"], "metrics": metrics,
            "criteria": criteria, "passed": all(criteria.values())}


def evaluate_accuracy(model, training_and_selection_points):
    """Evaluate one fixed model; all points ever used for training/selection matter."""
    import numpy as np
    import torch
    profile, digest = _profile()
    device, dtype = _location(model)
    orders = profile["validation_orders"]
    coarse, refined = (_physical_integrals(model, order) for order in orders)
    metrics = dict(refined)
    metrics.update(profile_sha256=digest,
                   validation_orders=orders,
                   reference_l2_squared=5/6+2/math.pi,
                   reference_h1_seminorm_squared=1+math.pi**2/2,
                   reference_source_l2_squared=math.pi**4/2,
                   minimum_validation_distance=min(minimum_coordinate_distance(
                       _rule(order)[0], training_and_selection_points) for order in orders),
                   refinement_delta_max=max(abs(refined[key]-coarse[key]) for key in (
                       "l2_relative", "h1_seminorm_relative", "strong_residual_relative")),
                   coarse_metrics=coarse)
    with torch.enable_grad():
        boundary = torch.tensor([[0.], [1.]], device=device, dtype=dtype, requires_grad=True)
        values = model(boundary)
        derivative = _derivative(values, boundary, create_graph=False)
        metrics["boundary_max"] = float((values-boundary).abs().max().detach().cpu())
        flux = derivative.detach().cpu().numpy().ravel()*np.array([1., -1.])
    metrics["boundary_outward_flux"] = flux.tolist()
    metrics["flux_balance_abs"] = float(abs(flux.sum()-2*math.pi))
    metrics["boundary_flux_max_error"] = float(np.max(abs(flux-np.array([1+math.pi, math.pi-1]))))
    metrics["l2_stability_violation"] = max(0., refined["l2_abs"]-refined["strong_residual_l2"]/math.pi**2)
    metrics["h1_stability_violation"] = max(0., refined["h1_seminorm_abs"]-refined["strong_residual_l2"]/math.pi)
    reference_errors = []
    for cells in profile["finite_difference_cells"]:
        x, reference = finite_difference_reference(cells)
        weights = np.full(cells+1, 1/cells)
        weights[[0, -1]] *= .5
        truth = x+np.sin(math.pi*x)
        reference_errors.append(float(np.sqrt(np.dot(weights, (reference-truth)**2))/math.sqrt(5/6+2/math.pi)))
    with torch.no_grad():
        prediction = model(torch.tensor(x[:, None].copy(), device=device, dtype=dtype)).cpu().numpy().ravel()
    metrics.update(fd_cells=profile["finite_difference_cells"],
                   fd_reference_errors=reference_errors,
                   fd_reference_l2_relative=reference_errors[-1],
                   fd_model_l2_relative=float(np.sqrt(np.dot(weights, (prediction-reference)**2)/np.dot(weights, reference**2))),
                   fd_convergence_orders=[math.log(reference_errors[index]/reference_errors[index+1], 2)
                                          for index in range(len(reference_errors)-1)])
    return assess_accuracy(metrics)
