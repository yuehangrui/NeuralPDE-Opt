"""Independent state, residual and residual-gradient diagnostics."""
import torch

from neuralpde_ch02.models import gradient, laplacian
from neuralpde_ch02.problems import Poisson
from .objective import quadrature_rule
from .accuracy import evaluate_accuracy, minimum_coordinate_distance


def evaluate_model(model, config, config_id, sources):
    """Evaluate a saved 1-D model on an independent, higher-order rule."""
    problem = Poisson(1)
    points, weights = quadrature_rule(config.validation_order)
    training_points, _ = quadrature_rule(config.train_order)
    native_distance = minimum_coordinate_distance(points, training_points)
    model.eval()
    with torch.enable_grad():
        x = points.detach().clone().requires_grad_(True)
        prediction = model(x)
        derivative = gradient(prediction, x)
        residual = -laplacian(prediction, x) - problem.source(x)
        residual_gradient = gradient(residual, x)
    exact = problem.exact(points)
    exact_gradient = problem.gradient(points)
    l2_sq = (weights * (prediction.detach() - exact).square()).sum()
    h1_sq = (weights * (derivative.detach() - exact_gradient).square()).sum()
    exact_l2_sq = (weights * exact.square()).sum()
    exact_h1_sq = (weights * exact_gradient.square()).sum()
    residual_sq = (weights * residual.detach().square()).sum()
    residual_gradient_sq = (weights * residual_gradient.detach().square()).sum()
    boundary = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    with torch.no_grad():
        boundary_error = (model(boundary) - problem.exact(boundary)).abs().max()
    scalars = (l2_sq, h1_sq, exact_l2_sq, exact_h1_sq, residual_sq,
               residual_gradient_sq, boundary_error)
    if not all(bool(torch.isfinite(value)) for value in scalars):
        raise ValueError("nonfinite independent gPINN evaluation")
    if bool(exact_l2_sq <= 0) or bool(exact_h1_sq <= 0):
        raise ValueError("reference norms must be positive")
    return {
        "schema": "ch02-gpinn-v1",
        "method": config.method,
        "gamma_g": float(config.gamma_g),
        "seed": config.seed,
        "config_id": config_id,
        "source_sha256": sources,
        "l2_relative": float(torch.sqrt(l2_sq / exact_l2_sq)),
        "h1_seminorm_relative": float(torch.sqrt(h1_sq / exact_h1_sq)),
        "strong_residual_l2": float(torch.sqrt(residual_sq)),
        "residual_gradient_l2": float(torch.sqrt(residual_gradient_sq)),
        "boundary_max": float(boundary_error),
        "validation_order": config.validation_order,
        "validation_points": len(points),
        "training_order": config.train_order,
        "training_points": config.train_order,
        "optimizer": "Adam",
        "optimizer_steps": config.adam_steps,
        "reference_used_for_training": False,
        "reference_used_for_selection": False,
        "independent_evaluation": config.validation_order > config.train_order and native_distance > 1e-14,
        "minimum_validation_training_distance": native_distance,
        "accuracy": evaluate_accuracy(model, training_points),
        "scope": "one fixed-grid 1-D manufactured Poisson instance; no superiority claim",
    }
