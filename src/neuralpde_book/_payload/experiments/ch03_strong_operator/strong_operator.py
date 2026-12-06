"""Strong-form physics-informed neural operator for the Chapter 3 example.

The representative discretizes the manuscript's input-distribution loss for
``-epsilon * Delta y + c(x) y = 1`` on the unit square with homogeneous
Dirichlet boundary data.  The reaction coefficient is a smooth, four-parameter
continuous cosine field.  The same parameter vector therefore denotes the same
PDE input on every grid used by the independent-resolution evaluation.

This is a self-contained implementation of the stated residual objective; no
upstream source code is vendored or copied here.  The design is informed by the
strong-residual operator formulation in the book and the public PINO/TensorPILS
literature noted in ``completion-20261201/research/remaining-coverage-literature.md``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import torch


SCHEMA_VERSION = "ch03-strong-operator-v2"
OBJECTIVE_ID = "eq_3.38_discrete_strong"
INPUT_DISTRIBUTION_ID = "smooth_cosine_reaction_k4_uniform_coefficients_v1"
PARAMETER_KEY = "input_parameters"
SAMPLE_ID_KEY = "sample_id"
COEFFICIENT_MODES = ((1, 0), (0, 1), (1, 1), (2, 1))
COEFFICIENT_BASE = 1.25
COEFFICIENT_AMPLITUDE = 0.25
REQUIRED_INPUTS = ("c", "f", "g")
BOUNDARY_QUADRATURE_ID = "composite_trapezoid_unique_corners_weight_h"
BULK_QUADRATURE_ID = "interior_voronoi_rectangle_boundary_cover_v1"


def _finite_scalar(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _as_field(name: str, value: object, reference: torch.Tensor) -> torch.Tensor:
    """Validate one batched nodal field without detaching it from autograd."""

    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if value.ndim != 3 or value.shape != reference.shape:
        raise ValueError(f"{name} must have shape (batch, n+1, n+1)")
    if value.device != reference.device or value.dtype != reference.dtype:
        raise ValueError(f"{name} must share prediction device and dtype")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value


def validate_inputs(prediction: torch.Tensor, inputs: Mapping[str, object]) -> int:
    """Validate a nodal PDE batch and return its grid resolution ``n``."""

    if not isinstance(prediction, torch.Tensor) or prediction.ndim != 3:
        raise ValueError("prediction must have shape (batch, n+1, n+1)")
    if prediction.shape[0] < 1:
        raise ValueError("prediction batch must be nonempty")
    if prediction.shape[1] != prediction.shape[2] or prediction.shape[1] < 3:
        raise ValueError("prediction must use a square grid with n >= 2")
    if not prediction.is_floating_point():
        raise ValueError("prediction must use a floating-point dtype")
    if not torch.isfinite(prediction).all():
        raise ValueError("prediction must be finite")
    if not isinstance(inputs, Mapping):
        raise ValueError("PDE inputs must be a mapping")
    missing = [name for name in REQUIRED_INPUTS if name not in inputs]
    if missing:
        raise ValueError("missing PDE input(s): " + ", ".join(missing))
    for name in REQUIRED_INPUTS:
        _as_field(name, inputs[name], prediction)
    if torch.any(inputs["c"] <= 0):
        raise ValueError("c must be strictly positive for this reaction family")
    return int(prediction.shape[1] - 1)


def _boundary_values(field: torch.Tensor) -> torch.Tensor:
    """Return each boundary node once; corners have total edge weight ``h``."""

    return torch.cat(
        (
            field[:, 0, :],
            field[:, -1, :],
            field[:, 1:-1, 0],
            field[:, 1:-1, -1],
        ),
        dim=1,
    )


def boundary_quadrature_weights(n: int, *, device=None, dtype=torch.float64) -> torch.Tensor:
    """Composite trapezoid weights for unique boundary nodes on a unit square.

    Each corner occurs on two edges with half weight on each edge, so its
    combined unique-node weight is ``h``.  The returned weights therefore sum
    to the perimeter, four, and are ordered like :func:`_boundary_values`.
    """

    if type(n) is not int or n < 2:
        raise ValueError("n must be an integer >= 2")
    if dtype not in {torch.float16, torch.float32, torch.float64, torch.bfloat16}:
        raise ValueError("dtype must be a floating-point torch dtype")
    h = 1.0 / n
    # Each edge's composite trapezoid gives h/2 at its two corners and h at
    # non-corner nodes.  Merging the two incidences of each geometric corner
    # yields h at all nodes in the unique-node ordering above.
    return torch.full((4 * n,), h, device=device, dtype=dtype)


def bulk_quadrature_weights(n: int, *, device=None, dtype=torch.float64) -> torch.Tensor:
    """Voronoi rectangle weights for interior collocation nodes.

    The one-dimensional cells are bounded by the domain endpoints and the
    midpoints between interior nodes.  Tensor products cover the full unit
    square while assigning the boundary strips to their nearest interior
    collocation nodes.  Weights sum to one for every ``n >= 2``.
    """

    if type(n) is not int or n < 2:
        raise ValueError("n must be an integer >= 2")
    if dtype not in {torch.float16, torch.float32, torch.float64, torch.bfloat16}:
        raise ValueError("dtype must be a floating-point torch dtype")
    if n == 2:
        one_dimensional = torch.ones((1,), device=device, dtype=dtype)
    else:
        one_dimensional = torch.full((n - 1,), 1.0 / n, device=device, dtype=dtype)
        one_dimensional[0] = 1.5 / n
        one_dimensional[-1] = 1.5 / n
    return torch.outer(one_dimensional, one_dimensional)


def strong_residuals(
    prediction: torch.Tensor,
    inputs: Mapping[str, object],
    *,
    epsilon: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute bulk and homogeneous/general Dirichlet residual fields.

    The bulk residual is the five-point central-difference form of
    ``-epsilon * Laplacian(y) + c*y - f`` at interior collocation nodes.  The
    boundary residual is ``y-g`` with each boundary node returned once.
    """

    epsilon = _finite_scalar(epsilon, "epsilon")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    n = validate_inputs(prediction, inputs)
    h2 = (1.0 / n) ** 2
    y = prediction
    laplacian = (
        (y[:, 2:, 1:-1] - 2.0 * y[:, 1:-1, 1:-1] + y[:, :-2, 1:-1])
        + (y[:, 1:-1, 2:] - 2.0 * y[:, 1:-1, 1:-1] + y[:, 1:-1, :-2])
    ) / h2
    bulk = -epsilon * laplacian + inputs["c"][:, 1:-1, 1:-1] * y[
        :, 1:-1, 1:-1
    ] - inputs["f"][:, 1:-1, 1:-1]
    boundary = _boundary_values(y) - _boundary_values(inputs["g"])
    return bulk, boundary


def strong_objective(
    prediction: torch.Tensor,
    inputs: Mapping[str, object],
    *,
    epsilon: float = 0.01,
    boundary_weight: float = 1.0,
    target: torch.Tensor | None = None,
    data_weight: float = 0.0,
    return_data: bool = False,
):
    """Evaluate Eq. (3.38) using explicit unit-square quadrature.

    The bulk integral uses Voronoi rectangle weights on interior collocation
    nodes; these partition the full unit square and sum to one.  The boundary
    integral uses composite trapezoid weights ``h`` on
    unique boundary nodes, so the weights sum to the physical perimeter four.
    The leading batch mean approximates the input-distribution expectation.
    ``boundary_weight`` is therefore not also hiding a perimeter normalization.
    """

    boundary_weight = _finite_scalar(boundary_weight, "boundary_weight")
    data_weight = _finite_scalar(data_weight, "data_weight")
    if boundary_weight < 0:
        raise ValueError("boundary_weight must be nonnegative")
    if data_weight < 0:
        raise ValueError("data_weight must be nonnegative")
    n = validate_inputs(prediction, inputs)
    bulk, boundary = strong_residuals(prediction, inputs, epsilon=epsilon)
    bulk_weights = bulk_quadrature_weights(
        n, device=bulk.device, dtype=bulk.dtype
    )
    bulk_loss = (bulk.square() * bulk_weights.unsqueeze(0)).sum(dim=(1, 2)).mean()
    boundary_weights = boundary_quadrature_weights(
        n, device=boundary.device, dtype=boundary.dtype
    )
    boundary_loss = (boundary.square() * boundary_weights.unsqueeze(0)).sum(1).mean()
    if target is None:
        if data_weight:
            raise ValueError("data_weight requires target")
        data_loss = prediction.sum() * 0.0
    else:
        _as_field("target", target, prediction)
        data_loss = (prediction - target).square().mean()
    total = bulk_loss + boundary_weight * boundary_loss + data_weight * data_loss
    if return_data:
        return total, bulk_loss, boundary_loss, data_loss
    return total, bulk_loss, boundary_loss


def discretize_parameters(
    parameters: torch.Tensor,
    n: int,
    *,
    seed: int,
    start_index: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, object]:
    """Discretize the same continuous coefficient samples on a requested grid."""

    if type(n) is not int or n < 2:
        raise ValueError("n must be an integer >= 2")
    if dtype not in {torch.float16, torch.float32, torch.float64, torch.bfloat16}:
        raise ValueError("dtype must be a floating-point torch dtype")
    if type(seed) is not int or seed < 0 or type(start_index) is not int or start_index < 0:
        raise ValueError("seed and start_index must be nonnegative integers")
    if not isinstance(parameters, torch.Tensor) or parameters.ndim != 2:
        raise ValueError("parameters must have shape (batch, 4)")
    if parameters.shape[0] < 1 or parameters.shape[1] != len(COEFFICIENT_MODES):
        raise ValueError("parameters must have shape (nonempty batch, 4)")
    if not parameters.is_floating_point():
        raise ValueError("parameters must use a floating-point dtype")
    if not torch.isfinite(parameters).all() or torch.any(parameters < -1) or torch.any(parameters > 1):
        raise ValueError("cosine parameters must be finite and lie in [-1, 1]")

    params = parameters.to(device=device, dtype=dtype)
    axis = torch.linspace(0.0, 1.0, n + 1, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    basis = torch.stack(
        [torch.cos(math.pi * kx * xx) * torch.cos(math.pi * ky * yy)
         for kx, ky in COEFFICIENT_MODES],
        dim=0,
    )
    c = COEFFICIENT_BASE + (COEFFICIENT_AMPLITUDE / len(COEFFICIENT_MODES)) * torch.einsum(
        "bk,kij->bij", params, basis
    )
    f = torch.ones_like(c)
    g = torch.zeros_like(c)
    return {
        "c": c,
        "f": f,
        "g": g,
        PARAMETER_KEY: params,
        SAMPLE_ID_KEY: tuple(
            f"{INPUT_DISTRIBUTION_ID}:seed={seed}:index={start_index + i:06d}"
            for i in range(params.shape[0])
        ),
    }


def sample_pde_inputs(
    batch_size: int,
    n: int,
    *,
    seed: int = 0,
    start_index: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, object]:
    """Sample smooth PDE inputs whose IDs are resolution-independent.

    A seeded four-vector ``alpha in [-1,1]^4`` defines
    ``c(x,y)=1.25 + 0.25/4 sum_k alpha_k phi_k(x,y)`` using the frozen cosine
    modes.  The same ``seed`` and index range produce the exact same vectors at
    every grid resolution; only the continuous field's discretization changes.
    ``f=1`` and ``g=0`` are fixed for this representative.
    """

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int or seed < 0 or type(start_index) is not int or start_index < 0:
        raise ValueError("seed and start_index must be nonnegative integers")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Draw through start_index so requesting a later contiguous range produces
    # the same parameters as slicing a single seeded population.
    parameters = 2.0 * torch.rand(
        (start_index + batch_size, len(COEFFICIENT_MODES)),
        generator=generator,
        dtype=torch.float64,
    ) - 1.0
    parameters = parameters[start_index:]
    return discretize_parameters(
        parameters,
        n,
        seed=seed,
        start_index=start_index,
        device=device,
        dtype=dtype,
    )


def validate_config(config: Mapping[str, object]) -> dict[str, object]:
    """Validate the complete frozen training/evaluation protocol."""

    required = {
        "schema_version", "purpose", "objective", "grid_n", "epsilon",
        "boundary_weight", "data_weight", "bulk_quadrature",
        "boundary_quadrature", "seeds", "input_distribution", "coefficient_field",
        "model_family", "train_inputs",
        "validation_inputs", "heldout_inputs", "validation_seed", "heldout_seed",
        "independent_grids", "batch_size", "epochs", "learning_rate",
        "width", "latent_dim", "eval_batch_size", "acceptance",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError("missing config field(s): " + ", ".join(missing))
    if config["schema_version"] != SCHEMA_VERSION or config["objective"] != OBJECTIVE_ID:
        raise ValueError("unsupported strong-operator protocol")
    if config["purpose"] != "standalone_strong_form_operator_representative":
        raise ValueError("unsupported purpose")
    if "scientific_profile" in config:
        from .scientific import protocol
        scientific = protocol()
        if (config["scientific_profile"] != scientific["profile"]
                or config["grid_n"] != scientific["training_grid"]
                or config["epsilon"] != 0.01
                or scientific["heldout_seed"] in config["seeds"]
                or scientific["heldout_seed"] == config["validation_seed"]):
            raise ValueError("scientific profile or input independence differs from its declared protocol")
    if config["input_distribution"] != INPUT_DISTRIBUTION_ID:
        raise ValueError("unsupported input distribution")
    expected_field = {
        "base": COEFFICIENT_BASE,
        "amplitude": COEFFICIENT_AMPLITUDE,
        "modes": [list(mode) for mode in COEFFICIENT_MODES],
        "parameter_low": -1.0,
        "parameter_high": 1.0,
    }
    if config["coefficient_field"] != expected_field:
        raise ValueError("coefficient-field parameterization differs from the frozen protocol")
    if config["model_family"] != "coordinate_deeponet_hard_dirichlet_v1":
        raise ValueError("unsupported operator architecture")
    if config["bulk_quadrature"] != BULK_QUADRATURE_ID:
        raise ValueError("unsupported bulk quadrature")
    if config["boundary_quadrature"] != BOUNDARY_QUADRATURE_ID:
        raise ValueError("unsupported boundary quadrature")
    if type(config["grid_n"]) is not int or config["grid_n"] < 2:
        raise ValueError("grid_n must be an integer >= 2")
    if "refinement" in config:
        refinement=config["refinement"]
        keys={"steps","max_iter","max_eval","history_size","learning_rate","tolerance_grad","tolerance_change"}
        if not isinstance(refinement,Mapping) or set(refinement)!=keys:
            raise ValueError("refinement must declare the complete L-BFGS budget")
        for key in ("steps","max_iter","max_eval","history_size"):
            if type(refinement[key]) is not int or refinement[key]<1:
                raise ValueError("refinement " + key + " must be a positive integer")
        for key in ("learning_rate","tolerance_grad","tolerance_change"):
            if _finite_scalar(refinement[key],key)<=0:
                raise ValueError("refinement " + key + " must be positive")
        if refinement["max_eval"]<refinement["max_iter"]:
            raise ValueError("refinement max_eval must cover max_iter")
    for key in ("epsilon", "boundary_weight", "data_weight", "learning_rate"):
        value = _finite_scalar(config[key], key)
        if key == "epsilon" and value <= 0:
            raise ValueError("epsilon must be positive")
        if key == "learning_rate" and value <= 0:
            raise ValueError("learning_rate must be positive")
        if key == "boundary_weight" and value <= 0:
            raise ValueError("boundary_weight must be positive")
        if key == "data_weight" and value < 0:
            raise ValueError("data_weight must be nonnegative")
        if key == "data_weight" and value != 0:
            raise ValueError("this label-free representative requires data_weight=0")
    for key in ("train_inputs", "validation_inputs", "heldout_inputs", "batch_size", "epochs", "eval_batch_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("width", "latent_dim"):
        if type(config[key]) is not int or config[key] < 4:
            raise ValueError(f"{key} must be an integer >= 4")
    if type(config["validation_seed"]) is not int or config["validation_seed"] < 0:
        raise ValueError("validation_seed must be a nonnegative integer")
    if type(config["heldout_seed"]) is not int or config["heldout_seed"] < 0:
        raise ValueError("heldout_seed must be a nonnegative integer")
    seeds = config["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("seeds must be a nonempty list of nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    if config["validation_seed"] in seeds or config["heldout_seed"] in seeds:
        raise ValueError("validation and heldout seeds must be disjoint from training seeds")
    if config["validation_seed"] == config["heldout_seed"]:
        raise ValueError("validation and heldout seeds must be distinct")
    grids = config["independent_grids"]
    if not isinstance(grids, list) or len(grids) < 2 or any(type(n) is not int or n < 2 for n in grids):
        raise ValueError("independent_grids must contain at least two integer grids >= 2")
    if grids != sorted(set(grids)):
        raise ValueError("independent_grids must be strictly increasing and unique")
    if config["grid_n"] not in grids:
        raise ValueError("independent_grids must include the training resolution")
    acceptance = config["acceptance"]
    expected_gates = {
        "require_finite_bulk_and_boundary": True,
        "require_reload_identity": True,
        "require_unseen_input_evaluation": True,
        "require_independent_grid_evaluation": True,
        "require_same_continuous_inputs_across_grids": True,
    }
    if not isinstance(acceptance, Mapping) or dict(acceptance) != expected_gates:
        raise ValueError("acceptance gates must exactly match the frozen protocol")
    return dict(config)


def load_config(path: str | Path) -> dict[str, object]:
    """Load and validate the standalone protocol JSON."""

    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, Mapping):
        raise ValueError("config root must be an object")
    return validate_config(config)
