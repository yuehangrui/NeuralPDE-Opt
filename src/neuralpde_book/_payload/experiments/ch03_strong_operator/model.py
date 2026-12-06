"""A compact DeepONet-style coordinate operator for the frozen PDE family."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .strong_operator import COEFFICIENT_MODES, PARAMETER_KEY, discretize_parameters


class CoordinateDeepONet(nn.Module):
    """Map continuous coefficient parameters and coordinates to a solution.

    The branch network encodes the four coefficients defining ``c(x,y)`` and
    the trunk network encodes query coordinates. Their latent product is a
    mesh-independent operator representation. A hard homogeneous-Dirichlet
    factor enforces ``y=0`` on the square boundary exactly.
    """

    def __init__(self, width: int = 64, latent_dim: int = 64):
        super().__init__()
        if type(width) is not int or width < 4:
            raise ValueError("width must be an integer >= 4")
        if type(latent_dim) is not int or latent_dim < 4:
            raise ValueError("latent_dim must be an integer >= 4")
        self.width = width
        self.latent_dim = latent_dim
        self.branch = nn.Sequential(
            nn.Linear(len(COEFFICIENT_MODES), width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, latent_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, latent_dim),
        )

    def architecture(self) -> dict[str, object]:
        return {
            "name": "coordinate_deeponet_hard_dirichlet_v1",
            "coefficient_modes": [list(mode) for mode in COEFFICIENT_MODES],
            "width": self.width,
            "latent_dim": self.latent_dim,
            "boundary_lifting": "16*x*(1-x)*y*(1-y)",
        }

    def forward(self, inputs: dict[str, object]) -> torch.Tensor:
        if not isinstance(inputs, Mapping):
            raise ValueError("operator inputs must be a mapping")
        parameters = inputs.get(PARAMETER_KEY)
        coefficient = inputs.get("c")
        if (
            not isinstance(parameters, torch.Tensor)
            or parameters.ndim != 2
            or parameters.shape[1] != len(COEFFICIENT_MODES)
        ):
            raise ValueError("operator input must contain input_parameters with shape (batch, 4)")
        if not isinstance(coefficient, torch.Tensor) or coefficient.ndim != 3:
            raise ValueError("operator input must contain nodal c with shape (batch, n+1, n+1)")
        if coefficient.shape[0] != parameters.shape[0] or coefficient.shape[1] != coefficient.shape[2]:
            raise ValueError("parameter and nodal coefficient batch/grid mismatch")
        if coefficient.shape[1] < 3:
            raise ValueError("operator grid must have n >= 2")
        for name, value in ((PARAMETER_KEY, parameters), ("c", coefficient)):
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"{name} must be a finite floating-point tensor")
        if torch.any(parameters < -1) or torch.any(parameters > 1):
            raise ValueError("cosine parameters must lie in [-1, 1]")
        weight = self.branch[0].weight
        parameters = parameters.to(device=weight.device, dtype=weight.dtype)
        n = int(coefficient.shape[1] - 1)
        expected = discretize_parameters(
            parameters,
            n,
            seed=0,
            device=weight.device,
            dtype=weight.dtype,
        )["c"]
        coefficient = coefficient.to(device=weight.device, dtype=weight.dtype)
        if not torch.allclose(coefficient, expected, rtol=1.0e-6, atol=1.0e-6):
            raise ValueError("nodal c does not match the declared continuous input parameters")
        source = inputs.get("f")
        boundary = inputs.get("g")
        if not isinstance(source, torch.Tensor) or source.shape != coefficient.shape:
            raise ValueError("this operator family requires the fixed nodal source f=1")
        if not isinstance(boundary, torch.Tensor) or boundary.shape != coefficient.shape:
            raise ValueError("this operator family requires homogeneous Dirichlet data g=0")
        if any(not value.is_floating_point() or not torch.isfinite(value).all()
               for value in (source, boundary)):
            raise ValueError("f and g must be finite floating-point tensors")
        source = source.to(device=weight.device, dtype=weight.dtype)
        boundary = boundary.to(device=weight.device, dtype=weight.dtype)
        if not torch.equal(source, torch.ones_like(source)):
            raise ValueError("this operator family is frozen to the source f=1")
        if not torch.equal(boundary, torch.zeros_like(boundary)):
            raise ValueError("hard lifting only supports homogeneous boundary data g=0")
        axis = torch.linspace(0.0, 1.0, n + 1, device=weight.device, dtype=weight.dtype)
        xx, yy = torch.meshgrid(axis, axis, indexing="ij")
        coords = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
        branch_features = self.branch(parameters)
        trunk_features = self.trunk(coords)
        raw = (branch_features @ trunk_features.transpose(0, 1)) / (self.latent_dim ** 0.5)
        lifting = 16.0 * xx * (1.0 - xx) * yy * (1.0 - yy)
        return raw.reshape(parameters.shape[0], n + 1, n + 1) * lifting.unsqueeze(0)
