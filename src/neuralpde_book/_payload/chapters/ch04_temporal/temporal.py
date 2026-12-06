"""Minimal time-dependent hybrid FEM--NN representative.

This module deliberately uses a one-dimensional P1 FEM mesh so that the time
discretisation and its discrete adjoint remain inspectable.  The neural closure
is state dependent: ``N_h(y,t;W)`` is evaluated at every theta step, at the
current nodal state.  The implementation is a representative hook, not a
claim of general parabolic or nonlinear solver coverage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


Tensor = torch.Tensor
CHECKPOINT_SCHEMA = "ch04-temporal-checkpoint-v1"


@dataclass(frozen=True)
class TemporalConfig:
    """Frozen protocol for the representative theta-scheme."""

    n_elements: int = 8
    time_steps: int = 8
    t_final: float = 1.0
    theta: float = 0.5
    hidden_width: int = 12
    hidden_depth: int = 2
    newton_iterations: int = 12
    newton_tolerance: float = 1e-10
    quadrature_order: int = 3
    dtype: str = "float64"

    @property
    def dt(self) -> float:
        return self.t_final / self.time_steps

    def validate(self) -> "TemporalConfig":
        if type(self.n_elements) is not int or self.n_elements < 2:
            raise ValueError("n_elements must be an integer >= 2")
        if type(self.time_steps) is not int or self.time_steps < 1:
            raise ValueError("time_steps must be an integer >= 1")
        if not math.isfinite(self.t_final) or self.t_final <= 0:
            raise ValueError("t_final must be positive and finite")
        if not math.isfinite(self.theta) or not 0 <= self.theta <= 1:
            raise ValueError("theta must lie in [0, 1]")
        if type(self.hidden_width) is not int or self.hidden_width < 1:
            raise ValueError("hidden_width must be a positive integer")
        if type(self.hidden_depth) is not int or self.hidden_depth < 1:
            raise ValueError("the closure network must have positive width/depth")
        if type(self.newton_iterations) is not int or self.newton_iterations < 1:
            raise ValueError("newton_iterations must be a positive integer")
        if not math.isfinite(self.newton_tolerance) or self.newton_tolerance <= 0:
            raise ValueError("invalid Newton budget")
        if type(self.quadrature_order) is not int or self.quadrature_order < 1:
            raise ValueError("quadrature_order must be a positive integer")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        return self


class P1LineMesh:
    """Interior P1 matrices for ``-y_xx`` with homogeneous Dirichlet data."""

    def __init__(self, n_elements: int, *, dtype: torch.dtype = torch.float64):
        if type(n_elements) is not int or n_elements < 2:
            raise ValueError("n_elements must be an integer >= 2")
        h = 1.0 / n_elements
        n = n_elements - 1
        self.n_elements = n_elements
        self.h = h
        self.x = torch.arange(1, n_elements, dtype=dtype) * h
        self.mass = torch.diag(torch.full((n,), 2.0 * h / 3, dtype=dtype))
        self.stiffness = torch.diag(torch.full((n,), 2.0 / h, dtype=dtype))
        if n > 1:
            off_m = torch.full((n - 1,), h / 6, dtype=dtype)
            off_k = torch.full((n - 1,), -1.0 / h, dtype=dtype)
            self.mass = self.mass + torch.diag(off_m, 1) + torch.diag(off_m, -1)
            self.stiffness = self.stiffness + torch.diag(off_k, 1) + torch.diag(off_k, -1)

    def load(self, nodal_field: Tensor) -> Tensor:
        """Mass-matrix load for a nodal P1 field, retained for linear checks."""
        return self.mass @ nodal_field

    def quadrature(self, order: int) -> tuple[Tensor, Tensor, Tensor]:
        """Return physical Gauss points, interior basis values and weights.

        Arrays have shapes ``(elements, order)``, ``(elements, order, dofs)``
        and ``(elements, order)``.  The boundary basis functions are omitted
        because their values are fixed to zero by the homogeneous Dirichlet
        condition.  The closure and source are evaluated at these same points
        and integrated with this same frozen rule.
        """
        if type(order) is not int or order < 1:
            raise ValueError("quadrature order must be a positive integer")
        xi_np, weight_np = np.polynomial.legendre.leggauss(order)
        xi = torch.as_tensor((xi_np + 1.0) / 2.0, dtype=self.x.dtype)
        gauss_weights = torch.as_tensor(weight_np, dtype=self.x.dtype) * (self.h / 2.0)
        left = torch.arange(self.n_elements, dtype=self.x.dtype) * self.h
        points = left[:, None] + self.h * xi[None, :]
        basis = torch.zeros(
            (self.n_elements, order, self.n_elements - 1), dtype=self.x.dtype
        )
        left_values = 1.0 - xi
        right_values = xi
        for element in range(self.n_elements):
            if 1 <= element < self.n_elements:
                basis[element, :, element - 1] = left_values
            if 1 <= element + 1 < self.n_elements:
                basis[element, :, element] = right_values
        weights = gauss_weights.expand(self.n_elements, -1).clone()
        return points, basis, weights


def _source_identity() -> dict:
    """Hash the executable temporal branch and its frozen default protocol."""
    root = Path(__file__).resolve().parent
    paths = (
        root / "__init__.py",
        root / "temporal.py",
        root / "cli.py",
        root / "optimization.py",
        root / "config.json",
    )
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": "ch04-temporal-source-v1",
        "files": files,
        "tree_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _tensor_sha256(value: Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _require_finite(value: Tensor, name: str) -> None:
    """Reject non-finite values before they enter a solve or acceptance check."""
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")


class ClosureNet(nn.Module):
    """Small MLP with a functional parameter-vector path for adjoint checks."""

    def __init__(self, width: int = 12, depth: int = 2, *, dtype=torch.float64):
        super().__init__()
        if width < 1 or depth < 1:
            raise ValueError("width and depth must be positive")
        layers = [nn.Linear(3, width)]
        layers.extend(nn.Linear(width, width) for _ in range(depth - 1))
        layers.append(nn.Linear(width, 1))
        self.layers = nn.ModuleList(layers)
        self.to(dtype=dtype)

    def forward(self, features: Tensor) -> Tensor:
        value = features
        for layer in self.layers[:-1]:
            value = torch.tanh(layer(value))
        return self.layers[-1](value)

    def pack(self) -> Tensor:
        """Return parameters as one differentiable vector."""
        return torch.cat([p.reshape(-1) for p in self.parameters()])

    def forward_vector(self, theta: Tensor, features: Tensor) -> Tensor:
        """Evaluate the same network using a flat parameter vector."""
        value = features
        offset = 0
        for layer_index, layer in enumerate(self.layers):
            weight_count = layer.out_features * layer.in_features
            weight = theta[offset : offset + weight_count].reshape(
                layer.out_features, layer.in_features
            )
            offset += weight_count
            bias = theta[offset : offset + layer.out_features]
            offset += layer.out_features
            value = F.linear(value, weight, bias)
            if layer_index < len(self.layers) - 1:
                value = torch.tanh(value)
        if offset != theta.numel():
            raise ValueError("closure parameter vector has the wrong size")
        return value


class TemporalHybrid:
    """Forward theta integrator plus a discrete-adjoint gradient hook."""

    def __init__(
        self,
        config: TemporalConfig = TemporalConfig(),
        *,
        forcing=None,
        initial=None,
        dtype: Optional[torch.dtype] = None,
    ):
        self.config = config.validate()
        self.dtype = dtype or (torch.float64 if config.dtype == "float64" else torch.float32)
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        self.config = replace(
            self.config, dtype="float64" if self.dtype == torch.float64 else "float32"
        )
        self.mesh = P1LineMesh(config.n_elements, dtype=self.dtype)
        self.net = ClosureNet(config.hidden_width, config.hidden_depth, dtype=self.dtype)
        self.times = torch.linspace(0, config.t_final, config.time_steps + 1, dtype=self.dtype)
        self.quadrature_x, self.quadrature_basis, self.quadrature_weights = (
            self.mesh.quadrature(config.quadrature_order)
        )
        self._forcing = forcing
        self._initial = initial
        self._checkpoint_record: Optional[dict] = None

    def initial_state(self) -> Tensor:
        if self._initial is None:
            return torch.sin(math.pi * self.mesh.x).to(self.dtype)
        value = torch.as_tensor(self._initial, dtype=self.dtype)
        if value.shape != self.mesh.x.shape:
            raise ValueError("initial state must have one value per interior node")
        return value.clone()

    def forcing(self, t: Tensor, x: Optional[Tensor] = None) -> Tensor:
        """Manufactured source for ``y=sin(pi*x) exp(-t)`` when closure is zero."""
        locations = self.mesh.x if x is None else torch.as_tensor(x, dtype=self.dtype)
        if self._forcing is not None:
            value = torch.as_tensor(self._forcing(locations, t), dtype=self.dtype)
            if value.shape != locations.shape:
                raise ValueError("forcing must match the requested spatial locations")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("forcing must be finite")
            return value
        return (math.pi**2 - 1.0) * torch.sin(math.pi * locations) * torch.exp(-t)

    def exact_trajectory(self) -> Tensor:
        return torch.stack(
            [torch.sin(math.pi * self.mesh.x) * torch.exp(-t) for t in self.times]
        )

    def closure(
        self,
        y: Tensor,
        t: Tensor,
        theta: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> Tensor:
        """Evaluate ``N_h`` at explicit coordinates and a state/time pair."""
        locations = self.mesh.x if x is None else torch.as_tensor(x, dtype=self.dtype)
        state = torch.as_tensor(y, dtype=self.dtype)
        if state.shape != locations.shape:
            raise ValueError("closure state and coordinates must have matching shapes")
        time = torch.broadcast_to(torch.as_tensor(t, dtype=self.dtype), state.shape)
        params = self.net.pack() if theta is None else theta
        features = torch.stack((locations, time, state), dim=-1)
        return self.net.forward_vector(params, features).squeeze(-1)

    def _assemble_quadrature_load(self, values: Tensor) -> Tensor:
        """Assemble ``int values * phi_i dx`` with the frozen Gauss rule."""
        if values.shape != self.quadrature_x.shape:
            raise ValueError("quadrature values must match the frozen point grid")
        return torch.einsum(
            "eqi,eq,eq->i", self.quadrature_basis, values, self.quadrature_weights
        )

    def _interpolate_to_quadrature(self, nodal_values: Tensor) -> Tensor:
        if nodal_values.shape != self.mesh.x.shape:
            raise ValueError("nodal values must match the interior P1 degrees of freedom")
        return torch.einsum("eqi,i->eq", self.quadrature_basis, nodal_values)

    def residual(
        self,
        y_new: Tensor,
        y_old: Tensor,
        t_new: Tensor,
        t_old: Tensor,
        theta: Optional[Tensor] = None,
    ) -> Tensor:
        """Residual with closure/source evaluated at ``(y_{n+theta}, t_{n+theta})``."""
        dt = t_new - t_old
        if not bool(torch.isfinite(dt)) or float(dt) <= 0:
            raise ValueError("time points must be strictly increasing")
        stage = self.config.theta
        y_stage = (1.0 - stage) * y_old + stage * y_new
        t_stage = (1.0 - stage) * t_old + stage * t_new
        y_quadrature = self._interpolate_to_quadrature(y_stage)
        closure_values = self.closure(
            y_quadrature, t_stage, theta, x=self.quadrature_x
        )
        forcing_values = self.forcing(t_stage, x=self.quadrature_x)
        load = self._assemble_quadrature_load(forcing_values + closure_values)
        residual = (
            self.mesh.mass @ ((y_new - y_old) / dt)
            + self.mesh.stiffness @ y_stage
            - load
        )
        _require_finite(residual, "theta-step residual")
        return residual

    def _step(self, y_old: Tensor, t_old: Tensor, t_new: Tensor, theta: Tensor) -> Tensor:
        _require_finite(y_old, "old state")
        _require_finite(theta, "closure parameters")
        y = y_old.detach().clone()
        for _ in range(self.config.newton_iterations):
            y = y.detach().requires_grad_(True)
            r = self.residual(y, y_old, t_new, t_old, theta)
            residual_norm = torch.linalg.vector_norm(r)
            _require_finite(residual_norm, "theta-step residual norm")
            if float(residual_norm.detach()) <= self.config.newton_tolerance:
                return y.detach()
            jac = torch.autograd.functional.jacobian(
                lambda z: self.residual(z, y_old, t_new, t_old, theta),
                y,
                create_graph=False,
            )
            _require_finite(jac, "theta-step Jacobian")
            try:
                delta = torch.linalg.solve(jac, r)
            except RuntimeError as exc:
                raise RuntimeError("theta-step Newton Jacobian is singular") from exc
            _require_finite(delta, "theta-step Newton correction")
            y_next = (y - delta).detach()
            _require_finite(y_next, "new state")
            y = y_next
        final = self.residual(y, y_old, t_new, t_old, theta)
        final_norm = torch.linalg.vector_norm(final)
        _require_finite(final_norm, "final theta-step residual norm")
        if float(final_norm.detach()) > self.config.newton_tolerance:
            raise RuntimeError("theta-step Newton iteration did not converge to the requested tolerance")
        return y.detach()

    def forward(self, theta: Optional[Tensor] = None, initial: Optional[Tensor] = None) -> Tensor:
        """Solve all time levels and return ``(time_steps+1, interior_dofs)``."""
        params = self.net.pack().detach() if theta is None else torch.as_tensor(theta, dtype=self.dtype).detach()
        expected_parameters = self.net.pack().numel()
        if params.ndim != 1 or params.numel() != expected_parameters:
            raise ValueError("closure parameter vector has the wrong shape")
        _require_finite(params, "closure parameters")
        y = self.initial_state() if initial is None else torch.as_tensor(initial, dtype=self.dtype)
        if y.shape != self.mesh.x.shape:
            raise ValueError("initial state has the wrong shape")
        _require_finite(y, "initial state")
        states = [y.detach().clone()]
        for index in range(self.config.time_steps):
            states.append(self._step(states[-1], self.times[index], self.times[index + 1], params))
        return torch.stack(states)

    def trajectory_loss(self, states: Tensor, observations: Optional[Tensor] = None) -> Tensor:
        target = self._observations(observations)
        if target.shape != states.shape:
            raise ValueError("observations must match the full trajectory shape")
        _require_finite(states, "trajectory states")
        error = states[1:] - target[1:]
        loss = 0.5 * error.square().mean()
        _require_finite(loss, "trajectory loss")
        return loss

    def discrete_adjoint(
        self, theta: Optional[Tensor] = None, observations: Optional[Tensor] = None
    ) -> dict:
        """Return backward discrete adjoints and ``dJ/dW`` for the frozen trajectory."""
        target = self._observations(observations)
        params = self.net.pack().detach() if theta is None else torch.as_tensor(theta, dtype=self.dtype)
        params = params.detach().clone().requires_grad_(True)
        states = self.forward(params)
        if target.shape != states.shape:
            raise ValueError("observations must match the full trajectory shape")
        count = float(states[1:].numel())
        state_grad = (states[1:] - target[1:]) / count
        _require_finite(state_grad, "trajectory loss state gradient")
        a_blocks, b_blocks, g_blocks = [], [], []
        residual_norms = []
        for index in range(self.config.time_steps):
            old, new = states[index], states[index + 1]
            t_old, t_new = self.times[index], self.times[index + 1]
            a = torch.autograd.functional.jacobian(
                lambda z: self.residual(z, old, t_new, t_old, params), new
            )
            b = torch.autograd.functional.jacobian(
                lambda z: self.residual(new, z, t_new, t_old, params), old
            )
            g = torch.autograd.functional.jacobian(
                lambda w: self.residual(new, old, t_new, t_old, w), params
            )
            _require_finite(a, "discrete adjoint state Jacobian")
            _require_finite(b, "discrete adjoint history Jacobian")
            _require_finite(g, "discrete adjoint parameter Jacobian")
            a_blocks.append(a.detach())
            b_blocks.append(b.detach())
            g_blocks.append(g.detach())
            residual_norm = torch.linalg.vector_norm(
                self.residual(new, old, t_new, t_old, params)
            )
            _require_finite(residual_norm, "discrete adjoint step residual norm")
            residual_norms.append(float(residual_norm))
        lambdas = [None] * self.config.time_steps
        for index in reversed(range(self.config.time_steps)):
            rhs = state_grad[index]
            if index + 1 < self.config.time_steps:
                rhs = rhs + b_blocks[index + 1].T @ lambdas[index + 1]
            try:
                lambdas[index] = torch.linalg.solve(a_blocks[index].T, -rhs)
            except RuntimeError as exc:
                raise RuntimeError("discrete adjoint block is singular") from exc
            _require_finite(lambdas[index], "discrete adjoint state")
        gradient = torch.zeros_like(params)
        for g, lam in zip(g_blocks, lambdas):
            gradient = gradient + g.T @ lam
        _require_finite(gradient, "discrete adjoint parameter gradient")
        return {
            "loss": float(self.trajectory_loss(states, target)),
            "states": states,
            "adjoints": torch.stack(lambdas),
            "gradient": gradient,
            "step_residual_norms": residual_norms,
        }

    @staticmethod
    def _gradient_indices(indices: Optional[Iterable[int]], parameter_count: int) -> tuple[int, ...]:
        """Validate the derivative sample before performing any forward solve."""
        selected = tuple(range(parameter_count)) if indices is None else tuple(indices)
        if not selected or any(type(index) is not int for index in selected):
            raise ValueError("gradient indices must be a nonempty sequence of integers")
        if len(set(selected)) != len(selected):
            raise ValueError("gradient indices must be distinct")
        if any(index < 0 or index >= parameter_count for index in selected):
            raise IndexError("gradient index outside parameter vector")
        return selected

    def finite_difference_gradient(
        self,
        theta: Optional[Tensor] = None,
        observations: Optional[Tensor] = None,
        *,
        epsilon: float = 1e-6,
        indices: Optional[Iterable[int]] = None,
    ) -> Tensor:
        """Central finite-difference hook for selected closure parameters."""
        if epsilon <= 0 or not math.isfinite(epsilon):
            raise ValueError("epsilon must be positive and finite")
        params = self.net.pack().detach() if theta is None else torch.as_tensor(theta, dtype=self.dtype).detach()
        selected = self._gradient_indices(indices, params.numel())
        gradient = torch.zeros_like(params)
        for index in selected:
            direction = torch.zeros_like(params)
            direction[index] = epsilon
            plus = self.trajectory_loss(self.forward(params + direction), observations)
            minus = self.trajectory_loss(self.forward(params - direction), observations)
            gradient[index] = (plus - minus) / (2 * epsilon)
        _require_finite(gradient, "finite-difference parameter gradient")
        return gradient

    def gradient_check(
        self,
        theta: Optional[Tensor] = None,
        observations: Optional[Tensor] = None,
        *,
        epsilon: float = 1e-6,
        indices: Optional[Iterable[int]] = None,
    ) -> dict:
        """Compare the discrete-adjoint direction with central finite differences."""
        params = self.net.pack().detach() if theta is None else torch.as_tensor(theta, dtype=self.dtype)
        selected = self._gradient_indices(indices, params.numel())
        if epsilon <= 0 or not math.isfinite(epsilon):
            raise ValueError("epsilon must be positive and finite")
        adjoint = self.discrete_adjoint(theta, observations)["gradient"]
        finite_difference = self.finite_difference_gradient(
            theta, observations, epsilon=epsilon, indices=selected
        )
        mask = torch.zeros_like(adjoint, dtype=torch.bool)
        mask[list(selected)] = True
        error = (adjoint[mask] - finite_difference[mask]).abs()
        scale = torch.maximum(adjoint[mask].abs(), finite_difference[mask].abs()).clamp_min(1e-14)
        return {
            "max_absolute_error": float(error.max()),
            "max_relative_error": float((error / scale).max()),
            "checked_parameters": int(mask.sum()),
            "adjoint_gradient": adjoint,
            "finite_difference_gradient": finite_difference,
        }

    def gradient_step(
        self,
        theta: Optional[Tensor] = None,
        observations: Optional[Tensor] = None,
        *,
        learning_rate: float = 1e-2,
    ) -> Tensor:
        """One explicit parameter update, useful for a short server smoke run."""
        if learning_rate <= 0 or not math.isfinite(learning_rate):
            raise ValueError("learning_rate must be positive and finite")
        params = self.net.pack().detach() if theta is None else torch.as_tensor(theta, dtype=self.dtype)
        gradient = self.discrete_adjoint(params, observations)["gradient"]
        updated = params.detach() - learning_rate * gradient
        _require_finite(updated, "updated closure parameters")
        return updated

    def _set_parameters(self, parameters: Tensor) -> None:
        values = torch.as_tensor(parameters, dtype=self.dtype).detach().reshape(-1)
        expected = self.net.pack().numel()
        if values.numel() != expected or not bool(torch.isfinite(values).all()):
            raise ValueError("parameter vector has an invalid size or non-finite values")
        offset = 0
        with torch.no_grad():
            for layer in self.net.layers:
                weight_count = layer.weight.numel()
                layer.weight.copy_(values[offset : offset + weight_count].reshape_as(layer.weight))
                offset += weight_count
                bias_count = layer.bias.numel()
                layer.bias.copy_(values[offset : offset + bias_count].reshape_as(layer.bias))
                offset += bias_count

    def _observations(self, observations: Optional[Tensor]) -> Tensor:
        target = self.exact_trajectory() if observations is None else torch.as_tensor(
            observations, dtype=self.dtype
        )
        expected_shape = (self.config.time_steps + 1, self.config.n_elements - 1)
        if tuple(target.shape) != expected_shape or not bool(torch.isfinite(target).all()):
            raise ValueError(f"observations must be finite with shape {expected_shape}")
        return target.detach().clone()

    def train(
        self,
        observations: Optional[Tensor] = None,
        *,
        epochs: int = 1,
        learning_rate: float = 1e-2,
        seed: int = 0,
    ) -> dict:
        """Train the closure by explicit discrete-adjoint gradient descent.

        This small deterministic loop is an executable lifecycle, not a claim
        that fixed-step gradient descent is a suitable optimizer for every
        inverse problem.  `save_checkpoint` records the resulting model and its
        fixed observation protocol.
        """
        if type(epochs) is not int or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        target = self._observations(observations)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for layer in self.net.layers:
                layer.reset_parameters()
        parameters = self.net.pack().detach()
        history = []
        for _ in range(epochs):
            result = self.discrete_adjoint(parameters, target)
            history.append(float(result["loss"]))
            parameters = parameters - learning_rate * result["gradient"]
            _require_finite(parameters, "trained closure parameters")
        self._set_parameters(parameters)
        final = self.discrete_adjoint(self.net.pack().detach(), target)
        return {
            "seed": seed,
            "epochs": epochs,
            "learning_rate": float(learning_rate),
            "loss_history": history,
            "final_loss": float(final["loss"]),
            "final_step_residual_norms": final["step_residual_norms"],
        }

    def save_checkpoint(
        self,
        path: str | Path,
        observations: Optional[Tensor] = None,
        *,
        training: Optional[dict] = None,
    ) -> dict:
        """Save model, protocol, source identity and reload verification targets."""
        if self._forcing is not None:
            raise ValueError("checkpoint lifecycle currently requires the built-in forcing")
        if self._initial is not None:
            raise ValueError("checkpoint lifecycle currently requires the built-in initial state")
        training_record = {} if training is None else training
        try:
            json.dumps(training_record, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("training metadata must be finite JSON data") from exc
        target = self._observations(observations)
        parameters = self.net.pack().detach()
        result = self.discrete_adjoint(parameters, target)
        record = {
            "schema": CHECKPOINT_SCHEMA,
            "source_identity": _source_identity(),
            "config": asdict(self.config),
            "parameters": parameters.cpu(),
            "initial_state": self.initial_state().cpu(),
            "observations": target.cpu(),
            "observations_sha256": _tensor_sha256(target),
            "expected_trajectory": result["states"].detach().cpu(),
            "expected_gradient": result["gradient"].detach().cpu(),
            "expected_loss": float(result["loss"]),
            "training": training_record,
        }
        destination = Path(path)
        if destination.is_symlink():
            raise ValueError("checkpoint destination must not be a symlink")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(descriptor)
        try:
            torch.save(record, temporary_name)
            os.replace(temporary_name, destination)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
        return {
            "checkpoint": str(destination),
            "source_tree_sha256": record["source_identity"]["tree_sha256"],
            "observations_sha256": record["observations_sha256"],
            "loss": record["expected_loss"],
        }

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "TemporalHybrid":
        """Load only a checkpoint bound to the current temporal source identity."""
        source = Path(path)
        if source.is_symlink() or not source.is_file():
            raise ValueError("checkpoint must be a regular, non-symlink file")
        record = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(record, dict) or record.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("unsupported temporal checkpoint schema")
        if record.get("source_identity") != _source_identity():
            raise ValueError("temporal checkpoint source identity mismatch")
        config = TemporalConfig(**record["config"]).validate()
        model = cls(config)
        saved_initial = torch.as_tensor(record["initial_state"], dtype=model.dtype)
        if saved_initial.shape != model.mesh.x.shape or not torch.equal(
            saved_initial, model.initial_state()
        ):
            raise ValueError("checkpoint initial state differs from the built-in initial state")
        model._set_parameters(record["parameters"])
        observations = model._observations(record["observations"])
        if _tensor_sha256(observations) != record.get("observations_sha256"):
            raise ValueError("checkpoint observations hash mismatch")
        model._checkpoint_record = record
        return model

    def verify_checkpoint(self, *, rtol: Optional[float] = None, atol: Optional[float] = None) -> dict:
        """Recompute trajectory/adjoint and compare with saved checkpoint evidence."""
        if self._checkpoint_record is None:
            raise ValueError("load a checkpoint before verification")
        default_tolerance = 1e-8 if self.dtype == torch.float64 else 2e-5
        rtol = default_tolerance if rtol is None else rtol
        atol = default_tolerance if atol is None else atol
        if not math.isfinite(rtol) or not math.isfinite(atol) or rtol < 0 or atol < 0:
            raise ValueError("verification tolerances must be finite and nonnegative")
        record = self._checkpoint_record
        observations = self._observations(record["observations"])
        saved_trajectory = torch.as_tensor(record["expected_trajectory"], dtype=self.dtype)
        saved_gradient = torch.as_tensor(record["expected_gradient"], dtype=self.dtype)
        expected_trajectory_shape = (self.config.time_steps + 1, self.config.n_elements - 1)
        if tuple(saved_trajectory.shape) != expected_trajectory_shape:
            raise ValueError("checkpoint trajectory evidence has the wrong shape")
        if tuple(saved_gradient.shape) != tuple(self.net.pack().shape):
            raise ValueError("checkpoint gradient evidence has the wrong shape")
        _require_finite(saved_trajectory, "checkpoint trajectory evidence")
        _require_finite(saved_gradient, "checkpoint gradient evidence")
        expected_loss = float(record["expected_loss"])
        if not math.isfinite(expected_loss):
            raise ValueError("checkpoint loss evidence must be finite")
        result = self.discrete_adjoint(self.net.pack().detach(), observations)
        trajectory_error = float((result["states"] - saved_trajectory).abs().max())
        gradient_error = float((result["gradient"] - saved_gradient).abs().max())
        trajectory_match = torch.allclose(result["states"], saved_trajectory, rtol=rtol, atol=atol)
        gradient_match = torch.allclose(result["gradient"], saved_gradient, rtol=rtol, atol=atol)
        loss_match = math.isclose(
            float(result["loss"]),
            expected_loss,
            rel_tol=rtol,
            abs_tol=atol,
        )
        return {
            "passed": bool(trajectory_match and gradient_match and loss_match),
            "source_tree_sha256": record["source_identity"]["tree_sha256"],
            "observations_sha256": record["observations_sha256"],
            "trajectory_max_abs_error": trajectory_error,
            "gradient_max_abs_error": gradient_error,
            "trajectory_match": bool(trajectory_match),
            "gradient_match": bool(gradient_match),
            "loss_match": bool(loss_match),
            "loss": float(result["loss"]),
            "step_residual_norms": result["step_residual_norms"],
        }

    @classmethod
    def verify_saved_checkpoint(cls, path: str | Path) -> dict:
        """Load and re-evaluate a saved checkpoint in one fail-closed call."""
        return cls.load_checkpoint(path).verify_checkpoint()


def forward(config: TemporalConfig = TemporalConfig(), theta: Optional[Tensor] = None) -> Tensor:
    """Module-level convenience wrapper for the frozen representative protocol."""
    return TemporalHybrid(config).forward(theta)

