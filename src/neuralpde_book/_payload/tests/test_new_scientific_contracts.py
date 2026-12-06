"""Independent numerical contracts for the migrated scientific branches.

These tests deliberately import the public payload packages through the
server's PYTHONPATH.  They never select a checkout or modify sys.path.  This
file was prepared by source inspection only; it was not executed locally.

References are independent of the production residual and quadrature helpers:
an element-assembled linear P1 theta scheme, the analytic uniform-P1 sine
eigenmode, and a continuous (not stencil-manufactured) square-domain solution.
All training artifacts belong to pytest's tmp_path, outside the payload tree.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from chapters.ch04_temporal.temporal import TemporalConfig, TemporalHybrid
from experiments.ch03_strong_operator import workflow as strong_workflow
from experiments.ch03_strong_operator.model import CoordinateDeepONet
from experiments.ch03_strong_operator.strong_operator import (
    load_config,
    sample_pde_inputs,
    strong_residuals,
)


def _temporal_config(*, theta: float, time_steps: int, n_elements: int = 4):
    """Keep the mesh and six-point quadrature fixed in each time study."""
    return TemporalConfig(
        n_elements=n_elements,
        time_steps=time_steps,
        t_final=0.2,
        theta=theta,
        hidden_width=2,
        hidden_depth=1,
        newton_iterations=4,
        newton_tolerance=1.0e-12,
        quadrature_order=6,
        dtype="float64",
    )


def _independent_p1_matrices(n_elements: int):
    """Assemble full local element matrices, then eliminate boundary DOFs.

    This does not call P1LineMesh or inspect the solver's assembled matrices.
    On an element of length h, M_e=h/6 [[2,1],[1,2]] and
    K_e=1/h [[1,-1],[-1,1]].
    """
    h = 1.0 / n_elements
    mass = np.zeros((n_elements + 1, n_elements + 1), dtype=np.float64)
    stiffness = np.zeros_like(mass)
    local_mass = (h / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
    local_stiffness = (1.0 / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])
    for element in range(n_elements):
        nodes = np.ix_([element, element + 1], [element, element + 1])
        mass[nodes] += local_mass
        stiffness[nodes] += local_stiffness
    return mass[1:-1, 1:-1], stiffness[1:-1, 1:-1]


@pytest.mark.parametrize("theta", [0.5, 1.0], ids=["CN", "BE"])
def test_temporal_zero_closure_matches_independent_linear_theta_baseline(theta):
    """Catch a wrong mass, stage, load integral, theta weight, or time update.

    For f(x,t)=(1+x+x^2)(1+t+t^2), an interior hat has the exact load
    b_i=h(1+x_i+x_i^2)+h^3/6.  Quadratic time dependence distinguishes
    stage evaluation from averaging endpoint source values when theta=1/2.
    """
    config = _temporal_config(theta=theta, time_steps=5, n_elements=5)
    n = config.n_elements
    h = 1.0 / n
    x = np.arange(1, n, dtype=np.float64) / n
    initial = np.array([0.12, -0.08, 0.23, 0.05], dtype=np.float64)

    def continuous_forcing(locations, time):
        return (1.0 + locations + locations.square()) * (1.0 + time + time.square())

    problem = TemporalHybrid(
        config,
        forcing=continuous_forcing,
        initial=torch.from_numpy(initial.copy()),
    )
    zero_parameters = torch.zeros_like(problem.net.pack())
    closure = problem.closure(
        torch.from_numpy(initial.copy()),
        torch.tensor(0.073, dtype=torch.float64),
        theta=zero_parameters,
        x=torch.from_numpy(x.copy()),
    )
    assert torch.equal(closure, torch.zeros_like(closure)), "zero weights must give zero closure"

    actual = problem.forward(theta=zero_parameters)
    mass, stiffness = _independent_p1_matrices(n)
    exact_spatial_load = h * (1.0 + x + x**2) + h**3 / 6.0
    dt = config.t_final / config.time_steps
    left = mass + theta * dt * stiffness
    right = mass - (1.0 - theta) * dt * stiffness
    expected = [initial.copy()]
    for index in range(config.time_steps):
        stage_time = (index + theta) * dt
        load = (1.0 + stage_time + stage_time**2) * exact_spatial_load
        expected.append(np.linalg.solve(left, right @ expected[-1] + dt * load))

    assert actual.shape == (config.time_steps + 1, n - 1)
    assert bool(torch.isfinite(actual).all())
    torch.testing.assert_close(
        actual,
        torch.from_numpy(np.stack(expected)),
        rtol=2.0e-11,
        atol=2.0e-12,
    )


@pytest.mark.parametrize(
    ("theta", "ratio_bounds", "finest_error_bound"),
    [
        pytest.param(1.0, (1.85, 2.10), 0.08, id="BE-first-order"),
        pytest.param(0.5, (3.90, 4.10), 0.001, id="CN-second-order"),
    ],
)
def test_temporal_time_order_against_exact_same_p1_semidiscretization(
    theta, ratio_bounds, finest_error_bound
):
    """Catch lost BE/CN order without mixing time and space errors.

    On the fixed uniform P1 mesh, v_i=sin(pi*i/n) is an exact generalized
    eigenvector, K v=lambda_h M v, with
    lambda_h=6*n^2*(1-cos(pi/n))/(2+cos(pi/n)).  With zero source and zero
    closure the *same semidiscrete system* therefore has exact solution
    exp(-lambda_h*t)*v, regardless of its error relative to the continuum PDE.

    BE has log(R(z))=-z+z^2/2+O(z^3); CN has
    log(R(z))=-z-z^3/12+O(z^5).  Halving dt gives error ratios 2 and 4.
    The fixed sequence has max lambda_h*dt < 0.27, well inside the smooth
    asymptotic regime, while the errors remain far above roundoff/Newton error.
    """
    n = 4
    final_time = 0.2
    steps_sequence = (8, 16, 32)
    x = np.arange(1, n, dtype=np.float64) / n
    mode = np.sin(math.pi * x)
    cosine = math.cos(math.pi / n)
    eigenvalue = 6.0 * n**2 * (1.0 - cosine) / (2.0 + cosine)
    exact_final = math.exp(-eigenvalue * final_time) * mode
    errors = []

    for steps in steps_sequence:
        config = _temporal_config(theta=theta, time_steps=steps, n_elements=n)
        assert config.t_final == final_time
        problem = TemporalHybrid(
            config,
            forcing=lambda locations, time: torch.zeros_like(locations),
            initial=torch.from_numpy(mode.copy()),
        )
        zero_parameters = torch.zeros_like(problem.net.pack())
        trajectory = problem.forward(theta=zero_parameters)
        assert bool(torch.isfinite(trajectory).all())
        final = trajectory[-1].detach().cpu().numpy()
        error = float(np.linalg.norm(final - exact_final) / np.linalg.norm(exact_final))
        assert math.isfinite(error) and error > 1.0e-7, (
            "the order study must resolve nonzero time error above solver noise",
            theta,
            steps,
            error,
        )
        errors.append(error)

    assert errors[0] > errors[1] > errors[2] > 0.0
    assert errors[-1] < finest_error_bound, (theta, errors)
    for coarse_error, fine_error in zip(errors, errors[1:]):
        ratio = coarse_error / fine_error
        assert ratio_bounds[0] <= ratio <= ratio_bounds[1], (
            f"theta={theta}: time error ratio {ratio:.8g} outside {ratio_bounds}; "
            f"errors={errors} on steps={steps_sequence}"
        )


@pytest.mark.parametrize("epsilon", [0.01, 0.37], ids=["physical-epsilon", "rescaled-epsilon"])
def test_strong_continuous_manufactured_bulk_residual_is_second_order(epsilon):
    """Catch a wrong sign/spacing/epsilon without manufacturing f by stencil.

    y=sin(pi*x)sin(pi*y) has continuous -Delta y=2*pi^2*y, so the prescribed
    source is exactly f=(2*epsilon*pi^2+c)*y.  The central-difference residual
    equals -epsilon*pi^4*h^2*y/6+O(h^4).  Because ||y||_L2=1/2, its L2 error
    divided by h^2 tends to epsilon*pi^4/12.  The h^2-weighted interior sum
    integrates this squared sine mode exactly on every grid in the study.
    """
    grids = (8, 16, 32)
    errors = []
    for n in grids:
        axis = torch.linspace(0.0, 1.0, n + 1, dtype=torch.float64)
        xx, yy = torch.meshgrid(axis, axis, indexing="ij")
        exact_solution = torch.sin(math.pi * xx) * torch.sin(math.pi * yy)
        coefficient = 1.25 + 0.2 * torch.cos(math.pi * xx) * torch.cos(2.0 * math.pi * yy)
        continuous_source = (2.0 * epsilon * math.pi**2 + coefficient) * exact_solution
        inputs = {
            "c": coefficient.unsqueeze(0),
            "f": continuous_source.unsqueeze(0),
            "g": torch.zeros_like(exact_solution).unsqueeze(0),
        }
        bulk, boundary = strong_residuals(
            exact_solution.unsqueeze(0), inputs, epsilon=epsilon
        )
        assert bulk.shape == (1, n - 1, n - 1)
        assert bool(torch.isfinite(bulk).all())
        assert float(boundary.abs().max()) < 5.0e-15
        assert float(bulk[0, n // 2 - 1, n // 2 - 1]) < 0.0
        # Physical rectangle weights h^2; avoid a grid-dependent plain RMS.
        error = float(torch.linalg.vector_norm(bulk) / n)
        assert math.isfinite(error) and error > 1.0e-9
        errors.append(error)

    assert errors[0] > errors[1] > errors[2]
    for coarse_error, fine_error in zip(errors, errors[1:]):
        ratio = coarse_error / fine_error
        assert 3.95 <= ratio <= 4.05, (epsilon, grids, errors, ratio)
    leading_constant = epsilon * math.pi**4 / 12.0
    assert math.isclose(
        errors[-1] * grids[-1] ** 2,
        leading_constant,
        rel_tol=0.01,
        abs_tol=0.0,
    ), "the residual must have the independently derived h^2 coefficient"


def test_strong_tiny_training_changes_real_checkpoint_parameters_and_honors_budget(
    tmp_path, monkeypatch
):
    """Catch skipped/no-op optimization or saving the untrained initial model.

    The observer delegates every call to the genuine torch Adam step, records
    its real gradient/update norms, and leaves both optimization and objective
    code intact.  Thus history counts alone cannot satisfy the budget check.
    Independent same-seed model tensors and actual predictions also establish
    that the checkpoint contains a learned change.
    """
    config_path = Path(strong_workflow.__file__).with_name("config_tiny.json")
    config = load_config(config_path)
    seed = int(config["seeds"][0])
    epochs = int(config["epochs"])
    steps_per_epoch = math.ceil(int(config["train_inputs"]) / int(config["batch_size"]))
    expected_steps = epochs * steps_per_epoch
    # Fail before training if the named tiny fixture silently becomes costly.
    assert epochs == 1 and expected_steps == 2
    assert int(config["grid_n"]) <= 8
    assert int(config["train_inputs"]) <= 4
    assert int(config["width"]) <= 8 and int(config["latent_dim"]) <= 8

    run_dir = tmp_path / "tiny-strong-training"
    payload_root = Path(strong_workflow.__file__).resolve().parents[2]
    assert not run_dir.resolve().is_relative_to(payload_root), (
        "training artifacts must remain outside the frozen payload"
    )
    observed_steps = []
    real_adam_step = torch.optim.Adam.step

    def observe_real_adam_step(optimizer, *args, **kwargs):
        parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.requires_grad
        ]
        before = [parameter.detach().clone() for parameter in parameters]
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        assert gradients and all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        gradient_squared = sum(float(gradient.detach().double().square().sum()) for gradient in gradients)
        result = real_adam_step(optimizer, *args, **kwargs)
        update_squared = sum(
            float((parameter.detach().double() - old.double()).square().sum())
            for parameter, old in zip(parameters, before)
        )
        observed_steps.append((math.sqrt(gradient_squared), math.sqrt(update_squared)))
        return result

    monkeypatch.setattr(torch.optim.Adam, "step", observe_real_adam_step)
    # Restore the caller's RNG state after constructing/training the real nets.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial_model = CoordinateDeepONet(
            width=int(config["width"]), latent_dim=int(config["latent_dim"])
        ).to(device="cpu", dtype=torch.float32)
        initial_model.eval()
        initial_parameters = {
            name: parameter.detach().clone()
            for name, parameter in initial_model.named_parameters()
        }
        manifest = strong_workflow.train_run(config_path, run_dir, seed=seed, device="cpu")
        checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
        learned_model = CoordinateDeepONet(
            width=int(config["width"]), latent_dim=int(config["latent_dim"])
        ).to(device="cpu", dtype=torch.float32)
        learned_model.load_state_dict(checkpoint["state_dict"], strict=True)
        learned_model.eval()

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    saved_manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert saved_manifest == manifest
    assert manifest["optimizer_steps"] == expected_steps
    assert manifest["epochs_completed"] == epochs
    assert len(history) == epochs
    for epoch, row in enumerate(history, start=1):
        assert row["epoch"] == epoch
        assert row["optimizer_steps"] == epoch * steps_per_epoch
        assert math.isfinite(row["train_objective"]) and row["train_objective"] >= 0.0
        assert math.isfinite(row["validation_objective"]) and row["validation_objective"] >= 0.0
    assert len(observed_steps) == expected_steps
    assert all(
        math.isfinite(gradient_norm) and gradient_norm > 0.0
        and math.isfinite(update_norm) and update_norm > 0.0
        for gradient_norm, update_norm in observed_steps
    ), "every reported optimizer step must perform a finite, nonzero tensor update"

    learned_parameters = dict(learned_model.named_parameters())
    assert learned_parameters.keys() == initial_parameters.keys()
    assert all(bool(torch.isfinite(parameter).all()) for parameter in learned_parameters.values())
    changed_names = [
        name for name, parameter in learned_parameters.items()
        if not torch.equal(parameter.detach(), initial_parameters[name])
    ]
    assert changed_names, "checkpoint is identical to the same-seed untrained model"
    delta_squared = sum(
        float((parameter.detach().double() - initial_parameters[name].double()).square().sum())
        for name, parameter in learned_parameters.items()
    )
    initial_squared = sum(float(parameter.double().square().sum()) for parameter in initial_parameters.values())
    assert initial_squared > 0.0
    assert math.sqrt(delta_squared / initial_squared) > 1.0e-6, (
        "checkpoint change must exceed negligible floating-point perturbations",
        changed_names,
    )

    probe = sample_pde_inputs(
        1, int(config["grid_n"]), seed=int(config["heldout_seed"]),
        device="cpu", dtype=torch.float32,
    )
    with torch.no_grad():
        initial_prediction = initial_model(probe)
        learned_prediction = learned_model(probe)
    assert bool(torch.isfinite(learned_prediction).all())
    assert float((learned_prediction - initial_prediction).abs().max()) > 1.0e-7, (
        "the saved parameter update must alter the real operator prediction"
    )
