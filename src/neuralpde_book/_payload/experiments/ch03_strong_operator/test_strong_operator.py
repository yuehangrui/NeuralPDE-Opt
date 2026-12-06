"""Pytest contracts for the complete Chapter 3 strong-operator workflow.

Run from the payload root with
``python -m pytest -q experiments/ch03_strong_operator/test_strong_operator.py``.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.ch03_strong_operator.model import CoordinateDeepONet
from experiments.ch03_strong_operator import workflow as workflow_module
from experiments.ch03_strong_operator.strong_operator import (
    BOUNDARY_QUADRATURE_ID,
    BULK_QUADRATURE_ID,
    INPUT_DISTRIBUTION_ID,
    boundary_quadrature_weights,
    bulk_quadrature_weights,
    load_config,
    sample_pde_inputs,
    strong_objective,
    strong_residuals,
    validate_config,
)
from experiments.ch03_strong_operator.workflow import evaluate_run, train_run, verify_run


HERE = Path(__file__).resolve().parent


def test_full_batch_physics_refinement_has_audited_budget_and_reload(tmp_path):
    config = load_config(HERE / "config_tiny.json")
    config["refinement"] = {"steps":2,"max_iter":3,"max_eval":6,"history_size":5,
                            "learning_rate":1.0,"tolerance_grad":1e-7,"tolerance_change":1e-10}
    path=tmp_path/"refinement.json"
    path.write_text(json.dumps(config))
    run=tmp_path/"run"
    manifest=train_run(path,run,seed=0)
    assert manifest["optimizer_steps"] == 4
    assert manifest["refinement_steps_completed"] == 2
    history=json.loads((run/"history.json").read_text())
    assert [row["stage"] for row in history] == ["adam","lbfgs","lbfgs"]
    assert history[-1]["closure_evaluations"] >= 2
    assert history[-1]["train_objective"] < history[0]["train_objective"]
    evaluate_run(run)
    assert verify_run(run)["status"] == "identity_verified"


def _manufactured_batch(batch=2, n=4, dtype=torch.float64, epsilon=1.0):
    x = torch.linspace(0.0, 1.0, n + 1, dtype=dtype)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    y = torch.sin(np.pi * xx) * torch.sin(np.pi * yy)
    c = torch.full_like(y, 2.0)
    h2 = (1.0 / n) ** 2
    laplacian = (
        (y[2:, 1:-1] - 2.0 * y[1:-1, 1:-1] + y[:-2, 1:-1])
        + (y[1:-1, 2:] - 2.0 * y[1:-1, 1:-1] + y[1:-1, :-2])
    ) / h2
    f = torch.zeros_like(y)
    f[1:-1, 1:-1] = -epsilon * laplacian + 2.0 * y[1:-1, 1:-1]
    g = torch.zeros_like(y)
    return {
        "c": c.unsqueeze(0).repeat(batch, 1, 1),
        "f": f.unsqueeze(0).repeat(batch, 1, 1),
        "g": g.unsqueeze(0).repeat(batch, 1, 1),
    }, y.unsqueeze(0).repeat(batch, 1, 1)


def test_discrete_manufactured_solution_has_zero_residual():
    inputs, prediction = _manufactured_batch()
    bulk, boundary = strong_residuals(prediction, inputs, epsilon=1.0)
    assert torch.max(torch.abs(bulk)).item() < 2.0e-12
    assert torch.max(torch.abs(boundary)).item() < 2.0e-12


def test_discrete_manufactured_solution_respects_physical_epsilon_scale():
    epsilon = 0.01
    inputs, prediction = _manufactured_batch(epsilon=epsilon)
    bulk, boundary = strong_residuals(prediction, inputs, epsilon=epsilon)
    assert torch.max(torch.abs(bulk)).item() < 2.0e-12
    assert torch.max(torch.abs(boundary)).item() < 2.0e-12


def test_empty_prediction_batch_is_rejected():
    inputs, prediction = _manufactured_batch(batch=1)
    with pytest.raises(ValueError, match="nonempty"):
        strong_residuals(prediction[:0], {key: value[:0] for key, value in inputs.items()})


def test_boundary_quadrature_is_composite_trapezoid_with_physical_perimeter():
    for n in (2, 4, 32, 64):
        weights = boundary_quadrature_weights(n)
        assert weights.shape == (4 * n,)
        assert torch.allclose(weights, torch.full_like(weights, 1.0 / n))
        assert torch.allclose(weights.sum(), torch.tensor(4.0, dtype=weights.dtype))
        bulk_weights = bulk_quadrature_weights(n)
        assert bulk_weights.shape == (n - 1, n - 1)
        assert torch.allclose(bulk_weights.sum(), torch.tensor(1.0, dtype=bulk_weights.dtype))

    inputs, prediction = _manufactured_batch(batch=1, n=4)
    prediction = torch.zeros_like(prediction)
    prediction[:, 0, :] = 1.0
    prediction[:, -1, :] = 1.0
    prediction[:, :, 0] = 1.0
    prediction[:, :, -1] = 1.0
    _, _, boundary_loss = strong_objective(prediction, inputs, epsilon=1.0)
    assert torch.allclose(boundary_loss, torch.tensor(4.0, dtype=prediction.dtype))


def test_input_parameters_are_identical_when_discretized_on_new_grids():
    at_32 = sample_pde_inputs(5, 32, seed=7, start_index=3, dtype=torch.float64)
    at_64 = sample_pde_inputs(5, 64, seed=7, start_index=3, dtype=torch.float64)
    at_128 = sample_pde_inputs(5, 128, seed=7, start_index=3, dtype=torch.float64)
    assert at_32["sample_id"] == at_64["sample_id"] == at_128["sample_id"]
    assert torch.equal(at_32["input_parameters"], at_64["input_parameters"])
    assert torch.equal(at_32["input_parameters"], at_128["input_parameters"])
    assert at_32["c"].shape[-1] == 33
    assert at_64["c"].shape[-1] == 65
    assert at_128["c"].shape[-1] == 129
    for item in (at_32, at_64, at_128):
        assert 1.0 <= float(item["c"].min())
        assert float(item["c"].max()) <= 1.5


def test_input_sampler_ranges_are_contiguous_by_index():
    whole = sample_pde_inputs(7, 12, seed=11)
    tail = sample_pde_inputs(3, 12, seed=11, start_index=4)
    assert torch.equal(whole["input_parameters"][4:], tail["input_parameters"])
    assert whole["sample_id"][4:] == tail["sample_id"]


def test_boundary_residual_is_separate_and_weighted_and_gradient_flows():
    inputs, prediction = _manufactured_batch(batch=2)
    prediction = prediction.clone()
    prediction[0, 0, 2] = 0.25
    prediction.requires_grad_(True)
    _, boundary = strong_residuals(prediction, inputs, epsilon=1.0)
    assert torch.max(torch.abs(boundary[0])).item() == 0.25
    total, bulk_loss, boundary_loss, data_loss = strong_objective(
        prediction,
        inputs,
        epsilon=1.0,
        boundary_weight=3.0,
        target=torch.zeros_like(prediction),
        data_weight=0.5,
        return_data=True,
    )
    assert torch.allclose(total, bulk_loss + 3.0 * boundary_loss + 0.5 * data_loss)
    total.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_coordinate_deeponet_returns_grid_field_and_enforces_zero_boundary():
    inputs = sample_pde_inputs(3, 16, seed=2)
    model = CoordinateDeepONet(width=8, latent_dim=8)
    output = model(inputs)
    assert output.shape == (3, 17, 17)
    edge = torch.cat(
        (output[:, 0, :], output[:, -1, :], output[:, 1:-1, 0], output[:, 1:-1, -1]),
        dim=1,
    )
    assert torch.equal(edge, torch.zeros_like(edge))


def test_coordinate_deeponet_rejects_field_parameter_mismatch():
    inputs = sample_pde_inputs(1, 8, seed=3)
    inputs["c"] = inputs["c"].clone()
    inputs["c"][:, 2, 2] += 0.05
    model = CoordinateDeepONet(width=8, latent_dim=8)
    with pytest.raises(ValueError, match="does not match"):
        model(inputs)


@pytest.mark.parametrize("field,value", [("f", 2.0), ("g", 0.1)])
def test_coordinate_deeponet_fails_closed_for_out_of_family_source_or_boundary(field, value):
    inputs = sample_pde_inputs(1, 8, seed=3)
    inputs[field] = inputs[field].clone()
    inputs[field][:, 2, 2] = value
    model = CoordinateDeepONet(width=8, latent_dim=8)
    with pytest.raises(ValueError):
        model(inputs)


def test_config_freezes_input_quadrature_evaluation_and_training_protocol():
    config = load_config(HERE / "config.json")
    assert config["schema_version"] == "ch03-strong-operator-v2"
    assert config["objective"] == "eq_3.38_discrete_strong"
    assert config["input_distribution"] == INPUT_DISTRIBUTION_ID
    assert config["coefficient_field"]["modes"] == [[1, 0], [0, 1], [1, 1], [2, 1]]
    assert config["model_family"] == "coordinate_deeponet_hard_dirichlet_v1"
    assert config["bulk_quadrature"] == BULK_QUADRATURE_ID
    assert config["boundary_quadrature"] == BOUNDARY_QUADRATURE_ID
    assert config["acceptance"]["require_same_continuous_inputs_across_grids"] is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_distribution", "nodewise_iid_c"),
        ("model_family", "energy_fno"),
        ("coefficient_field", {"base": 1.25}),
        ("bulk_quadrature", "unweighted_mean"),
        ("boundary_quadrature", "perimeter_normalized_mean"),
        ("boundary_weight", 0.0),
        ("data_weight", 0.5),
        ("independent_grids", [64, 32, 128]),
        ("heldout_seed", 0),
        ("heldout_seed", 101),
        ("train_inputs", 0),
    ],
)
def test_config_rejects_protocol_drift(field, value):
    config = load_config(HERE / "config.json")
    config[field] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_config_rejects_missing_or_disabled_acceptance_gate():
    config = load_config(HERE / "config.json")
    del config["acceptance"]["require_reload_identity"]
    with pytest.raises(ValueError):
        validate_config(config)
    config = load_config(HERE / "config.json")
    config["acceptance"]["require_reload_identity"] = False
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0, "n": 8},
        {"batch_size": 1, "n": 1},
        {"batch_size": 1, "n": 8, "seed": -1},
        {"batch_size": 1, "n": 8, "start_index": -1},
    ],
)
def test_sampler_rejects_invalid_population_protocol(kwargs):
    defaults = {"batch_size": 1, "n": 8}
    defaults.update(kwargs)
    with pytest.raises(ValueError):
        sample_pde_inputs(**defaults)


def test_training_evaluation_reload_and_verification_identity_chain(tmp_path):
    config_path = HERE / "config_tiny.json"
    run_dir = tmp_path / "run"
    manifest = train_run(config_path, run_dir, seed=0, device="cpu")
    assert manifest["optimizer_steps"] == 2
    evaluation = evaluate_run(run_dir, device="cpu")
    assert len(evaluation["grid_results"]) == 2
    assert evaluation["grid_results"][0]["sample_ids"] == evaluation["grid_results"][1]["sample_ids"]
    result = verify_run(run_dir, device="cpu")
    assert result["status"] == "identity_verified"
    assert result["scientific_acceptance"] == "pending"
    assert result["same_input_ids_across_grids"] is True

    report_path = run_dir / "evaluation.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["grid_results"][0]["boundary_l2_squared"] += 0.1
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="fresh checkpoint evaluation"):
        verify_run(run_dir, device="cpu")
    evaluate_run(run_dir, device="cpu")

    checkpoint = run_dir / "checkpoint.pt"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="artifact"):
        verify_run(run_dir, device="cpu")


def test_fresh_evaluation_rejects_parameter_drift_with_stable_sample_ids(monkeypatch):
    grid_results = iter(
        (
            {"sample_ids": ["heldout:0"], "input_parameters_sha256": "first"},
            {"sample_ids": ["heldout:0"], "input_parameters_sha256": "second"},
        )
    )
    monkeypatch.setattr(
        workflow_module,
        "_evaluate_grid",
        lambda *args, **kwargs: next(grid_results),
    )
    manifest = {
        "branch_id": "ch03_strong_operator",
        "seed": 0,
        "source_identity": "source",
        "config_identity": "config",
        "artifacts": {"checkpoint.pt": "checkpoint"},
    }
    config = {
        "independent_grids": [4, 8],
        "heldout_seed": 202,
        "heldout_inputs": 1,
        "input_distribution": "smooth_cosine_reaction_k4_uniform_coefficients_v1",
    }
    with pytest.raises(RuntimeError, match="parameter hashes"):
        workflow_module._fresh_evaluation(
            manifest, config, object(), torch.device("cpu")
        )
