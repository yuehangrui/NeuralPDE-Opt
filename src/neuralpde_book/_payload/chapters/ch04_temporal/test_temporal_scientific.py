"""Independent scientific acceptance contracts; run on the numerical server."""

import hashlib
import importlib
import importlib.util
import math
from dataclasses import replace

import pytest
import torch

from .temporal import TemporalConfig, TemporalHybrid


def _science():
    name = __package__ + ".scientific"
    assert importlib.util.find_spec(name) is not None, "independent temporal assessment is missing"
    return importlib.import_module(name)


def _training_metadata(science):
    return {key: value for key, value in science.protocol()["training"].items()
            if key not in {"config", "seeds"}} | {"seed": 3, "iterations": 200,
            "max_iterations": 200, "stop_reason": "iteration_budget"}


def test_continuum_norm_detects_error_even_when_every_nodal_value_is_exact():
    science = _science()
    model = TemporalHybrid(TemporalConfig(n_elements=2, time_steps=2))
    model._set_parameters(torch.zeros_like(model.net.pack()))
    states = torch.exp(-model.times[:, None])
    report = science.trajectory_metrics(model, states, amplitude=1.0, decay_rate=1.0)
    # A tent function has norm^2=1/3 and its product with sin(pi*x)
    # integrates to 4/pi^2. A nodal Euclidean norm would report zero error.
    expected = math.sqrt(5.0 / 3.0 - 16.0 / math.pi**2)
    assert report["space_time_relative_l2"] == pytest.approx(expected, rel=1e-10)
    assert report["terminal_relative_l2"] == pytest.approx(expected, rel=1e-10)
    assert report["closure_rms"] == 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_continuum_norm_rejects_nonfinite_states(bad):
    science = _science()
    model = TemporalHybrid(TemporalConfig(n_elements=2, time_steps=2))
    states = torch.ones((3, 1), dtype=model.dtype)
    states[1, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        science.trajectory_metrics(model, states, amplitude=1.0, decay_rate=1.0)


def test_scientific_acceptance_rejects_smoke_training_protocol(tmp_path):
    science = _science()
    model = TemporalHybrid(TemporalConfig(n_elements=3, time_steps=2))
    path = tmp_path / "smoke.pt"
    model.save_checkpoint(path, training={"epochs": 2, "learning_rate": 1e-5, "seed": 3})
    with pytest.raises(ValueError, match="training protocol"):
        science.assess_checkpoint(path)


def test_reproducible_but_inaccurate_checkpoint_fails_independent_acceptance(tmp_path):
    science = _science()
    model = TemporalHybrid(science.training_config())
    parameters = torch.zeros_like(model.net.pack())
    parameters[-1] = 4.0
    model._set_parameters(parameters)
    path = tmp_path / "inaccurate.pt"
    model.save_checkpoint(path, training=_training_metadata(science))
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    assert TemporalHybrid.verify_saved_checkpoint(path)["passed"]
    report = science.assess_checkpoint(path)
    assert not report["accuracy"]["passed"]
    assert report["accuracy"]["metrics"]["training_input_refined"]["space_time_relative_l2"] > 0.02
    assert report["accuracy"]["metrics"]["low_amplitude_fast_decay"]["closure_rms"] == pytest.approx(4.0)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert report["identity"]["checkpoint_sha256"] == before
    assert report["independence"]["held_out_cases"] == 3


def test_scientific_acceptance_requires_original_observation_protocol(tmp_path):
    science = _science()
    model = TemporalHybrid(science.training_config())
    path = tmp_path / "different-observations.pt"
    model.save_checkpoint(path, observations=0.5 * model.exact_trajectory(),
                          training=_training_metadata(science))
    with pytest.raises(ValueError, match="observations"):
        science.assess_checkpoint(path)


def test_operator_gates_use_independent_references_and_full_gradient_norms():
    report = _science().operator_assessment()["operator_correctness"]
    assert report["passed"], report
    metrics = report["metrics"]
    assert metrics["gradient_checked_parameters"] > 3
    assert len(metrics["crank_nicolson_errors"]) == 3
    assert len(metrics["backward_euler_errors"]) == 3
    assert len(metrics["spatial_l2_errors"]) == 3
    assert len(metrics["quadrature_orders"]) == 3


def test_small_prediction_error_cannot_hide_unmet_training_convergence(tmp_path):
    science = _science()
    model = TemporalHybrid(science.training_config())
    model._set_parameters(torch.zeros_like(model.net.pack()))
    path = tmp_path / "untrained-zero-closure.pt"
    training = _training_metadata(science)
    training.update(converged=True, final_loss=0.0, final_gradient_norm=0.0)
    model.save_checkpoint(path, training=training)
    report = science.assess_checkpoint(path)
    assert not report["accuracy"]["passed"], "prediction accuracy cannot substitute for training convergence"
    assert report["accuracy"]["training"]["loss"] > 1e-9
