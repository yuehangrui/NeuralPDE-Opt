"""Independent analytic and negative controls; run only on the Linux server."""
import importlib
import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from chapters.ch02_gpinn.metrics import evaluate_model
from chapters.ch02_gpinn.training import RunConfig


def accuracy_api():
    try:
        return importlib.import_module("chapters.ch02_gpinn.accuracy")
    except ModuleNotFoundError as error:
        if error.name != "chapters.ch02_gpinn.accuracy":
            raise
        pytest.fail("independent predeclared Poisson accuracy verifier is absent")


class AnalyticField(torch.nn.Module):
    def __init__(self, amplitude=1., offset=0., frequency=1):
        super().__init__()
        self.amplitude, self.offset, self.frequency = amplitude, offset, frequency

    def forward(self, x):
        return x + self.amplitude*torch.sin(self.frequency*math.pi*x) + self.offset


def test_native_metrics_do_not_call_overlapping_odd_gauss_rules_independent():
    config = RunConfig(train_order=5, validation_order=7, adam_steps=1)
    report = evaluate_model(AnalyticField(), config, "analytic", {})
    assert report["independent_evaluation"] is False, "both odd rules contain x=0.5"


def test_exact_field_passes_and_has_correct_outward_physical_flux():
    result = accuracy_api().evaluate_accuracy(AnalyticField(), torch.tensor([[.2], [.4]]))
    assert result["passed"], result
    metrics = result["metrics"]
    np.testing.assert_allclose(metrics["boundary_outward_flux"], [1+math.pi, math.pi-1], atol=1e-12)
    assert metrics["flux_balance_abs"] < 1e-12
    assert max(abs(order-2) for order in metrics["fd_convergence_orders"]) < .01
    assert metrics["reference_l2_squared"] == pytest.approx(5/6+2/math.pi)


def test_sine_amplitude_perturbation_matches_closed_form_norms_and_fails():
    result = accuracy_api().evaluate_accuracy(AnalyticField(amplitude=1.02), [[.2]])
    metrics = result["metrics"]
    assert metrics["strong_residual_relative"] == pytest.approx(.02, abs=1e-12)
    assert metrics["l2_relative"] == pytest.approx(.02/math.sqrt(2)/math.sqrt(5/6+2/math.pi))
    assert metrics["h1_seminorm_relative"] == pytest.approx(.02*math.pi/math.sqrt(2)/math.sqrt(1+math.pi**2/2))
    assert not result["passed"]
    assert not result["criteria"]["strong_residual_relative"]


def test_wrong_boundary_fails_even_when_interior_residual_is_zero():
    result = accuracy_api().evaluate_accuracy(AnalyticField(offset=.1), [[.2]])
    assert not result["passed"]
    assert not result["criteria"]["boundary"]
    assert result["metrics"]["strong_residual_relative"] < 1e-12


def test_shared_validation_coordinate_fails_independence():
    api = accuracy_api()
    node = (np.polynomial.legendre.leggauss(256)[0][0]+1)/2
    result = api.evaluate_accuracy(AnalyticField(), [[node]])
    assert not result["passed"]
    assert not result["criteria"]["independent_evaluation"]


def test_high_frequency_small_state_error_still_fails_strong_residual():
    class OscillatoryError(AnalyticField):
        def forward(self, x):
            return super().forward(x) + 1e-4*torch.sin(30*math.pi*x)
    result = accuracy_api().evaluate_accuracy(OscillatoryError(), [[.2]])
    assert result["criteria"]["l2_relative"]
    assert not result["criteria"]["strong_residual_relative"]
    assert not result["passed"]


def test_nonfinite_values_cannot_be_accepted():
    api = accuracy_api()
    report = api.evaluate_accuracy(AnalyticField(), [[.2]])
    report["metrics"]["strong_residual_relative"] = float("nan")
    rejected = api.assess_accuracy(report["metrics"])
    assert not rejected["criteria"]["finite_metrics"]
    assert not rejected["passed"]


def test_tiny_budget_native_run_reports_failed_accuracy(tmp_path):
    from chapters.ch02_gpinn.training import train
    report = train(RunConfig(width=4, depth=1, train_order=8, validation_order=16, adam_steps=1), tmp_path/"tiny")
    assert "accuracy" in report, "native evaluation must carry an actual accuracy decision"
    assert report["accuracy"]["passed"] is False


def test_acceptance_import_stays_free_of_numerical_runtime():
    code = ("import sys; from chapters.ch02_gpinn.accuracy import assess_accuracy; "
            "assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules; "
            "assert not assess_accuracy({})['passed']; assert not assess_accuracy(None)['passed']")
    run = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout+run.stderr


def test_native_cli_returns_failure_for_failed_accuracy(monkeypatch, capsys):
    from chapters.ch02_gpinn import cli
    monkeypatch.setattr(cli, "evaluate_run", lambda *a, **k: {"accuracy": {"passed": False}})
    assert cli.main(["evaluate", "--output", "unused"]) != 0
    assert '"passed": false' in capsys.readouterr().out
