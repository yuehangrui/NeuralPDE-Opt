"""Independent continuous manufactured and sparse-reference regression checks."""
import math

import numpy as np
import pytest
import torch

from .scientific import (assess_metrics, coefficient_numpy, grid_metrics,
                         solve_reference, accuracy_checks, protocol)
from .strong_operator import discretize_parameters, strong_residuals


def manufactured(n):
    x, y = np.meshgrid(np.linspace(0, 1, n + 1),
                       np.linspace(0, 1, n + 1), indexing="ij")
    wave = np.sin(np.pi*x)*np.sin(2*np.pi*y)
    exact = wave + 0.25 + x + 2*y
    c = 1 + x/3 + y/5
    f = 0.07*5*np.pi**2*wave + c*exact
    return c, f, exact


def test_sparse_reference_second_order_for_continuous_variable_coefficient_pde():
    errors = []
    for n in (16, 32, 64):
        c, f, exact = manufactured(n)
        result = solve_reference(c, f, exact, epsilon=0.07)
        errors.append(np.linalg.norm(result["solution"] - exact)/(n + 1))
        assert result["linear_relative_residual"] < 1e-11
        np.testing.assert_allclose(result["solution"][[0, -1]], exact[[0, -1]])
    assert all(math.log(a/b, 2) > 1.95 for a,b in zip(errors, errors[1:]))


def test_training_stencil_converges_to_continuous_manufactured_operator():
    errors = []
    for n in (16, 32, 64):
        c, f, exact = manufactured(n)
        t = lambda value: torch.tensor(value[None], dtype=torch.float64)
        bulk, boundary = strong_residuals(t(exact), {"c":t(c), "f":t(f), "g":t(exact)}, epsilon=0.07)
        errors.append(float(torch.linalg.vector_norm(bulk))/n)
        assert float(boundary.abs().max()) == 0
    assert all(math.log(a/b, 2) > 1.95 for a,b in zip(errors, errors[1:]))


def test_numpy_coefficient_matches_declared_fourier_field_on_unseen_coordinates():
    parameters = np.array([0.2, -0.9, 0.5, 0.7])
    reference = coefficient_numpy(parameters, 17)
    sampled = discretize_parameters(torch.tensor(parameters[None]), 17, seed=8, dtype=torch.float64)
    np.testing.assert_allclose(reference, sampled["c"][0].numpy(), rtol=0, atol=5e-16)


def test_sparse_reference_matches_independent_sine_series_for_constant_reaction():
    n, c, epsilon = 64, 1.25, 0.01
    shape = (n + 1, n + 1)
    reference = solve_reference(np.full(shape, c), np.ones(shape), np.zeros(shape), epsilon=epsilon)
    k = np.arange(1, 202, 2, dtype=float)
    basis = np.sin(np.pi*np.linspace(0, 1, n + 1)[:,None]*k[None,:])
    amplitudes = 16/(np.pi**2*k[:,None]*k[None,:]) / (epsilon*np.pi**2*(k[:,None]**2+k[None,:]**2)+c)
    spectral = basis @ amplitudes @ basis.T
    assert np.linalg.norm(reference["solution"]-spectral)/np.linalg.norm(spectral) < 0.001
    assert reference["solution"].min() >= -1e-14
    assert reference["solution"].max() <= 1/c


def test_coarse_reference_passes_refined_oracle_but_zero_model_fails():
    n=32
    p=np.array([0.2,-0.3,0.4,0.1])
    c=coefficient_numpy(p,n)
    coarse=solve_reference(c,np.ones_like(c),np.zeros_like(c),epsilon=0.01)
    refined_c=coefficient_numpy(p,2*n)
    fine=solve_reference(refined_c,np.ones_like(refined_c),np.zeros_like(refined_c),epsilon=0.01)
    good=grid_metrics(coarse["solution"], p, epsilon=0.01, reference=coarse, refined_reference=fine)
    bad=grid_metrics(np.zeros_like(c), p, epsilon=0.01, reference=coarse, refined_reference=fine)
    assert good["relative_l2"] < 0.004
    assert good["relative_energy"] < 0.01
    assert good["discrete_stability_satisfied"] is True
    assert bad["relative_l2"] == pytest.approx(1)
    assert bad["relative_residual"] == pytest.approx(1)


def test_science_gate_is_fail_closed_for_missing_nonfinite_and_failed_measurements():
    assert assess_metrics([])["passed"] is False
    row = {"relative_l2":0.001, "relative_energy":0.002,
           "relative_residual":0.01, "boundary_max":0.,
           "reference_relative_l2_change":0.0001,
           "reference_relative_energy_change":0.001,
           "linear_relative_residual":1e-13,
           "discrete_stability_satisfied":True}
    assert assess_metrics([row])["passed"] is True
    for name in ("relative_l2", "relative_energy", "relative_residual"):
        assert assess_metrics([dict(row, **{name:float("nan")})])["passed"] is False
        assert assess_metrics([dict(row, **{name:1.0})])["passed"] is False
    del row["reference_relative_l2_change"]
    assert assess_metrics([row])["passed"] is False


def test_reference_rejects_nonphysical_and_nonfinite_fields():
    shape=(5,5)
    for c in (np.zeros(shape), np.full(shape,np.nan)):
        with pytest.raises(ValueError):
            solve_reference(c,np.ones(shape),np.zeros(shape),epsilon=0.01)


def test_cached_verdict_cannot_be_forged_with_passed_or_incomplete_samples():
    assert not all(accuracy_checks({"passed": True}).values())
    p=protocol()
    row={"relative_l2":0.001,"relative_energy":0.002,"relative_residual":0.01,
         "boundary_max":0.,"reference_relative_l2_change":0.0001,
         "reference_relative_energy_change":0.001,"linear_relative_residual":1e-13,
         "discrete_stability_satisfied":True}
    ids=[f"smooth_cosine_reaction_k4_uniform_coefficients_v1:seed={p['heldout_seed']}:index={i:06d}"
         for i in range(p["heldout_inputs"])]
    rows=[dict(row,grid_n=n,reference_grid_n=2*n,sample_id=i)
          for n in p["evaluation_grids"] for i in ids]
    report=dict(assess_metrics(rows),grid_metrics=rows,heldout_sample_ids=ids,
                training_seed=3,validation_seed=211,training_grid=64)
    assert all(accuracy_checks(report).values())
    report["grid_metrics"]=rows[:-1]
    assert not all(accuracy_checks(report).values())
    report["grid_metrics"]=rows
    report["training_seed"]=307
    assert not all(accuracy_checks(report).values())


@pytest.mark.parametrize("field", ["coefficient", "source", "boundary"])
def test_reference_rejects_complex_pde_fields_before_real_cast(field):
    fields = dict(coefficient=np.ones((5,5)), source=np.ones((5,5)),
                  boundary=np.zeros((5,5)))
    fields[field] = fields[field].astype(complex) + 1j
    with pytest.raises(ValueError, match="real numeric"):
        solve_reference(fields["coefficient"], fields["source"], fields["boundary"], epsilon=0.01)


def test_scientific_reference_rejects_complex_inputs_and_predictions():
    with pytest.raises(ValueError, match="real numeric"):
        coefficient_numpy(np.array([0.1,0.2,0.3,0.4])+1j, 4)
    with pytest.raises(ValueError, match="real numeric"):
        grid_metrics(np.ones((5,5), dtype=complex)+1j, np.zeros(4), epsilon=0.01)
    # Numeric-looking strings must not become valid physical evidence.
    with pytest.raises(ValueError, match="real numeric"):
        coefficient_numpy(["0", "0", "0", "0"], 4)
