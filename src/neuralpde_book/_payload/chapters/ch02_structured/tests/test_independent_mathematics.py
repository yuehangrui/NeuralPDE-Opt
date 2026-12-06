"""Independent flux, conservation and three-grid reference checks."""
import math

import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
import torch

from chapters.ch02_structured import solver


class PolynomialField(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, x):
        state = x*(1-x) + 0*self.anchor
        flux = -(1+x)*(1-2*x) + 0*self.anchor
        return torch.cat((state, flux), dim=1) if self.mode == "mixed" else state


@pytest.mark.parametrize("mode", ["multiscale", "mixed", "data", "xpinn"])
def test_physical_outward_boundary_flux_and_integrated_balance(mode):
    # u=x(1-x), a=1+x => p=-a*u', f=p'=1+4*x.
    # Outward normals are (-1,+1): p*n=(1,2), sum=3=int f.
    model = PolynomialField(mode)
    x = np.linspace(0., 1., 19)
    state, physical_flux = solver._state_flux_prediction(model, x)
    np.testing.assert_allclose(state, x*(1-x), atol=1e-15)
    np.testing.assert_allclose(physical_flux, -(1+x)*(1-2*x), atol=1e-15)
    np.testing.assert_allclose(physical_flux[[0, -1]]*[-1, 1], [1, 2], atol=1e-15)
    assert physical_flux[-1]-physical_flux[0] == pytest.approx(3.)


@pytest.mark.parametrize("mode", ["xpinn", "multiscale", "mixed", "data"])
def test_variable_coefficient_reference_three_grid_convergence_without_exact_api(mode, monkeypatch):
    monkeypatch.setattr(solver, "exact_state", lambda *args: (_ for _ in ()).throw(AssertionError("reference leaked")))
    monkeypatch.setattr(solver, "exact_flux", lambda *args: (_ for _ in ()).throw(AssertionError("flux leaked")))
    errors = []
    for size in (129, 257, 513):
        x, state = solver.fd_reference(mode, size)
        truth = x*(1-x)*(1+.4*x)+.18*np.sin(2*np.pi*x)
        if mode == "multiscale":
            truth += .08*np.sin(12*np.pi*x)
        errors.append(np.linalg.norm(state-truth)/np.linalg.norm(truth))
        # Independent control-volume balance checks the numerical solve itself.
        h = 1/(size-1)
        face = .5*(x[1:]+x[:-1])
        face_flux = -(1+face)*np.diff(state)/h
        f = solver.forcing(torch.tensor(x[1:-1, None], dtype=torch.float64), mode).numpy().ravel()
        np.testing.assert_allclose(np.diff(face_flux)/h, f, rtol=2e-9, atol=1e-9)
    assert all(1.95 < math.log(errors[i]/errors[i+1], 2) < 2.05 for i in range(2))


def test_xpinn_residual_continuity_alone_does_not_imply_flux_continuity():
    # A nonzero homogeneous solution log(1+x) has zero -((1+x)u')'.
    # Thus matching PDE residuals can hide nonzero state and flux jumps.
    x = torch.tensor([[.37]], dtype=torch.float64, requires_grad=True)
    left = lambda q: q*q
    right = lambda q: q*q+torch.log1p(q)
    state, conormal, residual = solver.interface_jumps(left, right, x)
    assert abs(residual.item()) < 1e-12
    assert abs(conormal.item()) == pytest.approx(1.)
    assert abs(state.item()) > .3


def test_variable_coefficient_term_cannot_be_dropped_from_operator():
    x = torch.tensor([[.13], [.43], [.89]], dtype=torch.float64, requires_grad=True)
    state = x**3
    prescribed_source = -6*x-9*x*x
    correct = solver._operator_residual(state, x, prescribed_source)
    assert correct.abs().max().item() < 1e-12
    wrong_without_a_prime = -(1+x)*6*x-prescribed_source
    assert wrong_without_a_prime.abs().min().item() > .01
