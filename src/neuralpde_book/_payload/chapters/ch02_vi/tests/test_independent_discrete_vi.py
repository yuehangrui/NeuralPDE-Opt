"""Solve an independent discrete convex VI without calling a truth field."""
import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg

from chapters.ch02_vi.core import VIProblem


def active_set_obstacle(cells, forcing, boundary):
    h = 1/cells
    x = np.linspace(0., 1., cells+1)
    operator = scipy.sparse.diags([-np.ones(cells-2), 2*np.ones(cells-1), -np.ones(cells-2)], [-1, 0, 1], format="csc")/h**2
    rhs = np.asarray(forcing(x[1:-1])).copy()
    rhs[0] += boundary[0]/h**2
    rhs[-1] += boundary[1]/h**2
    active = np.ones(cells-1, dtype=bool)
    values = np.zeros(cells-1)
    for _ in range(cells):
        free = ~active
        values[:] = 0
        if free.any():
            values[free] = scipy.sparse.linalg.spsolve(operator[free][:, free], rhs[free])
        multiplier = operator@values-rhs
        new_active = values-.5*h**2*multiplier <= 0
        if np.array_equal(active, new_active):
            assert values.min() >= -1e-12
            assert multiplier.min() >= -1e-10
            assert np.abs(values*multiplier).max() < 1e-11
            return x, np.concatenate(([boundary[0]], values, [boundary[1]]))
        active = new_active
    pytest.fail("independent discrete active-set solver did not converge")


@pytest.mark.parametrize("kind", ["obstacle", "l1"])
def test_three_discrete_grids_recover_dead_core_and_boundary_flux(kind, monkeypatch):
    problem = VIProblem(kind)
    monkeypatch.setattr(VIProblem, "exact", lambda *args: (_ for _ in ()).throw(AssertionError("truth leak")))
    monkeypatch.setattr(VIProblem, "gradient", lambda *args: (_ for _ in ()).throw(AssertionError("gradient leak")))
    errors = []
    for cells in (80, 160, 320):
        # For the certified positive-boundary alpha=2 L1 example the positive
        # branch shifts f by alpha; this is its discrete convex obstacle form.
        source = lambda x: problem.source(x)-(problem.alpha if kind == "l1" else 0.)
        x, state = active_set_obstacle(cells, source, (.09, .09))
        truth = np.maximum(np.abs(x-.5)-.2, 0.)**2
        errors.append(np.max(np.abs(state-truth)))
        h = 1/cells
        left_derivative = (-3*state[0]+4*state[1]-state[2])/(2*h)
        right_derivative = (3*state[-1]-4*state[-2]+state[-3])/(2*h)
        np.testing.assert_allclose([left_derivative, right_derivative], [-.6, .6], atol=1e-10)
        assert np.max(state[(x>=.3)&(x<=.7)]) < 1e-11
    # Contact-aligned piecewise quadratics are solved exactly by this stencil.
    assert max(errors) < 1e-11
