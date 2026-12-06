"""Temporal-only mathematical and lifecycle gates; no neural optimization.

The _source_* functions and their helpers retain the original student function
bodies from test_new_scientific_contracts.py/test_new_branch_regressions.py.
Unittest loops replace pytest parameterization without changing their cases.
Additional regressions cover the exact final Newton tolerance and a multi-DOF,
multi-time-step implicit adjoint with scaled directional finite differences.
These tests do not certify trained accuracy or full scientific acceptance.
"""
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from chapters.ch04_temporal.temporal import TemporalConfig, TemporalHybrid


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

def _source_test_temporal_zero_closure_matches_independent_linear_theta_baseline(theta):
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

def _source_test_temporal_time_order_against_exact_same_p1_semidiscretization(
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

def _small_temporal_config(**changes):
    values = {
        "n_elements": 2,
        "time_steps": 1,
        "t_final": 0.125,
        "theta": 1.0,
        "hidden_width": 1,
        "hidden_depth": 1,
        "newton_iterations": 8,
        "newton_tolerance": 1e-5,
        "quadrature_order": 2,
        "dtype": "float64",
    }
    values.update(changes)
    return TemporalConfig(**values)

def _zero_closure(model):
    """Keep checkpoint regressions independent of random Newton initialisation."""
    with torch.no_grad():
        for parameter in model.net.parameters():
            parameter.zero_()

def _source_test_temporal_checkpoint_preserves_explicit_effective_dtype(
    tmp_path, configured_dtype, effective_dtype
):
    """An explicit dtype must survive save/load instead of reverting to config."""
    problem = TemporalHybrid(
        _small_temporal_config(dtype=configured_dtype), dtype=effective_dtype
    )
    _zero_closure(problem)
    checkpoint = tmp_path / "effective-dtype.pt"
    problem.save_checkpoint(checkpoint, problem.exact_trajectory())

    restored = TemporalHybrid.load_checkpoint(checkpoint)

    assert restored.dtype == effective_dtype
    assert restored.mesh.mass.dtype == effective_dtype
    assert restored.net.pack().dtype == effective_dtype
    torch.testing.assert_close(restored.net.pack(), problem.net.pack(), rtol=0, atol=0)
    assert restored.verify_checkpoint()["passed"]

def _source_test_temporal_builtin_checkpoint_can_be_saved_again_after_reload(tmp_path):
    """Reloading the built-in initial state must retain the checkpoint lifecycle."""
    problem = TemporalHybrid(_small_temporal_config())
    _zero_closure(problem)
    observations = problem.exact_trajectory()
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    problem.save_checkpoint(first, observations)

    restored = TemporalHybrid.load_checkpoint(first)
    restored.save_checkpoint(second, observations)

    reloaded_again = TemporalHybrid.load_checkpoint(second)
    torch.testing.assert_close(
        reloaded_again.net.pack(), problem.net.pack(), rtol=0, atol=0
    )
    assert reloaded_again.verify_checkpoint()["passed"]

class TemporalFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_closure_matches_independent_assembled_theta_system(self):
        for theta in (0.5, 1.0):
            with self.subTest(theta=theta):
                _source_test_temporal_zero_closure_matches_independent_linear_theta_baseline(theta)

    def test_be_and_cn_time_orders_separate_spatial_error(self):
        for theta, bounds, finest in ((1.0, (1.85, 2.10), 0.08), (0.5, (3.90, 4.10), 0.001)):
            with self.subTest(theta=theta):
                _source_test_temporal_time_order_against_exact_same_p1_semidiscretization(theta, bounds, finest)

    def test_effective_checkpoint_dtype_survives_configuration_override(self):
        for configured, effective in (("float64", torch.float32), ("float32", torch.float64)):
            with self.subTest(configured=configured, effective=effective), tempfile.TemporaryDirectory() as directory:
                _source_test_temporal_checkpoint_preserves_explicit_effective_dtype(Path(directory), configured, effective)

    def test_builtin_checkpoint_can_be_saved_again_after_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            _source_test_temporal_builtin_checkpoint_can_be_saved_again_after_reload(Path(directory))

    def test_final_newton_correction_respects_the_same_declared_tolerance(self):
        config = TemporalConfig(n_elements=3, time_steps=1, t_final=0.25,
                                hidden_width=2, hidden_depth=1, newton_iterations=1)
        problem = TemporalHybrid(config, forcing=lambda x, t: torch.zeros_like(x))
        problem.closure = lambda y, t, theta=None, x=None: y.square() + 0.05
        old = torch.tensor([0.2, -0.1], dtype=torch.float64)
        parameters = problem.net.pack().detach()
        t0, t1 = problem.times
        initial_residual = problem.residual(old, old, t1, t0, parameters)
        jacobian = torch.autograd.functional.jacobian(
            lambda y: problem.residual(y, old, t1, t0, parameters), old)
        after_one = old - torch.linalg.solve(jacobian, initial_residual)
        remainder = float(torch.linalg.vector_norm(problem.residual(after_one, old, t1, t0, parameters)))
        self.assertGreater(remainder, 1e-14, "nonlinear counterexample must have a resolvable remainder")
        self.assertGreater(float(torch.linalg.vector_norm(initial_residual)), 2 * remainder)
        problem.config = replace(config, newton_tolerance=remainder / 10)
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            problem._step(old, t0, t1, parameters)
        # Positive control: one final correction really inside the stated
        # tolerance must remain accepted, rather than always failing at budget.
        problem.config = replace(config, newton_tolerance=2 * remainder)
        solved = problem._step(old, t0, t1, parameters)
        torch.testing.assert_close(solved, after_one, rtol=1e-13, atol=1e-14)
        actual = float(torch.linalg.vector_norm(problem.residual(solved, old, t1, t0, parameters)))
        self.assertLessEqual(actual, problem.config.newton_tolerance)

    def test_multidof_discrete_adjoint_matches_scaled_directional_differences(self):
        for theta in (0.35, 1.0):
            with self.subTest(theta=theta), torch.random.fork_rng():
                torch.manual_seed(17)
                config = TemporalConfig(n_elements=5, time_steps=3, t_final=0.4,
                                        theta=theta, hidden_width=3, hidden_depth=1,
                                        newton_iterations=20, newton_tolerance=1e-12,
                                        quadrature_order=4)
                problem = TemporalHybrid(config)
                parameters = problem.net.pack().detach()
                observations = problem.exact_trajectory()
                result = problem.discrete_adjoint(parameters, observations)
                self.assertEqual(result["states"].shape, (4, 4))
                self.assertGreater(float(torch.linalg.vector_norm(result["gradient"])), 1e-7)
                self.assertLessEqual(max(result["step_residual_norms"]), config.newton_tolerance)
                indices = torch.arange(parameters.numel(), dtype=parameters.dtype)
                directions = (torch.linspace(0.1, 1.0, parameters.numel(), dtype=parameters.dtype),
                              torch.cos(0.7 * indices + 0.2))
                for direction in directions:
                    direction = direction / torch.linalg.vector_norm(direction)
                    derivative = torch.dot(result["gradient"], direction)
                    for epsilon in (1e-5, 2.5e-6):
                        plus = problem.trajectory_loss(problem.forward(parameters + epsilon * direction), observations)
                        minus = problem.trajectory_loss(problem.forward(parameters - epsilon * direction), observations)
                        finite_difference = (plus - minus) / (2 * epsilon)
                        torch.testing.assert_close(derivative, finite_difference, rtol=2e-5, atol=2e-8)


if __name__ == "__main__":
    unittest.main()

