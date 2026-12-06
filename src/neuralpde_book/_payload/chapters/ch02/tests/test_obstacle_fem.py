"""Independent checks for the obstacle reference, not neural loss mirrors."""
import unittest
import numpy as np
from neuralpde_ch02.mesh import make_mesh
from neuralpde_ch02.obstacle_fem import solve_obstacle, evaluate_p1


class ConstantObstacle:
    def __init__(self, dim, obstacle=None):
        self.dim = dim
        self.level = (-1/32 if dim == 1 else -0.05) if obstacle is None else obstacle
        self.name = f"obstacle{dim}d"

    def source(self, x):
        return np.full(x.shape[:-1] + (1,), -1.)

    def lifting(self, x):
        return np.zeros(x.shape[:-1] + (1,))

    def obstacle(self, x):
        return np.full(x.shape[:-1] + (1,), self.level)


def exact_1d(x):
    return -1/32 + 0.5 * np.maximum(np.abs(x-0.5)-0.25, 0.)**2


def grad_1d(x):
    return np.where(x < 0.25, x-0.25, np.where(x > 0.75, x-0.75, 0.))


class ObstacleFEMTests(unittest.TestCase):
    def test_affine_evaluation_and_rejection(self):
        rng = np.random.default_rng(52)
        for dim in (1, 2):
            mesh = make_mesh(dim, 7)
            coefficients = np.arange(1, dim+1)
            values = 0.3 + mesh.nodes @ coefficients
            points = np.concatenate((rng.random((50, dim)), np.zeros((1, dim)), np.ones((1, dim))))
            y, gradient = evaluate_p1(mesh, values, points)
            np.testing.assert_allclose(y[:, 0], 0.3 + points @ coefficients, atol=2e-15)
            np.testing.assert_allclose(gradient, np.broadcast_to(coefficients, points.shape), atol=1e-14)
            with self.assertRaises(ValueError):
                evaluate_p1(mesh, values, -np.ones((1, dim)))

    def test_analytic_contact_and_refinement(self):
        problem = ConstantObstacle(1)
        errors = []
        for n in (16, 32):
            mesh, values, diagnostics = solve_obstacle(problem, n)
            np.testing.assert_allclose(values[:, None], exact_1d(mesh.nodes), atol=2e-14)
            x, w, _ = mesh.quadrature(4)
            y, gradient = evaluate_p1(mesh, values, x)
            l2 = np.sqrt(np.sum(w[..., None] * (y-exact_1d(x))**2))
            h1 = np.sqrt(np.sum(w[..., None] * (gradient-grad_1d(x))**2))
            errors.append((l2, h1))
            self.assertTrue(diagnostics["converged"])
            self.assertLess(diagnostics["projected_kkt_density_max"], 1e-10)
            contact = mesh.nodes[:, 0][np.isclose(values, -1/32, atol=1e-12)]
            self.assertAlmostEqual(contact.min(), 0.25)
            self.assertAlmostEqual(contact.max(), 0.75)
        self.assertGreater(errors[0][0]/errors[1][0], 3.9)
        self.assertGreater(errors[0][1]/errors[1][1], 1.9)

    def test_two_dimensional_kkt_and_activity(self):
        problem = ConstantObstacle(2)
        for n in (8, 16):
            mesh, values, diagnostics = solve_obstacle(problem, n)
            self.assertLess(diagnostics["primal_violation_max"], 1e-10)
            self.assertLess(diagnostics["dual_density_violation_max"], 1e-10)
            self.assertLess(diagnostics["complementarity_density_max"], 1e-10)
            self.assertGreater(diagnostics["contact_node_fraction"], 0.)
            self.assertLess(diagnostics["contact_node_fraction"], 1.)
            self.assertLess(diagnostics["boundary_max"], 1e-14)
            # Symmetry in x/y is independent of the PDAS working set.
            np.testing.assert_allclose(values.reshape(n+1, n+1), values.reshape(n+1, n+1).T, atol=1e-12)

    def test_inactive_obstacle_recovers_linear_poisson(self):
        problem = ConstantObstacle(1, obstacle=-1.)
        mesh, values, diagnostics = solve_obstacle(problem, 16)
        np.testing.assert_allclose(values, 0.5 * mesh.nodes[:, 0] * (mesh.nodes[:, 0]-1), atol=1e-13)
        self.assertEqual(diagnostics["contact_nodes"], 0)
        self.assertLess(diagnostics["free_stationarity_density_max"], 1e-10)

    def test_incompatible_boundary_rejected(self):
        with self.assertRaises(ValueError):
            solve_obstacle(ConstantObstacle(1, obstacle=0.1), 8)


if __name__ == "__main__":
    unittest.main()
