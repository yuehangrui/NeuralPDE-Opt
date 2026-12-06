"""Independent 1D finite-difference PDE recovery and classical sparse optimum.

SciPy's tridiagonal band solver is independent of the differentiable Green
matrix used in training. Interior quadrature is h I; n counts intervals.
"""

import math

import numpy as np
from scipy.linalg import solve_banded

from .problem import Problem, prox_l1_box


class Grid:
    def __init__(self, n=96, problem=None):
        if type(n) is not int or n < 4:
            raise ValueError("n must be an integer >=4 (number of intervals)")
        self.n, self.h = n, 1.0 / n
        self.problem = Problem() if problem is None else problem
        if not isinstance(self.problem, Problem):
            raise ValueError("problem must be a sparse-control Problem")
        self.x = np.arange(1, n, dtype=np.float64) / n
        self.source, self.target = self.problem.data(self.x)
        self.bands = np.zeros((3, n - 1), dtype=np.float64)
        self.bands[0, 1:] = -n ** 2
        self.bands[1, :] = 2 * n ** 2
        self.bands[2, :-1] = -n ** 2
        # Exact spectral norm of the inverse Dirichlet difference Laplacian.
        self.s_norm = 1.0 / (4 * n ** 2 * math.sin(math.pi / (2 * n)) ** 2)

    def check(self, value):
        result = np.asarray(value, dtype=np.float64)
        if result.shape != (self.n - 1,) or not np.isfinite(result).all():
            raise ValueError("expected a finite interior-grid vector")
        return result

    def norm(self, value):
        return float(np.sqrt(self.h * np.sum(self.check(value) ** 2)))

    def solve(self, rhs):
        return solve_banded((1, 1), self.bands, self.check(rhs),
                            overwrite_ab=False, overwrite_b=False, check_finite=True)

    def apply(self, value):
        value = self.check(value)
        padded = np.pad(value, (1, 1))
        return self.n ** 2 * (2 * value - padded[:-2] - padded[2:])

    def recover(self, control):
        """Recover y and the physical p from control, including nonzero f."""
        state = self.solve(self.check(control) + self.source)
        adjoint = self.solve(state - self.target)
        return state, adjoint

    def cost(self, control):
        control = self.check(control)
        state = self.solve(control + self.source)
        return float(self.h * (
            0.5 * np.sum((state - self.target) ** 2)
            + 0.5 * self.problem.alpha * np.sum(control ** 2)
            + self.problem.rho * np.sum(np.abs(control))))

    def proximal_residual(self, control, adjoint=None):
        control = self.check(control)
        if adjoint is None:
            _, adjoint = self.recover(control)
        return self.norm(control - self.problem.control(self.check(adjoint)))

    def reference(self, tol=1e-12, max_iter=4000):
        """Proximal gradient for the strictly convex discrete L1/box problem.

        The smooth gradient is p+alpha*u. Its Euclidean Lipschitz constant is
        alpha+||S||^2 (h I is a scalar mass). Stopping uses the physical-adjoint
        proximal fixed point, rather than a relative iterate-change heuristic.
        """
        if not math.isfinite(tol) or tol <= 0 or type(max_iter) is not int or max_iter < 1:
            raise ValueError("invalid classical stopping parameters")
        problem = self.problem
        step = 1.0 / (problem.alpha + self.s_norm ** 2)
        control = np.zeros(self.n - 1, dtype=np.float64)
        for iteration in range(max_iter + 1):
            state, adjoint = self.recover(control)
            residual = self.proximal_residual(control, adjoint)
            if residual <= tol:
                return dict(control=control, state=state, adjoint=adjoint,
                            cost=self.cost(control), iterations=iteration,
                            proximal_residual_l2=residual, tolerance=tol,
                            method="proximal gradient; exact FD spectral step")
            if iteration < max_iter:
                control = prox_l1_box(control - step * (adjoint + problem.alpha * control),
                                      step * problem.rho, problem.lower, problem.upper)
        raise RuntimeError(f"sparse-control reference unconverged: residual={residual:.3e}")
