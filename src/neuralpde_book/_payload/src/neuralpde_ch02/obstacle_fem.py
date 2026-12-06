"""P1 obstacle reference: solve a bound-constrained convex quadratic program.

The inequality is imposed at mesh nodes, i.e. against the P1 interpolant of the
obstacle. For the constant benchmark obstacles this is the same obstacle at
all points of every element. The multiplier below is a discrete nodal force,
not a pointwise Laplacian of a P1 field. Dividing by lumped mass supplies a
mesh-scaled diagnostic; it is not a continuum multiplier certificate.
"""
import time
import numpy as np
from scipy.sparse.linalg import spsolve
from .mesh import make_mesh


def _lumped_mass(mesh):
    volume = mesh.determinants / (2 if mesh.dim == 2 else 1)
    weights = np.zeros(len(mesh.nodes))
    np.add.at(weights, mesh.elements.ravel(),
              np.repeat(volume / (mesh.dim + 1), mesh.dim + 1))
    return weights


def solve_obstacle(problem, n, order=6, tol=1e-10, max_iter=500):
    """Return ``mesh, nodal_values, diagnostics`` for y >= obstacle.

    The primal-dual active-set iteration solves the strictly convex discrete
    problem to its KKT conditions. Failure raises instead of returning an
    uncertified reference. Boundary data come from ``problem.lifting``.
    ``tol`` bounds primal violation and the lumped-mass-scaled dual and free
    stationarity residuals. The reported multiplier has sign K*y-F >= 0.
    """
    if not np.isfinite(tol) or tol <= 0 or max_iter < 1:
        raise ValueError("tol must be positive and max_iter at least one")
    start = time.perf_counter()
    mesh = make_mesh(problem.dim, n)
    matrix = mesh.stiffness()
    load = mesh.load(problem, order)
    lower = np.asarray(problem.obstacle(mesh.nodes), dtype=float).reshape(-1)
    values = np.asarray(problem.lifting(mesh.nodes), dtype=float).reshape(-1).copy()
    if lower.size != len(mesh.nodes) or values.size != len(mesh.nodes):
        raise ValueError("obstacle and lifting must return one scalar per node")
    if not np.isfinite(lower).all() or not np.isfinite(values).all() or not np.isfinite(load).all():
        raise ValueError("non-finite obstacle problem data")
    interior = mesh.interior
    boundary = np.setdiff1d(np.arange(len(mesh.nodes)), interior)
    if np.any(lower[boundary] > values[boundary] + tol):
        raise ValueError("boundary data violate the obstacle")
    a = matrix[interior][:, interior].tocsr()
    # Interior entries are absolute state values, not lifting corrections.
    boundary_field = values.copy()
    boundary_field[interior] = 0.
    rhs = (load - matrix @ boundary_field)[interior]
    bound = lower[interior]
    mass = _lumped_mass(mesh)[interior]
    diagonal = a.diagonal()
    u = np.maximum(spsolve(a, rhs), bound)
    converged = False
    for iteration in range(1, max_iter + 1):
        multiplier = a @ u - rhs
        active = multiplier - diagonal * (u - bound) >= 0.
        free = ~active
        candidate = bound.copy()
        if np.any(free):
            candidate[free] = spsolve(a[free][:, free],
                                      rhs[free] - a[free][:, active] @ bound[active])
        u = candidate
        multiplier = a @ u - rhs
        gap = u - bound
        scaled_multiplier = multiplier / mass
        primal = float(np.max(np.maximum(-gap, 0.)))
        dual = float(np.max(np.maximum(-scaled_multiplier, 0.)))
        free_stationarity = float(np.max(np.abs(scaled_multiplier[free]))) if np.any(free) else 0.
        complementarity = float(np.max(np.abs(gap * scaled_multiplier)))
        if max(primal, dual, free_stationarity, complementarity) <= tol:
            converged = True
            break
    if not converged:
        raise RuntimeError(f"Obstacle FEM did not converge in {max_iter} iterations: "
                           f"primal={primal:.3e}, dual={dual:.3e}, "
                           f"free_stationarity={free_stationarity:.3e}, "
                           f"complementarity={complementarity:.3e}")
    values[interior] = u
    contact = np.abs(gap) <= max(tol, 1e-12)
    diagnostics = dict(
        problem=getattr(problem, "name", f"obstacle{problem.dim}d"), dim=problem.dim,
        method="obstacle_fem", n=int(n), dofs=int(len(interior)),
        solver="primal_dual_active_set", converged=True, iterations=int(iteration),
        tolerance=float(tol), solve_seconds=float(time.perf_counter()-start),
        primal_violation_max=primal, dual_density_violation_max=dual,
        free_stationarity_density_max=free_stationarity,
        complementarity_density_max=complementarity,
        projected_kkt_density_max=float(np.max(np.abs(np.minimum(gap, scaled_multiplier)))),
        boundary_max=float(np.max(np.abs(values[boundary]-boundary_field[boundary]))),
        contact_nodes=int(np.sum(contact)), contact_node_fraction=float(np.mean(contact)),
        energy=float(0.5 * values @ (matrix @ values) - load @ values),
        obstacle_discretization="nodal P1 interpolant; exact for constant obstacles",
        multiplier_convention="K*y-F on interior nodes; density diagnostics divide by lumped mass",
    )
    return mesh, values, diagnostics


def evaluate_p1(mesh, values, points):
    """Evaluate a uniform P1 field and its elementwise gradient.

    ``points`` has shape (..., dim), including boundary points. Returns values
    (..., 1) and gradients (..., dim). On mesh edges either neighboring gradient
    is valid; this routine deterministically selects one incident element.
    Points outside the unit domain are rejected, not silently extrapolated.
    """
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float).reshape(-1)
    if points.ndim < 1 or points.shape[-1] != mesh.dim:
        raise ValueError("points must end in the spatial dimension")
    if len(values) != len(mesh.nodes) or not np.isfinite(values).all():
        raise ValueError("one finite value per mesh node is required")
    if not np.isfinite(points).all() or np.any(points < -1e-13) or np.any(points > 1+1e-13):
        raise ValueError("evaluation points must lie in [0,1]^dim")
    original_shape = points.shape[:-1]
    physical = np.clip(points.reshape(-1, mesh.dim), 0., 1.)
    coordinates = physical * mesh.n
    cells = np.minimum(np.floor(coordinates).astype(int), mesh.n-1)
    local = coordinates - cells
    if mesh.dim == 1:
        elements = cells[:, 0]
        phi = np.column_stack((1-local[:, 0], local[:, 0]))
    elif mesh.dim == 2:
        # Triangles: (00,10,11) for eta<=xi; (00,11,01) otherwise.
        xi, eta = local[:, 0], local[:, 1]
        first = eta <= xi
        elements = 2 * (cells[:, 0] * mesh.n + cells[:, 1]) + (~first).astype(int)
        phi = np.empty((len(physical), 3))
        phi[first] = np.column_stack((1-xi[first], xi[first]-eta[first], eta[first]))
        phi[~first] = np.column_stack((1-eta[~first], xi[~first], eta[~first]-xi[~first]))
    else:
        raise ValueError("only 1D and 2D uniform meshes are supported")
    nodal = values[mesh.elements[elements]]
    result = np.einsum("qa,qa->q", phi, nodal)
    gradients = np.einsum("qa,qad->qd", nodal, mesh.gradients[elements])
    return result.reshape(*original_shape, 1), gradients.reshape(*original_shape, mesh.dim)
