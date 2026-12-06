"""Finite-element load channels for VarMiON's volume and Neumann inputs.

The boundary datum ``q`` is the natural weak load (for
``-epsilon*Delta y + c*y = f``, this is ``epsilon * d_n y`` on the selected
Neumann edge). The three other square edges remain homogeneous Dirichlet.
This mixed-boundary reference is separate from the historical all-Dirichlet
dataset and does not alter its Q=0 model call.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import spsolve

from neuralpde_opt.chapter3.reaction import ReactionFEM
from neuralpde_opt.chapter3.reference import RELATIVE_NORM_FLOOR, finite_vector_norm


def assemble_top_neumann_load(mesh, q_top, order=4):
    """Assemble ``int_(y=1) q v_h ds`` for nodal, piecewise-linear ``q``.

    ``q_top[i]`` is the load value at ``(i / mesh.n, 1)``.  Two-point
    Gauss-Legendre quadrature is exact for the product of the linear load and
    linear P1 test trace; larger orders are accepted for audit comparisons.
    """
    if getattr(mesh, "dim", None) != 2 or type(getattr(mesh, "n", None)) is not int or mesh.n < 1:
        raise ValueError("Expected a structured two-dimensional unit-square mesh")
    n = mesh.n
    if mesh.nodes.shape != ((n + 1) ** 2, 2):
        raise ValueError("Mesh does not have the expected structured square topology")
    expected = np.stack(
        np.meshgrid(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 1.0, n + 1), indexing="ij"),
        axis=-1,
    ).reshape(-1, 2)
    if not np.allclose(mesh.nodes, expected, rtol=0.0, atol=1e-14):
        raise ValueError("Expected the unit-square node ordering used by the P1 mesh")
    q_top = np.asarray(q_top, dtype=np.float64)
    if q_top.shape != (n + 1,) or not np.isfinite(q_top).all():
        raise ValueError("q_top must contain one finite value at each top-edge node")
    if type(order) is not int or order < 2:
        raise ValueError("Boundary quadrature order must be an integer >= 2")

    nodes, weights = np.polynomial.legendre.leggauss(order)
    t, weights = (nodes + 1.0) / 2.0, weights / 2.0
    edge_basis = np.stack((1.0 - t, t), axis=1)
    load = np.zeros(len(mesh.nodes), dtype=np.float64)
    edge_length = 1.0 / n
    for i in range(n):
        edge_nodes = np.array([i * (n + 1) + n, (i + 1) * (n + 1) + n])
        q_values = edge_basis @ q_top[i : i + 2]
        local_load = edge_length * np.einsum("q,q,qa->a", weights, q_values, edge_basis)
        np.add.at(load, edge_nodes, local_load)
    return load


def project_load_channels(basis, volume_load, boundary_load):
    """Apply the prescribed linear maps ``z_f=Phi.T b_f``, ``z_q=Phi.T b_q``.

    The basis must satisfy the selected mixed-boundary trial-space constraints.
    In particular, an all-Dirichlet basis vanishes on the Neumann edge and
    cannot represent a nonzero top-boundary response.
    """
    basis = np.asarray(basis, dtype=np.float64)
    volume_load = np.asarray(volume_load, dtype=np.float64)
    boundary_load = np.asarray(boundary_load, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] == 0 or basis.shape[1] == 0:
        raise ValueError("basis must be a nonempty (degrees_of_freedom, rank) matrix")
    if volume_load.shape != (basis.shape[0],) or boundary_load.shape != volume_load.shape:
        raise ValueError("Both load vectors must match the basis degrees of freedom")
    if not all(np.isfinite(a).all() for a in (basis, volume_load, boundary_load)):
        raise ValueError("Basis and load vectors must be finite")
    return basis.T @ volume_load, basis.T @ boundary_load


@dataclass(frozen=True)
class MixedBoundaryReference:
    """Discrete mixed-boundary solution and its separated load vectors."""

    values: np.ndarray
    volume_load: np.ndarray
    boundary_load: np.ndarray
    total_load: np.ndarray
    free_dofs: np.ndarray
    relative_free_residual: float


def solve_top_neumann_reference(fields, n, q_top=None, epsilon=0.01, order=4):
    """Solve the P1 reference problem with top Neumann and other edges Dirichlet.

    ``fields`` supplies the same ``reaction(points)`` and ``source(points)``
    interface as ``ReactionFEM``.  Setting ``q_top=None`` selects Q=0 for this
    mixed-boundary specialization; it does not change the historical model's
    all-Dirichlet source-only training data.
    """
    fem = ReactionFEM(n, epsilon=epsilon, order=order)
    q_top = np.zeros(n + 1, dtype=np.float64) if q_top is None else q_top
    matrix, volume_load, _ = fem.assemble(fields)
    boundary_load = assemble_top_neumann_load(fem.mesh, q_top, order=order)
    total_load = volume_load + boundary_load

    coordinates = fem.mesh.nodes
    dirichlet = (
        np.isclose(coordinates[:, 0], 0.0, rtol=0.0, atol=1e-14)
        | np.isclose(coordinates[:, 0], 1.0, rtol=0.0, atol=1e-14)
        | np.isclose(coordinates[:, 1], 0.0, rtol=0.0, atol=1e-14)
    )
    free_dofs = np.flatnonzero(~dirichlet)
    values = np.zeros(len(coordinates), dtype=np.float64)
    values[free_dofs] = spsolve(
        matrix[free_dofs][:, free_dofs], total_load[free_dofs]
    )
    residual = matrix @ values - total_load
    denominator = max(finite_vector_norm(total_load[free_dofs]), RELATIVE_NORM_FLOOR)
    relative_residual = float(finite_vector_norm(residual[free_dofs]) / denominator)
    if not np.isfinite(values).all() or not np.isfinite(relative_residual):
        raise ValueError("Nonfinite mixed-boundary reference solution")
    return MixedBoundaryReference(
        values=values,
        volume_load=volume_load,
        boundary_load=boundary_load,
        total_load=total_load,
        free_dofs=free_dofs,
        relative_free_residual=relative_residual,
    )
