"""Fixed-field diagnostics independent of the training test optimization."""
import math

import numpy as np
import torch

from neuralpde_ch02.problems import Poisson

from .core import field_derivative, weak_quotient


def gauss_rule(count, *, device="cpu", dtype=torch.float64):
    """Positive Gauss-Legendre rule on the physical interval [0,1]."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("quadrature count must be an integer >= 2")
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return (torch.as_tensor((nodes[:, None]+1)/2, device=device, dtype=dtype),
            torch.as_tensor(weights[:, None]/2, device=device, dtype=dtype))


def finite_difference_reference(cells):
    """Independent second-order central-difference solve, including the lift.

    Solve the tridiagonal system by Thomas elimination.  This solver uses only
    the PDE forcing and Dirichlet data, not the analytical reference solution.
    """
    if isinstance(cells, bool) or not isinstance(cells, int) or cells < 4:
        raise ValueError("fd_cells must be an integer >= 4")
    x = np.linspace(0., 1., cells+1)
    rhs = (math.pi**2*np.sin(math.pi*x[1:-1]))/cells**2
    rhs[-1] += 1.
    diagonal = np.full(cells-1, 2.)
    for index in range(1, cells-1):
        multiplier = -1./diagonal[index-1]
        diagonal[index] += multiplier
        rhs[index] -= multiplier*rhs[index-1]
    interior = np.empty(cells-1)
    interior[-1] = rhs[-1]/diagonal[-1]
    for index in range(cells-3, -1, -1):
        interior[index] = (rhs[index]+interior[index+1])/diagonal[index]
    return x, np.concatenate(([0.], interior, [1.]))


def _location(field):
    if isinstance(field, torch.nn.Module):
        first = next(field.parameters(), None)
        if first is not None:
            return first.device, first.dtype
    return torch.device("cpu"), torch.float64


def evaluate_pair(trial, adversary, *, train_points=64, eval_points=257,
                  fd_cells=1024, probe_count=16):
    """Evaluate the saved fields without adapting either network or its head.

    weak_probe_l2 is a finite independent dual norm over energy-orthonormal sine
    tests; it is a held-out diagnostic, not the norm over all of H1_0.
    """
    if isinstance(probe_count, bool) or not isinstance(probe_count, int) or probe_count < 1:
        raise ValueError("probe_count must be a positive integer")
    device, dtype = _location(trial)
    points, weights = gauss_rule(eval_points, device=device, dtype=dtype)
    train_x, train_w = gauss_rule(train_points, device=device, dtype=dtype)
    refined_x, refined_w = gauss_rule(2*eval_points+1, device=device, dtype=dtype)
    problem = Poisson(1)
    values, derivative = field_derivative(trial, points, create_graph=False)
    exact, gradient = problem.exact(points), problem.gradient(points)
    l2_abs = torch.sqrt((weights*(values-exact).square()).sum())
    h1_abs = torch.sqrt((weights*(derivative-gradient).square()).sum())
    l2_den = torch.sqrt((weights*exact.square()).sum())
    h1_den = torch.sqrt((weights*gradient.square()).sum())
    frequencies = torch.arange(1, probe_count+1, device=device, dtype=dtype)[None, :]*math.pi
    sine = math.sqrt(2.)*torch.sin(points*frequencies)/frequencies
    dsine = math.sqrt(2.)*torch.cos(points*frequencies)
    probe_residuals = (weights*(derivative*dsine-problem.source(points)*sine)).sum(dim=0)
    boundary = torch.tensor([[0.], [1.]], device=device, dtype=dtype)
    boundary_error = (trial(boundary)-boundary).abs().max()
    fd_x, fd_values = finite_difference_reference(fd_cells)
    fd_locations = torch.as_tensor(fd_x[:, None], device=device, dtype=dtype)
    learned_on_fd = trial(fd_locations).detach().cpu().numpy().reshape(-1)
    exact_on_fd = problem.exact(fd_x[:, None]).reshape(-1)
    fd_weights = np.full(fd_cells+1, 1./fd_cells)
    fd_weights[[0, -1]] /= 2
    fd_error = float(np.sqrt(np.dot(fd_weights, (learned_on_fd-fd_values)**2)))
    fd_norm = float(np.sqrt(np.dot(fd_weights, fd_values**2)))
    fd_exact_error = float(np.sqrt(np.dot(fd_weights, (fd_values-exact_on_fd)**2)))
    train_value = float(weak_quotient(trial, adversary, train_x, train_w).detach())
    eval_value = float(weak_quotient(trial, adversary, points, weights).detach())
    refined_value = float(weak_quotient(trial, adversary, refined_x, refined_w).detach())
    result = dict(l2_abs=float(l2_abs.detach()), l2_rel=float((l2_abs/l2_den).detach()),
                  h1_semi_abs=float(h1_abs.detach()), h1_semi_rel=float((h1_abs/h1_den).detach()),
                  boundary_max=float(boundary_error.detach()),
                  weak_probe_l2=float(torch.linalg.vector_norm(probe_residuals).detach()),
                  weak_probe_count=probe_count, wan_train=train_value, wan_eval=eval_value,
                  wan_refined=refined_value, quadrature_gap=abs(refined_value-train_value),
                  train_to_eval_gap=abs(eval_value-train_value),
                  evaluation_refinement_gap=abs(refined_value-eval_value),
                  fd_l2_abs=fd_error, fd_l2_rel=fd_error/fd_norm,
                  fd_reference_l2_abs=fd_exact_error,
                  lift_l2_abs=1/math.sqrt(2), train_points=train_points,
                  eval_points=eval_points, refined_eval_points=2*eval_points+1,
                  fd_cells=fd_cells)
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError("nonfinite WAN diagnostic")
    return result
