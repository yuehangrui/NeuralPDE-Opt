"""Independent piecewise-polynomial KKT reference; no torch or neural imports."""

import numpy as np


def _coefficients(problem, adjoint):
    xi, bm, bp = problem.interface, problem.beta_minus, problem.beta_plus
    dm, dp = (-.2, .3) if adjoint else (-2., -5.6)
    left, right = (0., 0.) if adjoint else (problem.boundary_left, problem.boundary_right)
    g0, g1 = (0., 0.) if adjoint else (problem.value_jump, problem.flux_jump)
    # Unknowns are [a_minus,b_minus,a_plus,b_plus] in .5*d*x²+a*x+b.
    matrix = np.array([[0., 1., 0., 0.], [0., 0., 1., 1.],
                       [-xi, -1., xi, 1.], [-bm, 0., bp, 0.]])
    rhs = np.array([left, right-.5*dp, g0-.5*(dp-dm)*xi*xi,
                    g1-(bp*dp-bm*dm)*xi])
    am, cm, ap, cp = np.linalg.solve(matrix, rhs)
    return {"minus": (.5*dm, am, cm), "plus": (.5*dp, ap, cp)}


def exact_reference(problem, x, side):
    if side not in ("minus", "plus"):
        raise ValueError("Unknown side")
    x = np.asarray(x, dtype=np.float64)
    low, high = (0., problem.interface) if side == "minus" else (problem.interface, 1.)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or np.any((x < low) | (x > high)):
        raise ValueError("Expected finite 1D points in the requested closed subdomain")
    result = {}
    for name, adjoint in (("state", False), ("adjoint", True)):
        quadratic, linear, constant = _coefficients(problem, adjoint)[side]
        result[name] = quadratic*x*x+linear*x+constant
        result[name+"_dx"] = 2*quadratic*x+linear
        result[name+"_dxx"] = np.full_like(x, 2*quadratic)
    result["control"] = np.clip(-result["adjoint"]/problem.alpha, problem.lower, problem.upper)
    return result
