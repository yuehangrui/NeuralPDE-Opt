"""Independent closed-form piecewise-quadratic KKT reference."""

import numpy as np


def _adjoint_trace(problem):
    xi, length = problem.interface, problem.right_length
    am = problem.curvature("minus", adjoint=True)
    ap = problem.curvature("plus", adjoint=True)
    denominator = problem.beta_plus / length + problem.beta_minus / xi
    return -(problem.beta_plus * ap * length + problem.beta_minus * am * xi) / denominator


def exact_reference(problem):
    """Return exact state/adjoint polynomials and projected trace control.

    The reference is for independent evaluation only.  The neural training
    objective uses only f, yd, interface jumps and the KKT residuals.
    """
    xi, length = problem.interface, problem.right_length
    q = _adjoint_trace(problem)
    control = float(np.clip(q / problem.alpha, problem.lower, problem.upper))

    # p(x)=q + s_side*(x-xi) + a_side*(x-xi)^2.  The slopes below impose the
    # external zero traces and continuity of the weighted adjoint flux.
    am_p = problem.curvature("minus", adjoint=True)
    ap_p = problem.curvature("plus", adjoint=True)
    sm_p = q / xi + am_p * xi
    sp_p = -q / length - ap_p * length

    # y_minus=y_L+b_m*x+a_m*x^2 and
    # y_plus=y_minus(xi)+g0+b_p*(x-xi)+a_p*(x-xi)^2.
    am_y = problem.curvature("minus")
    ap_y = problem.curvature("plus")
    constant_plus_slope = (
        problem.boundary_right - problem.value_jump - ap_y * length**2
    ) / length
    trace_y = (
        problem.beta_plus * constant_plus_slope
        + problem.beta_minus * problem.boundary_left / xi
        - problem.beta_minus * am_y * xi
        - (problem.flux_jump + control)
    ) / (problem.beta_plus / length + problem.beta_minus / xi)
    bm_y = (trace_y - problem.boundary_left - am_y * xi**2) / xi
    bp_y = constant_plus_slope - trace_y / length

    def evaluate(x, side):
        x = np.asarray(x, dtype=np.float64)
        if side == "minus":
            if np.any((x < 0.0) | (x > xi)):
                raise ValueError("minus points must lie in [0, interface]")
            y = problem.boundary_left + bm_y * x + am_y * x**2
            p = q + sm_p * (x - xi) + am_p * (x - xi) ** 2
        elif side == "plus":
            if np.any((x < xi) | (x > 1.0)):
                raise ValueError("plus points must lie in [interface, 1]")
            z = x - xi
            y = trace_y + problem.value_jump + bp_y * z + ap_y * z**2
            p = q + sp_p * z + ap_p * z**2
        else:
            raise ValueError("side must be 'minus' or 'plus'")
        return {"state": y, "adjoint": p, "control": np.full_like(x, control)}

    def derivative(x, side, field):
        x = np.asarray(x, dtype=np.float64)
        if field not in ("state", "adjoint"):
            raise ValueError("field must be 'state' or 'adjoint'")
        if side == "minus":
            if np.any((x < 0.0) | (x > xi)):
                raise ValueError("minus points must lie in [0, interface]")
            if field == "state":
                return bm_y + 2.0 * am_y * x
            return sm_p + 2.0 * am_p * (x - xi)
        if side == "plus":
            if np.any((x < xi) | (x > 1.0)):
                raise ValueError("plus points must lie in [interface, 1]")
            z = x - xi
            if field == "state":
                return bp_y + 2.0 * ap_y * z
            return sp_p + 2.0 * ap_p * z
        raise ValueError("side must be 'minus' or 'plus'")

    return {
        "control": control,
        "adjoint_trace": q,
        "state_trace_minus": trace_y,
        "evaluate": evaluate,
        "state_curvature": {"minus": am_y, "plus": ap_y},
        "adjoint_curvature": {"minus": am_p, "plus": ap_p},
        "control_projection": float(np.clip(q / problem.alpha, problem.lower, problem.upper)),
        "derivative": derivative,
    }
