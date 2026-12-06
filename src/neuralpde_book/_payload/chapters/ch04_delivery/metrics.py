"""Common physical metrics; these functions never select a trained model.

Book/code notation:
Book 4.6: distinguish predicted y from the state recovered by solving the true PDE for u. control_gradient=alpha*u+p uses that recovered state and true adjoint.
"""

import numpy as np
from chapters.ch04_adaptation.operator_data import ALPHA, EIGENVALUES, kkt


def control_metrics(f, yd, u, y_prediction=None, p_prediction=None):
    if p_prediction is not None and y_prediction is None:
        raise ValueError("adjoint diagnostics require a state prediction")
    values = [f, yd, u]
    if y_prediction is not None:
        values.append(y_prediction)
    if p_prediction is not None:
        values.append(p_prediction)
    fields = [np.atleast_2d(np.asarray(v)) for v in values]
    shape = fields[0].shape
    if (
        len(shape) != 2
        or shape[0] == 0
        or shape[1] != len(EIGENVALUES)
        or not all(
            v.shape == shape and v.dtype.kind in "fiu" and np.isfinite(v).all()
            for v in fields
        )
    ):
        raise ValueError("invalid coefficient fields")
    fields = [v.astype(np.float64, copy=False) for v in fields]
    f, yd, u = fields[:3]
    y = (f + u) / EIGENVALUES
    ystar, ustar, _ = kkt(f, yd)
    norm = lambda v: np.linalg.norm(v, axis=1)
    rel = lambda e, ref: norm(e) / np.maximum(norm(ref), 1e-14)
    control_gradient = ALPHA * u + (y - yd) / EIGENVALUES
    g0 = (f / EIGENVALUES - yd) / EIGENVALUES
    j = 0.125 * (np.sum((y - yd) ** 2, 1) + ALPHA * np.sum(u * u, 1))
    jstar = 0.125 * (np.sum((ystar - yd) ** 2, 1) + ALPHA * np.sum(ustar * ustar, 1))
    result = dict(
        control_relative_l2=rel(u - ustar, ustar),
        recovered_state_relative_l2=rel(y - ystar, ystar),
        true_objective=j,
        reference_objective=jstar,
        objective_gap=j - jstar,
        objective_gap_relative=(j - jstar) / np.maximum(abs(jstar), 1e-14),
        true_gradient_l2=0.5 * norm(control_gradient),
        true_gradient_relative=rel(control_gradient, g0),
    )
    if y_prediction is not None:
        yp = fields[3]
        result.update(
            raw_state_relative_l2=rel(yp - ystar, ystar),
            state_residual_relative=rel(EIGENVALUES * yp - u - f, f),
            raw_objective=0.125 * (np.sum((yp - yd) ** 2, 1) + ALPHA * np.sum(u * u, 1)),
        )
        if p_prediction is not None:
            pp = fields[4]
            result.update(
                adjoint_residual_relative=rel(EIGENVALUES * pp - yp + yd, yd),
                optimality_residual_l2=0.5 * norm(ALPHA * u + pp),
            )
    return result


def state_metrics(rhs, y):
    """State diagnostics with a 1e-14 coefficient-norm denominator floor.

    This matches control_metrics: an exact zero solution has zero relative
    error; a nonzero prediction at zero reference is measured against the
    floor. Absolute L2 errors include the sine basis mass factor sqrt(1/4).
    """
    rhs, y = [np.atleast_2d(np.asarray(v)) for v in (rhs, y)]
    if (
        rhs.ndim != 2
        or rhs.shape != y.shape
        or rhs.shape[0] == 0
        or rhs.shape[1] != len(EIGENVALUES)
        or not all(
            v.dtype.kind in "fiu" and np.isfinite(v).all()
            for v in (rhs, y)
        )
    ):
        raise ValueError("invalid state coefficient fields")
    # Keep the denominator floor representable even for float16 inputs.
    rhs, y = [v.astype(np.result_type(v.dtype, np.float64), copy=False) for v in (rhs, y)]
    truth = rhs / EIGENVALUES
    error = np.linalg.norm(y - truth, axis=1)
    residual = np.linalg.norm(EIGENVALUES * y - rhs, axis=1)
    return dict(
        state_relative_l2=error / np.maximum(np.linalg.norm(truth, axis=1), 1e-14),
        state_residual_relative=residual / np.maximum(np.linalg.norm(rhs, axis=1), 1e-14),
        state_absolute_l2=0.5 * error,
        state_residual_l2=0.5 * residual,
    )


def aggregate(values):
    return {
        key: dict(mean=float(np.mean(a)), std=float(np.std(a)), max=float(np.max(a)))
        for key, a in values.items()
    }
