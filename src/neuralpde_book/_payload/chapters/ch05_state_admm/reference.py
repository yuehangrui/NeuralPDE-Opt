"""Classical independent sparse state-QP reference, used only in assessment."""

import time
import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve
from chapters.ch05.reference import Grid
from chapters.ch05_delivery.reference import state_qp


def reference(problem, n):
    # Reuse the previously independently checked reference for the default
    # public source. The nonzero-source extension assembles its own sparse A;
    # it does not invoke either ADMM smooth block or the coordinate network.
    if problem.source == 0.0:
        return state_qp(n, cap=problem.cap, alpha=problem.alpha)
    started = time.time()
    grid = Grid(n)
    m = n - 1
    t = diags(
        [-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)],
        [-1, 0, 1], format="csr",
    ) * n * n
    a = (kron(t, eye(m)) + kron(eye(m), t)).tocsr()
    hessian = (eye(m * m) + problem.alpha * (a.T @ a)).tocsr()
    f, yd = problem.fields(grid.points)
    rhs = yd.ravel() + problem.alpha * (a.T @ f.ravel())
    y = spsolve(hessian, rhs)
    multiplier = np.zeros_like(y)
    diagonal = hessian.diagonal()
    seen, history = set(), []
    for k in range(150):
        active = multiplier + diagonal * (y - problem.cap) > 0
        if active.tobytes() in seen:
            raise RuntimeError("independent source-QP active set cycle")
        seen.add(active.tobytes())
        free = ~active
        y = np.full_like(rhs, problem.cap)
        if free.any():
            y[free] = spsolve(
                hessian[free][:, free],
                rhs[free] - hessian[free][:, active] @ y[active],
            )
        gradient = hessian @ y - rhs
        multiplier = np.where(active, -gradient, 0.0)
        violation = float(np.maximum(y - problem.cap, 0).max())
        dual_violation = float(np.maximum(-multiplier, 0).max())
        stationarity = float(np.abs(gradient + multiplier).max())
        history.append(dict(
            iteration=k + 1, active=int(active.sum()), violation=violation,
            dual_violation=dual_violation, stationarity_inf=stationarity,
        ))
        if violation < 1e-11 and dual_violation < 5e-8 and stationarity < 5e-8:
            break
    else:
        raise RuntimeError("independent source-QP did not converge")
    u = (a @ y - f.ravel()).reshape(m, m)
    y, multiplier = y.reshape(m, m), multiplier.reshape(m, m)
    return dict(y=y, u=u, mu=multiplier, yd=yd), dict(
        n=n, iterations=k + 1, seconds=time.time() - started,
        objective=float(0.5 * grid.norm(y - yd) ** 2 + 0.5 * problem.alpha * grid.norm(u) ** 2),
        feasibility=violation, dual_violation=dual_violation,
        stationarity_inf=stationarity,
        complementarity_inf=float(np.abs(multiplier * (y - problem.cap)).max()),
        history=history,
        definition="Independent sparse FD upper-state QP with nonzero source; not a neural or continuous certificate",
    )
