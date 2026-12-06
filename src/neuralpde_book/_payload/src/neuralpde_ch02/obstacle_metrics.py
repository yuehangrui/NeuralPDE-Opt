"""Independent VI diagnostics. A small sampled prox loss is not a certificate."""
import math
import numpy as np
import torch
from .mesh import make_mesh
from .models import gradient, laplacian
from .obstacle_objectives import projected_residual
from .obstacle_fem import evaluate_p1


def field(model, problem, points, batch=2048):
    device = next(model.parameters()).device
    ys, gs, qs = [], [], []
    for start in range(0, len(points), batch):
        x = torch.tensor(points[start:start+batch], dtype=torch.float64, device=device, requires_grad=True)
        y = model(x)
        g = gradient(y, x)
        q = -laplacian(y, x)-problem.source(x)
        ys.append(y.detach().cpu().numpy()[:, 0])
        gs.append(g.detach().cpu().numpy())
        qs.append(q.detach().cpu().numpy()[:, 0])
    return np.concatenate(ys), np.concatenate(gs), np.concatenate(qs)


def evaluate_obstacle(model, problem, n, order, tau, reference=None):
    mesh = make_mesh(problem.dim, n)
    xp, wp, _ = mesh.quadrature(order)
    x, w = xp.reshape(-1, problem.dim), wp.ravel()
    y, g, q = field(model, problem, x)
    gap = y-problem.obstacle(x)[:, 0]
    f = problem.source(x)[:, 0]
    norm = lambda a: float(np.sqrt(np.dot(w, np.asarray(a)**2)))
    if problem.dim == 1:
        ref_y, ref_g = problem.exact(x)[:, 0], problem.gradient(x)
        ref_contact = (x[:, 0] >= .25) & (x[:, 0] <= .75)
        reference_name = 'analytic'
    else:
        if reference is None:
            raise ValueError('2D validation requires an independent FEM reference')
        rm, rv = reference
        ref_y, ref_g = evaluate_p1(rm, rv, x)
        ref_y = np.asarray(ref_y).reshape(-1)
        # Reference contact is classified independently with a fixed nodal-QP tolerance.
        ref_contact = (ref_y-problem.obstacle(x)[:, 0]) <= 1e-8
        reference_name = f'P1 obstacle QP n={rm.n}'
    l2 = norm(y-ref_y)
    h1 = float(np.sqrt(np.dot(w, np.sum((g-ref_g)**2, axis=1))))
    ref_l2, ref_h1 = norm(ref_y), float(np.sqrt(np.dot(w, np.sum(ref_g**2, axis=1))))
    energy = float(np.dot(w, .5*np.sum(g*g, axis=1)-f*y))
    ref_energy = float(np.dot(w, .5*np.sum(ref_g*ref_g, axis=1)-f*ref_y))
    out = dict(reference=reference_name, validation_n=n, validation_order=order,
               l2_abs=l2, l2_rel=l2/max(ref_l2, 1e-14), h1_semi_abs=h1, h1_semi_rel=h1/max(ref_h1, 1e-14),
               obstacle_violation_l2=norm(np.maximum(-gap, 0)), obstacle_violation_max=float(np.maximum(-gap, 0).max()),
               dual_violation_l2=norm(np.maximum(-q, 0)), dual_violation_max=float(np.maximum(-q, 0).max()),
               complementarity_l2=norm(gap*q), energy=energy, reference_energy=ref_energy,
               energy_difference=energy-ref_energy, min_gap=float(gap.min()), min_reaction=float(q.min()))
    obstacle_scale = abs(problem.obstacle_level)
    out['obstacle_violation_relative_max'] = out['obstacle_violation_max']/obstacle_scale
    out['complementarity_relative_l2'] = out['complementarity_l2']/obstacle_scale
    # One common evaluation tau for comparing runs trained with different tau.
    for t in sorted(set([tau, .1])):
        out[f'projected_residual_l2_tau_{t:g}'] = norm(np.minimum(gap/t, q))
    for tol in [1e-4, 1e-3, 5e-3]:
        pred = np.abs(gap) <= tol
        ref_gap = ref_y-problem.obstacle(x)[:, 0]
        out[f'contact_mismatch_measure_tol_{tol:g}'] = float(np.dot(w, pred != (np.abs(ref_gap) <= tol)))
        out[f'contact_mismatch_to_zero_gap_set_tol_{tol:g}'] = float(np.dot(w, pred != ref_contact))
        out[f'contact_measure_tol_{tol:g}'] = float(np.dot(w, pred))
    xb = torch.tensor(problem.boundary_points(), dtype=torch.float64, device=next(model.parameters()).device)
    with torch.no_grad():
        out['boundary_max'] = float((model(xb)-problem.lifting(xb)).abs().max().cpu())
    if problem.dim == 1:
        # Correct energy identity includes the contact reaction term of the exact solution.
        exact_q = ((x[:, 0] > .25) & (x[:, 0] < .75)).astype(float)
        cross = float(np.dot(w, exact_q*(y-ref_y)))
        out['energy_identity_defect'] = abs(energy-ref_energy-.5*h1*h1-cross)
        out['reaction_cross_term'] = cross
    return out


def save_fields(model, problem, path, reference=None, n=201):
    t = np.linspace(0, 1, n)
    if problem.dim == 1:
        x = t[:, None]
    else:
        xx, yy = np.meshgrid(t, t, indexing='ij')
        x = np.stack([xx.ravel(), yy.ravel()], -1)
    y, g, q = field(model, problem, x)
    ref = problem.exact(x)[:, 0] if problem.dim == 1 else np.asarray(evaluate_p1(*reference, x)[0]).reshape(-1)
    np.savez_compressed(path, points=x, y=y, gradient=g, reaction=q, obstacle=problem.obstacle(x)[:, 0], reference=ref)
    if problem.dim == 1:
        bounds = {}
        gap = y-problem.obstacle(x)[:, 0]
        for tol in [1e-4, 1e-3, 5e-3]:
            active = np.abs(gap) <= tol
            changes = np.flatnonzero(active[1:] != active[:-1])
            crossings = ((t[changes]+t[changes+1])/2).tolist()
            bounds[f'{tol:g}'] = dict(crossings=crossings, components=int(np.sum(np.diff(np.r_[False, active, False].astype(int)) == 1)),
                                    threshold_contact_boundary_error=max(abs(crossings[0]-.25), abs(crossings[1]-.75)) if len(crossings)==2 else None,
                                    exact_threshold_crossings=[max(0., .25-math.sqrt(2*tol)), min(1., .75+math.sqrt(2*tol))],
                                    error_vs_thresholded_exact=max(abs(crossings[0]-(.25-math.sqrt(2*tol))), abs(crossings[1]-(.75+math.sqrt(2*tol)))) if len(crossings)==2 else None)
        return bounds
    return None
