"""Reload final models and independently check identities, references and metrics.

This supplemental audit does not modify training sources, models or thresholds.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from book_checkpoint_io import load_checkpoint as load_data_checkpoint
from neuralpde_ch02.mesh import make_mesh
from neuralpde_ch02.models import CoordinateMLP
from neuralpde_ch02.obstacle_problems import ObstaclePoisson
from neuralpde_ch02.obstacle_metrics import evaluate_obstacle
from neuralpde_ch02.obstacle_fem import solve_obstacle, evaluate_p1
from neuralpde_ch02.obstacle_training import source_identity
from neuralpde_ch02.training import save_json, validate_checkpoint_progress
from neuralpde_ch02.validation import validate_reference_levels
from neuralpde_ch02.obstacle_cli import validate_selection


def _finite_nonnegative(value, name):
    if not np.isfinite(value) or value < 0:
        raise ValueError('Invalid nonnegative finite diagnostic: ' + name)
    return float(value)


def _verify_reference(root, config, dim):
    """Check every saved FEM array against an independent solve and its KKT."""
    problem = ObstaclePoisson(dim)
    levels = config['fem_levels'][str(dim)]
    validate_reference_levels(levels)
    record = json.loads((root/'fem'/f'obstacle{dim}d_reference.json').read_text())
    if [row['n'] for row in record['solves']] != levels:
        raise ValueError('Missing or mismatched FEM solve levels')
    differences = record['differences_to_finest']
    if [(row['n'], row['fine_n']) for row in differences] != [(n, levels[-1]) for n in levels[:-1]]:
        raise ValueError('Missing or mismatched FEM refinement levels')
    solutions, checks = [], []
    for n, reported in zip(levels, record['solves']):
        mesh, independently_solved, fresh = solve_obstacle(problem, n)
        path = root/'fem'/f'obstacle{dim}d_n{n}.npz'
        with np.load(path, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['nodes'], mesh.nodes)
            np.testing.assert_array_equal(arrays['elements'], mesh.elements)
            values = np.asarray(arrays['values']).copy()
        if values.shape != independently_solved.shape or not np.isfinite(values).all():
            raise ValueError('Invalid FEM nodal field')
        np.testing.assert_allclose(values, independently_solved, rtol=1e-11, atol=1e-12)
        # Check the actual NPZ field, independently of both saved booleans and
        # the fresh solver's diagnostics. Multipliers are nodal forces / mass.
        matrix = mesh.stiffness()
        force = matrix@values-mesh.load(problem, order=6)
        volume = mesh.determinants/(2 if dim == 2 else 1)
        mass = np.zeros(len(mesh.nodes))
        np.add.at(mass, mesh.elements.ravel(), np.repeat(volume/(dim+1), dim+1))
        interior = mesh.interior
        boundary = np.setdiff1d(np.arange(len(mesh.nodes)), interior)
        gap = values[interior]-problem.obstacle(mesh.nodes[interior])[:, 0]
        density = force[interior]/mass[interior]
        kkt = float(np.max(np.abs(np.minimum(gap, density))))
        boundary_error = float(np.max(np.abs(values[boundary]-problem.lifting(mesh.nodes[boundary])[:, 0])))
        if not reported['converged'] or reported['projected_kkt_density_max'] > 1e-9:
            raise ValueError('Reported FEM KKT failure')
        if not fresh['converged'] or not np.isfinite(kkt) or kkt > 1e-9 or boundary_error > 1e-12:
            raise ValueError('Saved FEM field fails independent KKT/boundary check')
        checks.append(dict(n=n, independent_kkt_density_max=kkt,
                           saved_vs_resolved_max=float(np.max(np.abs(values-independently_solved))),
                           npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        solutions.append((mesh, values))
    finest = solutions[-1]
    x, w, _ = finest[0].quadrature(3)
    x, w = x.reshape(-1, dim), w.ravel()
    fy, fg = evaluate_p1(*finest, x)
    measured = []
    for solution, reported in zip(solutions[:-1], differences):
        y, g = evaluate_p1(*solution, x)
        current = dict(l2_difference=float(np.sqrt(np.dot(w, (y[:, 0]-fy[:, 0])**2))),
                       h1_semi_difference=float(np.sqrt(np.dot(w, np.sum((g-fg)**2, axis=1)))))
        for name, value in current.items():
            _finite_nonnegative(reported[name], name)
            np.testing.assert_allclose(reported[name], value, rtol=1e-10, atol=1e-12)
        measured.append(current)
    refinement = all(measured[i+1]['l2_difference'] < measured[i]['l2_difference'] and
                     measured[i+1]['h1_semi_difference'] < measured[i]['h1_semi_difference']
                     for i in range(len(measured)-1))
    return finest, dict(dim=dim, kkt_passed=True, refinement_passed=refinement,
                        levels=levels, independent_solves=checks, independently_integrated_differences=measured)


def _verify_signature(signature, saved, expected):
    if signature != expected:
        raise ValueError('Run signature differs from expected configuration/dimension/seed/tau/source')
    ident = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    if saved['config_id'] != ident or saved['source_sha256'] != expected['source_sha256']:
        raise ValueError('Run identity mismatch')
    for name in ['dim', 'seed', 'tau']:
        if saved[name] != expected[name]:
            raise ValueError('Run metric metadata mismatch: ' + name)
    return ident


def _verify_checkpoint(checkpoint, portable, ident, config):
    if checkpoint['config_id'] != ident:
        raise ValueError('Checkpoint identity mismatch')
    progress = checkpoint['progress']
    validate_checkpoint_progress(progress, config, obstacle=True)
    if progress['adam_done'] != config['adam_steps'] or progress['lbfgs_budget_done'] != config['lbfgs_steps']:
        raise ValueError('Checkpoint training budget incomplete')
    if set(checkpoint['model']) != set(portable):
        raise ValueError('Checkpoint and portable model keys differ')
    for key, value in portable.items():
        committed = checkpoint['model'][key]
        if (not isinstance(value, torch.Tensor) or not isinstance(committed, torch.Tensor)
                or value.dtype != committed.dtype or value.shape != committed.shape
                or not torch.isfinite(value).all() or not torch.isfinite(committed).all()
                or not torch.equal(committed.cpu(), value.cpu())):
            raise ValueError('Checkpoint and portable model weights differ: ' + key)


def _verify_training_records(run, saved, checkpoint, config):
    """Reject inconsistent derived history and reported counters, without repair."""
    progress = checkpoint['progress']
    try:
        history = json.loads((Path(run)/'history.json').read_text())
    except (OSError, ValueError) as error:
        raise ValueError('Missing or invalid serialized training history') from error
    if history != progress['history']:
        raise ValueError('Serialized training history differs from checkpoint journal')
    count = saved.get('objective_evaluations')
    if (isinstance(count, bool) or not isinstance(count, int) or count < 0
            or count != progress['objective_evaluations']):
        raise ValueError('Reported objective-evaluation counter differs from checkpoint')
    seconds = saved.get('training_seconds')
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not np.isfinite(seconds) or seconds < 0 or seconds != progress['training_seconds']):
        raise ValueError('Reported training time differs from checkpoint')
    actual = saved.get('lbfgs_actual_iterations')
    optimizer = checkpoint['lbfgs']
    first = optimizer['param_groups'][0]['params'][0]
    recorded_actual = optimizer['state'].get(first, {}).get('n_iter', 0)
    if (type(actual) is not int or type(recorded_actual) is not int
            or not 0 <= actual <= config['lbfgs_steps'] or actual != recorded_actual):
        raise ValueError('Reported actual L-BFGS iterations differ from checkpoint')


def audit_experiment(root, dims=None):
    root = Path(root)
    experiment = json.loads((root/'EXPERIMENT.json').read_text())
    config = experiment['config']
    sources = source_identity()
    if experiment['source_sha256'] != sources:
        raise ValueError('Source differs from frozen run')
    if 'selection' in experiment:
        selection = validate_selection(experiment['selection'])
        if (root/'.running.lock').exists():
            raise ValueError('Selected experiment is still locked by a writer')
        if dims is not None and list(dims) != selection['dims']:
            raise ValueError('Requested dimensions differ from recorded selection')
        status_path = root/'RUN_STATUS.json'
        if not status_path.is_file():
            raise ValueError('Selected experiment has no completed run status')
        status = json.loads(status_path.read_text())
        if status.get('completed') is not True or any(status.get(key) != values for key, values in selection.items()):
            raise ValueError('Run status differs from completed recorded selection')
    else:
        # Historical records and the dedicated tau driver retain their original
        # config/source-only identity. The driver audits before final status.
        selection = validate_selection(dict(
            dims=list(dims) if dims is not None else [1, 2],
            seeds=config['seeds'], taus=config['taus'],
        ))
    dims = selection['dims']
    expected_folders = {f'obstacle{dim}d_tau{tau:g}_seed{seed}'
                        for dim in dims for tau in selection['taus'] for seed in selection['seeds']}
    actual_folders = {path.name for path in root.glob('obstacle*d_tau*_seed*')}
    if actual_folders != expected_folders:
        missing = sorted(expected_folders-actual_folders)
        unexpected = sorted(actual_folders-expected_folders)
        raise ValueError(f'Model inventory differs from recorded selection: missing={missing}, unexpected={unexpected}')
    criteria = config['acceptance']
    rows, fem_checks = [], []
    torch.set_num_threads(2)
    for dim in dims:
        problem = ObstaclePoisson(dim)
        pc = config['problems'][str(dim)]
        reference, fem_check = _verify_reference(root, config, dim)
        fem_checks.append(fem_check)
        for tau in selection['taus']:
            for seed in selection['seeds']:
                run = root/f'{problem.name}_tau{tau:g}_seed{seed}'
                saved = json.loads((run/'metrics.json').read_text())
                signature = json.loads((run/'config.json').read_text())
                expected = dict(config=config, dim=dim, seed=seed, tau=tau, source_sha256=sources)
                ident = _verify_signature(signature, saved, expected)
                if saved['adam_steps'] != config['adam_steps'] or saved['lbfgs_budget'] != config['lbfgs_steps']:
                    raise ValueError('Incomplete training budget')
                portable = torch.load(run/'model.pt', map_location='cpu', weights_only=True)
                checkpoint = load_data_checkpoint(run/'checkpoint.pt', map_location='cpu')
                _verify_checkpoint(checkpoint, portable, ident, config)
                _verify_training_records(run, saved, checkpoint, config)
                model = CoordinateMLP(problem, pc['width'], pc['depth']).double()
                model.load_state_dict(portable)
                reload = evaluate_obstacle(model, problem, pc['validation_n'], config['validation_order'], tau, reference)
                refined = evaluate_obstacle(model, problem, pc['validation_n']+1, config['validation_order']+1, tau, reference)
                refinement_keys = ['l2_rel', 'h1_semi_rel', 'projected_residual_l2_tau_0.1', 'obstacle_violation_l2', 'dual_violation_l2']
                for key in refinement_keys:
                    reload['quadrature_refinement_abs_change_'+key] = abs(refined[key]-reload[key])
                # Recompute every accepted metric, rather than accepting a
                # finite base reload while trusting the stored refinement.
                keys = set(criteria) | {'l2_rel', 'h1_semi_rel', 'obstacle_violation_max',
                                       'dual_violation_l2', 'projected_residual_l2_tau_0.1',
                                       'complementarity_l2', 'boundary_max'}
                deltas = {key: abs(reload[key]-saved[key]) for key in keys}
                reload_ok = all(np.isfinite(value) and value < 1e-9 for value in deltas.values())
                accuracy = {key: np.isfinite(reload[key]) and reload[key] <= limit
                            for key, limit in criteria.items()}
                if dim == 2:
                    aligned = evaluate_obstacle(model, problem, reference[0].n, 3, tau, reference)
                    aligned_change = abs(aligned['h1_semi_rel']-reload['h1_semi_rel'])
                    stored_aligned = saved['fem_aligned_validation']
                    aligned_deltas = {key: abs(aligned[key]-stored_aligned[key])
                                      for key in ['l2_rel', 'h1_semi_rel', 'projected_residual_l2_tau_0.1']}
                    aligned_deltas['h1_semi_rel_aligned_abs_change'] = abs(aligned_change-saved['h1_semi_rel_aligned_abs_change'])
                    reload_ok = reload_ok and all(np.isfinite(value) and value < 1e-9 for value in aligned_deltas.values())
                    accuracy['fem_aligned_h1_agreement'] = np.isfinite(aligned_change) and aligned_change <= .01
                    deltas.update({'aligned_'+key: value for key, value in aligned_deltas.items()})
                rows.append(dict(dim=dim, seed=seed, tau=tau, reload_ok=bool(reload_ok),
                                 reload_deltas=deltas, empirical_accuracy={k: bool(v) for k, v in accuracy.items()},
                                 passed=bool(reload_ok and all(accuracy.values())), checkpoint_matches_portable=True,
                                 expected_signature_verified=True,
                                 model_sha256=hashlib.sha256((run/'model.pt').read_bytes()).hexdigest()))
    expected_count = len(selection['seeds'])*len(selection['taus'])*len(dims)
    if not rows or len(rows) != expected_count:
        raise ValueError('Formal inventory incomplete')
    return dict(passed=bool(all(row['passed'] for row in rows) and
                           all(fem['kkt_passed'] and fem['refinement_passed'] for fem in fem_checks)),
                note='Empirical preset thresholds, not continuum certificates; 2D reference has a documented discretization error.',
                criteria=criteria, expected_runs=expected_count, audited_dimensions=dims,
                selection=selection, runs=rows, fem=fem_checks,
                numerical_source_sha256=sources,
                audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--dims', nargs='+', type=int, choices=[1, 2])
    args = parser.parse_args()
    result = audit_experiment(args.output, args.dims)
    save_json(Path(args.output)/'OBSTACLE_AUDIT.json', result)
    print(json.dumps(dict(passed=result['passed'], runs=len(result['runs']), fem=result['fem'])), flush=True)
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
