"""One-dimensional, paired-initialization obstacle tau study.

Calls the frozen training and audit implementations without changing numerical
code. All final iterates are reported, including any that miss preset gates.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    """Keep the previous committed JSON readable if serialization/writing fails."""
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                prefix=path.name+'.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def summarize(root, config, audit):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    columns = ['tau', 'l2_rel', 'h1_semi_rel', 'obstacle_violation_relative_max',
               'dual_violation_l2', 'complementarity_relative_l2', 'projected_residual_l2_tau_0.1']
    rows = []
    lines = ['# One-dimensional obstacle tau sensitivity', '',
             'Three fresh seed-0 runs, identical initial weights and quadrature; all final iterates retained.',
             'This is a single-instance sensitivity check, not a statistical ranking or an update to the formal default.',
             'The historical tau=0.01 continued run is excluded from this comparison.', '',
             '| Training tau | Relative L2 | Relative gradient seminorm | Relative maximum penetration | Dual violation L2 | Relative complementarity L2 | Common residual (tau_ref=0.1) | Preset gates |',
             '|---|---|---|---|---|---|---|---|']
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for index, (tau, check) in enumerate(zip(config['taus'], audit['runs'])):
        run = root / f'obstacle1d_tau{tau:g}_seed0'
        metrics = json.loads((run / 'metrics.json').read_text())
        failed = {key: dict(value=metrics[key], limit=config['acceptance'][key])
                  for key, passed in check['empirical_accuracy'].items() if not passed}
        row = dict(tau=tau, metrics=metrics, all_preset_gates_passed=check['passed'], failed_gates=failed)
        rows.append(row)
        lines.append('|' + '|'.join([f'{metrics[key]:.6g}' for key in columns] +
                                  ['PASS' if check['passed'] else 'FAIL']) + '|')
        with np.load(run / 'fields.npz', allow_pickle=False) as fields:
            x = fields['points'][:, 0]
            label = f'tau={tau:g}'
            if index == 0:
                axes[0].plot(x, fields['reference'], 'k-', label='Analytic')
                axes[0].plot(x, fields['obstacle'], 'k:', label='Obstacle')
                axes[2].plot(x, ((x > .25) & (x < .75)).astype(float), 'k-', label='Analytic (a.e.)')
            axes[0].plot(x, fields['y'], '--', label=label)
            axes[1].plot(x, fields['y'] - fields['reference'], label=label)
            axes[2].plot(x, fields['reaction'], '--', label=label)
    for axis, title in zip(axes, ['State', 'State error', 'Reaction -y"-f']):
        axis.set(xlabel='x', title=title)
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(root / 'tau_comparison.png', dpi=180)
    plt.close(fig)
    lines += ['', '## Budget and actual optimization cost', '',
              '| Tau | Adam steps | Nominal L-BFGS budget | Actual L-BFGS iterations | Objective evaluations | Training seconds |',
              '|---|---|---|---|---|---|']
    for row in rows:
        m = row['metrics']
        lines.append('|' + '|'.join(f'{m[key]:.6g}' for key in ['tau', 'adam_steps', 'lbfgs_budget',
                     'lbfgs_actual_iterations', 'objective_evaluations', 'training_seconds']) + '|')
    lines += ['', 'Timing excludes reference construction, validation and checkpoint I/O.',
              'The L-BFGS budget counts allowed iterations in blocks; actual iterations and closure evaluations are reported separately.',
              'Gate limits are unchanged from the formal obstacle experiment. H1 denotes the gradient seminorm.',
              'Residuals computed with each training tau have different scaling and are not used to rank runs.',
              'The common residual is min((y-psi)/0.1, -Delta y-f), evaluated with the same independent quadrature for all runs.',
              'No validation/test-based model selection was performed; every row uses its final iterate.', '',
              '## Preset gate outcomes', '']
    for row in rows:
        lines.append(f'- tau={row["tau"]:g}: ' + ('all gates passed.' if not row['failed_gates'] else
                     '; '.join(f'{key}={value["value"]:.6g} > {value["limit"]:g}' for key, value in row['failed_gates'].items())))
    lines += ['', 'See OBSTACLE_AUDIT.json for independent CPU reload, checkpoint identity, FEM KKT and quadrature-refinement checks.',
              'INITIALIZATION.json records the actual pre-update checkpoint weights, not only the seed setting.',
              'A save observer records initial weights without modifying tensors, optimizers, losses or progress.',
              'This study covers one one-dimensional problem and one seed; it does not establish robustness across seeds, problems or dimensions.']
    (root / 'TAU_STUDY_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    workspace, output = Path(args.workspace).resolve(), Path(args.output).resolve()
    if output == workspace or workspace in output.parents:
        raise ValueError('Output must be outside the frozen workspace')
    manifest = json.loads((workspace / 'PAYLOAD_MANIFEST.json').read_text())
    for name, expected in manifest['files'].items():
        path = workspace / name
        if path.is_symlink() or not path.resolve().is_relative_to(workspace) or sha(path) != expected:
            raise ValueError('Frozen source mismatch: ' + name)
    config = json.loads(Path(args.config).read_text())
    if config['seeds'] != [0] or config['study']['dimensions'] != [1]:
        raise ValueError('This paired study requires dim=1 and seed=0')
    if config['taus'] != [.003, .01, .03] or config['study']['common_evaluation_tau'] != .1:
        raise ValueError('This protocol fixes three taus and common evaluation tau=0.1')
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError('Use a new output directory or explicitly review and resume')
    sys.path[:0] = [str(workspace / 'src'), str(workspace)]
    import numpy as np
    import torch
    from neuralpde_ch02.models import CoordinateMLP
    from neuralpde_ch02.obstacle_problems import ObstaclePoisson
    from neuralpde_ch02.obstacle_objectives import ObstacleObjective
    from neuralpde_ch02.obstacle_training import run_obstacle, source_identity
    from neuralpde_ch02.obstacle_cli import prepare_references, report
    from neuralpde_ch02.training import environment
    from neuralpde_ch02.validation import validate_training, validate_reference_levels

    validate_training(config, 1)
    for dim in [1, 2]:
        validate_reference_levels(config['fem_levels'][str(dim)])

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    identity = dict(config=config, source_sha256=source_identity())
    runner_identity = dict(runner_sha256=sha(__file__), manifest_sha256=sha(workspace/'PAYLOAD_MANIFEST.json'),
                           device=args.device)
    identities = [('EXPERIMENT.json', identity), ('STUDY_SOURCE.json', runner_identity)]

    def check_output_identity(under_lock=False):
        files = list(output.iterdir()) if output.exists() else []
        if under_lock:
            files = [path for path in files if path.name != '.running.lock']
        if files:
            if not args.resume:
                raise FileExistsError('Use a new output directory or explicitly review and resume')
            if not all((output/name).is_file() for name, _ in identities):
                raise ValueError('Nonempty resume requires both existing experiment identities')
        for name, expected in identities:
            if (output/name).exists() and json.loads((output/name).read_text()) != expected:
                raise ValueError('Resume identity mismatch: ' + name)

    check_output_identity()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / '.running.lock'
    with lock.open('x') as handle:
        handle.write(str(os.getpid()))
    owns_output = False
    try:
        # Recheck under the exclusive lock before any experiment metadata write.
        check_output_identity(under_lock=True)
        runtime = environment()
        runtime['study_device'] = args.device
        if (output/'environment.json').exists():
            if json.loads((output/'environment.json').read_text()) != runtime:
                raise ValueError('Resume runtime differs; retain the original environment record')
        for name, expected in identities:
            if not (output/name).exists():
                write(output/name, expected)
        if not (output/'environment.json').exists():
            write(output / 'environment.json', runtime)
        owns_output = True
        write(output / 'RUN_STATUS.json', dict(completed=False, stage='preflight', pid=os.getpid()))
        pc, problem = config['problems']['1'], ObstaclePoisson(1)
        initial = []
        for tau in config['taus']:
            torch.manual_seed(0)
            np.random.seed(0)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(0)
            model = CoordinateMLP(problem, pc['width'], pc['depth']).to(device=args.device, dtype=torch.float64)
            objective = ObstacleObjective(problem, pc['train_n'], config['quadrature_order'], tau, args.device)
            initial.append(dict(tau=tau, model_sha256=state_digest(model.state_dict()),
                                quadrature_sha256=state_digest({k: getattr(objective, k) for k in ['x', 'weights', 'f', 'psi']}),
                                initial_loss=float(objective(model).detach())))
        if len({row['model_sha256'] for row in initial}) != 1 or len({row['quadrature_sha256'] for row in initial}) != 1:
            raise ValueError('Paired initialization or quadrature differs')
        write(output / 'PREFLIGHT.json', dict(passed=True, torch_default_dtype=str(torch.get_default_dtype()), runs=initial))
        refs = prepare_references(config, output)
        original_save = torch.save
        for tau, expected in zip(config['taus'], initial):
            run = output / f'obstacle1d_tau{tau:g}_seed0'
            write(output / 'RUN_STATUS.json', dict(completed=False, stage='training', current_tau=tau, pid=os.getpid()))

            def observe_save(obj, destination, *positional, **keywords):
                if isinstance(obj, dict) and 'progress' in obj:
                    progress = obj['progress']
                    if progress['adam_done'] == 0 and progress['lbfgs_budget_done'] == 0:
                        digest = state_digest(obj['model'])
                        if digest != expected['model_sha256']:
                            raise ValueError('Actual initial checkpoint differs from paired preflight')
                        original_save({k: v.detach().cpu().clone() for k, v in obj['model'].items()}, run/'initial_model.pt')
                        write(run/'INITIALIZATION.json', dict(expected, actual_model_sha256=digest,
                              verified_before_first_update=True, initial_model_file_sha256=sha(run/'initial_model.pt')))
                return original_save(obj, destination, *positional, **keywords)

            torch.save = observe_save
            try:
                run_obstacle(config, 1, 0, tau, output, args.device, refs[1])
            finally:
                torch.save = original_save
            receipt = json.loads((run/'INITIALIZATION.json').read_text())
            actual_initial = torch.load(run/'initial_model.pt', map_location='cpu', weights_only=True)
            if state_digest(actual_initial) != expected['model_sha256'] or not receipt['verified_before_first_update']:
                raise ValueError('Initial weight evidence mismatch')
        report(output)
        write(output / 'RUN_STATUS.json', dict(completed=False, stage='independent_audit', pid=os.getpid()))
        audit_path = workspace/'experiments/ch02_obstacle_v1/audit.py'
        spec = importlib.util.spec_from_file_location('frozen_obstacle_audit', audit_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        audit = module.audit_experiment(output, dims=[1])
        write(output / 'OBSTACLE_AUDIT.json', audit)
        integrity = all(row['reload_ok'] and row['expected_signature_verified'] and row['checkpoint_matches_portable']
                        for row in audit['runs']) and all(row['kkt_passed'] and row['refinement_passed'] for row in audit['fem'])
        if not integrity or source_identity() != identity['source_sha256']:
            raise ValueError('Independent audit or frozen source identity failed')
        rows = summarize(output, config, audit)
        write(output/'TAU_STUDY.json', dict(completed=True, integrity_passed=True,
              all_taus_meet_preset_gates=audit['passed'], dimensions=[1], seeds=[0], runs=rows,
              default_tau_changed=False, source_sha256=identity['source_sha256']))
        write(output/'RUN_STATUS.json', dict(completed=True, integrity_passed=True,
              all_taus_meet_preset_gates=audit['passed'], dims=[1], seeds=[0], taus=config['taus']))
        print(json.dumps(dict(completed=True, integrity_passed=True, all_taus_meet_preset_gates=audit['passed'])), flush=True)
    except BaseException as error:
        if owns_output:
            write(output/'RUN_STATUS.json', dict(completed=False, failed=True, error=str(error), traceback=traceback.format_exc()))
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
