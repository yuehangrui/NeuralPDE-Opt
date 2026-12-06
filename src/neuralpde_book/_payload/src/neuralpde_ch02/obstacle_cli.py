"""Explicit obstacle experiment entry point; never writes into historical results."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from .obstacle_problems import ObstaclePoisson
from .obstacle_fem import solve_obstacle, evaluate_p1
from .obstacle_training import run_obstacle, source_identity
from .training import save_json, environment
from .validation import validate_reference_levels, validate_training


def validate_selection(selection):
    """Return a checked effective inventory without changing the run config."""
    if not isinstance(selection, dict) or set(selection) != {'dims', 'seeds', 'taus'}:
        raise ValueError('Selection must contain exactly dims, seeds and taus')
    for name in ('dims', 'seeds', 'taus'):
        values = selection[name]
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError('Selection inventory must be nonempty: ' + name)
        if name == 'dims':
            valid = all(type(value) is int and value in (1, 2) for value in values)
        elif name == 'seeds':
            valid = all(type(value) is int and 0 <= value < 2**32 for value in values)
        else:
            valid = all(type(value) in (int, float) and math.isfinite(value) and value > 0
                        for value in values)
        if not valid or len(set(values)) != len(values):
            raise ValueError('Invalid or duplicate selection values: ' + name)
    if len({f'{tau:g}' for tau in selection['taus']}) != len(selection['taus']):
        raise ValueError('Selected tau values collide in run directory names')
    return dict(dims=list(selection['dims']), seeds=list(selection['seeds']),
                taus=[float(value) for value in selection['taus']])


def prepare_references(config, output):
    # Validate the entire reference plan before the first FEM solve or write.
    for dim in (1, 2):
        validate_reference_levels(config['fem_levels'][str(dim)])
    refs = {}
    for dim in [1, 2]:
        rows, solutions = [], []
        for n in config['fem_levels'][str(dim)]:
            mesh, values, diagnostics = solve_obstacle(ObstaclePoisson(dim), n)
            rows.append(dict(diagnostics))
            solutions.append((mesh, values))
            path = output/'fem'/f'obstacle{dim}d_n{n}.npz'
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, nodes=mesh.nodes, elements=mesh.elements, values=values)
        fine = solutions[-1]
        convergence = []
        # Nested FEM grids: finest-mesh quadrature resolves all P1 gradient jumps.
        from .mesh import make_mesh
        x, w, _ = make_mesh(dim, fine[0].n).quadrature(3)
        x, w = x.reshape(-1, dim), w.ravel()
        fy, fg = evaluate_p1(*fine, x)
        fy = np.asarray(fy).reshape(-1)
        for mesh, values in solutions[:-1]:
            y, g = evaluate_p1(mesh, values, x)
            y = np.asarray(y).reshape(-1)
            convergence.append(dict(n=mesh.n, fine_n=fine[0].n,
                l2_difference=float(np.sqrt(np.dot(w, (y-fy)**2))),
                h1_semi_difference=float(np.sqrt(np.dot(w, np.sum((g-fg)**2,axis=1))))))
        save_json(output/'fem'/f'obstacle{dim}d_reference.json', dict(solves=rows, differences_to_finest=convergence,
                   note='P1 nodal-obstacle QP; for constant obstacles nodal feasibility implies elementwise feasibility. Dual variables are FE loads, not pointwise reaction densities.'))
        refs[dim] = fine
    return refs


def report(output):
    rows = [json.loads(p.read_text()) for p in sorted(output.glob('obstacle*d_tau*/metrics.json'))]
    save_json(output/'aggregate.json', rows)
    lines = ['# Prox-PINN obstacle experiments', '', 'Final models, no label-based selection. H1 means gradient seminorm.', '',
             '|dim|tau|seed|relative L2|relative H1 seminorm|max obstacle violation|dual violation L2|common prox residual L2|',
             '|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append('|'+ '|'.join(str(r[k]) if k in ['dim','tau','seed'] else f'{r[k]:.5e}' for k in
                 ['dim','tau','seed','l2_rel','h1_semi_rel','obstacle_violation_max','dual_violation_l2','projected_residual_l2_tau_0.1'])+'|')
    lines += ['', '2D errors are against the declared finest FEM reference, not an exact continuum solution.',
              'FEM KKT/convergence and quadrature-refinement changes are stored separately.',
              'Contact classifications depend on the explicitly reported tolerances.',
              'Timing excludes validation and checkpoint I/O. No speedup or optimality certificate is claimed.']
    (output/'summary.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for p in sorted(output.glob('obstacle*d_tau*/fields.npz')):
        a = np.load(p)
        dim = a['points'].shape[1]
        if dim == 1:
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
            x = a['points'][:,0]
            axes[0].plot(x,a['reference'],label='Exact'); axes[0].plot(x,a['y'],'--',label='Prox-PINN')
            axes[0].plot(x,a['obstacle'],':',label='Obstacle'); axes[0].legend()
            axes[1].plot(x,a['reaction'],label='Reaction -y"-f'); axes[1].axhline(0,color='gray'); axes[1].legend()
        else:
            n = int(np.sqrt(len(a['y'])))
            fig, axes = plt.subplots(1,3,figsize=(12,3.5))
            for ax,key in zip(axes,['reference','y','reaction']):
                im=ax.imshow(a[key].reshape(n,n).T,origin='lower',extent=[0,1,0,1]); ax.set_title(key); fig.colorbar(im,ax=ax)
        fig.suptitle(p.parent.name); fig.tight_layout(); fig.savefig(p.parent/'solution.png',dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dims', nargs='+', type=int, choices=[1,2], default=[1,2])
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--taus', nargs='+', type=float)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    output = Path(args.output).resolve()
    source_root = Path(__file__).resolve().parents[2]
    if output == source_root or source_root in output.parents:
        raise ValueError('Output must be outside the immutable source workspace')
    if output.exists() and any(output.iterdir()) and not (output/'EXPERIMENT.json').is_file():
        raise ValueError('Refusing a nonempty output directory without an obstacle experiment identity')
    if args.report_only:
        output.mkdir(parents=True,exist_ok=True)
        report(output); return
    sources = source_identity()
    previous = None
    if (output/'EXPERIMENT.json').exists():
        previous = json.loads((output/'EXPERIMENT.json').read_text())
        if previous.get('config') != config or previous.get('source_sha256') != sources:
            raise ValueError('Existing output has different configuration/source identity')
        if 'selection' not in previous:
            raise ValueError('Legacy output has no immutable selection; audit it unchanged and use a new output directory')
    selection = validate_selection(dict(
        dims=args.dims,
        seeds=args.seeds if args.seeds is not None else config['seeds'],
        taus=args.taus if args.taus is not None else config['taus'],
    ))
    for dim in selection['dims']:
        validate_training(config, dim)
    if config.get('dtype', 'float64') != 'float64':
        raise ValueError('Obstacle training requires float64')
    for dim in (1, 2):
        validate_reference_levels(config['fem_levels'][str(dim)])
    identity=dict(config=config, source_sha256=sources, selection=selection)
    if previous is not None and previous != identity:
        raise ValueError('Existing output has different effective selection or experiment identity')
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    # Refuse concurrent writers; stale locks must be reviewed explicitly.
    lock=output/'.running.lock'
    with lock.open('x') as h:
        import os
        h.write(str(os.getpid()))
    try:
        # Recheck while holding the exclusive output lock, and never rewrite
        # matching identity/environment records during recovery.
        experiment_path = output/'EXPERIMENT.json'
        if experiment_path.exists():
            if json.loads(experiment_path.read_text()) != identity:
                raise ValueError('Existing output changed effective selection or experiment identity')
        elif previous is not None:
            raise ValueError('Existing experiment identity disappeared before recovery')
        runtime = environment()
        runtime['obstacle_device'] = args.device
        runtime['torch_default_dtype'] = str(torch.get_default_dtype())
        environment_path = output/'environment.json'
        if environment_path.exists() and json.loads(environment_path.read_text()) != runtime:
            raise ValueError('Existing output has a different runtime/device; original environment is retained')
        if not experiment_path.exists():
            save_json(experiment_path, identity)
        if not environment_path.exists():
            save_json(environment_path, runtime)
        save_json(output/'RUN_STATUS.json',dict(completed=False, **selection))
        refs=prepare_references(config,output)
        for dim in selection['dims']:
            for tau in selection['taus']:
                for seed in selection['seeds']:
                    run_obstacle(config,dim,seed,tau,output,args.device,refs.get(dim))
        report(output)
        save_json(output/'RUN_STATUS.json',dict(completed=True, **selection))
    finally:
        lock.unlink()


if __name__ == '__main__': main()
