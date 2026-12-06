"""Reproducible obstacle runs, explicit budgets, source-pinned resume, final models."""
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from book_checkpoint_io import load_checkpoint as load_data_checkpoint
from .models import CoordinateMLP
from .obstacle_problems import ObstaclePoisson
from .obstacle_objectives import ObstacleObjective
from .obstacle_metrics import evaluate_obstacle, save_fields
from .training import (save_json, sync, reconcile_checkpoint_history,
                       validate_completed_checkpoint, validate_portable_model)
from .validation import validate_training


def source_identity():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob('*.py'))}


def run_obstacle(config, dim, seed, tau, output, device, reference=None):
    validate_training(config, dim)
    if config.get('dtype', 'float64') != 'float64':
        raise ValueError('Obstacle training requires dtype=float64')
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    pc = config['problems'][str(dim)]
    problem = ObstaclePoisson(dim)
    run_dir = Path(output)/f'{problem.name}_tau{tau:g}_seed{seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    signature = dict(config=config, dim=dim, seed=seed, tau=tau, source_sha256=source_identity())
    ident = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    if (run_dir/'metrics.json').exists():
        existing = json.loads((run_dir/'metrics.json').read_text())
        if existing['config_id'] != ident:
            raise ValueError('Completed experiment has different identity; use a new output directory')
        if (run_dir/'checkpoint.pt').exists():
            saved = load_data_checkpoint(run_dir/'checkpoint.pt', map_location='cpu')
            validate_completed_checkpoint(run_dir, saved, existing, config, ident, obstacle=True)
        else:
            validate_portable_model(run_dir)
        return existing
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = CoordinateMLP(problem, pc['width'], pc['depth']).to(device=device, dtype=torch.float64)
    objective = ObstacleObjective(problem, pc['train_n'], config['quadrature_order'], tau, device)
    adam = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=config['lbfgs_block'],
                             max_eval=3*config['lbfgs_block'], history_size=50,
                             tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn='strong_wolfe')
    state = dict(adam_done=0, lbfgs_budget_done=0, objective_evaluations=0, training_seconds=0., history=[])
    cp = run_dir/'checkpoint.pt'
    if cp.exists():
        saved = load_data_checkpoint(cp, map_location=device)
        if saved['config_id'] != ident:
            raise ValueError('Resume rejected: source/configuration changed')
        model.load_state_dict(saved['model'])
        adam.load_state_dict(saved['adam'])
        lbfgs.load_state_dict(saved['lbfgs'])
        state = saved['progress']
        torch.set_rng_state(saved['torch_rng'].cpu())
        reconcile_checkpoint_history(run_dir, state, config, obstacle=True)
    save_json(run_dir/'config.json', signature)

    def checkpoint(stage):
        loss = float(objective(model).detach())
        if not math.isfinite(loss):
            raise FloatingPointError('Nonfinite obstacle training loss')
        state['history'].append(dict(stage=stage, loss=loss, adam=state['adam_done'],
                                     lbfgs_budget=state['lbfgs_budget_done'], seconds=state['training_seconds']))
        torch.save(dict(config_id=ident, model=model.state_dict(), adam=adam.state_dict(),
                        lbfgs=lbfgs.state_dict(), progress=state, torch_rng=torch.get_rng_state()), run_dir/'checkpoint.tmp')
        (run_dir/'checkpoint.tmp').replace(cp)
        save_json(run_dir/'history.json', state['history'])
        print(f'{run_dir.name} {stage} Adam={state["adam_done"]} LBFGS_budget={state["lbfgs_budget_done"]} loss={loss:.6e}', flush=True)
    if not state['history']:
        checkpoint('initial')
    while state['adam_done'] < config['adam_steps']:
        end = min(state['adam_done']+config['log_every'], config['adam_steps'])
        sync(device)
        start = time.perf_counter()
        while state['adam_done'] < end:
            adam.zero_grad(set_to_none=True)
            loss = objective(model)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite Adam loss')
            loss.backward()
            adam.step()
            state['adam_done'] += 1
            state['objective_evaluations'] += 1
        sync(device)
        state['training_seconds'] += time.perf_counter()-start
        checkpoint('adam')
    while state['lbfgs_budget_done'] < config['lbfgs_steps']:
        count = min(config['lbfgs_block'], config['lbfgs_steps']-state['lbfgs_budget_done'])
        lbfgs.param_groups[0].update(max_iter=count, max_eval=3*count)
        def closure():
            lbfgs.zero_grad(set_to_none=True)
            loss = objective(model)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite LBFGS loss')
            loss.backward()
            state['objective_evaluations'] += 1
            return loss
        sync(device)
        start = time.perf_counter()
        lbfgs.step(closure)
        sync(device)
        state['training_seconds'] += time.perf_counter()-start
        state['lbfgs_budget_done'] += count
        checkpoint('lbfgs')
    # Report actual iterations, closures and stationarity, not nominal budget as iterations.
    model.zero_grad(set_to_none=True)
    final_loss = objective(model)
    final_loss.backward()
    grad_inf = max(float(p.grad.abs().max()) for p in model.parameters())
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, run_dir/'model.pt')
    metrics = evaluate_obstacle(model, problem, pc['validation_n'], config['validation_order'], tau, reference)
    refined = evaluate_obstacle(model, problem, pc['validation_n']+1, config['validation_order']+1, tau, reference)
    for key in ['l2_rel', 'h1_semi_rel', 'projected_residual_l2_tau_0.1', 'obstacle_violation_l2', 'dual_violation_l2']:
        metrics['quadrature_refinement_abs_change_'+key] = abs(refined[key]-metrics[key])
    if dim == 2:
        aligned = evaluate_obstacle(model, problem, reference[0].n, 3, tau, reference)
        metrics['fem_aligned_validation'] = aligned
        metrics['h1_semi_rel_aligned_abs_change'] = abs(aligned['h1_semi_rel']-metrics['h1_semi_rel'])
    metrics['free_boundary_diagnostics'] = save_fields(model, problem, run_dir/'fields.npz', reference, n=1001 if dim==1 else 161)
    metrics.update(config_id=ident, dim=dim, seed=seed, tau=tau, device=device, final_training_loss=float(final_loss.detach()),
                   final_parameter_gradient_inf=grad_inf, training_seconds=state['training_seconds'], objective_evaluations=state['objective_evaluations'],
                   adam_steps=state['adam_done'], lbfgs_budget=state['lbfgs_budget_done'],
                   lbfgs_actual_iterations=int(lbfgs.state[next(model.parameters())].get('n_iter', 0)),
                   source_sha256=signature['source_sha256'], dtype='float64', n_params=sum(p.numel() for p in model.parameters()))
    if not all(math.isfinite(v) for v in metrics.values() if isinstance(v, (float,int))):
        raise FloatingPointError('Nonfinite final metric')
    save_json(run_dir/'metrics.json', metrics)
    print(f'COMPLETE {run_dir.name} L2={metrics["l2_rel"]:.4e} H1semi={metrics["h1_semi_rel"]:.4e} violation={metrics["obstacle_violation_max"]:.4e}', flush=True)
    return metrics
