"""A bounded Chapter 2 PINN example: train, save, reload and verify on CPU.

This walkthrough reuses the accepted Poisson numerical implementation. Its
small budget and preset demonstration gates are separate from formal studies.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from book_checkpoint_io import load_checkpoint
from neuralpde_ch02.models import CoordinateMLP
from neuralpde_ch02.problems import Poisson
from neuralpde_ch02.metrics import evaluate
from neuralpde_ch02.training import run_one, environment


CONFIG = {
    'name': 'public_cpu_demo', 'seeds': [0], 'methods': ['pinn'],
    'dtype': 'float64', 'adam_steps': 200, 'lbfgs_steps': 100,
    'lbfgs_block': 50, 'log_every': 100, 'learning_rate': 0.001,
    'quadrature_order': 4, 'validation_order': 6,
    'problems': {'1': {'width': 16, 'depth': 2, 'train_n': 8,
                        'validation_n': 32, 'weak_validation_n': 16}},
    'fem_levels': {'1': [16, 32]},
}
GATES = {'l2_rel_max': 0.05, 'boundary_max': 1e-12,
         'reload_metric_absolute_tolerance': 1e-12}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    destination = Path(output).expanduser().resolve()
    source = Path(__file__).resolve().parent
    if destination.exists():
        raise FileExistsError('Choose a fresh demo output directory')
    if destination.is_relative_to(source):
        raise ValueError('Demo output must be outside the numerical sources')
    if any((parent/'WORKSPACE.json').exists() for parent in destination.parents):
        raise ValueError('Keep the demo outside initialized workspaces')
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination/'CONFIG.json', dict(config=CONFIG, gates=GATES,
        purpose='Disposable CPU walkthrough, not a formal experiment',
        payload_sha256=sha(source/'PAYLOAD_MANIFEST.json')))
    write_json(destination/'ENVIRONMENT.json', environment())
    started = time.perf_counter()
    torch.set_num_threads(2)
    metrics = run_one(CONFIG, 1, 'pinn', 0, destination/'training', 'cpu')
    folder = destination/'training/poisson1d_pinn_seed0'
    model_path = folder/'model.pt'
    model_hash = sha(model_path)
    problem = Poisson(1)
    model = CoordinateMLP(problem, width=16, depth=2).double()
    model.load_state_dict(load_checkpoint(model_path, map_location='cpu'), strict=True)
    model.eval()
    pc = CONFIG['problems']['1']
    reloaded = evaluate(model, problem, pc['validation_n'], CONFIG['validation_order'],
                        weak_n=pc['weak_validation_n'])
    keys = ['l2_rel', 'h1_semi_rel', 'boundary_max', 'strong_residual_l2',
            'weak_residual_enriched', 'energy']
    differences = {name: abs(float(metrics[name])-float(reloaded[name])) for name in keys}
    passed = (
        all(math.isfinite(float(reloaded[name])) for name in keys)
        and max(differences.values()) <= GATES['reload_metric_absolute_tolerance']
        and reloaded['l2_rel'] <= GATES['l2_rel_max']
        and reloaded['boundary_max'] <= GATES['boundary_max']
        and sha(model_path) == model_hash
    )
    audit = dict(passed=passed, model_sha256=model_hash, metrics=reloaded,
                 metric_absolute_differences=differences, gates=GATES,
                 nominal_adam_steps=CONFIG['adam_steps'],
                 nominal_lbfgs_budget=CONFIG['lbfgs_steps'],
                 actual_lbfgs_iterations=metrics['lbfgs_actual_iterations'],
                 objective_evaluations=metrics['objective_evaluations'],
                 formal_scientific_acceptance=False)
    write_json(destination/'RELOAD_AUDIT.json', audit)
    x = torch.linspace(0, 1, 101, dtype=torch.float64).reshape(-1, 1)
    with torch.no_grad():
        numerical = model(x).numpy().reshape(-1)
        exact = problem.exact(x).numpy().reshape(-1)
    with (destination/'predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['x', 'state_neural', 'state_exact'])
        writer.writerows(zip(x.numpy().reshape(-1), numerical, exact))
    receipt = dict(passed=passed, seconds=time.perf_counter()-started,
                   purpose='Small CPU installation and numerical walkthrough',
                   formal_training=False, seed=0, l2_rel=reloaded['l2_rel'],
                   reload_audit_sha256=sha(destination/'RELOAD_AUDIT.json'),
                   model_sha256=model_hash)
    write_json(destination/'DEMO_COMPLETE.json', receipt)
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    return run(parser.parse_args().output)


if __name__ == '__main__':
    raise SystemExit(main())
