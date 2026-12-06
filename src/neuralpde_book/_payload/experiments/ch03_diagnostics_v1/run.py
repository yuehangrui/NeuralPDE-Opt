"""Read-only Chapter 3 evidence and fixed-model validation diagnostics.

This command creates a fresh external output directory. Historical training
identities stay attached to the retained weights; this is not a new training
or held-out-test certification.
"""
import argparse
from datetime import datetime, timezone
import importlib
from pathlib import Path
import sys
import time
import traceback

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE), str(SOURCE / 'src')]
from experiments.ch03_diagnostics_v1.common import dump, finish, new_output, runtime

STAGES = ('evidence', 'physics_checks', 'hints_traces', 'resolution', 'costs')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, help='Retained standalone training assets; read only')
    parser.add_argument('--output', required=True, help='New directory outside source and retained assets')
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=list(STAGES))
    args = parser.parse_args(argv)
    if len(args.stages) != len(set(args.stages)):
        parser.error('Diagnostic stages must be distinct')
    rt = runtime(args.workspace)
    output = new_output(args.output, rt.root)
    started = time.perf_counter()
    protocol = dict(schema='ch03-fixed-validation-diagnostics-v1',
        generated_utc=datetime.now(timezone.utc).isoformat(), source=rt.source,
        stages=args.stages, split='val', training_started=False,
        checkpoint_selection=False, device='cpu', numerical_threads=2,
        saved_predictions=dict(direct_models=54, validation_cases_per_model=[32, 64]),
        hints=dict(indices=[0, 5, 10, 15], period=10, eta=.9, omega=2/3,
                   rtol=1e-8, atol=1e-12, maxiter=10000),
        resolution=dict(indices=[0, 1, 2, 3], intervals=[32, 64, 128], reference_intervals=256),
        costs=dict(indices=[0, 1, 2, 3], repeats=5, residual_tolerance=1e-8,
                   approximation_relative_l2_tolerances=[1e-2, 1e-3, 1e-4]),
        limitations=['Historical exposed-test scalar evidence is a separate appendix, never a selection input.',
            'Saved physical predictions use the nodal-P1 coefficient operator; resolution/cost use analytic-coefficient quadrature.',
            'CPU timing is a shared-host observation; historical trainer seconds do not constitute complete offline cost.',
            'Failures retain partial outputs. A rerun requires another fresh directory.'])
    dump(output / 'PROTOCOL.json', protocol)
    results = {}
    try:
        for stage in args.stages:
            destination = output / stage
            destination.mkdir(exist_ok=False)
            print('START ' + stage, flush=True)
            before = time.perf_counter()
            module = importlib.import_module('experiments.ch03_diagnostics_v1.' + stage)
            result = module.run(rt, destination)
            results[stage] = dict(wall_seconds=time.perf_counter() - before, result=result)
            dump(output / 'PROGRESS.json', dict(completed=list(results), results=results))
            print('COMPLETE ' + stage, flush=True)
        finish(rt, output, dict(stages=list(results), wall_seconds=time.perf_counter() - started))
        print('PASSED ' + str(output), flush=True)
    except BaseException as error:
        dump(output / 'FAILURE.json', dict(completed=list(results),
            error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(),
            wall_seconds=time.perf_counter() - started, training_started=False))
        raise


if __name__ == '__main__':
    main()
