"""Explicit lifecycle commands; every run stays in a verified workspace."""
import argparse
import json
from . import __version__
from .workspace import initialize, run, verify, run_obstacle_workspace, run_ch03_diagnostics, run_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init', help='Create a fresh verified workspace; no training')
    init.add_argument('directory')
    demo = sub.add_parser('demo', help='Explicit tiny CPU PINN training, reload and verification')
    demo.add_argument('--output', required=True, help='Fresh output directory outside installed sources')
    descriptions = {
        'check': 'Run registered numerical regression suites, including disposable fixtures',
        'prepare': 'Generate declared data and references in an initialized workspace',
        'train': 'Run the declared formal chapter training budget',
        'finish': 'Evaluate and report declared completed chapter runs',
        'verify': 'Audit declared chapter artifacts independently',
        'status': 'Inspect verified workspace status; no training',
        'smoke': 'Run declared small-budget integration fixtures',
        'pipeline': 'Run the full prepare/train/evaluate/audit pipeline',
        'extension-plan': 'Show registered representative experiment plans; no training',
        'extension-status': 'Inspect representative experiment status; no training',
        'extension-report': 'Write a source-bound report from existing representative results',
        'extension-train': 'Train one registered representative method/seed case',
        'extension-verify': 'Audit one registered representative method/seed case',
    }
    for command in ['check','prepare','train','finish','verify','status','smoke','pipeline',
                    'extension-plan','extension-status','extension-report','extension-train','extension-verify']:
        p = sub.add_parser(command, help=descriptions[command])
        p.add_argument('--workspace', required=True)
        if command.startswith('extension-'):
            p.add_argument('--extension-root', default='results/book_extensions')
            needs_case = command in ['extension-train','extension-verify']
            p.add_argument('--extension-id', required=needs_case)
            p.add_argument('--seed', type=int, required=needs_case)
        if command in ['train','finish','verify']:
            p.add_argument('--chapter', choices=['all','ch02','ch03','ch04','ch04-depth','ch05'],default='all')
        if command in ['train','pipeline']:
            p.add_argument('--resume', action='store_true')
    obstacle = sub.add_parser('obstacle', help='Explicit Chapter 2 obstacle Prox-PINN extension')
    obstacle.add_argument('--workspace', required=True)
    obstacle.add_argument('--config', default='experiments/ch02_obstacle_v1/full_5000.json')
    obstacle.add_argument('--output', required=True)
    obstacle.add_argument('--device', default='cpu')
    obstacle.add_argument('--dims', nargs='+', type=int, choices=[1,2], default=[1,2])
    obstacle.add_argument('--seeds', nargs='+', type=int)
    obstacle.add_argument('--taus', nargs='+', type=float)
    obstacle.add_argument('--report-only', action='store_true')
    diagnostics = sub.add_parser('ch03-diagnostics', help='Read-only retained validation diagnostics')
    diagnostics.add_argument('--workspace', required=True)
    diagnostics.add_argument('--output', required=True)
    diagnostics.add_argument('--stages', nargs='+', choices=[
        'evidence', 'physics_checks', 'hints_traces', 'resolution', 'costs'])
    args = parser.parse_args()
    if args.command == 'demo':
        raise SystemExit(run_demo(args.output))
    if args.command == 'ch03-diagnostics':
        raise SystemExit(run_ch03_diagnostics(args.workspace, args.output, args.stages))
    if args.command == 'obstacle':
        forwarded = ['--config', args.config, '--output', args.output, '--device', args.device,
                     '--dims', *map(str,args.dims)]
        if args.seeds is not None: forwarded += ['--seeds', *map(str,args.seeds)]
        if args.taus is not None: forwarded += ['--taus', *map(str,args.taus)]
        if args.report_only: forwarded += ['--report-only']
        raise SystemExit(run_obstacle_workspace(args.workspace, forwarded))
    if args.command == 'init':
        root = initialize(args.directory)
        print(json.dumps({'workspace':str(root),'source_files':len(verify(root)['files'])}))
        return
    arguments = [args.command]
    for name in ['extension_root','extension_id','seed']:
        value = getattr(args,name,None)
        if value is not None: arguments += ['--'+name.replace('_','-'),str(value)]
    if hasattr(args,'chapter'): arguments += ['--chapter',args.chapter]
    if getattr(args,'resume',False): arguments += ['--resume']
    raise SystemExit(run(args.workspace,arguments))


if __name__ == '__main__':
    main()
