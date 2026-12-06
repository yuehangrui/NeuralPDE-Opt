"""Run installed launcher tests with the required installed-payload import paths.

Install the package and requirements-test.txt first. This does not run the
registered numerical suites or the formal experiment plan.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--junitxml', type=Path, help='Optional test receipt, preferably outside the checkout')
    parser.add_argument('--optimized', action='store_true', help='Run the same launcher assertions with Python -O')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    spec = importlib.util.spec_from_file_location('_installed_launcher_harness', Path(__file__).with_name('test_distributions.py'))
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    command = [sys.executable, '-I', '-B']
    if args.optimized or sys.flags.optimize:
        command.append('-O')
    command += ['-c', harness.PYTEST_BOOTSTRAP, str(root), '-q', '-p', 'no:cacheprovider', '--import-mode=importlib']
    if args.junitxml:
        command += ['--junitxml='+str(args.junitxml.resolve())]
    command += [str(root / 'tests')]
    print('Installed launcher tests only; numerical regression and formal experiments are separate.', flush=True)
    return subprocess.call(command, cwd=root, env=harness.isolated_environment(os.environ))


if __name__ == '__main__':
    raise SystemExit(main())
