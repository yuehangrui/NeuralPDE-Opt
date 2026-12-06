"""Install each built format in a fresh environment and test its launcher.

Each child venv is isolated from both the parent venv and base interpreter.
Pinned tools and pytest are installed from an explicit predownloaded wheelhouse.
Child operations never use an index. Numerical checks belong to the manual job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv


PYTEST_BOOTSTRAP = (
    'import pathlib,sys; import neuralpde_book; '
    'checkout=pathlib.Path(sys.argv[1]).resolve(); '
    'origin=pathlib.Path(neuralpde_book.__file__).resolve(); '
    '\nif origin.is_relative_to(checkout): raise RuntimeError("Installed package must be outside checkout")\n'
    'payload=origin.parent/"_payload"; '
    '\nif not payload.is_dir(): raise RuntimeError("Installed payload is missing")\n'
    'sys.path[:0]=[str(payload),str(payload/"src")]; '
    'import pytest; raise SystemExit(pytest.main(sys.argv[2:]))'
)


def isolated_environment(parent):
    env = {name: value for name, value in parent.items() if not name.startswith('PIP_')}
    for name in ('PYTHONPATH', 'PYTHONHOME', 'PYTEST_ADDOPTS', 'PYTEST_PLUGINS', 'PYTHONOPTIMIZE'):
        env.pop(name, None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
               PIP_NO_INDEX='1', PIP_NO_CACHE_DIR='1', PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_CONFIG_FILE=os.devnull)
    canonical_temp = str(Path(tempfile.gettempdir()).resolve())
    env.update(TEMP=canonical_temp, TMP=canonical_temp, TMPDIR=canonical_temp)
    return env


def create_child_environment(target):
    venv.EnvBuilder(with_pip=True, system_site_packages=False).create(target)
    return target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def wheelhouse_inventory(directory):
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError('An existing offline tool wheelhouse is required')
    files = sorted(directory.iterdir())
    if not files or any(not p.is_file() or p.is_symlink() or p.suffix != '.whl' for p in files):
        raise ValueError('The tool wheelhouse must contain only regular wheel files')
    names = {p.name.split('-', 1)[0].lower().replace('_', '-') for p in files}
    if not {'pip', 'setuptools', 'wheel', 'build', 'packaging', 'pyproject-hooks', 'pytest'}.issubset(names):
        raise ValueError('The offline wheelhouse is missing required build/test tools')
    return [dict(file=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--dist-dir', type=Path)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--tool-wheelhouse', type=Path, required=True,
                        help='Predownloaded exact build tools, pytest and their dependencies; no child network access')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    dist = (args.dist_dir or root / 'dist').resolve()
    wheelhouse = args.tool_wheelhouse.resolve()
    tools = wheelhouse_inventory(wheelhouse)
    reports = args.report_dir.resolve()
    reports.mkdir(parents=True, exist_ok=False)
    archives = [*dist.glob('*.whl'), *dist.glob('*.tar.gz')]
    if len(archives) != 2 or sum(p.suffix == '.whl' for p in archives) != 1:
        raise ValueError('Expected exactly one wheel and one source distribution')
    result = dict(schema='installed-release-launcher-v2', passed=False, formats=[], tool_wheelhouse=tools,
                  isolation='Fresh venvs; system_site_packages=False; explicit offline tool installation',
                  scope='Source/wheel/sdist and launcher tests; numerical science and formal training are separate')
    receipt = reports / 'INSTALLED.json'
    env = isolated_environment(os.environ)
    try:
        with tempfile.TemporaryDirectory(prefix='book-dist-check-') as temporary:
            temporary = Path(temporary).resolve()
            for archive in sorted(archives):
                kind = 'wheel' if archive.suffix == '.whl' else 'sdist'
                entry = dict(format=kind, archive=archive.name, passed=False, commands=[])
                result['formats'].append(entry)
                target = temporary / kind
                python = create_child_environment(target)
                log = reports / (kind + '.log')
                def run(command):
                    entry['commands'].append([str(x) for x in command])
                    with log.open('a', encoding='utf-8') as stream:
                        subprocess.run([str(x) for x in command], cwd=temporary, env=env, check=True,
                                       stdout=stream, stderr=subprocess.STDOUT)
                run([python, '-I', '-m', 'pip', 'install', '--no-index', '--find-links', wheelhouse,
                     '--upgrade', '-r', root / 'requirements-build.txt', '-r', root / 'requirements-test.txt'])
                run([python, '-I', '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-build-isolation',
                     '--force-reinstall', archive])
                probe = ('import importlib.util,json,sys; '
                         'bad=[n for n in ("numpy","scipy","torch") if importlib.util.find_spec(n) is not None]; '
                         'print(json.dumps(dict(prefix=sys.prefix,base_prefix=sys.base_prefix,numerical_modules=bad))); '
                         'sys.exit(1 if bad or sys.prefix==sys.base_prefix else 0)')
                run([python, '-I', '-B', '-c', probe])
                with (reports / (kind + '-environment.txt')).open('w', encoding='utf-8') as stream:
                    subprocess.run([str(python), '-I', '-m', 'pip', 'freeze', '--all'], cwd=temporary, env=env,
                                   check=True, stdout=stream, stderr=subprocess.STDOUT)
                for optimized in (False, True):
                    prefix = [python, '-I', '-B', *(['-O'] if optimized else [])]
                    run([*prefix, root / 'scripts/check_installed.py', '--source', root])
                    # Some launcher contracts import book_driver directly. Use
                    # only verified installed payload paths, never the checkout.
                    run([*prefix, '-c', PYTEST_BOOTSTRAP, root,
                         '-q', '-p', 'no:cacheprovider', '--import-mode=importlib',
                         '--junitxml='+str(reports / (kind + ('-optimized' if optimized else '') + '.xml')),
                         root / 'tests'])
                entry['passed'] = True
        result['passed'] = True
    except BaseException as error:
        result['failure_type'] = type(error).__name__
        raise
    finally:
        receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(passed=True, formats=[x['format'] for x in result['formats']])))


if __name__ == '__main__':
    main()
