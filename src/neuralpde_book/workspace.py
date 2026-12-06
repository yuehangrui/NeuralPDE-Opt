"""Create and verify self-contained workspaces; never borrow an old project path."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from . import __version__


RUNTIME_DIRS = {'data', 'development', 'logs', 'reports', 'results', 'verification'}
RUNTIME_FILES = {'CURRENT_TASK.json', 'WORKSPACE.json', '.book-running.lock'}


def _source_file_names(root):
    """List immutable source files, excluding only declared runtime outputs."""
    root = Path(root).resolve()
    names = set()
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current = Path(current)
        relative_dir = current.relative_to(root)
        if relative_dir.parts and relative_dir.parts[0] in RUNTIME_DIRS:
            directories[:] = []
            continue
        for directory in list(directories):
            path = current / directory
            if path.is_symlink():
                raise ValueError('Unsafe source directory: ' + path.relative_to(root).as_posix())
            if directory in {'__pycache__', '.pytest_cache'} or directory in RUNTIME_DIRS and not relative_dir.parts:
                directories.remove(directory)
        for filename in files:
            path = current / filename
            relative = path.relative_to(root)
            name = relative.as_posix()
            if name == 'PAYLOAD_MANIFEST.json' or name in RUNTIME_FILES:
                continue
            if {'__pycache__', '.pytest_cache'}.intersection(relative.parts) or path.suffix in {'.pyc', '.pyo'}:
                continue
            if path.is_symlink():
                raise ValueError('Unsafe source file: ' + name)
            if path.is_file():
                names.add(name)
    return names


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload():
    return Path(__file__).resolve().parent / '_payload'


def verify(root):
    root = Path(root).resolve()
    marker = root / 'WORKSPACE.json'
    if marker.exists():
        identity = json.loads(marker.read_text(encoding='utf-8'))
        if identity['payload_sha256'] != sha(root / 'PAYLOAD_MANIFEST.json'):
            raise ValueError('Workspace manifest identity mismatch')
    manifest = json.loads((root / 'PAYLOAD_MANIFEST.json').read_text(encoding='utf-8'))
    files = manifest.get('files')
    if not isinstance(files, dict):
        raise ValueError('Invalid source manifest')
    expected = set(files)
    actual = _source_file_names(root)
    if actual != expected:
        missing = sorted(expected - actual)
        unlisted = sorted(actual - expected)
        details = []
        if missing:
            details.append('missing=' + ','.join(missing[:10]))
        if unlisted:
            details.append('unlisted=' + ','.join(unlisted[:10]))
        raise ValueError('Payload file set mismatch: ' + '; '.join(details))
    for name, digest in files.items():
        unresolved = root / name
        target = unresolved.resolve()
        if not target.is_relative_to(root) or not target.is_file() or unresolved.is_symlink():
            raise ValueError('Unsafe or missing source: ' + name)
        if sha(target) != digest:
            raise ValueError('Source identity mismatch: ' + name)
    return manifest



def initialize(path):
    destination = Path(path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError('Choose a new workspace; existing directories are never overwritten')
    verify(payload())
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(payload(), destination)
    manifest = verify(destination)
    (destination / 'WORKSPACE.json').write_text(json.dumps(dict(
        version=__version__, payload_sha256=sha(destination/'PAYLOAD_MANIFEST.json'),
        source_files=len(manifest['files']), external_project_paths=[],
        training_started=False), indent=2)+'\n',encoding='utf-8')
    return destination


def run_demo(output):
    """Launch the explicit, bounded CPU example from verified installed sources."""
    source = payload().resolve()
    verify(source)
    destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise FileExistsError('Choose a fresh demo output directory')
    if destination.is_relative_to(source):
        raise ValueError('Demo output must be outside the installed numerical sources')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(source), str(source/'src')]),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2', MPLBACKEND='Agg', PYTHONUTF8='1')
    return subprocess.call([sys.executable, '-B', '-u', '-m', 'book_cpu_demo',
                            '--output', str(destination)], cwd=source, env=env)


def run(path, arguments):
    root = Path(path).expanduser().resolve()
    verify(root)
    if not (root / 'WORKSPACE.json').is_file():
        raise ValueError('Not an initialized independent workspace')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root),str(root/'src')]),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8', MPLBACKEND='Agg',
               PYTHONUTF8='1')
    lock = root / '.book-running.lock'
    exclusive = arguments[0] in ['check','prepare','smoke','train','finish','verify','pipeline','status',
        'extension-train','extension-verify','extension-report','extension-status']
    if exclusive:
        with lock.open('x', encoding='utf-8') as handle:
            json.dump(dict(pid=os.getpid(), arguments=arguments),handle)
    try:
        return subprocess.call([sys.executable, '-B', '-u', str(root/'book_driver.py'), *arguments],
                               cwd=root, env=env)
    finally:
        if exclusive:
            lock.unlink()


def run_obstacle_workspace(path, arguments):
    """Run the new extension without reinterpreting historical book_driver audits."""
    root = Path(path).expanduser().resolve()
    verify(root)
    if not (root/'WORKSPACE.json').is_file():
        raise ValueError('Not an initialized independent workspace')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), str(root/'src')]),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8', MPLBACKEND='Agg')
    lock = root/'.book-running.lock'
    with lock.open('x') as h:
        json.dump(dict(pid=os.getpid(), command='obstacle'),h)
    try:
        return subprocess.call([sys.executable,'-B','-u','-m','neuralpde_ch02.obstacle_cli',*arguments],cwd=root,env=env)
    finally:
        lock.unlink()


def run_ch03_diagnostics(path, output, stages=None):
    """Use verified installed source and read retained assets without locks/writes.

    The diagnostic itself binds the historical job/checkpoint/data identities.
    It does not reinterpret an old workspace as current training source.
    """
    source = payload().resolve()
    verify(source)
    root = Path(path).expanduser().resolve()
    destination = Path(output).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('Missing retained asset directory')
    if destination.exists():
        raise FileExistsError('Choose a new diagnostic output directory')
    if destination.is_relative_to(root) or destination.is_relative_to(source):
        raise ValueError('Diagnostic output must be outside source and retained assets')
    allowed = {'evidence', 'physics_checks', 'hints_traces', 'resolution', 'costs'}
    if stages is not None and (not stages or len(stages) != len(set(stages)) or not set(stages) <= allowed):
        raise ValueError('Invalid diagnostic stages')
    arguments = ['--workspace', str(root), '--output', str(destination)]
    if stages is not None:
        arguments += ['--stages', *stages]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(source), str(source/'src')]),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2', MPLBACKEND='Agg', PYTHONUTF8='1')
    return subprocess.call([sys.executable, '-B', '-u', '-m',
        'experiments.ch03_diagnostics_v1.run', *arguments], cwd=source, env=env)
