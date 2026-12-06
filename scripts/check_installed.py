"""Check an installed distribution with Python -I from outside the checkout.

No scientific dependencies or training are needed. Source bytes, provenance,
fresh initialization, tamper rejection and public CLI discovery are checked.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def source_files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*')
            if p.is_file() and not {'__pycache__', '.pytest_cache'}.intersection(p.parts)
            and p.suffix not in {'.pyc', '.pyo'}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args(argv)
    import neuralpde_book
    from neuralpde_book import workspace
    source = (args.source / 'src/neuralpde_book').resolve()
    installed = Path(neuralpde_book.__file__).resolve().parent
    if installed.is_relative_to(args.source.resolve()):
        raise RuntimeError('The source checkout shadowed the installed distribution')
    if source_files(installed) != source_files(source):
        raise RuntimeError('Installed source bytes differ from the complete source inventory')
    if importlib.metadata.version('neuralpde-book') != neuralpde_book.__version__:
        raise RuntimeError('Installed metadata version differs from package version')
    help_result = subprocess.run([sys.executable, '-I', '-B', '-m', 'neuralpde_book.cli', '--help'],
                                 check=True, capture_output=True, text=True)
    if 'extension-plan' not in help_result.stdout:
        raise RuntimeError('Public CLI did not advertise the extension planning command')
    with tempfile.TemporaryDirectory(prefix='book-installed-') as temporary:
        root = workspace.initialize(Path(temporary) / 'fresh')
        inventory = workspace.verify(root)
        if not inventory['files']:
            raise RuntimeError('Fresh installed workspace has no source inventory')
        try:
            workspace.initialize(root)
        except FileExistsError:
            pass
        else:
            raise RuntimeError('Initialization overwrote an existing directory')
        (root / 'book_driver.py').write_text('tampered\n', encoding='utf-8')
        try:
            workspace.verify(root)
        except ValueError:
            pass
        else:
            raise RuntimeError('Workspace verification accepted changed source')
    print(json.dumps(dict(passed=True, version=neuralpde_book.__version__,
                          installed_source_files=len(source_files(installed)),
                          scope='Installed launcher/source integrity only; no numerical training or accuracy claim')))


if __name__ == '__main__':
    main()
