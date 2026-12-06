"""Read-only release preflight. This is a bounded hygiene check, not a secret audit.

The source check never trains or imports numerical modules. Distribution members
are inspected in memory, never extracted. Diagnostics omit matched content.
"""
from __future__ import annotations

import argparse
import ast
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from urllib.parse import unquote, urlsplit
import zipfile

try:
    import tomllib
except ImportError:  # Python 3.10; declared in requirements-build.txt.
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = Path('src/neuralpde_book/_payload')
SKIP_DIRS = {'.git', '.venv', 'venv', 'build', 'dist', '__pycache__',
             '.pytest_cache', '.mypy_cache', '.ruff_cache'}
RUNTIME_DIRS = {'data', 'datasets', 'results', 'verification', 'checkpoints', 'runs'}
FORBIDDEN_SUFFIXES = {'.pt', '.pth', '.ckpt', '.npz', '.npy', '.h5', '.hdf5', '.mat', '.pkl', '.pickle'}
TEXT_SUFFIXES = {'.py', '.md', '.json', '.toml', '.txt', '.yml', '.yaml', '.sh', '.bat',
                 '.ps1', '.in', '.cff', '.cfg', '.ini', '.rst'}
CJK = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]')
SECRET_PATTERNS = (
    ('github_token', re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b')),
    ('github_fine_grained_token', re.compile(r'\bgithub_pat_[A-Za-z0-9_]{40,}\b')),
    ('aws_access_key', re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b')),
    ('private_key', re.compile(r'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----')),
)
REQUIRED_SUITES = {'checkpoint_compat', 'ch02', 'ch03_core', 'ch04', 'ch05',
                   'ch05_state_admm', 'ch05_lbfgs_review', 'dec05_lifecycle_accuracy'}


def issue(errors, code, path, detail, line=None):
    item = dict(code=code, path=str(path).replace('\\', '/'), detail=detail)
    if line is not None:
        item['line'] = line
    errors.append(item)


def forbidden_member(name):
    """Reject traversal, runtime outputs and model/data files, including nested ones."""
    normalized = name.replace('\\', '/')
    p = PurePosixPath(normalized)
    if normalized.startswith('/') or re.match(r'^[A-Za-z]:', normalized) or '..' in p.parts:
        return 'unsafe_path'
    if any(part in RUNTIME_DIRS | {'.git', '__pycache__', '.pytest_cache'} for part in p.parts):
        return 'runtime_artifact'
    if p.suffix.lower() in FORBIDDEN_SUFFIXES | {'.pyc', '.pyo'}:
        return 'runtime_artifact'
    if p.name in {'.env', 'id_rsa', 'id_ed25519', 'credentials', 'credentials.json'}:
        return 'credential_file'
    return None


def scan_text(name, content, errors, *, vendor=False, exceptions=None):
    try:
        text = content.decode('utf-8')
    except UnicodeDecodeError:
        if Path(name).suffix.lower() in TEXT_SUFFIXES:
            issue(errors, 'encoding', name, 'Text file is not valid UTF-8')
        return
    for number, line in enumerate(text.splitlines(), 1):
        digest = hashlib.sha256(line.encode('utf-8')).hexdigest()
        if CJK.search(line) and not vendor and (str(name), digest) not in (exceptions or set()):
            issue(errors, 'non_english', name, 'CJK text outside a pinned identity exception', number)
        for category, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                issue(errors, 'possible_secret', name, category + ' pattern; content redacted', number)


def load_exceptions(root, errors):
    """An exception binds one immutable identity line, never an entire source file."""
    path = root / 'scripts/release_text_exceptions.json'
    if not path.exists():
        return set()
    try:
        records = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(records, list):
            raise ValueError('Expected a list')
        allowed = set()
        for record in records:
            if set(record) != {'path', 'line_sha256', 'reason'} or not record['reason'].strip():
                raise ValueError('Require path, line_sha256 and a nonempty reason')
            if forbidden_member(record['path']) or not re.fullmatch(r'[0-9a-f]{64}', record['line_sha256']):
                raise ValueError('Unsafe exception path or digest')
            content = (root / record['path']).read_text(encoding='utf-8')
            hashes = {hashlib.sha256(line.encode('utf-8')).hexdigest() for line in content.splitlines()}
            if record['line_sha256'] not in hashes:
                raise ValueError('Stale exception does not match an existing line')
            allowed.add((record['path'], record['line_sha256']))
        return allowed
    except (ValueError, TypeError, KeyError, OSError):
        issue(errors, 'exception_file', path.relative_to(root), 'Invalid or stale pinned identity exceptions')
        return set()


def check_links(path, root, errors):
    # Only Markdown link syntax is interpreted. Mathematical [0,1] and (x,y)
    # separately are not links; dollar-delimited targets are ignored.
    text = path.read_text(encoding='utf-8')
    text = re.sub(r'```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`|\$\$[\s\S]*?\$\$|\$[^\n$]*\$',
                  lambda m: re.sub(r'[^\n]', ' ', m.group(0)), text)
    for match in re.finditer(r'(?<!!)\[[^\]\n]*\]\(([^\n]*?)\)', text):
        target = match.group(1).strip()
        if not target or '$' in target:
            continue
        if target.startswith('<'):
            target = target.split('>', 1)[0][1:]
        else:
            target = target.split(' ', 1)[0]
        parsed = urlsplit(target)
        if parsed.scheme in {'https', 'http', 'mailto'}:
            if parsed.scheme != 'mailto' and not parsed.netloc:
                issue(errors, 'broken_link', path.relative_to(root), 'Malformed external URL')
            continue
        if parsed.scheme or target.startswith('//'):
            issue(errors, 'broken_link', path.relative_to(root), 'Unsupported or local-machine URL')
            continue
        if not parsed.path:  # In-document anchors are not network/path checks.
            continue
        linked = (path.parent / unquote(parsed.path)).resolve()
        if not linked.is_relative_to(root.resolve()) or not linked.exists():
            issue(errors, 'broken_link', path.relative_to(root), 'Local link is missing or escapes this repository',
                  text.count('\n', 0, match.start()) + 1)


def check_suite_inventory(root, errors):
    path = root / PAYLOAD / 'book_checks.py'
    if not path.is_file():
        issue(errors, 'suite_inventory', PAYLOAD / 'book_checks.py', 'Native combined regression driver is missing')
        return []
    try:
        namespace = {'__file__': str(path), '__name__': '_release_book_checks'}
        # Direct compilation avoids creating __pycache__ in the source tree.
        exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), namespace)
        suites = namespace['suite_inventory'](path.parent)
        names = [suite['suite'] for suite in suites]
        if len(names) != len(set(names)) or not REQUIRED_SUITES.issubset(names):
            raise ValueError('Missing or duplicate required native suites')
        for suite in suites:
            args = suite['arguments']
            if suite['framework'] == 'pytest':
                targets = [arg.split('::', 1)[0] for arg in args if not arg.startswith('-') and arg != 'no:cacheprovider']
            elif 'discover' in args:
                targets = [args[args.index('-s') + 1]]
            else:
                targets = [arg.replace('.', '/') + '.py' for arg in args if not arg.startswith('-')]
            if not targets or any(not (path.parent / target).exists() for target in targets):
                raise ValueError('A registered suite target is missing')
        return names
    except (OSError, ValueError, KeyError, TypeError, ImportError, SyntaxError):
        issue(errors, 'suite_inventory', path.relative_to(root), 'Native suite declarations are invalid or target missing files')
        return []


def literal_package_version(root):
    """Read the public version without importing the package or dependencies."""
    tree = ast.parse((Path(root) / 'src/neuralpde_book/__init__.py').read_text(encoding='utf-8'))
    versions = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == '__version__' for t in n.targets)]
    if len(versions) != 1 or not isinstance(versions[0], str) or not versions[0].strip():
        raise ValueError('Expected one literal package version')
    return versions[0]


def check_source(root):
    root = Path(root).resolve()
    errors = []
    required = ('README.md', 'LICENSE', 'CITATION.cff', 'SECURITY.md', 'MANIFEST.in',
                'requirements-build.txt', 'requirements-supported.txt', 'requirements-test.txt')
    for name in required:
        if not (root / name).is_file():
            issue(errors, 'missing_release_file', name, 'Required public release file is missing')
    try:
        metadata = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))
        project = metadata['project']
        version = literal_package_version(root)
        if 'version' in project and project['version'] != version:
            issue(errors, 'version_mismatch', 'src/neuralpde_book/__init__.py', 'Package and project versions differ')
        if 'version' not in project and ('version' not in project.get('dynamic', []) or
                metadata.get('tool', {}).get('setuptools', {}).get('dynamic', {}).get('version', {}).get('attr')
                != 'neuralpde_book.__version__'):
            issue(errors, 'version_metadata', 'pyproject.toml', 'Dynamic version must use the literal public package attribute')
        citation = root / 'CITATION.cff'
        if citation.is_file():
            matches = re.findall(r'^version:\s*[\"\']?([^\s\"\']+)[\"\']?\s*$',
                                 citation.read_text(encoding='utf-8'), re.MULTILINE)
            if matches != [version]:
                issue(errors, 'citation_version', 'CITATION.cff', 'Citation and public package versions differ')
        manifest = json.loads((root / PAYLOAD / 'PAYLOAD_MANIFEST.json').read_text(encoding='utf-8'))
        if manifest.get('version') != version:
            issue(errors, 'version_mismatch', PAYLOAD / 'PAYLOAD_MANIFEST.json', 'Payload and project versions differ')
        if not isinstance(project.get('license'), str) or not project.get('license-files'):
            issue(errors, 'license_metadata', 'pyproject.toml', 'Declare an SPDX license expression and license-files')
        if not project.get('urls') or not project.get('authors'):
            issue(errors, 'project_metadata', 'pyproject.toml', 'Public project URLs and authors are required')
        for name, expected in manifest['files'].items():
            target = root / PAYLOAD / name
            if forbidden_member(name) or not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                issue(errors, 'payload_integrity', PAYLOAD / name, 'Payload entry is unsafe, absent or changed')
        actual = {p.relative_to(root / PAYLOAD).as_posix() for p in (root / PAYLOAD).rglob('*')
                  if p.is_file() and p.name != 'PAYLOAD_MANIFEST.json'
                  and not {'__pycache__', '.pytest_cache'}.intersection(p.parts)
                  and p.suffix not in {'.pyc', '.pyo'}}
        if actual != set(manifest['files']):
            issue(errors, 'payload_inventory', PAYLOAD, 'Payload inventory has missing or unlisted source files')
    except (OSError, ValueError, KeyError, TypeError, SyntaxError):
        version = None
        issue(errors, 'metadata', 'pyproject.toml', 'Project metadata or payload inventory is invalid')
    exceptions = load_exceptions(root, errors)
    scanned = 0
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if any(part in SKIP_DIRS or part.endswith('.egg-info') for part in relative.parts):
            continue
        if path.is_symlink():
            issue(errors, 'symlink', relative, 'Release source must use regular files/directories')
            continue
        if not path.is_file():
            continue
        scanned += 1
        problem = forbidden_member(relative.as_posix())
        if problem:
            issue(errors, problem, relative, 'Generated data, checkpoints or credential files must not be released')
        if relative.parts[0] == 'package':
            issue(errors, 'duplicate_package', relative, 'Remove the superseded nested package tree')
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {'LICENSE', '.gitignore', '.gitattributes'}:
            scan_text(relative.as_posix(), path.read_bytes(), errors,
                      vendor='third_party' in relative.parts, exceptions=exceptions)
    legal = root / PAYLOAD / 'third_party/ch03_upstream'
    for name in ('NOTICE.md', 'deepxde/LICENSE', 'galerkin-transformer/LICENSE'):
        if not (legal / name).is_file():
            issue(errors, 'vendor_license', (legal / name).relative_to(root), 'Retained third-party license/notice is missing')
    # Historical payload guides describe runtime workspaces. Public entry docs
    # must resolve locally; their historical output links are not rewritten.
    for path in [*root.glob('*.md'), *(root / 'docs').rglob('*.md')]:
        check_links(path, root, errors)
    suites = check_suite_inventory(root, errors)
    return dict(schema='release-preflight-v1', passed=not errors, version=version,
                files_scanned=scanned, suites=suites, errors=errors,
                scope='Current source and supplied archives only; not Git history or a complete secret/security audit')


def archive_members(path):
    if path.name.endswith('.whl') or path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if item.is_dir():
                    continue
                if ((item.external_attr >> 16) & 0o170000) == 0o120000:
                    raise ValueError('Archive symlink')
                if item.file_size > 50_000_000:
                    raise ValueError('Oversized archive member')
                yield item.filename, archive.read(item)
    else:
        with tarfile.open(path, 'r:*') as archive:
            for item in archive:
                if item.isdir():
                    continue
                if not item.isfile() or item.size > 50_000_000:
                    raise ValueError('Unsafe or oversized tar member')
                yield item.name, archive.extractfile(item).read()


def check_distribution(path, root):
    path, root = Path(path), Path(root)
    errors, seen = [], set()
    metadata_seen = False
    legal = set()
    total = 0
    exceptions = load_exceptions(root, errors)
    try:
        for name, content in archive_members(path):
            total += len(content)
            if total > 250_000_000:
                raise ValueError('Oversized distribution')
            if name in seen:
                issue(errors, 'duplicate_member', name, 'Distribution contains duplicate paths')
            seen.add(name)
            problem = forbidden_member(name)
            if problem:
                issue(errors, problem, name, 'Forbidden distribution member')
            if 'neuralpde_book/' in name:
                source_name = 'src/neuralpde_book/' + name.split('neuralpde_book/', 1)[1]
            elif path.name.endswith('.tar.gz') and '/' in name:
                source_name = name.split('/', 1)[1]
            else:
                source_name = name
            scan_text(source_name, content, errors, vendor='/third_party/' in name, exceptions=exceptions)
            if name.endswith(('/METADATA', '/PKG-INFO')):
                metadata_seen = True
                metadata = BytesParser().parsebytes(content)
                expected = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']
                if metadata.get('Name') != expected['name'] or metadata.get('Version') != literal_package_version(root):
                    issue(errors, 'distribution_metadata', name, 'Distribution name/version does not match source')
                if not metadata.get('License-Expression') or not metadata.get_all('License-File'):
                    issue(errors, 'distribution_license', name, 'Built metadata lacks license expression/files')
            for suffix in ('third_party/ch03_upstream/NOTICE.md', 'third_party/ch03_upstream/deepxde/LICENSE',
                           'third_party/ch03_upstream/galerkin-transformer/LICENSE'):
                if name.endswith(suffix):
                    legal.add(suffix)
        if not metadata_seen or len(legal) != 3:
            issue(errors, 'distribution_completeness', path.name, 'Missing metadata or retained vendor legal files')
        source_files = {p.relative_to(root / 'src').as_posix(): p.read_bytes()
                        for p in (root / 'src/neuralpde_book').rglob('*')
                        if p.is_file() and not {'__pycache__', '.pytest_cache'}.intersection(p.parts)
                        and p.suffix not in {'.pyc', '.pyo'}}
        installed = {}
        for name, content in archive_members(path):
            marker = 'neuralpde_book/'
            if marker in name:
                normalized = marker + name.split(marker, 1)[1]
                installed[normalized] = content
        if installed != source_files:
            issue(errors, 'distribution_source_mismatch', path.name, 'Packaged sources differ from complete source inventory')
    except (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile):
        issue(errors, 'invalid_archive', path.name, 'Cannot safely inspect this distribution')
    return dict(archive=path.name, passed=not errors, files=len(seen), errors=errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--dist', type=Path, action='append', default=[])
    parser.add_argument('--json', type=Path, help='Optional receipt outside the source tree')
    args = parser.parse_args(argv)
    result = check_source(args.root)
    result['distributions'] = [check_distribution(path, args.root) for path in args.dist]
    result['passed'] = result['passed'] and all(item['passed'] for item in result['distributions'])
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding='utf-8')
    print(text, end='')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
