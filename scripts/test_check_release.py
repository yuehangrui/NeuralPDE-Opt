"""Negative fixtures for publication gates; no repository mutation or training."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import warnings
import zipfile

spec = importlib.util.spec_from_file_location('check_release', Path(__file__).with_name('check_release.py'))
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseGateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ('README.md', 'LICENSE', 'CITATION.cff', 'SECURITY.md', 'MANIFEST.in',
                     'requirements-build.txt', 'requirements-supported.txt', 'requirements-test.txt'):
            self.put(name, 'Release fixture\n')
        self.put('CITATION.cff', 'cff-version: 1.2.0\nversion: "1.1.0rc1"\n')
        self.put('pyproject.toml', '[project]\nname="neuralpde-book"\nversion="1.1.0rc1"\n'
                 'license="MIT AND LGPL-2.1-only"\nlicense-files=["LICENSE"]\n'
                 'authors=[{name="Example Author"}]\n[project.urls]\nRepository="https://example.org/repo"\n')
        self.put('src/neuralpde_book/__init__.py', '__version__="1.1.0rc1"\n')
        self.payload = self.root / release.PAYLOAD
        self.put(release.PAYLOAD / 'target.py', '# A declared placeholder test target\n')
        names = sorted(release.REQUIRED_SUITES)
        self.put(release.PAYLOAD / 'book_checks.py', 'def suite_inventory(root):\n'
                 '    return [dict(suite=name, framework="unittest", arguments=["target", "-v"])\n'
                 '            for name in '+repr(names)+']\n')
        for name in ('NOTICE.md', 'deepxde/LICENSE', 'galerkin-transformer/LICENSE'):
            self.put(release.PAYLOAD / 'third_party/ch03_upstream' / name, 'Vendor legal fixture\n')
        self.manifest()

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        return path

    def manifest(self):
        files = {p.relative_to(self.payload).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in self.payload.rglob('*') if p.is_file() and p.name != 'PAYLOAD_MANIFEST.json'
                 and '__pycache__' not in p.parts}
        self.put(release.PAYLOAD / 'PAYLOAD_MANIFEST.json', json.dumps(dict(version='1.1.0rc1', files=files)))

    def codes(self):
        return {e['code'] for e in release.check_source(self.root)['errors']}

    def archive(self, extension='.whl', extra=()):
        members = [(p.relative_to(self.root / 'src').as_posix(), p.read_bytes())
                   for p in (self.root / 'src').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        metadata = (b'Metadata-Version: 2.4\nName: neuralpde-book\nVersion: 1.1.0rc1\n'
                    b'License-Expression: MIT AND LGPL-2.1-only\nLicense-File: LICENSE\n')
        members.append(('neuralpde_book-1.1.0rc1.dist-info/METADATA' if extension == '.whl'
                        else 'neuralpde_book-1.1.0rc1/PKG-INFO', metadata))
        path = self.root / ('fixture' + extension)
        if extension == '.whl':
            with warnings.catch_warnings(), zipfile.ZipFile(path, 'w') as archive:
                warnings.simplefilter('ignore', UserWarning)
                for name, data in [*members, *extra]:
                    archive.writestr(name, data)
        else:
            with tarfile.open(path, 'w:gz') as archive:
                for name, data in [*members, *extra]:
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
        return path

    def test_clean_source_and_both_distributions_pass(self):
        self.assertTrue(release.check_source(self.root)['passed'])
        for extension in ('.whl', '.tar.gz'):
            self.assertTrue(release.check_distribution(self.archive(extension), self.root)['passed'])

    def test_mathematics_does_not_trigger_language_or_link_gate(self):
        self.put('README.md', 'For x in [0,1], use (x,y), $[a](x)$, and [license](LICENSE).\n')
        self.assertEqual(self.codes(), set())

    def test_dynamic_version_is_read_without_importing_package(self):
        path = self.root / 'pyproject.toml'
        text = path.read_text(encoding='utf-8').replace('version="1.1.0rc1"', 'dynamic=["version"]')
        self.put('pyproject.toml', text+'\n[tool.setuptools.dynamic]\nversion={attr="neuralpde_book.__version__"}\n')
        self.put('src/neuralpde_book/__init__.py', '__version__="1.1.0rc1"\nraise RuntimeError("Must not import")\n')
        self.assertTrue(release.check_source(self.root)['passed'])
        self.assertTrue(release.check_distribution(self.archive(), self.root)['passed'])

    def test_citation_version_drift_is_rejected(self):
        self.put('CITATION.cff', 'version: "0.0.0"\n')
        self.assertIn('citation_version', self.codes())

    def test_cjk_code_rejected_but_vendor_grammar_retained(self):
        self.put('english.py', '# '+chr(0x4E2D)+'\n')
        self.assertIn('non_english', self.codes())
        (self.root / 'english.py').unlink()
        self.put(release.PAYLOAD / 'third_party/grammar.txt', chr(0x4E2D)+'\n')
        self.manifest()
        self.assertNotIn('non_english', self.codes())

    def test_identity_exception_is_bound_to_exact_line(self):
        text = 'identity="'+chr(0x4E2D)+'"'
        self.put('identity.py', text+'\n')
        record = dict(path='identity.py', line_sha256=hashlib.sha256(text.encode()).hexdigest(), reason='Immutable source identifier')
        self.put('scripts/release_text_exceptions.json', json.dumps([record]))
        self.assertNotIn('non_english', self.codes())
        self.put('identity.py', text+' changed\n')
        self.assertIn('exception_file', self.codes())
        self.assertIn('non_english', self.codes())

    def test_secret_diagnostic_never_echoes_matched_content(self):
        token = 'gh'+'p_'+'A'*36
        self.put('unsafe.txt', token+'\n')
        result = release.check_source(self.root)
        self.assertIn('possible_secret', {e['code'] for e in result['errors']})
        self.assertNotIn(token, json.dumps(result))

    def test_encrypted_and_plain_private_key_headers_are_redacted(self):
        for prefix in ('', 'ENCRYPTED ', 'OPENSSH ', 'RSA ', 'EC ', 'DSA '):
            with self.subTest(kind=prefix.strip() or 'PKCS8'):
                header = '-----'+'BEGIN '+prefix+'PRIVATE KEY'+'-----'
                self.put('unsafe.txt', header+'\nnot-real-key-material\n')
                result = release.check_source(self.root)
                self.assertIn('possible_secret', {e['code'] for e in result['errors']})
                self.assertNotIn(header, json.dumps(result))

    def test_missing_legal_files_and_metadata_rejected(self):
        (self.root / 'LICENSE').unlink()
        (self.payload / 'third_party/ch03_upstream/deepxde/LICENSE').unlink()
        self.put('pyproject.toml', '[project]\nname="neuralpde-book"\nversion="1.1.0rc1"\n')
        self.assertTrue({'missing_release_file', 'license_metadata', 'project_metadata', 'vendor_license'}.issubset(self.codes()))

    def test_version_and_payload_tampering_rejected(self):
        self.put('src/neuralpde_book/__init__.py', '__version__="0.0.0"\n')
        self.put(release.PAYLOAD / 'target.py', '# Changed\n')
        self.assertTrue({'version_mismatch', 'payload_integrity'}.issubset(self.codes()))

    def test_unlisted_payload_source_is_rejected(self):
        self.put(release.PAYLOAD / 'unlisted.py', '# Not inventoried\n')
        self.assertIn('payload_inventory', self.codes())

    def test_local_machine_and_missing_links_rejected(self):
        self.put('README.md', '[missing](missing.md) [machine](file:///private/path)\n')
        self.assertIn('broken_link', self.codes())

    def test_missing_native_suite_target_rejected(self):
        (self.payload / 'target.py').unlink()
        self.assertIn('suite_inventory', self.codes())

    def test_runtime_outputs_nested_or_root_are_rejected(self):
        self.put('results/run/summary.json', '{}')
        self.put('nested/model.pt', 'not a model')
        self.assertIn('runtime_artifact', self.codes())

    def test_malicious_archive_paths_and_outputs_rejected_without_extraction(self):
        for name in ('../outside.txt', '/absolute.txt', 'C:/outside.txt', 'results/x.json', 'x/model.pt'):
            result = release.check_distribution(self.archive(extra=[(name, b'bad')]), self.root)
            self.assertFalse(result['passed'], name)
        self.assertFalse((self.root.parent / 'outside.txt').exists())

    def test_duplicate_archive_paths_rejected(self):
        result = release.check_distribution(self.archive(extra=[('neuralpde_book/__init__.py', b'changed')]), self.root)
        self.assertIn('duplicate_member', {e['code'] for e in result['errors']})

    def test_source_files_missing_from_distribution_rejected(self):
        archive = self.archive()
        self.put('src/neuralpde_book/missing.py', '# New source not in the already-built archive\n')
        result = release.check_distribution(archive, self.root)
        self.assertIn('distribution_source_mismatch', {e['code'] for e in result['errors']})

    def test_tar_links_are_rejected(self):
        path = self.root / 'link.tar.gz'
        with tarfile.open(path, 'w:gz') as archive:
            info = tarfile.TarInfo('linked')
            info.type = tarfile.SYMTYPE
            info.linkname = '../outside'
            archive.addfile(info)
        result = release.check_distribution(path, self.root)
        self.assertIn('invalid_archive', {e['code'] for e in result['errors']})


if __name__ == '__main__':
    unittest.main()
