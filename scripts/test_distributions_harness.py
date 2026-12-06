"""Regression checks for nested-environment isolation and offline boundaries."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import venv

spec = importlib.util.spec_from_file_location('distribution_harness', Path(__file__).with_name('test_distributions.py'))
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


class DistributionHarnessTests(unittest.TestCase):
    def test_offline_wheelhouse_is_mandatory(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            harness.main(['--report-dir', 'unused'])
        self.assertEqual(error.exception.code, 2)

    def test_child_environment_removes_parent_paths_and_pip_redirects(self):
        env = harness.isolated_environment(dict(PATH='unchanged', PYTHONPATH='parent', PYTHONHOME='other',
                        PIP_TARGET='elsewhere', PIP_INDEX_URL='https://invalid.example', PIP_NO_CACHE_DIR='0', PYTEST_ADDOPTS='bad'))
        for name in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_INDEX_URL', 'PYTEST_ADDOPTS'):
            self.assertNotIn(name, env)
        self.assertEqual(env['PIP_NO_INDEX'], '1')
        self.assertEqual(env['PIP_NO_CACHE_DIR'], '1')
        self.assertEqual(env['PIP_CONFIG_FILE'], os.devnull)
        self.assertEqual(env['PATH'], 'unchanged')
        for name in ('TEMP', 'TMP', 'TMPDIR'):
            self.assertEqual(env[name], str(Path(tempfile.gettempdir()).resolve()))

    def test_wheelhouse_rejects_missing_tools_and_nonwheel_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'pytest-9.0.3-py3-none-any.whl').write_bytes(b'fixture')
            with self.assertRaisesRegex(ValueError, 'missing required'):
                harness.wheelhouse_inventory(root)
            (root / 'unexpected.txt').write_text('fixture', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'only regular wheel'):
                harness.wheelhouse_inventory(root)

    def test_real_child_of_venv_does_not_inherit_parent_or_base_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent, child = root / 'parent', root / 'child'
            venv.EnvBuilder(with_pip=False, system_site_packages=False).create(parent)
            parent_python = parent / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
            environment = harness.isolated_environment(os.environ)
            code = 'import json,site; print(json.dumps(site.getsitepackages()))'
            sites = json.loads(subprocess.check_output([str(parent_python), '-I', '-c', code], env=environment, text=True))
            sentinel = Path(sites[0]) / 'release_parent_only_sentinel'
            sentinel.mkdir(parents=True)
            (sentinel / '__init__.py').write_text('# Parent-only fixture\n', encoding='utf-8')
            bootstrap = (
                'import importlib.util,json,pathlib,subprocess,sys; '
                'assert importlib.util.find_spec("release_parent_only_sentinel") is not None; '
                'spec=importlib.util.spec_from_file_location("harness",sys.argv[1]); '
                'module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); '
                'python=module.create_child_environment(pathlib.Path(sys.argv[2])); '
                'probe="import importlib.util,json,sys; print(json.dumps(dict(parent_visible=importlib.util.find_spec(\\\"release_parent_only_sentinel\\\") is not None, numerical=[n for n in (\\\"numpy\\\",\\\"scipy\\\",\\\"torch\\\") if importlib.util.find_spec(n) is not None], isolated=sys.prefix!=sys.base_prefix)))"; '
                'subprocess.run([str(python),"-I","-c",probe],check=True)'
            )
            output = subprocess.check_output([str(parent_python), '-I', '-c', bootstrap,
                        str(Path(harness.__file__).resolve()), str(child)], env=environment, text=True)
            proof = json.loads(output)
            self.assertFalse(proof['parent_visible'])
            self.assertEqual(proof['numerical'], [])
            self.assertTrue(proof['isolated'])
            self.assertIn('include-system-site-packages = false', (child / 'pyvenv.cfg').read_text(encoding='utf-8'))

    def test_pytest_bootstrap_exposes_only_installed_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            child, checkout = root / 'child', root / 'checkout'
            checkout.mkdir()
            (checkout / 'book_driver.py').write_text('MARKER="checkout"\n', encoding='utf-8')
            venv.EnvBuilder(with_pip=False, system_site_packages=False).create(child)
            python = child / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
            env = harness.isolated_environment(os.environ)
            site = Path(subprocess.check_output([str(python), '-I', '-c',
                        'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True, env=env).strip())
            package = site / 'neuralpde_book'
            payload = package / '_payload'
            (payload / 'src').mkdir(parents=True)
            (package / '__init__.py').write_text('# Installed fixture\n', encoding='utf-8')
            (payload / 'book_driver.py').write_text('MARKER="installed"\n', encoding='utf-8')
            (payload / 'src/branch.py').write_text('MARKER="installed-src"\n', encoding='utf-8')
            (site / 'pytest.py').write_text('def main(args):\n'
                '    import book_driver,branch,json\n'
                '    print(json.dumps(dict(marker=book_driver.MARKER,branch=branch.MARKER,path=book_driver.__file__,args=args)))\n'
                '    return 0\n', encoding='utf-8')
            output = subprocess.check_output([str(python), '-I', '-B', '-c', harness.PYTEST_BOOTSTRAP,
                         str(checkout), 'fixture-target'], cwd=checkout, env=env, text=True)
            proof = json.loads(output)
            self.assertEqual(proof['marker'], 'installed')
            self.assertEqual(proof['branch'], 'installed-src')
            self.assertTrue(Path(proof['path']).is_relative_to(site))
            self.assertEqual(proof['args'], ['fixture-target'])

    def test_pytest_bootstrap_rejects_checkout_package_shadowing(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary).resolve()
            package = checkout / 'neuralpde_book'
            package.mkdir()
            (package / '__init__.py').write_text('# Must be rejected\n', encoding='utf-8')
            setup = 'import sys; sys.path.insert(0,sys.argv[1]); exec('+repr(harness.PYTEST_BOOTSTRAP)+')'
            result = subprocess.run([sys.executable, '-I', '-B', '-c', setup, str(checkout)],
                                    env=harness.isolated_environment(os.environ), capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Installed package must be outside checkout', result.stderr)


if __name__ == '__main__':
    unittest.main()
