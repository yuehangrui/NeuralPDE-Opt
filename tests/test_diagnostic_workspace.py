"""Ensure a diagnostic can never write into the retained training workspace."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from neuralpde_book.workspace import run_ch03_diagnostics, payload


class DiagnosticWorkspaceTests(unittest.TestCase):
    def test_rejects_existing_or_nested_outputs_before_subprocess(self):
        with tempfile.TemporaryDirectory() as temporary, patch('subprocess.call') as process:
            root = Path(temporary)
            with self.assertRaises(FileExistsError):
                run_ch03_diagnostics(root, root)
            for destination in [root/'diagnostic', payload()/'diagnostic']:
                with self.assertRaises(ValueError):
                    run_ch03_diagnostics(root, destination)
            process.assert_not_called()

    def test_runs_verified_source_with_separate_assets_without_workspace_lock(self):
        with tempfile.TemporaryDirectory() as temporary, patch('subprocess.call', return_value=0) as process:
            base = Path(temporary)
            assets = base/'assets'
            assets.mkdir()
            output = base/'new-output'
            self.assertEqual(run_ch03_diagnostics(assets, output, ['evidence']), 0)
            positional, keyword = process.call_args
            self.assertEqual(keyword['cwd'], payload().resolve())
            self.assertEqual(positional[0][-6:], ['--workspace', str(assets.resolve()),
                '--output', str(output.resolve()), '--stages', 'evidence'])
            self.assertEqual(list(assets.iterdir()), [])
            self.assertFalse(output.exists())

    def test_rejects_invalid_stage_requests(self):
        with tempfile.TemporaryDirectory() as temporary, patch('subprocess.call') as process:
            root = Path(temporary)
            assets = root/'assets'
            assets.mkdir()
            for stages in [[], ['train'], ['costs', 'costs']]:
                with self.assertRaises(ValueError):
                    run_ch03_diagnostics(assets, root/'new', stages)
            process.assert_not_called()
