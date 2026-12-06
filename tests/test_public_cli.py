"""Public launcher/version boundaries without importing scientific dependencies."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from neuralpde_book import __version__
from neuralpde_book import cli, workspace


class PublicCliTests(unittest.TestCase):
    def test_version_needs_no_subcommand_or_training(self):
        output = StringIO()
        with mock.patch('sys.argv', ['neuralpde-book', '--version']), redirect_stdout(output):
            with self.assertRaises(SystemExit) as result:
                cli.main()
        self.assertEqual(result.exception.code, 0)
        self.assertEqual(output.getvalue().strip(), __version__)

    def test_help_identifies_explicit_training_and_demo(self):
        output = StringIO()
        with mock.patch('sys.argv', ['neuralpde-book', '--help']), redirect_stdout(output):
            with self.assertRaises(SystemExit) as result:
                cli.main()
        self.assertEqual(result.exception.code, 0)
        self.assertIn('Explicit tiny CPU PINN', output.getvalue())
        self.assertIn('full prepare/train/evaluate/audit', output.getvalue())

    def test_demo_refuses_existing_outputs_before_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(workspace, 'verify'), mock.patch.object(workspace.subprocess, 'call') as run:
                with self.assertRaises(FileExistsError):
                    workspace.run_demo(directory)
                run.assert_not_called()

    def test_demo_refuses_writes_into_source(self):
        destination = workspace.payload() / 'new-demo-fixture'
        with mock.patch.object(workspace, 'verify'), mock.patch.object(workspace.subprocess, 'call') as run:
            with self.assertRaises(ValueError):
                workspace.run_demo(destination)
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
