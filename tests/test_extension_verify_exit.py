"""The installed lifecycle command must report failed verification to its caller."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from neuralpde_book import workspace


class ExtensionVerifyExitTests(unittest.TestCase):
    def test_missing_native_artifacts_make_package_verification_exit_unsuccessfully(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = workspace.initialize(Path(temporary) / 'independent-runtime')
            process = subprocess.run(
                [sys.executable, '-B', '-m', 'neuralpde_book.cli', 'extension-verify',
                 '--workspace', str(root), '--extension-id', 'gpinn', '--seed', '0'],
                cwd=root, env=dict(os.environ), capture_output=True, text=True, timeout=30)
            self.assertNotEqual(process.returncode, 0,
                                'caller received success for failed verification: ' + process.stdout)
            result = json.loads(process.stdout)
            self.assertIs(result['verified'], False)
            self.assertTrue(result['missing_artifacts'])
            self.assertFalse((root / '.book-running.lock').exists())


if __name__ == '__main__':
    unittest.main()
