"""Status commands that revalidate artifacts must join the workspace writer lock."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from neuralpde_book import workspace


class StatusRevalidationLockTests(unittest.TestCase):
    def test_real_cli_status_refuses_an_existing_writer_lock(self):
        for action in ('status', 'extension-status'):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as temporary:
                root = workspace.initialize(Path(temporary) / 'runtime')
                lock = root / '.book-running.lock'
                sentinel = b'{"owner": "another-verifier"}'
                lock.write_bytes(sentinel)
                process = subprocess.run(
                    [sys.executable, '-B', '-m', 'neuralpde_book.cli', action,
                     '--workspace', str(root)], cwd=root, env=dict(os.environ),
                    capture_output=True, text=True, timeout=30)
                self.assertNotEqual(process.returncode, 0,
                                    action + ' ignored a live writer lock: ' + process.stdout[:160])
                self.assertEqual(lock.read_bytes(), sentinel)

    def test_status_holds_its_lock_at_native_launch_and_releases_afterwards(self):
        for action in ('status', 'extension-status'):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as temporary:
                root = workspace.initialize(Path(temporary) / 'runtime')
                lock = root / '.book-running.lock'

                def at_launch(*args, **kwargs):
                    self.assertTrue(lock.is_file(), action + ' launched without a writer lock')
                    self.assertEqual(json.loads(lock.read_text())['arguments'], [action])
                    return 0

                with patch.object(workspace.subprocess, 'call', side_effect=at_launch):
                    self.assertEqual(workspace.run(root, [action]), 0)
                self.assertFalse(lock.exists())


if __name__ == '__main__':
    unittest.main()
