"""Native process evidence must survive repeated actions and failed processes."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import book_extensions as api


class ExtensionLogEvidenceTests(unittest.TestCase):
    def test_repeated_action_names_preserve_the_original_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_code, _, first_name = api._run(['-c', 'print("first-run")'], 'same-action', cwd=root)
            self.assertEqual(first_code, 0)
            first_content = (root / first_name).read_bytes()
            second_code, _, second_name = api._run(['-c', 'print("second-run")'], 'same-action', cwd=root)
            self.assertEqual(second_code, 0)
            self.assertEqual((root / first_name).read_bytes(), first_content,
                             'the second run overwrote evidence referenced by the first run')
            self.assertNotEqual(first_name, second_name)
            self.assertIn('second-run', (root / second_name).read_text())

    def test_a_timed_out_real_process_retains_both_partial_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            real_run = subprocess.run

            def short_timeout(*args, **kwargs):
                kwargs['timeout'] = 0.5
                return real_run(*args, **kwargs)

            with patch.object(api.subprocess, 'run', side_effect=short_timeout):
                with self.assertRaises(subprocess.TimeoutExpired):
                    api._run(['-c', 'import sys,time; print("partial-out",flush=True); print("partial-err",file=sys.stderr,flush=True); time.sleep(5)'],
                             'timed-out-action', cwd=root)
            logs = list((root / 'logs/book_extensions').glob('*.log'))
            self.assertEqual(len(logs), 1, 'failed process lost its audit log')
            text = logs[0].read_text()
            self.assertIn('partial-out', text)
            self.assertIn('partial-err', text)
            self.assertIn('TimeoutExpired', text)


if __name__ == '__main__':
    unittest.main()
