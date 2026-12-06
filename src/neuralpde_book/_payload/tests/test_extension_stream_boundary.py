"""Verify the real subprocess boundary preserves JSON separately from diagnostics."""
import json
from pathlib import Path
import tempfile
import unittest

import book_extensions as api


class ExtensionStreamBoundaryTests(unittest.TestCase):
    def test_native_warning_is_logged_but_does_not_corrupt_stdout_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, text, relative_log = api._run(
                ['-c', 'import json, warnings; warnings.warn("native solver diagnostic"); print(json.dumps({"passed": True}))'],
                'stream-boundary', cwd=Path(temporary))
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(text), {'passed': True})
            log = (Path(temporary) / relative_log).read_text(encoding='utf-8')
            self.assertIn('native solver diagnostic', log)
            self.assertIn('"passed": true', log)


if __name__ == '__main__':
    unittest.main()
