"""Generated datasets must not make a valid source workspace unverifiable."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from neuralpde_book import workspace


class GeneratedDataWorkspaceTests(unittest.TestCase):
    def test_source_identity_allows_generated_data_but_still_rejects_source_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'book_driver.py'
            source.write_text('VALUE = 1\n', encoding='utf-8')
            manifest = root / 'PAYLOAD_MANIFEST.json'
            manifest.write_text(json.dumps({'files': {'book_driver.py': workspace.sha(source)}}),
                                encoding='utf-8')
            (root / 'WORKSPACE.json').write_text(json.dumps({'payload_sha256': workspace.sha(manifest)}),
                                                encoding='utf-8')
            workspace.verify(root)
            generated = root / 'data/ch03/reaction_v1/train.npz'
            generated.parent.mkdir(parents=True)
            generated.write_bytes(b'representative-generated-dataset')
            workspace.verify(root)
            source.write_text('VALUE = 2\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Source identity mismatch'):
                workspace.verify(root)


if __name__ == '__main__':
    unittest.main()
