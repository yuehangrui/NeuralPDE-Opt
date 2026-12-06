"""Tau recovery must preserve committed identities and unrelated outputs."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from neuralpde_ch02.obstacle_training import source_identity
from neuralpde_ch02.training import environment

ROOT = Path(__file__).resolve().parents[3]
DRIVER = ROOT/'experiments/ch02_obstacle_v1/tau_sensitivity.py'
SPEC = importlib.util.spec_from_file_location('tau_driver_repair_tests', DRIVER)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


class TauRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = json.loads((ROOT/'experiments/ch02_obstacle_v1/tau_smoke.json').read_text())
        self.config_path = self.root/'config.json'
        self.config_path.write_text(json.dumps(self.config))
        self.output = self.root/'output'

    def invoke(self, resume=True):
        arguments = ['tau-study','--workspace',str(ROOT),'--config',str(self.config_path),
                     '--output',str(self.output),'--device','cpu']
        if resume:
            arguments.append('--resume')
        with patch.object(sys,'argv',arguments):
            driver.main()

    def create_identity(self):
        self.output.mkdir()
        driver.write(self.output/'EXPERIMENT.json',dict(config=self.config, source_sha256=source_identity()))
        driver.write(self.output/'STUDY_SOURCE.json',dict(runner_sha256=driver.sha(DRIVER),
                     manifest_sha256=driver.sha(ROOT/'PAYLOAD_MANIFEST.json'),device='cpu'))

    def snapshot(self):
        return {p.name:p.read_bytes() for p in self.output.iterdir() if p.is_file()}

    def test_atomic_write_failure_preserves_previous_committed_json(self):
        self.output.mkdir()
        path = self.output/'EXPERIMENT.json'
        driver.write(path,dict(previous=True))
        before = path.read_bytes()
        with patch.object(driver.os,'replace',side_effect=OSError('before commit')):
            with self.assertRaisesRegex(OSError,'before commit'):
                driver.write(path,dict(replacement=True))
        self.assertEqual(path.read_bytes(),before)
        self.assertEqual([p.name for p in self.output.iterdir()],['EXPERIMENT.json'])

    def test_locked_matching_resume_never_rewrites_metadata(self):
        self.create_identity()
        (self.output/'.running.lock').write_text('active-pid')
        before = self.snapshot()
        with patch.object(driver,'write',wraps=driver.write) as save:
            with self.assertRaises(FileExistsError):
                self.invoke()
        self.assertEqual(self.snapshot(),before)
        save.assert_not_called()

    def test_nonempty_unrelated_resume_is_rejected_without_any_change(self):
        self.output.mkdir()
        (self.output/'summary.md').write_text('historical summary')
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError,'both existing experiment identities'):
            self.invoke()
        self.assertEqual(self.snapshot(),before)

    def test_partial_identity_does_not_adopt_existing_output(self):
        self.output.mkdir()
        driver.write(self.output/'EXPERIMENT.json',dict(config=self.config,source_sha256=source_identity()))
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError,'both existing experiment identities'):
            self.invoke()
        self.assertEqual(self.snapshot(),before)

    def test_runtime_mismatch_does_not_overwrite_completed_evidence(self):
        self.create_identity()
        runtime = environment()
        runtime.update(study_device='cpu',torch='different-runtime')
        driver.write(self.output/'environment.json',runtime)
        driver.write(self.output/'RUN_STATUS.json',dict(completed=True))
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError,'Resume runtime differs'):
            self.invoke()
        self.assertEqual(self.snapshot(),before)

    def test_valid_resume_keeps_original_identity_bytes(self):
        self.create_identity()
        previous = {name:(self.output/name).read_bytes() for name in ['EXPERIMENT.json','STUDY_SOURCE.json']}
        # Stop before reference solves or any optimizer update.
        with patch('neuralpde_ch02.obstacle_cli.prepare_references',side_effect=RuntimeError('preflight stop')):
            with self.assertRaisesRegex(RuntimeError,'preflight stop'):
                self.invoke()
        for name, data in previous.items():
            self.assertEqual((self.output/name).read_bytes(),data)
        self.assertFalse((self.output/'.running.lock').exists())

    def test_invalid_progress_interval_is_rejected_before_output_creation(self):
        invalid = copy.deepcopy(self.config)
        invalid['log_every'] = 0
        self.config_path.write_text(json.dumps(invalid))
        with self.assertRaises(ValueError):
            self.invoke(resume=False)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
