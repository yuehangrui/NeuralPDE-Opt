"""Stdlib report transaction/resume tests; no scientific stages or training.

The real source/byte validators, renderer, transaction publisher, native empty
extension inventory, and pipeline are used. Chapter receipts and scope content
are explicit fixtures; chapter execution callbacks are not scientific audits.
"""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
SOURCE=HERE if (HERE/'book_driver.py').is_file() else HERE.parent
PROJECT=SOURCE if (SOURCE/'book_extensions.py').is_file() else HERE.parents[1]/'project/package/src/neuralpde_book/_payload'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extensions=load('_lifecycle_native_extensions',PROJECT/'book_extensions.py')
source_api=load('_lifecycle_source_profile',PROJECT/'book_source.py')
with patch.dict(sys.modules,{'book_extensions':extensions,'book_source':source_api}):
    driver=load('_lifecycle_driver',SOURCE/'book_driver.py')
    with patch.dict(sys.modules,{'book_driver':driver}):
        report=load('_lifecycle_report',SOURCE/'book_report.py')


class Interrupted(RuntimeError):pass


class FusionLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='fusion-report-lifecycle-')
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name).resolve()
        for module in (driver,report):
            active=patch.object(module,'ROOT',self.root)
            active.start();self.addCleanup(active.stop)
        # No training is launched; keep this control-flow test independent of
        # free space on the host's temporary drive. Source/gate checks remain real.
        capacity=patch.object(driver.shutil,'disk_usage',return_value=SimpleNamespace(free=8*1024**3))
        capacity.start();self.addCleanup(capacity.stop)
        for name in ('book_report.py','book_driver.py'):
            shutil.copyfile(SOURCE/name,self.root/name)
        shutil.copyfile(PROJECT/'book_source.py',self.root/'book_source.py')
        (self.root/'source.py').write_text('VALUE=1\n')
        source={name:self.sha(self.root/name) for name in ('book_report.py','book_driver.py','book_source.py','source.py')}
        driver.write(self.root/'PAYLOAD_MANIFEST.json',dict(identity=source_api.CURRENT_PROFILE,files=source))
        manifest=self.sha(self.root/'PAYLOAD_MANIFEST.json')
        for chapter in driver.CHAPTERS:
            for stage in ('TRAINING','DELIVERY','VERIFIED'):
                driver.write(self.root/'verification'/f'{chapter}_{stage}.json',dict(passed=True,payload_sha256=manifest))
            name='verification.json' if chapter=='ch03' else 'DELIVERY_AUDIT.json'
            driver.write(self.root/driver.RESULTS[chapter]/name,dict(passed=True,status='passed',
                         neural_runs=18,fem_runs=8,model_evaluations=54,
                         training_experiments=48,training_configurations=21))
        driver.write(self.root/driver.RESULTS['ch04-depth']/'protocol.json',dict(jobs=list(range(12))))
        driver.write(self.root/'results/ch03/final_v1_support/training_audit.json',dict(passed=True,count=57))
        driver.write(self.root/'verification/CHECKS.json',dict(passed=True,payload_sha256=manifest,
                     total_tests=1,optimized_mode_passed=True))
        driver.write(self.root/'verification/SMOKE.json',dict(passed=True,payload_sha256=manifest,chapter3_cases=[]))
        driver.write(self.root/'verification/PREPARATION.json',dict(passed=True))
        weights=self.root/'results/ch03/training_outside_final_test/model.pt'
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b'opaque retained weight fixture; no model is loaded\n')
        data=self.root/'data/training-input.bin'
        data.parent.mkdir()
        data.write_bytes(b'fixed training-data fixture\n')
        scope=dict(rows=[],mapping_provenance=dict(legacy=dict(book_sha256='fixture-legacy'),
                   chapter3=dict(book_sha256='fixture-current'),current_chapters=['2','3','4','5']))
        scoped=patch.object(report,'compose_scope',return_value=scope)
        scoped.start();self.addCleanup(scoped.stop)

    @staticmethod
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

    def generate(self,*args):
        with redirect_stdout(io.StringIO()):return report.generate_report(*args)

    def report_bytes(self):
        return {name:(self.root/'reports'/name).read_bytes() for name in report.REPORT_FILES}

    def test_fresh_seals_all_files_and_pending_extensions_stay_pending(self):
        final=self.generate()
        self.assertTrue(final['legacy_delivery_passed'])
        self.assertFalse(final['passed'])
        self.assertFalse(final['extensions_all_verified'])
        self.assertEqual(driver.read(self.root/'reports/BOOK_EXTENSIONS.json')['expected_cases'],69)
        self.assertTrue((self.root/'reports/.book-report/SEAL.json').is_file())
        self.assertEqual(sum(len(rows) for rows in report.CURRENT_SUBSECTIONS.values()),45)

    def test_complete_same_input_is_read_only_idempotent_reuse(self):
        first=self.generate()
        before=self.report_bytes()
        with patch.object(extensions,'summarize',side_effect=AssertionError('must not refresh sealed inputs')):
            self.assertEqual(self.generate(),first)
        self.assertEqual(self.report_bytes(),before)

    def test_pipeline_resume_does_not_rewrite_completed_receipts_or_fail(self):
        callbacks=[]
        def stage(chapter,*args):
            callbacks.append(chapter)
            driver.write(self.root/'verification'/f'{chapter}_VERIFIED.json',dict(passed=True,fixture_call=len(callbacks),
                         payload_sha256=self.sha(self.root/'PAYLOAD_MANIFEST.json')))
        def execute(arguments,name):
            self.assertEqual(arguments,['book_report.py'])
            report.main([])
        with patch.object(driver,'train_chapter',side_effect=stage), \
                patch.object(driver,'finish_chapter',side_effect=stage), \
                patch.object(driver,'verify_chapter',side_effect=stage), \
                patch.object(driver,'execute',side_effect=execute),redirect_stdout(io.StringIO()):
            driver.pipeline(resume=True)
            first_count=len(callbacks)
            first=self.report_bytes()
            driver.pipeline(resume=True)
        self.assertEqual(first_count,15)
        self.assertEqual(len(callbacks),first_count)
        self.assertEqual(self.report_bytes(),first)
        self.assertEqual(driver.read(self.root/'verification/PIPELINE.json')['state'],
                         'legacy_complete_extensions_pending')

    def test_partial_generation_resume_reuses_bound_staged_bytes(self):
        original=report._stage_report
        def interrupt(transaction,name,data):
            original(transaction,name,data)
            if name=='BOOK_CHECKLIST_ZH.md':raise Interrupted('between report files')
        with patch.object(report,'_stage_report',side_effect=interrupt),self.assertRaises(Interrupted):
            self.generate()
        active=driver.read(self.root/'reports/.book-report/ACTIVE.json')['transaction']
        transaction=self.root/'reports/.book-report/transactions'/active
        first=(transaction/'files/BOOK_CHECKLIST_ZH.md').read_bytes()
        final=self.generate()
        self.assertFalse(final['passed'])
        self.assertEqual((transaction/'files/BOOK_CHECKLIST_ZH.md').read_bytes(),first)
        self.assertEqual((self.root/'reports/BOOK_CHECKLIST_ZH.md').read_bytes(),first)

    def test_pipeline_managed_partial_reuses_bound_receipts(self):
        original=report._stage_report
        def interrupt(transaction,name,data):
            original(transaction,name,data)
            if name=='BOOK_EXTENSIONS.json':raise Interrupted('managed partial')
        with patch.object(report,'_stage_report',side_effect=interrupt),self.assertRaises(Interrupted):self.generate()
        def execute(arguments,name):report.main([])
        with patch.object(driver,'train_chapter',side_effect=AssertionError('unexpected training dispatch')), \
                patch.object(driver,'finish_chapter',side_effect=AssertionError('unexpected finish dispatch')), \
                patch.object(driver,'verify_chapter',side_effect=AssertionError('bound receipts must not be rewritten')), \
                patch.object(driver,'execute',side_effect=execute),redirect_stdout(io.StringIO()):
            driver.pipeline(resume=True)
        self.assertEqual(driver.read(self.root/'verification/PIPELINE.json')['state'],
                         'legacy_complete_extensions_pending')

    def test_pipeline_unbound_partial_does_not_skip_native_verification_boundary(self):
        partial=self.root/'reports/BOOK_EXTENSIONS.json'
        partial.parent.mkdir()
        partial.write_text('{"unbound_old_source":true}\n')
        def execute(arguments,name):report.main([])
        with patch.object(driver,'train_chapter') as train,patch.object(driver,'finish_chapter') as finish, \
                patch.object(driver,'verify_chapter') as verify, \
                patch.object(driver,'execute',side_effect=execute),redirect_stdout(io.StringIO()):
            driver.pipeline(resume=True)
        self.assertEqual(train.call_count,5)
        self.assertEqual(finish.call_count,5)
        self.assertEqual(verify.call_count,5,'unbound receipts must cross every original native verification boundary')
        self.assertFalse(driver.read(self.root/'reports/FINAL_AUDIT.json')['passed'])

    def test_partial_publication_resume_finishes_without_replacing_bound_bytes(self):
        original=report._atomic_bytes
        def interrupt(path,data):
            if path==self.root/'reports/AUDIT_REPORT_ZH.md':raise Interrupted('publishing')
            return original(path,data)
        with patch.object(report,'_atomic_bytes',side_effect=interrupt),self.assertRaises(Interrupted):
            self.generate()
        first=(self.root/'reports/BOOK_CHECKLIST_ZH.md').read_bytes()
        self.generate()
        self.assertEqual((self.root/'reports/BOOK_CHECKLIST_ZH.md').read_bytes(),first)

    def test_unbound_old_partial_is_preserved_before_recovery(self):
        partial=self.root/'reports/BOOK_EXTENSIONS.json'
        partial.parent.mkdir()
        partial.write_bytes(b'{"old_partial": true}\n')
        old=partial.read_bytes()
        self.generate()
        preserved=list((self.root/'reports/.book-report/transactions').glob('*/preserved_partial/BOOK_EXTENSIONS.json'))
        self.assertEqual(len(preserved),1)
        self.assertEqual(preserved[0].read_bytes(),old)
        self.assertNotEqual(partial.read_bytes(),old)

    def test_source_result_and_report_byte_drift_are_rejected_without_resigning(self):
        self.generate()
        seal=self.root/'reports/.book-report/SEAL.json'
        sealed=seal.read_bytes()
        for path in (self.root/'source.py',self.root/driver.RESULTS['ch02']/'DELIVERY_AUDIT.json',
                     self.root/'reports/BOOK_CHECKLIST_ZH.md'):
            original=path.read_bytes()
            path.write_bytes(original+b' ')
            with self.subTest(path=path.name),self.assertRaises(ValueError):self.generate()
            self.assertEqual(seal.read_bytes(),sealed)
            self.assertEqual(path.read_bytes(),original+b' ')
            path.write_bytes(original)

    def test_managed_partial_byte_drift_is_rejected(self):
        original=report._stage_report
        def interrupt(transaction,name,data):
            original(transaction,name,data)
            if name=='BOOK_EXTENSIONS.json':raise Interrupted('partial')
        with patch.object(report,'_stage_report',side_effect=interrupt),self.assertRaises(Interrupted):self.generate()
        active=driver.read(self.root/'reports/.book-report/ACTIVE.json')['transaction']
        artifact=self.root/'reports/.book-report/transactions'/active/'files/BOOK_EXTENSIONS.json'
        artifact.write_bytes(artifact.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'Partial report'):self.generate()
        self.assertFalse((self.root/'reports/FINAL_AUDIT.json').exists())

    def test_changed_inputs_after_interruption_do_not_relabel_partial_evidence(self):
        original=report._stage_report
        def interrupt(transaction,name,data):
            original(transaction,name,data)
            if name=='BOOK_EXTENSIONS.json':raise Interrupted('partial')
        with patch.object(report,'_stage_report',side_effect=interrupt),self.assertRaises(Interrupted):self.generate()
        active=driver.read(self.root/'reports/.book-report/ACTIVE.json')['transaction']
        artifact=self.root/'reports/.book-report/transactions'/active/'files/BOOK_EXTENSIONS.json'
        preserved=artifact.read_bytes()
        result=self.root/driver.RESULTS['ch02']/'DELIVERY_AUDIT.json'
        result.write_bytes(result.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'inputs changed'):self.generate()
        self.assertEqual(artifact.read_bytes(),preserved)
        self.assertFalse((self.root/'reports/FINAL_AUDIT.json').exists())

    def test_preserved_partial_evidence_remains_bound_after_completion(self):
        partial=self.root/'reports/BOOK_EXTENSIONS.json'
        partial.parent.mkdir()
        partial.write_text('{"unsealed": true}\n')
        self.generate()
        preserved=next((self.root/'reports/.book-report/transactions').glob('*/preserved_partial/BOOK_EXTENSIONS.json'))
        preserved.write_bytes(preserved.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'Preserved partial evidence'):self.generate()

    def test_extension_input_change_requires_explicit_new_report_revision(self):
        self.generate()
        driver.write(self.root/'results/book_extensions/new-evidence.json',dict(pending=True))
        with self.assertRaisesRegex(ValueError,'inputs changed'):self.generate()
        final=self.generate('reports/revision-2')
        self.assertFalse(final['passed'])
        self.assertTrue((self.root/'reports/revision-2/.book-report/SEAL.json').is_file())
        text=(self.root/'reports/revision-2/BOOK_CHECKLIST_ZH.md').read_text(encoding='utf-8')
        self.assertIn('](../../CH02_SCOPE.json)',text)
        self.assertNotIn('](../CH02_SCOPE.json)',text)
        self.generate('reports/revision-2/nested')
        nested=(self.root/'reports/revision-2/nested/AUDIT_REPORT_ZH.md').read_text(encoding='utf-8')
        self.assertIn('](../../../CH02_SCOPE.json)',nested)
        self.assertIn('](../../../results/ch02/full/DELIVERY_AUDIT.json)',nested)

    def test_training_weights_outside_final_test_are_bound(self):
        self.generate()
        weights=self.root/'results/ch03/training_outside_final_test/model.pt'
        weights.write_bytes(weights.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'inputs changed'):self.generate()

    def test_actual_training_data_bytes_are_bound(self):
        self.generate()
        data=self.root/'data/training-input.bin'
        data.write_bytes(data.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'inputs changed'):self.generate()

    def test_unsealed_complete_report_is_not_automatically_resigned(self):
        final=self.root/'reports/FINAL_AUDIT.json'
        final.parent.mkdir()
        final.write_text('{"passed": true}\n')
        old=final.read_bytes()
        with self.assertRaisesRegex(ValueError,'Unsealed complete'):self.generate()
        self.assertEqual(final.read_bytes(),old)

    def test_extension_verification_exception_is_not_swallowed(self):
        with patch.object(extensions,'summarize',side_effect=ValueError('native audit failed')), \
                self.assertRaisesRegex(ValueError,'native audit failed'):
            self.generate()
        self.assertFalse((self.root/'reports/.book-report/SEAL.json').exists())

    def test_unpinned_or_different_source_receipts_are_not_resigned(self):
        for stage in ('TRAINING','DELIVERY','VERIFIED'):
            path=self.root/'verification'/f'ch02_{stage}.json'
            original=path.read_bytes()
            for record in (dict(passed=True),dict(passed=True,payload_sha256='0'*64)):
                driver.write(path,record)
                preserved=path.read_bytes()
                with self.subTest(stage=stage,record=record),self.assertRaisesRegex(ValueError,'Incomplete delivery'):
                    self.generate()
                self.assertEqual(path.read_bytes(),preserved)
                self.assertFalse((self.root/'reports/.book-report/SEAL.json').exists())
            path.write_bytes(original)

    def test_train_and_finish_refuse_old_source_skip_before_execution(self):
        for stage,action in (('TRAINING',driver.train_chapter),('DELIVERY',driver.finish_chapter)):
            path=self.root/'verification'/f'ch02_{stage}.json'
            original=path.read_bytes()
            driver.write(path,dict(passed=True))
            old=path.read_bytes()
            with patch.object(driver,'execute') as execute,self.assertRaisesRegex(ValueError,'different-source'):
                action('ch02')
            self.assertEqual(path.read_bytes(),old)
            execute.assert_not_called()
            path.write_bytes(original)

    def test_new_stage_receipts_pin_source_only_after_native_execution(self):
        pin=self.sha(self.root/'PAYLOAD_MANIFEST.json')
        for stage,action in (('TRAINING',driver.train_chapter),('DELIVERY',driver.finish_chapter),
                             ('VERIFIED',driver.verify_chapter)):
            path=self.root/'verification'/f'ch02_{stage}.json'
            path.unlink()
            with patch.object(driver,'execute') as execute:action('ch02')
            execute.assert_called_once()
            self.assertEqual(driver.read(path)['payload_sha256'],pin)

    def test_unlisted_source_file_is_rejected_by_full_profile_verifier(self):
        self.generate()
        (self.root/'unlisted.py').write_text('VALUE=2\n')
        with self.assertRaisesRegex(ValueError,'file set mismatch'):self.generate()


if __name__=='__main__':unittest.main()
