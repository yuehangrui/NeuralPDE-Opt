"""Stdlib parser/inventory regressions: no scientific imports or formal runs."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import book_checks as api
except ModuleNotFoundError as error:
    if error.name!='book_checks':raise
    import importlib.util
    import sys
    source=Path(__file__).resolve().parent.parent/'book_checks.py'
    spec=importlib.util.spec_from_file_location('book_checks',source)
    api=importlib.util.module_from_spec(spec);sys.modules['book_checks']=api;spec.loader.exec_module(api)


class SummaryParserTests(unittest.TestCase):
    def test_unittest_final_summary_counts_skip_and_expected_failure(self):
        text='Ran 999 tests in 1s\nOK\nnoise\nRan 5 tests in 0.01s\n\nOK (skipped=1, expected failures=1)\n'
        counts=api._test_counts(text,'unittest')
        self.assertEqual((counts['registered'],counts['passed'],counts['skipped'],counts['xfailed']),(5,3,1,1))
        self.assertTrue(api._suite_passed(0,counts))

    def test_unittest_failure_error_and_unexpected_success_block_even_zero_exit(self):
        counts=api._test_counts('Ran 6 tests in 0.1s\nFAILED (failures=1, errors=1, skipped=1, unexpected successes=1)\n','unittest')
        self.assertEqual((counts['passed'],counts['failed'],counts['errors'],counts['skipped'],counts['xpassed']),(2,1,1,1,1))
        self.assertFalse(api._suite_passed(0,counts))

    def test_incomplete_or_empty_summary_does_not_authorize_success(self):
        for text in ('','Ran 4 tests in 0.2s\n','Ran 0 tests in 0.1s\nOK\n','4 passed'):
            for framework in ('pytest','unittest'):
                with self.subTest(text=text,framework=framework):self.assertFalse(api._suite_passed(0,api._test_counts(text,framework)))

    def test_pytest_final_summary_excludes_collection_progress_and_warnings(self):
        counts=api._test_counts('collected 999 items\n= 3 passed in 1.0s =\n= 2 failed, 7 passed, 1 skipped, 2 xfailed, 4 warnings in 0.3s =\n','pytest')
        self.assertEqual((counts['registered'],counts['passed'],counts['failed'],counts['skipped'],counts['xfailed']),(12,7,2,1,2))
        self.assertFalse(api._suite_passed(1,counts))

    def test_pytest_collection_error_has_no_invented_registered_case(self):
        counts=api._test_counts('ERROR collecting tests/test_bad.py\nInterrupted: 1 error during collection\n1 error in 0.1s\n','pytest')
        self.assertEqual(counts['registered'],0);self.assertEqual(counts['errors'],1)
        self.assertTrue(counts['collection_failed']);self.assertFalse(api._suite_passed(0,counts))

    def test_pytest_ansi_summary_and_xpass_policy(self):
        good=api._test_counts('\x1b[32m2 passed, 1 skipped in 0.01s\x1b[0m\n','pytest')
        self.assertTrue(api._suite_passed(0,good));self.assertFalse(api._suite_passed(7,good))
        xpass=api._test_counts('1 passed, 1 xpassed in 0.01s\n','pytest')
        self.assertFalse(api._suite_passed(0,xpass))

    def test_code_and_progress_chatter_is_not_a_summary(self):
        counts=api._test_counts('assert fake == "100 passed in 0.01s"\ncollected 5 items\n','pytest')
        self.assertFalse(counts['summary_complete']);self.assertEqual(counts['registered'],0)

    def test_partial_pytest_selection_is_counted_and_never_passes_gate(self):
        counts=api._test_counts('1 passed, 42 deselected in 0.01s\n','pytest')
        self.assertEqual(counts['passed'],1)
        self.assertEqual(counts['registered'],1,'deselected cases were not executed')
        self.assertEqual(counts['deselected'],42)
        self.assertFalse(api._suite_passed(0,counts))
        empty=api._test_counts('42 deselected in 0.01s\n','pytest')
        self.assertEqual(empty['registered'],0)
        self.assertEqual(empty['deselected'],42)
        self.assertFalse(api._suite_passed(0,empty))

    def test_unsupported_framework_is_rejected(self):
        with self.assertRaises(ValueError):api._test_counts('','unknown')


class SuiteInventoryTests(unittest.TestCase):
    def setUp(self):self.suites=api.suite_inventory(Path('/candidate/payload'));self.by_id={r['suite']:r for r in self.suites}

    def test_all_dev6_suites_and_protected_diagnostics_and_protocol_tests_remain(self):
        expected={'checkpoint_compat','ch02','ch03_core','ch03_pod_v1','ch03_physics_v1','ch03_varmion_v1',
                  'ch03_varmion_v2','ch03_hints_v1','ch03_diagnostics','ch03_entry','ch04','ch05'}
        self.assertTrue(expected.issubset(self.by_id))
        self.assertEqual(len([x for x in self.by_id['ch03_diagnostics']['arguments'] if x.startswith('experiments.')]),6)
        self.assertIn('chapters.ch04_delivery.test_protocol_binding',self.by_id['ch04']['arguments'])

    def test_new_modules_and_global_pytest_files_are_registered(self):
        expected={'ch02_vi','ch02_wan','ch02_structured','ch02_adaptive','ch02_gpinn','ch05_sparse',
                  'ch05_state_admm','ch05_interface_control','ch03_strong_operator','ch04_temporal',
                  'new_branch_regressions','new_scientific_contracts','ch03_fusion_options'}
        self.assertTrue(expected.issubset(self.by_id))
        covers={x for r in self.suites for x in r['covers']}
        self.assertTrue({'ch05_sparse','ch05_state_admm','ch05_interface_control','ch05_interface','ch05_obstacle'}.issubset(covers))
        self.assertIn('chapters.ch05_delivery.test_audit_protocol_regressions',self.by_id['ch05']['arguments'])
        self.assertIn('chapters.ch05_delivery.test_training_data_contract',self.by_id['ch05']['arguments'])

    def test_global_unittest_discovery_once_and_no_dedicated_duplicate_audit_suites(self):
        owners=[r for r in self.suites if r['framework']=='unittest' and '-s' in r['arguments'] and r['arguments'][r['arguments'].index('-s')+1]=='tests']
        self.assertEqual([r['suite'] for r in owners],['ch03_core'])
        self.assertEqual(len(self.suites),len(self.by_id))
        self.assertNotIn('book_extensions',self.by_id);self.assertNotIn('ch05_obstacle',self.by_id);self.assertNotIn('ch05_interface',self.by_id)
        self.assertEqual(len(self.suites),31)
        self.assertNotIn('ch03_upstream_functions',self.by_id)

    def test_function_selectors_do_not_rerun_classes_or_copied_strong_functions(self):
        fusion=[x for x in self.by_id['ch03_fusion_options']['arguments'] if '::' in x]
        self.assertEqual(len(fusion),6)
        self.assertTrue(all('::test_' in x and 'Tests::' not in x for x in fusion))
        self.assertFalse(any('continuous_manufactured' in x or 'tiny_training' in x for x in fusion))

    def test_candidate_paths_precede_retained_parent_pythonpath(self):
        parent={'PYTHONPATH':os.pathsep.join(['external/validation_tools','external/other']),'CUSTOM':'kept'}
        env=api._test_environment('/candidate/payload/tests','/candidate/payload',parent)
        paths=env['PYTHONPATH'].split(os.pathsep)
        self.assertEqual(paths[:3],['/candidate/payload/tests',str(Path('/candidate/payload')),str(Path('/candidate/payload')/'src')])
        self.assertEqual(paths[-1:],['external/validation_tools'])
        self.assertNotIn('external/other',paths);self.assertEqual(env['CUSTOM'],'kept')
        self.assertEqual(env['PYTHONDONTWRITEBYTECODE'],'1')

    def test_external_selection_plugins_and_python_optimization_are_removed(self):
        parent=dict(PYTEST_ADDOPTS='-k only_one -m quick',PYTEST_PLUGINS='old_plugin',
                    PYTHONOPTIMIZE='2',PYTEST_DISABLE_PLUGIN_AUTOLOAD='0',CUSTOM='kept')
        env=api._test_environment('/candidate/payload/tests','/candidate/payload',parent)
        for name in ('PYTEST_ADDOPTS','PYTEST_PLUGINS','PYTHONOPTIMIZE'):
            self.assertNotIn(name,env)
        self.assertEqual(env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'],'1')
        self.assertEqual(env['CUSTOM'],'kept')

    def test_unexpected_runner_exception_replaces_prior_success_with_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'verification').mkdir();(root/'PAYLOAD_MANIFEST.json').write_text('{}')
            (root/'verification/CHECKS.json').write_text('{"passed":true}')
            with patch.object(api,'suite_inventory',return_value=[{'suite':'fake'}]),patch.object(api,'_run_suite',side_effect=RuntimeError('fixture interruption')):
                with self.assertRaises(RuntimeError):api.run_checks(root)
            record=json.loads((root/'verification/CHECKS.json').read_text(encoding='utf-8'))
            self.assertFalse(record['passed']);self.assertEqual(record['state'],'failed')

    def test_inventory_preflight_exception_invalidates_old_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'verification').mkdir()
            previous=root/'verification/CHECKS.json'
            previous.write_text('{"passed":true}')
            with patch.object(api,'suite_inventory',side_effect=RuntimeError('inventory failed')), \
                    patch.object(api,'_run_suite') as run:
                with self.assertRaisesRegex(RuntimeError,'inventory failed'):api.run_checks(root)
            record=json.loads(previous.read_text())
            self.assertFalse(record['passed']);self.assertEqual(record['state'],'failed')
            self.assertIsNone(record['payload_sha256']);run.assert_not_called()

    def test_manifest_preflight_exception_invalidates_old_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'verification').mkdir()
            previous=root/'verification/CHECKS.json';previous.write_text('{"passed":true}')
            with patch.object(api,'suite_inventory',return_value=[]),self.assertRaises(FileNotFoundError):
                api.run_checks(root)
            record=json.loads(previous.read_text())
            self.assertFalse(record['passed']);self.assertEqual(record['state'],'failed')
            self.assertIsNone(record['payload_sha256'])

    def test_log_directory_preflight_exception_invalidates_old_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'verification').mkdir();(root/'PAYLOAD_MANIFEST.json').write_text('{}')
            previous=root/'verification/CHECKS.json';previous.write_text('{"passed":true}')
            original=Path.mkdir
            def mkdir(path,*args,**kwargs):
                if path.parent.name=='check_runs':raise PermissionError('log directory unavailable')
                return original(path,*args,**kwargs)
            with patch.object(api,'suite_inventory',return_value=[]),patch.object(Path,'mkdir',new=mkdir), \
                    self.assertRaisesRegex(PermissionError,'log directory unavailable'):
                api.run_checks(root)
            record=json.loads(previous.read_text())
            self.assertFalse(record['passed']);self.assertEqual(record['state'],'failed')

    def test_unwritable_initial_receipt_raises_without_claiming_invalidation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'verification').mkdir()
            previous=root/'verification/CHECKS.json';previous.write_text('{"passed":true}')
            with patch.object(api.os,'replace',side_effect=PermissionError('receipt is unwritable')), \
                    patch.object(api,'suite_inventory') as inventory, \
                    self.assertRaisesRegex(PermissionError,'receipt is unwritable'):
                api.run_checks(root)
            inventory.assert_not_called()
            self.assertTrue(json.loads(previous.read_text())['passed'])


class EntrypointIsolationTests(unittest.TestCase):
    def test_explicit_argv_and_patched_root_do_not_use_outer_unittest_arguments(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with patch.object(api,'ROOT',root), patch.object(api,'run_checks',return_value={'passed':True}) as run:
                with self.assertRaises(SystemExit) as caught:api.main([])
            self.assertEqual(caught.exception.code,0)
            run.assert_called_once_with(root)



if __name__=='__main__':unittest.main()
