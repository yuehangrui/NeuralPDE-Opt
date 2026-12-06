"""Lifecycle regressions for all manuscript completion branches."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class CompletionLifecycleTests(unittest.TestCase):
    def api(self):
        try:
            return importlib.import_module('book_extensions')
        except ModuleNotFoundError as error:
            if error.name != 'book_extensions':
                raise
            self.fail('Missing unified manuscript extension lifecycle')

    def test_inventory_covers_each_new_algorithm_and_declares_distinct_seeds(self):
        api = self.api()
        rows = api.inventory()
        by_id = {row['id']: row for row in rows}
        expected = {'vi-obstacle', 'vi-l1', 'state-admm', 'interface-soft', 'interface-hard',
                    'obstacle', 'wan', 'xpinn', 'multiscale', 'mixed',
                    'data-clean', 'data-noisy', 'sparse-control', 'adaptive-sampling',
                    'gpinn', 'strong-operator', 'temporal-fem-nn', 'interface-control'}
        self.assertEqual(set(by_id), expected)
        for row in rows:
            self.assertGreaterEqual(len(row['seeds']), 3)
            self.assertEqual(len(row['seeds']), len(set(row['seeds'])))
            self.assertTrue(row['manuscript_section'])
        self.assertNotEqual(by_id['data-clean']['parameters'], by_id['data-noisy']['parameters'])

    def test_empty_or_forged_completion_never_produces_complete_report(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = api.summarize(root)
            self.assertFalse(first['all_verified'])
            self.assertFalse(first['all_accuracy_targets_met'])
            self.assertEqual(len(first['missing']), sum(len(row['seeds']) for row in api.inventory()))
            # A cached top-level success record must not stand in for a model
            # and independent branch-specific artifact/source validation.
            (root/'COMPLETION.json').write_text(json.dumps({'all_verified': True,
                                                           'all_accuracy_targets_met': True}))
            row = api.inventory()[0]
            case = root/row['id']/('seed-'+str(row['seeds'][0]))
            case.mkdir(parents=True)
            (case/'report.json').write_text(json.dumps({'passed': True, 'accuracy_targets_met': True}))
            result = api.summarize(root)
            self.assertFalse(result['all_verified'])
            self.assertTrue(result['invalid'])
            with self.assertRaises(ValueError):
                api.write_report(root, require_complete=True)

    def test_relative_case_root_is_anchored_consistently(self):
        api = self.api()
        relative = 'results/book_extensions-relative-regression'
        expected = ROOT / relative / 'vi-obstacle' / 'seed-0'
        self.assertEqual(api._case_dir(relative, 'vi-obstacle', 0), expected)
        self.assertEqual(api._record_dir(relative), ROOT / relative)

    def test_relative_default_report_uses_payload_anchor_from_other_cwd(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            elsewhere = Path(temporary)/'other-working-directory'
            payload.mkdir()
            elsewhere.mkdir()
            relative = 'results/book_extensions-report-relative-regression'
            previous = Path.cwd()
            try:
                os.chdir(elsewhere)
                # The empty inventory isolates report-path semantics from all
                # numerical adapters. Relative roots have the same meaning as
                # they do in _case_dir and _record_dir.
                with patch.object(api, 'ROOT', payload), patch.object(api, 'inventory', return_value=[]):
                    api.write_report(relative)
                self.assertTrue((payload/relative/'BOOK_EXTENSIONS.json').is_file())
                self.assertFalse((elsewhere/relative/'BOOK_EXTENSIONS.json').exists())
            finally:
                os.chdir(previous)

    def _lifecycle_fixture(self, api, root, training_record=None, identifier='vi-obstacle'):
        """Minimal adapter-boundary fixture; no solver/model is imported."""
        (api.ROOT/'book_extension_acceptance.json').write_bytes(
            (ROOT/'book_extension_acceptance.json').read_bytes())
        row = next(item for item in api.inventory() if item['id'] == identifier)
        row['seeds'] = [0]
        case = api._case_dir(root, row['id'], 0)
        case.mkdir(parents=True)
        for name in row['required_artifacts']:
            (case/name).write_text('{}' if name.endswith('.json') else 'test artifact', encoding='utf-8')
        record = api._record_path(root, row['id'], 0, 'training')
        record.parent.mkdir(parents=True)
        data = training_record if training_record is not None else {
            'id': row['id'], 'seed': 0, 'output': case.as_posix(),
            'training_exit_code': 0, 'training_log': 'fixture-training.log',
        }
        record.write_text(json.dumps(data), encoding='utf-8')
        return row, case

    def test_absolute_external_output_can_record_a_successful_verification(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            root = Path(temporary)/'external-results'
            with patch.object(api, 'ROOT', payload):
                row, case = self._lifecycle_fixture(api, root)
                with patch.object(api, '_run', return_value=(0, '{}', 'fixture-verification.log')), \
                     patch.object(api, '_profile_mismatches', return_value=[]), \
                     patch.object(api, '_science', return_value={'adapter_gate': True}):
                    result = api.verify_case(root, row['id'], 0)
                self.assertTrue(result['verified'])
                metrics_path = Path(result['metrics_path'])
                resolved = metrics_path if metrics_path.is_absolute() else payload/metrics_path
                self.assertEqual(resolved.resolve(), (case/row['metrics']).resolve())

    def test_training_record_contents_are_checked_before_branch_verification(self):
        api = self.api()
        bad_records = [
            {},
            {'id': 'wrong-branch', 'seed': 0, 'training_exit_code': 0},
            {'id': 'vi-obstacle', 'seed': 99, 'training_exit_code': 0},
            {'id': 'vi-obstacle', 'seed': 0, 'training_exit_code': 1},
            {'id': 'vi-obstacle', 'seed': 0, 'training_exit_code': 0, 'output': '/unrelated/case'},
        ]
        for record in bad_records:
            with self.subTest(record=record), tempfile.TemporaryDirectory() as temporary:
                payload = Path(temporary)/'payload'
                payload.mkdir()
                root = payload/'results'
                with patch.object(api, 'ROOT', payload):
                    row, _ = self._lifecycle_fixture(api, root, training_record=record)
                    with patch.object(api, '_run', return_value=(0, '{}', 'fixture-verification.log')) as run, \
                         patch.object(api, '_profile_mismatches', return_value=[]), \
                         patch.object(api, '_science', return_value={'adapter_gate': True}):
                        result = api.verify_case(root, row['id'], 0)
                    self.assertFalse(result['verified'])
                    self.assertTrue(result.get('invalid'))
                    run.assert_not_called()

    def test_cached_summary_cannot_invent_a_successful_verification_record(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            root = payload/'results'
            with patch.object(api, 'ROOT', payload):
                row, _ = self._lifecycle_fixture(api, root)
                with patch.object(api, 'inventory', return_value=[row]), \
                     patch.object(api, '_run') as run, \
                     patch.object(api, '_profile_mismatches', return_value=[]), \
                     patch.object(api, '_science', return_value={'adapter_gate': True}):
                    result = api.summarize(root, revalidate=False)
                self.assertFalse(result['all_verified'])
                self.assertFalse(result['cases'][0]['verified'])
                self.assertFalse(api._record_path(root, row['id'], 0, 'verification').exists())
                run.assert_not_called()

    def test_cached_summary_rejects_well_formed_but_unbound_success(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            root = payload/'results'
            with patch.object(api, 'ROOT', payload):
                row, case = self._lifecycle_fixture(api, root)
                cache = api._record_path(root, row['id'], 0, 'verification')
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({
                    'id': row['id'], 'seed': 0, 'verified': True,
                    'accuracy_targets_met': True,
                    'science_checks': {'adapter_gate': True},
                    'metrics_path': (case/row['metrics']).as_posix(),
                }), encoding='utf-8')
                with patch.object(api, 'inventory', return_value=[row]), \
                     patch.object(api, '_run') as run:
                    result = api.summarize(root, revalidate=False)
                self.assertFalse(result['all_verified'])
                self.assertFalse(result['cases'][0]['verified'])
                run.assert_not_called()

    def test_verification_source_identity_excludes_runtime_outputs(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            source_files = {
                'chapters/ch02_vi/training.py': 'source',
                'chapters/ch02_vi/configs/representative.json': '{}',
            }
            runtime_files = {
                'results/book_extensions/BOOK_EXTENSIONS.json': '{}',
                'logs/train.log': 'runtime log',
                'reports/AUDIT_REPORT_ZH.md': 'runtime report',
                'verification/SMOKE.json': '{}',
                'development/smoke/metrics.json': '{}',
                'CURRENT_TASK.json': '{}',
                'WORKSPACE.json': '{}',
            }
            for name, content in {**source_files, **runtime_files}.items():
                path = payload/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding='utf-8')
            with patch.object(api, 'ROOT', payload):
                names = {name for name, _ in api._verification_source_paths(api.inventory()[0])}
            self.assertTrue(set(source_files).issubset(names))
            self.assertTrue(set(runtime_files).isdisjoint(names))

    def test_cached_summary_invalidates_when_required_artifact_changes(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            root = payload/'results'
            with patch.object(api, 'ROOT', payload):
                row, case = self._lifecycle_fixture(api, root)
                with patch.object(api, 'inventory', return_value=[row]), \
                     patch.object(api, '_run', return_value=(0, '{}', 'fixture-verification.log')), \
                     patch.object(api, '_profile_mismatches', return_value=[]), \
                     patch.object(api, '_science', return_value={'adapter_gate': True}):
                    verified = api.verify_case(root, row['id'], 0)
                    self.assertTrue(verified['verified'])
                (case/row['metrics']).write_text('{"changed": true}', encoding='utf-8')
                cached = api.summarize(root, revalidate=False)
                self.assertFalse(cached['all_verified'])
                self.assertFalse(cached['cases'][0]['verified'])

    def test_cached_summary_reuses_only_matching_verified_inputs(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            root = payload/'results'
            with patch.object(api, 'ROOT', payload):
                row, _ = self._lifecycle_fixture(api, root)
                with patch.object(api, 'inventory', return_value=[row]), \
                     patch.object(api, '_run', return_value=(0, '{}', 'fixture-verification.log')) as run, \
                     patch.object(api, '_profile_mismatches', return_value=[]), \
                     patch.object(api, '_science', return_value={'adapter_gate': True}):
                    fresh = api.verify_case(root, row['id'], 0)
                    self.assertTrue(fresh['verified'])
                    run.reset_mock()
                    cached = api.summarize(root, revalidate=False)
                self.assertTrue(cached['all_verified'])
                self.assertTrue(cached['all_accuracy_targets_met'])
                run.assert_not_called()

    def test_explicit_relative_report_destination_is_payload_anchored(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            elsewhere = Path(temporary)/'other-working-directory'
            payload.mkdir()
            elsewhere.mkdir()
            root = payload/'results'
            previous = Path.cwd()
            try:
                os.chdir(elsewhere)
                with patch.object(api, 'ROOT', payload), patch.object(api, 'inventory', return_value=[]):
                    api.write_report(root, destination='reports/explicit.json')
                self.assertTrue((payload/'reports/explicit.json').is_file())
                self.assertFalse((elsewhere/'reports/explicit.json').exists())
            finally:
                os.chdir(previous)

    def test_interface_uses_reloaded_evaluation_instead_of_saved_success_flag(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            root = payload/'results'
            with patch.object(api, 'ROOT', payload):
                row, case = self._lifecycle_fixture(api, root, identifier='interface-hard')
                (case/'report.json').write_text(json.dumps({
                    'runtime': {'seed': 0, 'device': 'cpu'}, 'formulation': 'hard',
                    'requested_optimizer_steps': row['parameters']['steps'], 'optimizer_steps': 1500,
                    'training_profile': row['parameters']['training_profile'],
                    'optimizer_schedule': {'profile': row['parameters']['training_profile'],
                                           'adam_max_steps': 1000, 'adam_steps': 1000,
                                           'lbfgs_max_iterations': 2000, 'lbfgs_iterations': 500,
                                           'lbfgs_tolerance_grad': 1e-10, 'lbfgs_tolerance_change': 1e-14},
                    'accuracy_targets_met': True,
                }), encoding='utf-8')
                # This is the actual interface evaluate CLI's JSON shape. The
                # reloaded fixed model violates the declared bulk-error gate,
                # even though its old training report says that it passed.
                fresh = {
                    'state_minus_rms': 1.0, 'state_plus_rms': 0.0,
                    'adjoint_minus_rms': 0.0, 'adjoint_plus_rms': 0.0,
                    'state_boundary_max': 0.0, 'adjoint_boundary_max': 0.0,
                    'state_value_jump_error': 0.0, 'adjoint_value_jump_error': 0.0,
                    'state_flux_jump_error': 0.0, 'adjoint_flux_jump_error': 0.0,
                    'state_l2_error': 0.0, 'adjoint_l2_error': 0.0, 'control_l2_error': 0.0,
                    'control_bound_violation': 0.0, 'points_per_side': 257,
                }
                with patch.object(api, '_run', return_value=(0, json.dumps(fresh), 'verify.log')):
                    result = api.verify_case(root, row['id'], 0)
                self.assertFalse(result['accuracy_targets_met'])

    def test_vi_and_structured_reject_saved_success_over_fresh_failed_diagnostics(self):
        api = self.api()
        for identifier in ('vi-obstacle', 'xpinn'):
            with self.subTest(branch=identifier), tempfile.TemporaryDirectory() as temporary:
                payload = Path(temporary)/'payload'
                payload.mkdir()
                with patch.object(api, 'ROOT', payload):
                    root = payload/'results'
                    row, case = self._lifecycle_fixture(api, root, identifier=identifier)
                    if identifier == 'vi-obstacle':
                        saved = dict.fromkeys(('l2_rel', 'h1_semi_rel', 'prox_residual_scaled_l2',
                                               'boundary_max', 'quadrature_l2_relative_change',
                                               'primal_violation_max'), 0.0)
                        fresh = dict(saved, l2_rel=1.0)
                    else:
                        saved = {'gates': {'state_error': True}, 'scientific_pass': True}
                        fresh = {'gates': {'state_error': False}, 'scientific_pass': False}
                    (case/row['metrics']).write_text(json.dumps(saved), encoding='utf-8')
                    with patch.object(api, '_run', return_value=(0, json.dumps(fresh), 'verify.log')), \
                         patch.object(api, '_profile_mismatches', return_value=[]):
                        result = api.verify_case(root, identifier, 0)
                    self.assertFalse(result['verified'], 'saved report disagrees with reloaded model')
                    self.assertIsNot(result.get('accuracy_targets_met'), True)

    def test_invalid_native_json_cannot_fall_back_to_saved_success(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            with patch.object(api, 'ROOT', payload):
                root = payload/'results'
                row, case = self._lifecycle_fixture(api, root)
                with patch.object(api, '_run', return_value=(0, 'not-json', 'verify.log')), \
                     patch.object(api, '_profile_mismatches', return_value=[]), \
                     patch.object(api, '_science', return_value={'fake_gate': True}):
                    result = api.verify_case(root, row['id'], 0)
                self.assertFalse(result['verified'])

    def test_wan_exit_two_is_measured_failure_not_broken_artifacts(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temporary:
            payload = Path(temporary)/'payload'
            payload.mkdir()
            with patch.object(api, 'ROOT', payload):
                root = payload/'results'
                row, case = self._lifecycle_fixture(api, root, identifier='wan')
                fresh = {'scientific_checks': {'l2': False, 'h1_seminorm': True},
                         'scientific_pass': False}
                (case/row['metrics']).write_text(json.dumps(fresh), encoding='utf-8')
                with patch.object(api, 'inventory', return_value=[row]), \
                     patch.object(api, '_run', return_value=(2, json.dumps(fresh), 'verify.log')), \
                     patch.object(api, '_profile_mismatches', return_value=[]):
                    result = api.verify_case(root, 'wan', 0)
                self.assertTrue(result['verified'])
                self.assertIs(result['accuracy_targets_met'], False)
                for text in ('', 'not-json', '{}', '{"scientific_pass": true}'):
                    with patch.object(api, 'inventory', return_value=[row]), \
                         patch.object(api, '_run', return_value=(2, text, 'verify.log')):
                        self.assertFalse(api.verify_case(root, 'wan', 0)['verified'])

    def test_frozen_state_profile_rejects_changed_physics_and_short_budget(self):
        api = self.api()
        row = next(item for item in api.inventory() if item['id'] == 'state-admm')
        config = {
            'inner': 'neural', 'grid': 16, 'alpha': 0.001, 'cap': 0.2, 'source': 0.0,
            'beta': row['parameters']['beta'], 'outer_steps': row['parameters']['outer_steps'],
            'inner_steps': row['parameters']['inner_steps'], 'tolerance': 1e-6,
            'inner_tolerance': 1e-7, 'width': row['parameters']['width'], 'depth': 2, 'seed': 0,
            'learning_rate': 1.0, 'device': 'cpu',
        }
        self.assertEqual(api._profile_mismatches(row, 0, Path('/unused'), {'config': config}), [])
        for key, changed in [('alpha', 1.0), ('cap', 20.0), ('source', 3.0),
                             ('outer_steps', 1), ('inner_steps', 1), ('beta', config['beta']+1.0), ('width', config['width']+1)]:
            with self.subTest(field=key):
                mismatches = api._profile_mismatches(row, 0, Path('/unused'),
                                                      {'config': {**config, key: changed}})
                self.assertTrue(mismatches, 'Modified representative field was accepted: '+key)

    def test_cli_verify_missing_artifacts_exits_unsuccessfully(self):
        self.api()
        with tempfile.TemporaryDirectory() as temporary:
            process = subprocess.run([sys.executable, '-B', str(ROOT/'book_extensions.py'),
                                      'verify', '--id', 'vi-obstacle', '--seed', '0',
                                      '--output', temporary], cwd=ROOT,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, timeout=30)
            self.assertNotEqual(process.returncode, 0, process.stdout)
            result = json.loads(process.stdout)
            self.assertFalse(result['verified'])

    def test_cli_plan_and_status_include_extensions_without_training(self):
        self.api()
        with tempfile.TemporaryDirectory() as temporary:
            for action in ('plan', 'status'):
                process = subprocess.run([sys.executable, '-B', str(ROOT/'book_extensions.py'),
                                          action, '--output', temporary], cwd=ROOT,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, timeout=30)
                self.assertEqual(process.returncode, 0, process.stdout)
                report = json.loads(process.stdout)
                if action == 'plan':
                    self.assertEqual(len(report['cases']), 18)
                    self.assertEqual(report['legacy_training_configurations'], 156)
                    self.assertGreaterEqual(report['new_training_configurations'], 42)
                else:
                    self.assertFalse(report['all_verified'])
            self.assertEqual(list(Path(temporary).rglob('*.pt')), [])


if __name__ == '__main__':
    unittest.main()
