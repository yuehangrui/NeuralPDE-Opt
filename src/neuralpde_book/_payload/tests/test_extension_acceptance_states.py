"""Accuracy is tri-state; identity-only success cannot establish numerical accuracy."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import book_extensions as api


class AccuracyStateTests(unittest.TestCase):
    def row(self, identifier):
        return next(row for row in api.inventory() if row['id'] == identifier)

    def test_truth_table_keeps_pending_distinct_from_failed(self):
        for checks, expected in [({}, None), ({'x': None}, None),
                                 ({'x': True, 'y': None}, None),
                                 ({'x': False, 'y': None}, False),
                                 ({'x': True}, True), ({'x': False}, False)]:
            with self.subTest(checks=checks):
                self.assertIs(api._accuracy_from_checks(checks), expected)
        for value in (0, 1, 'true', [], {}):
            with self.subTest(invalid=value), self.assertRaises(ValueError):
                api._accuracy_from_checks({'gate': value})

    def test_scientific_continuations_reject_missing_required_measurements(self):
        for identifier in ('gpinn', 'strong-operator', 'temporal-fem-nn'):
            checks = api._science(self.row(identifier), {'passed': True, 'accuracy_targets_met': True})
            self.assertTrue(checks)
            self.assertIs(api._accuracy_from_checks(checks), False)

    def test_adaptive_traceability_does_not_establish_numerical_accuracy(self):
        row = self.row('adaptive-sampling')
        report = {'traceability_gates': {'finite_metrics': True,
                                         'equal_total_optimizer_steps': True},
                  'accuracy_or_superiority_claim': False}
        checks = api._science(row, report)
        self.assertTrue(any(value is False for value in checks.values()))
        self.assertIs(api._accuracy_from_checks(checks), False)
        # A failed prerequisite is never hidden by the unknown accuracy target.
        report['traceability_gates']['equal_total_optimizer_steps'] = False
        self.assertIs(api._accuracy_from_checks(api._science(row, report)), False)

    def test_missing_artifacts_leave_accuracy_unassessed(self):
        with tempfile.TemporaryDirectory() as temporary:
            summary = api.summarize(temporary)
        self.assertFalse(summary['all_verified'])
        self.assertFalse(summary['accuracy_status_complete'])
        self.assertFalse(summary['all_accuracy_targets_met'])
        self.assertEqual(summary['acceptance_counts']['missing'], 69)
        self.assertTrue(all(item['accuracy_targets_met'] is None for item in summary['cases']))

    def _interface_report(self):
        limits = json.loads((api.ROOT / 'chapters/ch05_interface_control/config.json').read_text(encoding='utf-8'))['evaluation']
        names = ('state_minus_rms', 'state_plus_rms', 'adjoint_minus_rms', 'adjoint_plus_rms',
                 'controlled_state_flux_jump_error', 'adjoint_flux_jump_error',
                 'state_boundary_max', 'adjoint_boundary_max', 'state_value_jump_error',
                 'adjoint_value_jump_error', 'state_l2_error', 'adjoint_l2_error',
                 'control_l2_error', 'control_variational_violation')
        return {'verified': True, 'accuracy_targets_met': True,
                'evaluations': [dict.fromkeys(names, 0.0) | {'points_per_side': count}
                                for count in limits['points_per_side']]}

    def test_interface_control_uses_all_native_frozen_numeric_gates(self):
        row = self.row('interface-control')
        report = self._interface_report()
        self.assertIs(api._accuracy_from_checks(api._science(row, report)), True)
        for name in report['evaluations'][0]:
            if name == 'points_per_side':
                continue
            bad = copy.deepcopy(report)
            bad['evaluations'][1][name] = 1.0
            with self.subTest(metric=name):
                self.assertIs(api._accuracy_from_checks(api._science(row, bad)), False)

    def test_interface_control_rejects_claim_without_measurements_or_refinement(self):
        row = self.row('interface-control')
        for report in ({'accuracy_targets_met': True}, self._interface_report() | {'evaluations': []}):
            self.assertIs(api._accuracy_from_checks(api._science(row, report)), False)
        report = self._interface_report()
        report['evaluations'].pop()
        self.assertIs(api._accuracy_from_checks(api._science(row, report)), False)
        report = self._interface_report()
        report['evaluations'][1]['points_per_side'] = 257
        self.assertIs(api._accuracy_from_checks(api._science(row, report)), False)

    def test_interface_control_rejects_non_numeric_or_negative_errors(self):
        row = self.row('interface-control')
        for value in (True, None, -1.0, float('nan'), float('inf')):
            report = self._interface_report()
            report['evaluations'][0]['control_l2_error'] = value
            with self.subTest(value=value):
                self.assertIs(api._accuracy_from_checks(api._science(row, report)), False)

    def test_vi_norm_gates_reject_boolean_negative_or_nonfinite_measurements(self):
        row = self.row('vi-obstacle')
        good = dict.fromkeys(('l2_rel', 'h1_semi_rel', 'prox_residual_scaled_l2',
                              'boundary_max', 'quadrature_l2_relative_change',
                              'primal_violation_max'), 0.0)
        self.assertIs(api._accuracy_from_checks(api._science(row, good)), True)
        for metric in good:
            for value in (False, -1.0, None, float('nan'), float('inf')):
                with self.subTest(metric=metric, value=value):
                    checks = api._science(row, good | {metric: value})
                    self.assertIs(api._accuracy_from_checks(checks), False)

    def test_summary_counts_pending_failed_and_passed_separately(self):
        row = self.row('gpinn')
        row['seeds'] = [0, 1, 2]
        results = [{'id': 'gpinn', 'seed': seed, 'verified': True,
                    'accuracy_targets_met': value}
                   for seed, value in enumerate((None, False, True))]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed in row['seeds']:
                (root / 'gpinn' / f'seed-{seed}').mkdir(parents=True)
            with patch.object(api, 'inventory', return_value=[row]), \
                 patch.object(api, '_verify_case', side_effect=results):
                summary = api.summarize(root)
        self.assertTrue(summary['all_verified'])
        self.assertFalse(summary['accuracy_status_complete'])
        self.assertEqual(summary['acceptance_counts'],
                         {'passed': 1, 'failed': 1, 'pending': 1, 'missing': 0, 'invalid': 0})


if __name__ == '__main__':
    unittest.main()
