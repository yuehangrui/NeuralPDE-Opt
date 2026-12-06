"""Input guards and recovery of history from committed optimizer checkpoints."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from neuralpde_ch02 import obstacle_training, training
from neuralpde_ch02.validation import validate_reference_levels, validate_training


class Interrupted(RuntimeError):
    pass


class TrainingRepairTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = dict(name='training-repair', dtype='float64', learning_rate=.001,
            adam_steps=4, lbfgs_steps=4, lbfgs_block=2, log_every=2,
            quadrature_order=3, validation_order=4,
            problems={'1': dict(width=8, depth=2, train_n=4, validation_n=7, weak_validation_n=8)})

    def run_family(self, family, config, output):
        with contextlib.redirect_stdout(io.StringIO()):
            if family == 'poisson':
                return training.run_one(config, 1, 'vpinn', 7, output, 'cpu')
            return obstacle_training.run_obstacle(config, 1, 7, .01, output, 'cpu')

    def module(self, family):
        return training if family == 'poisson' else obstacle_training

    def folder(self, family, output):
        return output / ('poisson1d_vpinn_seed7' if family == 'poisson' else 'obstacle1d_tau0.01_seed7')

    def assert_models_equal(self, left, right):
        a = torch.load(left / 'model.pt', map_location='cpu', weights_only=True)
        b = torch.load(right / 'model.pt', map_location='cpu', weights_only=True)
        self.assertEqual(set(a), set(b))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_bad_configuration_is_rejected_before_any_output_or_optimizer(self):
        changes = [('log_every', 0), ('log_every', -1), ('log_every', True), ('log_every', .5),
                   ('lbfgs_block', 0), ('lbfgs_block', -2), ('adam_steps', -1),
                   ('adam_steps', 1.5), ('adam_steps', False), ('lbfgs_steps', -1),
                   ('learning_rate', 0), ('learning_rate', -1), ('learning_rate', float('nan')),
                   ('learning_rate', float('inf')), ('learning_rate', True),
                   ('learning_rate', 10**1000),
                   ('quadrature_order', 0), ('quadrature_order', 2.5), ('validation_order', 0),
                   ('dtype', 'float16'), ('dtype', 'not-a-dtype')]
        for family in ('poisson', 'obstacle'):
            for index, (key, value) in enumerate(changes):
                config = dict(self.config, **{key: value})
                output = self.root / f'{family}-bad-{index}'
                with self.subTest(family=family, key=key, value=value), \
                     patch.object(self.module(family), 'CoordinateMLP', side_effect=AssertionError('constructed model')), \
                     self.assertRaises(ValueError):
                    self.run_family(family, config, output)
                self.assertFalse(output.exists())
            for key, value in [('width', 0), ('depth', -1), ('train_n', 1),
                               ('validation_n', 1), ('weak_validation_n', 1)]:
                config = copy.deepcopy(self.config)
                config['problems']['1'][key] = value
                output = self.root / f'{family}-bad-{key}'
                with self.subTest(family=family, key=key), self.assertRaises(ValueError):
                    self.run_family(family, config, output)
                self.assertFalse(output.exists())

    def test_validation_is_read_only_and_minimal_obstacle_config_is_supported(self):
        original = copy.deepcopy(self.config)
        self.assertIsNone(validate_training(self.config, 1))
        self.assertEqual(self.config, original)
        minimal = copy.deepcopy(self.config)
        minimal.pop('dtype')
        minimal['problems']['1'].pop('weak_validation_n')
        self.assertIsNone(validate_training(minimal, 1))
        minimal['problems']['1']['weak_validation_n'] = None
        self.assertIsNone(validate_training(minimal, 1))
        minimal['problems']['1']['depth'] = 0
        self.assertIsNone(validate_training(minimal, 1))
        for dimension in (0, 3, True, 1.5):
            with self.subTest(dimension=dimension), self.assertRaises(ValueError):
                validate_training(self.config, dimension)
        output = self.root / 'wrong-obstacle-dtype'
        with self.assertRaisesRegex(ValueError, 'float64'):
            self.run_family('obstacle', dict(self.config, dtype='float32'), output)
        self.assertFalse(output.exists())

    def test_reference_levels_resolve_every_coarse_grid(self):
        for levels in ([4, 8, 16], [4, 6, 12]):
            original = list(levels)
            self.assertIsNone(validate_reference_levels(levels))
            self.assertEqual(levels, original)
        for levels in ([4, 8], [4, 4, 8], [8, 4, 16], [3, 6, 8],
                       [1, 2, 4], [2, 4., 8], [True, 4, 8], None):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                validate_reference_levels(levels)

    def test_final_checkpoint_precedes_history_and_resume_recovers_it(self):
        for family in ('poisson', 'obstacle'):
            with self.subTest(family=family):
                output = self.root / (family + '-final-gap')
                module = self.module(family)
                original_save = module.save_json

                def fail_before_final_history(path, data):
                    if (Path(path).name == 'history.json' and data[-1]['stage'] == 'lbfgs'
                            and data[-1]['lbfgs_budget'] == 4):
                        raise Interrupted('final checkpoint committed before history')
                    return original_save(path, data)

                with patch.object(module, 'save_json', fail_before_final_history), self.assertRaises(Interrupted):
                    self.run_family(family, self.config, output)
                folder = self.folder(family, output)
                checkpoint = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=False)
                self.assertEqual(json.loads((folder / 'history.json').read_text())[-1]['lbfgs_budget'], 2)
                self.assertEqual(checkpoint['progress']['history'][-1]['lbfgs_budget'], 4)
                resumed = self.run_family(family, self.config, output)
                self.assertEqual(json.loads((folder / 'history.json').read_text()), checkpoint['progress']['history'])
                direct_output = self.root / (family + '-direct-final-gap')
                direct = self.run_family(family, self.config, direct_output)
                self.assert_models_equal(folder, self.folder(family, direct_output))
                self.assertEqual(resumed['objective_evaluations'], direct['objective_evaluations'])

    def test_adam_and_lbfgs_checkpoint_resume_remain_bitwise_equal(self):
        for family in ('poisson', 'obstacle'):
            direct_output = self.root / (family + '-direct')
            direct = self.run_family(family, self.config, direct_output)
            for stage in ('adam', 'lbfgs'):
                with self.subTest(family=family, stage=stage):
                    output = self.root / (family + '-' + stage)
                    module = self.module(family)
                    original_save = module.save_json

                    def fail_after_checkpoint(path, data):
                        original_save(path, data)
                        if Path(path).name == 'history.json' and data[-1]['stage'] == stage:
                            raise Interrupted('checkpoint committed')

                    with patch.object(module, 'save_json', fail_after_checkpoint), self.assertRaises(Interrupted):
                        self.run_family(family, self.config, output)
                    resumed = self.run_family(family, self.config, output)
                    self.assert_models_equal(self.folder(family, output), self.folder(family, direct_output))
                    self.assertEqual(resumed['objective_evaluations'], direct['objective_evaluations'])
                    self.assertEqual(resumed['lbfgs_actual_iterations'], direct['lbfgs_actual_iterations'])

    def test_completed_skip_reconciles_history_without_changing_model_or_rng(self):
        for family in ('poisson', 'obstacle'):
            with self.subTest(family=family):
                output = self.root / (family + '-completed')
                metrics = self.run_family(family, self.config, output)
                folder = self.folder(family, output)
                checkpoint = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=False)
                retained = {name: (folder / name).read_bytes() for name in ('metrics.json', 'model.pt', 'checkpoint.pt')}
                (folder / 'history.json').write_text('{', encoding='utf-8')
                rng = torch.get_rng_state().clone()
                with patch.object(self.module(family), 'CoordinateMLP', side_effect=AssertionError('completed run restarted')):
                    self.assertEqual(self.run_family(family, self.config, output), metrics)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertEqual(json.loads((folder / 'history.json').read_text()), checkpoint['progress']['history'])
                for name, value in retained.items():
                    self.assertEqual((folder / name).read_bytes(), value)

    def test_completed_skip_rejects_wrong_checkpoint_before_rewriting_history(self):
        for family in ('poisson', 'obstacle'):
            output = self.root / (family + '-wrong-checkpoint')
            self.run_family(family, self.config, output)
            folder = self.folder(family, output)
            original = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=False)
            for change in ('identity', 'budget', 'weights'):
                with self.subTest(family=family, change=change):
                    checkpoint = copy.deepcopy(original)
                    if change == 'identity':
                        if family == 'poisson':
                            checkpoint['progress']['config_id'] = 'other'
                        else:
                            checkpoint['config_id'] = 'other'
                    elif change == 'budget':
                        checkpoint['progress']['adam_done'] -= 1
                    else:
                        checkpoint['model'][next(iter(checkpoint['model']))].add_(.1)
                    torch.save(checkpoint, folder / 'checkpoint.pt')
                    (folder / 'history.json').write_text('stale-history', encoding='utf-8')
                    with self.assertRaises(ValueError):
                        self.run_family(family, self.config, output)
                    self.assertEqual((folder / 'history.json').read_text(), 'stale-history')

    def test_weights_only_completion_requires_a_finite_portable_model(self):
        for family in ('poisson', 'obstacle'):
            with self.subTest(family=family):
                output = self.root / (family + '-weights-only')
                metrics = self.run_family(family, self.config, output)
                folder = self.folder(family, output)
                weights = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
                (folder / 'checkpoint.pt').unlink()
                with patch.object(self.module(family), 'CoordinateMLP', side_effect=AssertionError('completed run restarted')):
                    self.assertEqual(self.run_family(family, self.config, output), metrics)
                    (folder / 'model.pt').unlink()
                    with self.assertRaisesRegex(ValueError, 'portable model'):
                        self.run_family(family, self.config, output)
                    weights[next(iter(weights))].view(-1)[0] = float('nan')
                    torch.save(weights, folder / 'model.pt')
                    with self.assertRaisesRegex(ValueError, 'finite tensors'):
                        self.run_family(family, self.config, output)


if __name__ == '__main__':
    unittest.main()
