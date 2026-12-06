"""Black-box regression tests for the chapter 2.4.2 interval WAN."""
from dataclasses import asdict
from importlib import import_module
import json
from contextlib import redirect_stdout
from io import StringIO
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch


PAYLOAD = Path(__file__).resolve().parents[3]
DTYPE = torch.float64


def rule(count=64):
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return (torch.tensor((nodes[:, None]+1)/2, dtype=DTYPE),
            torch.tensor(weights[:, None]/2, dtype=DTYPE))


class WanContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def api(self, suffix):
        name = 'chapters.ch02_wan.' + suffix
        try:
            return import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name == name:
                self.fail('Missing Chapter 2.4.2 interval WAN implementation: ' + name)
            raise

    def small(self):
        training = self.api('training')
        return training.RunConfig(seed=17, width=8, depth=2, test_width=5,
                                  train_points=32, eval_points=97, fd_cells=128,
                                  rounds=2, ascent_steps=1, descent_steps=3)

    def test_weak_quotient_matches_integrated_polynomial_and_rescaling(self):
        core = self.api('core')
        points, weights = rule()
        trial = lambda xx: xx + 2*xx*(1-xx)
        residual = 2/3 - 4/math.pi
        for scale in (1., -7., .005):
            for epsilon in (0., .25):
                test = lambda xx: scale*xx*(1-xx)
                observed = core.weak_quotient(trial, test, points, weights, epsilon=epsilon)
                expected = (scale*residual)**2/(scale**2/3+epsilon)
                self.assertAlmostEqual(float(observed), expected, delta=2e-12)
        with self.assertRaises(ValueError):
            core.weak_quotient(trial, lambda xx: 0*xx, points, weights, epsilon=0.)
        self.assertEqual(float(core.weak_quotient(trial, lambda xx: 0*xx, points, weights, epsilon=.1)), 0.)

    def test_best_response_matches_independent_weighted_matrix_oracle(self):
        core = self.api('core')
        from neuralpde_ch02.problems import Poisson

        points, weights = rule(96)
        adversary = core.RBFAdversary(3).double()
        with torch.no_grad():
            adversary.centres.copy_(torch.tensor([.15, .5, .85], dtype=DTYPE))
            adversary.log_widths.copy_(torch.log(torch.tensor([2., 3., 2.], dtype=DTYPE)))
        # Form each feature derivative independently with autograd, rather than
        # using the implementation's analytic feature_derivatives routine.
        differentiable_points = points.detach().clone().requires_grad_(True)
        features = adversary.features(differentiable_points)
        columns = []
        for column in range(adversary.head.numel()):
            derivative = torch.autograd.grad(
                features[:, column].sum(), differentiable_points,
                retain_graph=column+1 < adversary.head.numel())[0]
            columns.append(derivative[:, 0])
        weighted_derivatives = torch.stack(columns, dim=1)

        # u=x+2x(1-x) has derivative 3-4x. Build r and G from their
        # definitions, then solve the nonsingular three-dimensional system.
        point_column = points[:, 0]
        trial_derivative = (3.-4.*point_column)[:, None]
        source = Poisson(1).source(points)
        quadrature_weights = weights[:, 0]
        gram = weighted_derivatives.T @ (quadrature_weights[:, None]*weighted_derivatives)
        residual = (weighted_derivatives.T @ (quadrature_weights[:, None]*trial_derivative)
                    - features.detach().T @ (quadrature_weights[:, None]*source)).reshape(-1)
        self.assertLess(float(torch.linalg.cond(gram)), 1e8)
        oracle_head = torch.linalg.solve(gram, residual)
        oracle_value = residual @ oracle_head
        self.assertGreater(float(oracle_value), 1e-8)

        trial = lambda xx: xx+2*xx*(1-xx)
        response_value = core.refresh_head(trial, adversary, points, weights)
        torch.testing.assert_close(torch.tensor(response_value, dtype=DTYPE), oracle_value,
                                   rtol=2e-9, atol=2e-11)
        head = adversary.head.detach()
        energy = head @ gram @ head
        self.assertAlmostEqual(float(energy), 1., delta=2e-10)
        torch.testing.assert_close(core.weak_quotient(trial, adversary, points, weights),
                                   oracle_value, rtol=2e-9, atol=2e-11)

    def test_game_moves_hidden_features_up_then_primal_down(self):
        core, training = self.api('core'), self.api('training')
        trial, adversary = training.make_pair(self.small())
        points, weights = rule(40)
        end = torch.tensor([[0.], [1.]], dtype=DTYPE)
        torch.testing.assert_close(trial(end), end, rtol=0, atol=0)
        torch.testing.assert_close(adversary(end), end*0, rtol=0, atol=0)
        initial_features = adversary.features(points).detach().clone()
        first_hidden = trial.net[0].weight.detach().clone()
        initial_adversarial_value = float(core.weak_quotient(trial, adversary, points, weights))
        core.ascent_step(trial, adversary, points, weights, rate=.03)
        after_ascent = float(core.weak_quotient(trial, adversary, points, weights))
        self.assertGreater(after_ascent, initial_adversarial_value + 1e-10)
        self.assertGreater(float((adversary.features(points)-initial_features).abs().max()), 1e-10)
        torch.testing.assert_close(first_hidden, trial.net[0].weight, rtol=0, atol=0)
        frozen_direction = {key: param.detach().clone() for key, param in adversary.state_dict().items()}
        core.descent_step(trial, adversary, points, weights, iterations=3)
        self.assertLess(float(core.weak_quotient(trial, adversary, points, weights)), after_ascent-1e-9)
        self.assertGreater(float((trial.net[0].weight-first_hidden).abs().max()), 1e-10)
        for key, old in frozen_direction.items():
            torch.testing.assert_close(adversary.state_dict()[key], old, rtol=0, atol=0)

    def test_independent_reference_matches_errors_of_lift(self):
        metrics = self.api('metrics')
        lift = lambda xx: xx
        direction = lambda xx: xx*(1-xx)
        report = metrics.evaluate_pair(lift, direction, train_points=32, eval_points=97, fd_cells=256)
        self.assertAlmostEqual(report['l2_abs'], 1/math.sqrt(2), delta=1e-8)
        self.assertAlmostEqual(report['h1_semi_abs'], math.pi/math.sqrt(2), delta=1e-8)
        self.assertAlmostEqual(report['weak_probe_l2'], math.pi/math.sqrt(2), delta=1e-8)
        self.assertAlmostEqual(report['fd_l2_abs'], 1/math.sqrt(2), delta=3e-5)
        self.assertAlmostEqual(report['wan_eval'], 48/math.pi**2, delta=1e-8)
        self.assertLess(report['quadrature_gap'], 1e-8)
        self.assertEqual(report['boundary_max'], 0.)

    def test_coarse_finite_difference_reference_fails_scientific_acceptance(self):
        metrics, training = self.api('metrics'), self.api('training')
        exact = lambda xx: xx+torch.sin(math.pi*xx)
        test = lambda xx: xx*(1-xx)
        coarse = metrics.evaluate_pair(exact, test, train_points=32, eval_points=97,
                                       fd_cells=4)
        self.assertGreater(coarse['fd_reference_l2_abs'], 1e-3)

        # Hold every existing acceptance dimension at an ideal value so this
        # negative case can fail only if the reference's own accuracy is gated.
        otherwise_passing = dict(l2_rel=0., h1_semi_rel=0., boundary_max=0.,
                                 fd_l2_rel=0., quadrature_gap=0.,
                                 fd_reference_l2_abs=coarse['fd_reference_l2_abs'])
        checks = training.scientific_acceptance(otherwise_passing)
        self.assertFalse(all(checks.values()), checks)

    def test_optimizer_never_requests_exact_reference_labels(self):
        core, training = self.api('core'), self.api('training')
        from neuralpde_ch02.problems import Poisson
        trial, adversary = training.make_pair(self.small())
        points, weights = rule(32)
        with patch.object(Poisson, 'exact', side_effect=AssertionError('supervised label')), \
             patch.object(Poisson, 'gradient', side_effect=AssertionError('reference flux')):
            core.ascent_step(trial, adversary, points, weights, rate=.02)
            core.descent_step(trial, adversary, points, weights, iterations=2)

    def test_small_lifecycle_reloads_both_fields_and_rejects_artifact_tampering(self):
        training = self.api('training')
        config = self.small()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'run'
            initial_trial, initial_test = training.make_pair(config)
            expected = training.run_one(config, output)
            trial, adversary, loaded_config = training.load_run(output)
            self.assertEqual(loaded_config, config)
            points, _ = rule(16)
            self.assertGreater(float((initial_trial.net[0].weight-trial.net[0].weight).abs().max()), 1e-10)
            self.assertGreater(float((initial_test.features(points)-adversary.features(points)).abs().max()), 1e-10)
            history = json.loads((output/'history.json').read_text())
            self.assertEqual(len(history), config.rounds)
            for record in history:
                self.assertGreaterEqual(record['after_ascent']+1e-10, record['before_ascent'])
                self.assertLessEqual(record['after_descent'], record['after_ascent']+1e-9)
            for key in ('l2_rel', 'h1_semi_rel', 'wan_eval', 'fd_l2_abs', 'weak_probe_l2'):
                self.assertAlmostEqual(training.evaluate_run(output)[key], expected[key], delta=1e-12)
            with self.assertRaises((ValueError, FileExistsError)):
                training.run_one(config, output)
            for filename in ('model.pt', 'adversary.pt', 'config.json'):
                path = output/filename
                original = path.read_bytes()
                path.write_bytes(original+b' ')
                with self.subTest(filename=filename), self.assertRaises(ValueError):
                    training.load_run(output)
                path.write_bytes(original)
            stamp = output/'provenance.json'
            metadata = json.loads(stamp.read_text())
            source = metadata['source_sha256']
            self.assertTrue(source)
            source[next(iter(source))] = '0'*64
            stamp.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                training.load_run(output)

    def test_cli_train_and_fresh_process_evaluation(self):
        self.api('cli')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_file, output = root/'tiny.json', root/'trial'
            config_file.write_text(json.dumps(asdict(self.small())))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PAYLOAD), str(PAYLOAD/'src')]))
            prefix = [sys.executable, '-B', '-m', 'chapters.ch02_wan.cli']
            reports = []
            for action in (['train', '--config', str(config_file)], ['evaluate']):
                run = subprocess.run(prefix+action+['--output', str(output)], cwd=PAYLOAD, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
                # The tiny profile is an execution/reload contract, not a
                # scientific accuracy run.  Explicit evaluate still exposes
                # a failed scientific gate through its nonzero exit status.
                expected_code = 0 if action[0] == 'train' else 2
                self.assertEqual(run.returncode, expected_code, run.stdout)
                reports.append(json.loads(run.stdout.strip().splitlines()[-1]))
            self.assertAlmostEqual(reports[0]['l2_rel'], reports[1]['l2_rel'], delta=1e-12)
            self.assertIn('fd_l2_abs', reports[1])

    def test_cli_reports_failed_scientific_acceptance_with_nonzero_exit(self):
        cli = self.api('cli')
        report = {'scientific_pass': False,
                  'scientific_checks': {'l2': False, 'fd_reference': True}}
        output = StringIO()
        with patch.object(sys, 'argv', ['wan-cli', 'evaluate', '--output', 'unused-run']), \
             patch.object(cli, 'evaluate_run', return_value=report), \
             redirect_stdout(output):
            try:
                cli.main()
            except SystemExit as error:
                exit_code = error.code
            else:
                exit_code = 0

        lines = output.getvalue().strip().splitlines()
        self.assertTrue(lines, 'failed acceptance must still emit its JSON report')
        self.assertEqual(json.loads(lines[-1]), report)
        self.assertNotEqual(exit_code, 0, 'failed scientific acceptance must fail the CLI process')


if __name__ == '__main__':
    unittest.main()
