"""Independent math, optimizer, training and artifact regression checks."""

import importlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize


def component(case, name):
    path = f"{__package__}.{name}" if __package__ else f"chapters.ch05_sparse.{name}"
    try:
        return importlib.import_module(path)
    except ModuleNotFoundError as error:
        if error.name != path:
            raise
        case.fail(f"sparse-control {name} component is missing")


def dense_poisson(n):
    side = np.full(n - 2, -1.)
    return n ** 2 * (2 * np.eye(n - 1) + np.diag(side, 1) + np.diag(side, -1))


class SparseControlTests(unittest.TestCase):
    def test_physical_adjoint_threshold_and_asymmetric_bounds(self):
        problem = component(self, 'problem').Problem(alpha=.25, rho=.125, lower=-.5, upper=.75)
        points = np.array([-1., -.25, -.125, 0., .125, .1875, 1.])
        np.testing.assert_allclose(problem.control(points), [.75, .5, 0., 0., 0., -.25, -.5])

    def test_problem_accepts_a_valid_one_sided_box(self):
        """The Chapter 5 box definition only requires lower <= upper.

        The scalar L1/box proximal map is valid for a one-sided actuator too;
        the problem wrapper should not impose an extra sign-crossing contract.
        """
        problem = component(self, 'problem').Problem(alpha=.25, rho=.125,
                                                      lower=0., upper=.75)
        values = problem.control(np.array([-1., 0., 1.]))
        np.testing.assert_allclose(values, [.75, 0., 0.])

    def test_one_sided_assessment_uses_a_feasible_baseline_without_fake_normalization(self):
        pipeline = component(self, 'workflow')
        for lower, upper in ((100., 101.), (-101., -100.)):
            with self.subTest(lower=lower, upper=upper):
                problem = component(self, 'problem').Problem(lower=lower, upper=upper)
                config = pipeline.Config(train_n=8, eval_n=(12,), iterations=1, width=4,
                                         problem=problem)
                model = pipeline.build_model(config, device='cpu')
                metrics, fields = pipeline._grid_assessment(model, config, 12)
                grid = component(self, 'reference').Grid(12, problem)
                baseline = np.clip(np.zeros(11), lower, upper)
                self.assertAlmostEqual(metrics['feasible_baseline_objective'], grid.cost(baseline), places=12)
                self.assertIsNone(metrics['feasible_zero_objective'])
                self.assertIsNone(metrics['reference_improvement_over_zero'])
                self.assertIsNone(metrics['normalized_excess_cost'])
                self.assertEqual(metrics['objective_normalization_status'],
                                 'undefined_zero_reference_improvement')
                self.assertFalse(metrics['gates']['objective_normalization_defined'])
                self.assertFalse(metrics['passed'])
                self.assertLessEqual(abs(metrics['reference_improvement_over_baseline']),
                                     metrics['objective_normalization_roundoff_tolerance'])
                np.testing.assert_allclose(fields['n12_reference_control'], baseline, rtol=0, atol=1e-11)
                # Undefined ratios are JSON null, never NaN/Inf or a tiny floor.
                json.dumps(metrics, allow_nan=False)

    def test_zero_width_box_reports_absolute_error_and_undefined_relative_control(self):
        pipeline = component(self, 'workflow')
        problem = component(self, 'problem').Problem(lower=0., upper=0.)
        config = pipeline.Config(train_n=8, eval_n=(12,), iterations=1, width=4,
                                 problem=problem)
        model = pipeline.build_model(config, device='cpu')
        metrics, _ = pipeline._grid_assessment(model, config, 12)
        self.assertEqual(metrics['control_error_l2'], 0.)
        self.assertIsNone(metrics['relative_control_l2'])
        self.assertIsNone(metrics['normalized_excess_cost'])
        self.assertFalse(metrics['gates']['reference_control_nonzero'])
        self.assertFalse(metrics['gates']['relative_control_l2'])
        self.assertFalse(metrics['passed'])
        json.dumps(metrics, allow_nan=False)

    def test_default_objective_normalization_keeps_the_original_arithmetic(self):
        pipeline = component(self, 'workflow')
        config = pipeline.Config(train_n=8, eval_n=(12,), iterations=1, width=4)
        model = pipeline.build_model(config, device='cpu')
        metrics, fields = pipeline._grid_assessment(model, config, 12)
        grid = component(self, 'reference').Grid(12, config.problem)
        truth = grid.reference()
        zero_cost = grid.cost(np.zeros(11))
        expected = (grid.cost(fields['n12_control']) - truth['cost']) / (zero_cost - truth['cost'])
        self.assertEqual(metrics['feasible_zero_objective'], zero_cost)
        self.assertEqual(metrics['reference_improvement_over_zero'], zero_cost - truth['cost'])
        self.assertEqual(metrics['normalized_excess_cost'], expected)
        self.assertEqual(metrics['objective_normalization_status'], 'defined')
        self.assertTrue(metrics['gates']['objective_normalization_defined'])

    def test_worse_than_feasible_baseline_reference_is_rejected(self):
        pipeline = component(self, 'workflow')
        grid = component(self, 'reference').Grid(12)
        control = np.zeros(11)
        with self.assertRaisesRegex(ValueError, 'worse than the feasible'):
            pipeline._objective_gap_metrics(grid, control, grid.cost(control) + 1.)

    def test_nonzero_source_mass_and_adjoint_directional_derivative(self):
        ref = component(self, 'reference')
        problem = component(self, 'problem').Problem()
        n = 19
        grid = ref.Grid(n, problem)
        matrix = dense_poisson(n)
        points = np.arange(1, n) / n
        source, target = problem.data(points)
        self.assertGreater(np.linalg.norm(source), .1)
        control = .2 + .04 * np.cos(3 * np.pi * points)
        direction = .2 + np.sin(2 * np.pi * points)

        def independent_cost(value):
            state = np.linalg.solve(matrix, value + source)
            return (np.sum((state - target) ** 2 + problem.alpha * value ** 2) / 2
                    + problem.rho * np.sum(np.abs(value))) / n

        state, adjoint = grid.recover(control)
        np.testing.assert_allclose(matrix @ state, control + source, atol=2e-12)
        np.testing.assert_allclose(matrix.T @ adjoint, state - target, atol=2e-12)
        self.assertAlmostEqual(grid.cost(control), independent_cost(control), places=13)
        epsilon = 1e-5
        slope = (independent_cost(control + epsilon * direction)
                 - independent_cost(control - epsilon * direction)) / (2 * epsilon)
        self.assertAlmostEqual(slope, direction @ (adjoint + problem.alpha * control
                                                   + problem.rho * np.sign(control)) / n, places=9)

    def test_classical_control_against_independent_split_qp(self):
        ref = component(self, 'reference')
        problem = component(self, 'problem').Problem()
        n = 28
        grid = ref.Grid(n, problem)
        source, target = problem.data(np.arange(1, n) / n)
        inverse = np.linalg.inv(dense_poisson(n))

        def value_gradient(split):
            positive, negative = np.split(split, 2)
            control = positive - negative
            error = inverse @ (control + source) - target
            value = (error @ error + problem.alpha * (control @ control)) / 2 + problem.rho * sum(split)
            derivative = inverse.T @ error + problem.alpha * control
            return value, np.r_[derivative + problem.rho, -derivative + problem.rho]

        qp = minimize(value_gradient, np.zeros(2 * (n - 1)), jac=True, method='L-BFGS-B',
                      bounds=[(0, problem.upper)] * (n - 1) + [(0, -problem.lower)] * (n - 1),
                      options={'ftol': 1e-15, 'gtol': 1e-11, 'maxiter': 1000})
        self.assertTrue(qp.success, qp.message)
        expected = qp.x[:n - 1] - qp.x[n - 1:]
        result = grid.reference()
        np.testing.assert_allclose(result['control'], expected, atol=4e-6)
        self.assertLess(result['proximal_residual_l2'], 1e-9)
        self.assertGreater(np.count_nonzero(abs(expected) < 1e-7), 1)
        self.assertTrue(np.any(expected < problem.lower + 1e-7))
        self.assertTrue(np.any(expected > problem.upper - 1e-7))

    def test_reload_independent_evaluation_and_tamper(self):
        pipeline = component(self, 'workflow')
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'artifact'
            config = pipeline.Config(seed=11, train_n=32, eval_n=(48, 64), iterations=95)
            report = pipeline.train(path, config)
            self.assertEqual(report, pipeline.verify(path))
            self.assertLess(report['training']['final_loss'], report['training']['initial_loss'] * .02)
            model, loaded = pipeline.load(path)
            original = pipeline.build_model(loaded)
            change = torch.linalg.vector_norm(model.hidden.weight - original.hidden.weight)
            self.assertGreater(float(change.detach()), 1e-5)
            grid = component(self, 'reference').Grid(64, loaded.problem)
            coords = torch.tensor(grid.x, dtype=torch.float64)
            with torch.no_grad():
                scaled = model(coords).numpy()
            control = np.clip(np.sign(-scaled) * np.maximum(abs(scaled) - loaded.problem.rho / loaded.problem.alpha, 0),
                              loaded.problem.lower, loaded.problem.upper)
            matrix = dense_poisson(64)
            source, target = loaded.problem.data(grid.x)
            state = np.linalg.solve(matrix, source + control)
            adjoint = np.linalg.solve(matrix.T, state - target)
            true_prox = np.clip(np.sign(-adjoint) * np.maximum(abs(adjoint) - loaded.problem.rho, 0)
                                / loaded.problem.alpha, loaded.problem.lower, loaded.problem.upper)
            metric = report['grids'][-1]
            self.assertAlmostEqual(metric['proximal_residual_l2'], np.linalg.norm(control - true_prox) / 8, places=10)
            self.assertAlmostEqual(metric['zero_fraction'], np.mean(control == 0), places=12)
            self.assertEqual(metric['n'], 64)
            for filename in ('report.json', 'config.json', 'model.pt'):
                member = path / filename
                saved = member.read_bytes()
                member.write_bytes(saved + b' ')
                with self.assertRaises(ValueError, msg=filename):
                    pipeline.verify(path)
                member.write_bytes(saved)
            manifest_path = path / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            self.assertTrue(manifest['sources'])
            key = next(iter(manifest['sources']))
            manifest['sources'][key] = '0' * 64
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                pipeline.verify(path)

    def test_study_binds_acceptance_to_frozen_scientific_configuration(self):
        pipeline = component(self, 'workflow')
        self.assertEqual(tuple(pipeline.STUDY_SEEDS), (11, 29, 47))
        default = pipeline.Config()
        self.assertEqual(default.train_n, 64)
        self.assertEqual(default.eval_n, (96, 192))

        seen = []

        def stub_train(output, config):
            output = Path(output)
            output.mkdir(parents=True)
            (output / 'manifest.json').write_text('{}', encoding='utf-8')
            seen.append(config)
            return {'passed': True, 'training': {}, 'grids': []}

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(pipeline, 'train', side_effect=stub_train):
                frozen = pipeline.study(Path(tmp) / 'frozen', default)
            self.assertEqual([item.seed for item in seen], [11, 29, 47])
            self.assertTrue(all(item.train_n == 64 and item.eval_n == (96, 192) for item in seen))
            self.assertTrue(frozen.get('acceptance_passed', frozen.get('passed', False)))

            custom_config = pipeline.Config(train_n=32, eval_n=(48, 64), iterations=95)
            seen.clear()
            with patch.object(pipeline, 'train', side_effect=stub_train) as training:
                try:
                    custom = pipeline.study(Path(tmp) / 'custom', custom_config)
                except ValueError:
                    # The strict policy may reject a non-frozen study before training.
                    self.assertEqual(training.call_count, 0)
                else:
                    # Or run a clearly marked exploratory study without claiming
                    # that its custom mesh/budget met the frozen scientific gate.
                    self.assertEqual(custom.get('study_kind'), 'custom')
                    self.assertFalse(custom.get('acceptance_passed', False))

    def test_cuda_training_and_inference_reload_device_contract(self):
        pipeline = component(self, 'workflow')
        import torch

        self.assertIn('device', inspect.signature(pipeline.train).parameters)
        self.assertIn('device', inspect.signature(pipeline.load).parameters)
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable; required-CUDA gate must run on the designated GPU host')

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cuda-run'
            config = pipeline.Config(seed=11, train_n=16, eval_n=(24, 32), iterations=8, width=8)
            report = pipeline.train(path, config, device='cuda')
            self.assertEqual(report['training']['device'], 'cuda')
            verified = pipeline.verify(path, device='cuda')
            self.assertEqual(verified['config'], report['config'])
            self.assertEqual(verified['passed'], report['passed'])
            model, restored = pipeline.load(path, device='cuda')
            self.assertEqual(restored, config)
            self.assertEqual(next(model.parameters()).device.type, 'cuda')
            coords = torch.linspace(0, 1, 9, dtype=torch.float64, device='cuda')
            with torch.no_grad():
                prediction = model(coords)
            self.assertEqual(prediction.device.type, 'cuda')
            self.assertTrue(bool(torch.isfinite(prediction).all()))
