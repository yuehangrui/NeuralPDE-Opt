"""Derivative, reference-integration and effective-inventory repair checks."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from neuralpde_ch02.models import CoordinateMLP, gradient, laplacian
from neuralpde_ch02.obstacle_problems import ObstaclePoisson
from neuralpde_ch02 import obstacle_cli as cli


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    'obstacle_contract_repair_audit', ROOT/'experiments/ch02_obstacle_v1/audit.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def small_config():
    return dict(
        name='obstacle-contract-repair', seeds=[0], taus=[.003, .01, .03],
        adam_steps=2, lbfgs_steps=2, lbfgs_block=1, log_every=1,
        learning_rate=.001, quadrature_order=3, validation_order=4,
        problems={
            '1': dict(width=4, depth=1, train_n=4, validation_n=9),
            '2': dict(width=4, depth=1, train_n=4, validation_n=9),
        },
        fem_levels={'1': [4, 8, 16], '2': [4, 8, 16]},
        acceptance={
            'l2_rel': .03, 'h1_semi_rel': .15, 'obstacle_violation_relative_max': .05,
            'dual_violation_l2': .15, 'complementarity_relative_l2': .05,
            'projected_residual_l2_tau_0.1': .1, 'boundary_max': 1e-12,
            'quadrature_refinement_abs_change_l2_rel': .002,
            'quadrature_refinement_abs_change_h1_semi_rel': .01,
            'quadrature_refinement_abs_change_projected_residual_l2_tau_0.1': .01,
        },
    )


class DerivativeRepairTests(unittest.TestCase):
    def test_affine_and_constant_derivatives_keep_parameter_gradients(self):
        detached_x = torch.tensor([[.2], [.4]], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            gradient(torch.sin(detached_x), detached_x)
        for dim in (1, 2):
            x = torch.linspace(.1, .9, 7*dim, dtype=torch.float64).reshape(7, dim).requires_grad_(True)
            a = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
            b = torch.nn.Parameter(torch.tensor(3., dtype=torch.float64))
            y = a*x.sum(dim=1, keepdim=True)+b
            first = gradient(y, x)
            second = laplacian(y, x)
            self.assertTrue(torch.equal(first, a.expand_as(x)))
            self.assertTrue(torch.equal(second, torch.zeros_like(y)))
            (first.sum()+second.sum()).backward()
            self.assertEqual(float(a.grad), 7*dim)
            self.assertIsNotNone(b.grad)
            self.assertEqual(float(b.grad), 0.)

            constant = torch.nn.Parameter(torch.tensor(4., dtype=torch.float64))
            x = x.detach().requires_grad_(True)
            y = constant.expand(7, 1)
            first, second = gradient(y, x), laplacian(y, x)
            self.assertTrue(torch.equal(first, torch.zeros_like(x)))
            self.assertTrue(torch.equal(second, torch.zeros_like(y)))
            (first.sum()+second.sum()).backward()
            self.assertIsNotNone(constant.grad)
            self.assertEqual(float(constant.grad), 0.)

            x = x.detach().requires_grad_(True)
            second = laplacian(torch.full((7, 1), 2., dtype=torch.float64), x)
            second.sum().backward()
            self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_nonlinear_values_gradients_and_short_trajectory_are_exactly_unchanged(self):
        def old_gradient(y, x):
            return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]

        def old_laplacian(y, x):
            first = old_gradient(y, x)
            return sum(torch.autograd.grad(first[:, i:i+1], x, torch.ones_like(first[:, i:i+1]),
                                           create_graph=True, retain_graph=True)[0][:, i:i+1]
                       for i in range(x.shape[1]))

        for dim in (1, 2):
            torch.manual_seed(321)
            original = CoordinateMLP(ObstaclePoisson(dim), 5, 2).double()
            repaired = copy.deepcopy(original)
            optimizers = [torch.optim.Adam(model.parameters(), lr=.002)
                          for model in (original, repaired)]
            points = torch.linspace(.08, .92, 19*dim, dtype=torch.float64).reshape(19, dim)
            for _ in range(3):
                losses = []
                for model, optimizer, first, second in zip(
                        (original, repaired), optimizers,
                        (old_gradient, gradient), (old_laplacian, laplacian)):
                    x = points.clone().requires_grad_(True)
                    optimizer.zero_grad(set_to_none=True)
                    y = model(x)
                    loss = ((-second(y, x)+1)**2).sum()+.2*(first(y, x)**2).sum()
                    loss.backward()
                    losses.append(loss.detach())
                self.assertTrue(torch.equal(*losses))
                for left, right in zip(original.parameters(), repaired.parameters()):
                    self.assertTrue(torch.equal(left.grad, right.grad))
                for optimizer in optimizers:
                    optimizer.step()
                for left, right in zip(original.parameters(), repaired.parameters()):
                    self.assertTrue(torch.equal(left, right))


class ObstacleContractRepairTests(unittest.TestCase):
    def invoke(self, config, output, *overrides):
        config_path = output.parent/'config.json'
        config_path.write_text(json.dumps(config), encoding='utf-8')
        arguments = ['obstacle', '--config', str(config_path), '--output', str(output),
                     '--device', 'cpu', *overrides]
        with patch.object(sys, 'argv', arguments), contextlib.redirect_stdout(io.StringIO()):
            cli.main()

    @staticmethod
    def snapshot(root):
        return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.rglob('*') if path.is_file()}

    def test_invalid_reference_plan_is_rejected_before_any_solve_or_write(self):
        for levels in ([4, 8], [4, 6, 16], [4, 8, 8], [4, 8, 16.0], [4, 8, True]):
            with self.subTest(levels=levels), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                config = {'fem_levels': {'1': [4, 8, 16], '2': levels}}
                output = root/'must-not-exist'
                with patch.object(cli, 'solve_obstacle', side_effect=AssertionError('FEM solve started')):
                    with self.assertRaises(ValueError):
                        cli.prepare_references(config, output)
                self.assertFalse(output.exists())
                with self.assertRaises(ValueError):
                    audit._verify_reference(output, config, 2)

    def test_real_cli_overrides_audit_status_and_inventory_are_coherent(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'overrides'
            self.invoke(config, output, '--dims', '1', '--seeds', '7', '--taus', '.1')
            experiment = json.loads((output/'EXPERIMENT.json').read_text())
            selection = dict(dims=[1], seeds=[7], taus=[.1])
            self.assertEqual(experiment['config'], config)
            self.assertEqual(experiment['selection'], selection)
            self.assertEqual(json.loads((output/'RUN_STATUS.json').read_text()), dict(completed=True, **selection))
            checked = audit.audit_experiment(output)
            self.assertEqual(checked['expected_runs'], 1)
            self.assertEqual(checked['selection'], selection)
            self.assertTrue(checked['runs'][0]['reload_ok'])
            self.assertTrue(checked['runs'][0]['checkpoint_matches_portable'])
            # Two steps need not meet scientific accuracy gates.
            self.assertEqual((checked['runs'][0]['dim'], checked['runs'][0]['seed'], checked['runs'][0]['tau']), (1, 7, .1))

            before = self.snapshot(output)
            with self.assertRaisesRegex(ValueError, 'selection'):
                self.invoke(config, output, '--dims', '1', '--seeds', '8', '--taus', '.1')
            self.assertEqual(self.snapshot(output), before)
            with self.assertRaisesRegex(ValueError, 'dimensions'):
                audit.audit_experiment(output, dims=[1, 2])

            with patch.object(cli, 'environment', return_value={'changed_runtime': True}):
                with self.assertRaisesRegex(ValueError, 'runtime/device'):
                    self.invoke(config, output, '--dims', '1', '--seeds', '7', '--taus', '.1')
            self.assertEqual(self.snapshot(output), before)
            original_identity = (output/'EXPERIMENT.json').read_bytes()
            original_environment = (output/'environment.json').read_bytes()
            self.invoke(config, output, '--dims', '1', '--seeds', '7', '--taus', '.1')
            self.assertEqual((output/'EXPERIMENT.json').read_bytes(), original_identity)
            self.assertEqual((output/'environment.json').read_bytes(), original_environment)

            status = output/'RUN_STATUS.json'
            original_status = status.read_bytes()
            status.write_text(json.dumps(dict(completed=True, dims=[1], seeds=[8], taus=[.1])))
            with self.assertRaisesRegex(ValueError, 'status'):
                audit.audit_experiment(output)
            status.write_bytes(original_status)

            (output/'.running.lock').write_text('123')
            with self.assertRaisesRegex(ValueError, 'locked'):
                audit.audit_experiment(output)
            (output/'.running.lock').unlink()

            extra = output/'obstacle1d_tau0.2_seed7'
            extra.mkdir()
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                audit.audit_experiment(output)
            extra.rmdir()
            run = output/'obstacle1d_tau0.1_seed7'
            run.rename(output/'held-back')
            with self.assertRaisesRegex(ValueError, 'missing'):
                audit.audit_experiment(output)
            (output/'held-back').rename(run)

            legacy_identity = dict(experiment)
            legacy_identity.pop('selection')
            (output/'EXPERIMENT.json').write_text(json.dumps(legacy_identity))
            before = self.snapshot(output)
            with self.assertRaisesRegex(ValueError, 'Legacy output'):
                self.invoke(config, output, '--dims', '1', '--seeds', '7', '--taus', '.1')
            self.assertEqual(self.snapshot(output), before)

    def test_legacy_tau_driver_identity_audits_all_three_runs_before_final_status(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'legacy'
            self.invoke(config, output, '--dims', '1')
            identity = json.loads((output/'EXPERIMENT.json').read_text())
            identity.pop('selection')
            (output/'EXPERIMENT.json').write_text(json.dumps(identity))
            (output/'RUN_STATUS.json').write_text(json.dumps(dict(completed=False, stage='independent_audit', pid=123)))
            checked = audit.audit_experiment(output, dims=[1])
            self.assertEqual(checked['expected_runs'], 3)
            self.assertEqual([row['tau'] for row in checked['runs']], [.003, .01, .03])
            self.assertTrue(all(row['reload_ok'] for row in checked['runs']))
            extra = output/'obstacle2d_tau0.01_seed0'
            extra.mkdir()
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                audit.audit_experiment(output, dims=[1])


if __name__ == '__main__':
    unittest.main()
