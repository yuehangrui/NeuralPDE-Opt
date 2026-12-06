import ast
import dataclasses
import importlib
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def solver():
    name = "chapters.ch02_structured.solver"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        raise AssertionError("missing structured PDE solver: XPINN, multiscale, mixed and data") from exc


def points(values):
    return torch.tensor(values, dtype=torch.float64).reshape(-1, 1).requires_grad_()


class StructuredTests(unittest.TestCase):
    def assert_scalar_close(self, actual, expected):
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-12),
            f"{actual!r} != {expected!r} within rtol=1e-6, atol=1e-12",
        )

    def assert_sequence_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for index, (got, want) in enumerate(zip(actual, expected)):
            self.assertTrue(
                math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-12),
                f"element {index}: {got!r} != {want!r} within rtol=1e-6, atol=1e-12",
            )

    def check_physical_traces(self, location):
        api = solver()
        left = lambda coord: coord**2 + 2*coord
        right = lambda coord: 3*coord**2 - coord + 1
        state, conormal, residual = api.interface_jumps(left, right, points([location]))
        self.assert_scalar_close(state.item(), -2*location**2 + 3*location - 1)
        self.assert_scalar_close(conormal.item(), (1+location)*(3-4*location))
        self.assert_scalar_close(residual.item(), 1+8*location)

    def test_physical_traces_at_interface_029(self):
        self.check_physical_traces(0.29)

    def test_physical_traces_at_interface_071(self):
        self.check_physical_traces(0.71)

    def test_mixed_system_uses_physical_flux_and_first_derivatives(self):
        api = solver()
        coord = points([0.2, 0.6])
        state = coord**3
        flux = -3*coord**2*(1+coord)
        forcing = -6*coord-9*coord**2
        constitutive, balance = api.mixed_residual(state, flux, coord, forcing)
        self.assertLess(constitutive.abs().max().item(), 1e-12)
        self.assertLess(balance.abs().max().item(), 1e-12)
        shifted, unbalanced = api.mixed_residual(state, flux+2*coord, coord, forcing)
        torch.testing.assert_close(shifted, 2*coord)
        torch.testing.assert_close(unbalanced, torch.full_like(coord, 2))

    def test_fourier_coordinates_keep_physical_derivative_scales(self):
        api = solver()
        coord = points([0.0, 0.041])
        features = api.fourier_features(coord, (1, 6))
        sixth_sine = features[:, 1:2]
        first = torch.autograd.grad(sixth_sine.sum(), coord, create_graph=True)[0]
        second = torch.autograd.grad(first.sum(), coord)[0]
        torch.testing.assert_close(first, 12*math.pi*torch.cos(12*math.pi*coord))
        torch.testing.assert_close(second, -(12*math.pi)**2*torch.sin(12*math.pi*coord))

    def test_multiscale_fourier_map_is_consumed_by_trainable_network_layer(self):
        api = solver()
        config = api.Config(mode="multiscale", width=8, depth=1)
        model = api.build_model(config)
        coord = points([0.031, 0.173, 0.419, 0.827])
        expected = api.fourier_features(coord, (1, 2, 4, 6))
        first_layer = model.net.hidden[0]
        self.assertIsInstance(first_layer, torch.nn.Linear)
        self.assertTrue(any(parameter.requires_grad for parameter in first_layer.parameters()))
        received = []
        handle = first_layer.register_forward_pre_hook(
            lambda _module, args: received.append(args[0].detach().clone())
        )
        try:
            model(coord)
        finally:
            handle.remove()
        self.assertEqual(len(received), 1)
        self.assertEqual(
            tuple(received[0].shape), tuple(expected.shape),
            "the first trainable layer must receive the prescribed Fourier feature map",
        )
        torch.testing.assert_close(received[0], expected)

    def test_sixth_mode_metric_uses_the_predicted_field(self):
        api = solver()

        class PrescribedField(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mode = "multiscale"
                self.net = torch.nn.Module()
                # Deliberately disagree with the field's sixth-mode amplitude.
                self.net.coefficients = torch.nn.Parameter(torch.tensor([9.0], dtype=torch.float64))

            def forward(self, coord):
                return 0.23*torch.sin(12*math.pi*coord)

        model = PrescribedField()
        self.assert_scalar_close(api._sixth_amplitude(model), 0.23)

    def test_torch_load_calls_are_restricted_to_weights_only(self):
        api = solver()
        source = Path(api.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        torch_modules = {"torch"}
        torch_load_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch":
                        torch_modules.add(alias.asname or "torch")
            elif isinstance(node, ast.ImportFrom) and node.module == "torch":
                for alias in node.names:
                    if alias.name == "load":
                        torch_load_names.add(alias.asname or "load")

        calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            is_torch_load = (
                isinstance(function, ast.Attribute)
                and function.attr == "load"
                and isinstance(function.value, ast.Name)
                and function.value.id in torch_modules
            ) or (isinstance(function, ast.Name) and function.id in torch_load_names)
            if is_torch_load:
                calls.append(node)

        unsafe = []
        for call in calls:
            weights_only = next((kw.value for kw in call.keywords if kw.arg == "weights_only"), None)
            if not isinstance(weights_only, ast.Constant) or weights_only.value is not True:
                unsafe.append(f"line {call.lineno}")
        self.assertFalse(
            unsafe,
            "all torch.load calls must use restricted weights_only=True loading; "
            "store plain metadata in a non-pickle format instead: " + ", ".join(unsafe),
        )

    def test_observation_misfit_has_no_heldout_dependency(self):
        api = solver()
        config = api.Config(mode="data", seed=4)
        train, heldout = api.observations(config)
        train_again, heldout_again = api.observations(config)
        self.assertEqual(len(train[0]), 16)
        self.assertEqual(len(heldout[0]), 12)
        self.assertTrue(set(train[0].flatten().tolist()).isdisjoint(heldout[0].flatten().tolist()))
        for old, new in zip((*train, *heldout), (*train_again, *heldout_again)):
            self.assertTrue(torch.equal(old, new))
        coord, noisy = train
        clean = coord*(1-coord)*(1+0.4*coord) + 0.18*torch.sin(2*math.pi*coord)
        self.assertGreater((noisy-clean).abs().max().item(), 0.001)
        model = api.build_model(config)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        interior = api.collocation(config)
        parts = api.loss_terms(model, config, interior, train)
        self.assert_scalar_close(parts['data'].item(), noisy.square().mean().item())
        heldout[1].add_(100)
        again = api.loss_terms(model, config, interior, train)
        self.assertTrue(all(torch.equal(parts[key], again[key]) for key in parts))
        shifted = api.loss_terms(model, config, interior, (coord, noisy+1))
        self.assert_scalar_close(shifted['data'].item(), (noisy+1).square().mean().item())
        self.assertNotEqual(shifted['total'].item(), parts['total'].item())

    def test_fixed_seed_observation_splits_are_disjoint_and_both_cover_domain(self):
        api = solver()
        for seed in (0, 2, 5):
            config = api.Config(mode="data", seed=seed)
            train, heldout = api.observations(config)
            train_again, heldout_again = api.observations(config)
            self.assertTrue(torch.equal(train[0], train_again[0]))
            self.assertTrue(torch.equal(train[1], train_again[1]))
            self.assertTrue(torch.equal(heldout[0], heldout_again[0]))
            self.assertTrue(torch.equal(heldout[1], heldout_again[1]))
            self.assertEqual(len(train[0]), 16)
            self.assertEqual(len(heldout[0]), 12)
            train_points = set(train[0].flatten().tolist())
            heldout_points = set(heldout[0].flatten().tolist())
            self.assertTrue(train_points.isdisjoint(heldout_points))
            for name, subset in (("training", train[0]), ("holdout", heldout[0])):
                self.assertLess(subset.min().item(), 0.35, f"{name} split lacks left-domain coverage")
                self.assertGreater(subset.max().item(), 0.65, f"{name} split lacks right-domain coverage")

    def test_mixed_residual_rms_scales_constitutive_and_balance_separately(self):
        api = solver()

        class KnownMixedResidual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mode = "mixed"
                self.anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

            def forward(self, coord):
                state = torch.zeros_like(coord) + 0*self.anchor
                flux = 0.7 + 1.3*coord + 0*self.anchor
                return torch.cat((state, flux), dim=1)

        model = KnownMixedResidual()
        coord = torch.linspace(0.03, 0.97, 47, dtype=torch.float64)
        x = coord.reshape(-1, 1).requires_grad_()
        source = api.forcing(x, "data")
        values = model(x)
        constitutive, balance = api.mixed_residual(values[:, :1], values[:, 1:2], x, source)
        flux_scale = torch.sqrt(api.exact_flux(x, "data").square().mean())
        balance_scale = torch.sqrt(source.square().mean())
        expected = torch.sqrt(0.5*((constitutive.square().mean()/flux_scale.square()) +
                                   (balance.square().mean()/balance_scale.square())))
        actual = api._residual_rms(model, coord)
        self.assert_scalar_close(actual, expected.item())

    def check_training_lifecycle(self, mode):
        api = solver()
        config = api.Config(mode=mode, seed=1, width=10, n_train=64, adam_steps=5,
                            lbfgs_steps=0, n_eval=129)
        initial = api.build_model(config)
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)/'run'
            report = api.train(config, run_dir)
            loaded, recovered = api.load_run(run_dir)
            self.assertEqual(config, recovered)
            branches = ['left', 'right'] if mode == 'xpinn' else ['net']
            for branch in branches:
                keys = [key for key, _ in initial.named_parameters() if key.startswith(branch+'.')]
                self.assertTrue(keys)
                self.assertFalse(torch.equal(initial.state_dict()[keys[0]], loaded.state_dict()[keys[0]]))
            coords = points([0.19, 0.43, 0.89])
            predicted = loaded(coords)[:, 0]
            self.assert_sequence_close(predicted.tolist(), report['probe_state'])
            self.assert_sequence_close(api.evaluate_run(run_dir)['probe_state'], report['probe_state'])
            with self.assertRaises((ValueError, FileExistsError)):
                api.train(dataclasses.replace(config, seed=2), run_dir)
            original = (run_dir/'config.json').read_bytes()
            (run_dir/'config.json').write_bytes(original + b' ')
            with self.assertRaises(ValueError):
                api.load_run(run_dir)
            (run_dir/'config.json').write_bytes(original)
            path = run_dir/'model.pt'
            path.write_bytes(path.read_bytes()[:-7])
            with self.assertRaises(ValueError):
                api.evaluate_run(run_dir)

    def test_xpinn_training_reloads_and_detects_artifact_damage(self):
        self.check_training_lifecycle('xpinn')

    def test_multiscale_training_reloads_and_detects_artifact_damage(self):
        self.check_training_lifecycle('multiscale')

    def test_mixed_training_reloads_and_detects_artifact_damage(self):
        self.check_training_lifecycle('mixed')

    def test_data_training_reloads_and_detects_artifact_damage(self):
        self.check_training_lifecycle('data')

    def test_independent_fd_converges_at_second_order(self):
        api = solver()
        import numpy as np

        errors = []
        for size in (65, 129):
            coord, reference = api.fd_reference('multiscale', size)
            truth = (coord*(1-coord)*(1+.4*coord) + .18*np.sin(2*np.pi*coord)
                     + .08*np.sin(12*np.pi*coord))
            errors.append(np.max(np.abs(reference-truth)))
        self.assertGreater(errors[0], 0)
        self.assertGreater(errors[0]/errors[1], 3.8)
        self.assertLess(errors[0]/errors[1], 4.3)


if __name__ == '__main__':
    unittest.main()
