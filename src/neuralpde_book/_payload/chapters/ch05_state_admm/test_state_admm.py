"""Book Eq. (5.28) regression contracts; execute on the numerical server."""

from dataclasses import replace
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from chapters.ch05.reference import Grid
from chapters.ch05_delivery.reference import state_qp
from .problem import Problem, Config
from .algorithm import exact_inner, outer_step, solve
from .models import CoordinateState, NeuralInner, neural_objective
from .reference import reference as source_qp_reference
from .training import run, load, verify, evaluate


class StateADMMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_z_first_unscaled_multiplier_and_state_difference_dual(self):
        grid, problem, beta = Grid(8), Problem(), 2.0
        old_y = np.full((7, 7), 0.4)
        old_multiplier = np.full((7, 7), 0.1)

        def inner(z, multiplier):
            np.testing.assert_allclose(z, 0.2)
            np.testing.assert_allclose(multiplier, 0.1)
            y = np.full((7, 7), 0.3)
            return {
                "y": y, "u": grid.apply(y), "solver_kind": "test_inner",
                "inner_gradient_l2": 1.0, "inner_control_residual_l2": 1.0,
                "inner_converged": False,
            }

        result = outer_step(grid, problem, beta, old_y, old_multiplier, inner)
        np.testing.assert_allclose(result["z"], 0.2)
        np.testing.assert_allclose(result["multiplier"], 0.3)
        self.assertAlmostEqual(result["primal_l2"], 0.0875)
        self.assertAlmostEqual(result["dual_l2"], 0.175)

    def test_projection_multiplier_sign_on_mixed_unsaturated_fields(self):
        # A reversed or omitted multiplier can pass the all-saturated test above.
        grid, problem, beta = Grid(8), Problem(), 2.0
        old_y = np.full((7, 7), 0.1)
        old_multiplier = np.full((7, 7), 0.1)
        old_y[0, 0] = 0.4
        old_multiplier[0, 1] = -0.2
        old_y[1, 0] = -0.1
        old_y[1, 1], old_multiplier[1, 1] = 0.2, 0.0
        expected = np.full((7, 7), 0.15)
        expected[0, 0] = 0.2
        expected[0, 1] = 0.0
        expected[1, 0] = -0.05  # The upper-state constraint has no lower bound.
        expected[1, 1] = 0.2

        result = outer_step(
            grid, problem, beta, old_y, old_multiplier,
            lambda z, multiplier: exact_inner(grid, problem, z, multiplier, beta),
        )
        np.testing.assert_allclose(result["z"], expected, atol=1e-14, rtol=0)

    def test_exact_smooth_block_includes_nonzero_source_and_multiplier(self):
        grid = Grid(8)
        problem = Problem(source=0.3)
        z = np.full((7, 7), 0.1)
        multiplier = np.full((7, 7), -0.05)
        beta = 1.7
        result = exact_inner(grid, problem, z, multiplier, beta)
        f, yd = problem.fields(grid.points)
        y, u = result["y"], result["u"]
        np.testing.assert_allclose(u, grid.apply(y) - f, atol=1e-12)
        residual = y - yd + problem.alpha * grid.apply(u) + multiplier + beta * (y - z)
        self.assertLess(float(grid.norm(residual)), 1e-10)
        self.assertEqual(result["solver_kind"], "classical_exact")

    def test_exact_outer_converges_to_independent_state_qp(self):
        config = Config(inner="exact", grid=8, outer_steps=2000, tolerance=1e-9)
        result = solve(config)
        reference, _ = state_qp(8)
        grid = Grid(8)
        self.assertTrue(result["converged"])
        self.assertLess(grid.norm(result["fields"]["u"] - reference["u"]), 2e-6)
        self.assertLess(grid.norm(result["fields"]["y"] - reference["y"]), 2e-7)

    def test_nonzero_source_exact_outer_matches_independent_sparse_qp(self):
        # Omitting f from u=A*y-f or from the independent QP must change this result.
        config = Config(inner="exact", grid=8, source=0.3, outer_steps=3000, tolerance=1e-9)
        result = solve(config)
        truth, quality = source_qp_reference(config.problem(), config.grid)
        grid = Grid(config.grid)
        f, yd = config.problem().fields(grid.points)
        self.assertTrue(result["converged"], result["history"][-1])
        self.assertLess(grid.norm(result["fields"]["u"] - truth["u"]), 2e-6)
        self.assertLess(grid.norm(result["fields"]["y"] - truth["y"]), 2e-7)
        # Check the independent reference fields, not just its self-reported flags.
        self.assertLess(grid.norm(grid.apply(truth["y"]) - truth["u"] - f), 1e-10)
        self.assertLess(float(np.maximum(truth["y"] - config.cap, 0).max()), 1e-10)
        self.assertGreaterEqual(float(truth["mu"].min()), -5e-8)
        stationarity = truth["y"] - yd + config.alpha * grid.apply(truth["u"]) + truth["mu"]
        self.assertLess(grid.norm(stationarity), 5e-8)
        self.assertLess(float(np.abs(truth["mu"] * (truth["y"] - config.cap)).max()), 1e-8)
        fields = result["fields"]
        objective = 0.5 * grid.norm(fields["y"] - yd)**2 + 0.5 * config.alpha * grid.norm(fields["u"])**2
        self.assertLess(abs(float(objective) - quality["objective"]), 1e-8)

    def test_reference_fields_have_zero_relative_control_and_excess_cost(self):
        # A missing metric makes the book-level science gate fail even for the
        # independently solved optimum. No neural optimization is needed here.
        config = Config(grid=8, source=0.3)
        truth, _ = source_qp_reference(config.problem(), config.grid)
        fields = {"y": truth["y"], "u": truth["u"], "multiplier": truth["mu"]}
        metrics, _, _, _ = evaluate(config, fields)
        for key in ("control_relative_l2", "normalized_excess_cost"):
            self.assertIn(key, metrics, "book-level science gate needs " + key)
            self.assertTrue(np.isfinite(metrics[key]))
            self.assertLess(abs(metrics[key]), 1e-10)

    def test_relative_control_error_uses_independent_reference_norm(self):
        # This catches a constant/default diagnostic, an absolute norm, or a
        # denominator taken from the returned candidate instead of the QP.
        config = Config(grid=8, source=0.3)
        grid = Grid(config.grid)
        problem = config.problem()
        truth, _ = source_qp_reference(problem, config.grid)
        points = grid.points
        perturbation = 0.2 * np.sin(2 * np.pi * points[..., 0]) * np.sin(np.pi * points[..., 1])
        u = truth["u"] + perturbation
        forcing, _ = problem.fields(points)
        fields = {"y": grid.solve(u + forcing), "u": u, "multiplier": truth["mu"]}
        metrics, _, _, _ = evaluate(config, fields)
        expected = float(grid.norm(perturbation) / grid.norm(truth["u"]))
        self.assertIn("control_relative_l2", metrics)
        self.assertGreater(expected, 0.0)
        self.assertAlmostEqual(metrics["control_relative_l2"], expected, places=12)

    def test_feasible_zero_state_has_positive_normalized_excess_cost(self):
        # y=0, u=-f is PDE feasible and below the positive upper-state cap.
        # A zero placeholder or reversed objective-gap sign must not pass.
        # The exact nonzero normalization scale is intentionally not pinned
        # here: the original gate declared a limit, but omitted its denominator.
        config = Config(grid=8, source=0.3)
        grid = Grid(config.grid)
        forcing, target = config.problem().fields(grid.points)
        zeros = np.zeros_like(forcing)
        fields = {"y": zeros, "u": -forcing, "multiplier": zeros}
        metrics, reference_report, _, _ = evaluate(config, fields)
        independent_baseline_cost = float(0.5 * grid.norm(target) ** 2
                                          + 0.5 * config.alpha * grid.norm(forcing) ** 2)
        self.assertAlmostEqual(metrics["recovered_objective"], independent_baseline_cost, places=12)
        self.assertGreater(independent_baseline_cost, reference_report["objective"])
        self.assertIn("normalized_excess_cost", metrics)
        self.assertTrue(np.isfinite(metrics["normalized_excess_cost"]))
        self.assertGreater(metrics["normalized_excess_cost"], 0.0)

    def test_one_neural_inner_solve_changes_hidden_parameters(self):
        grid, problem = Grid(8), Problem()
        inner = NeuralInner(grid, problem, beta=1.0, width=8, depth=2, steps=12, seed=3)
        before = inner.net.net[0].weight.detach().clone()
        old = np.zeros((7, 7))
        result = outer_step(grid, problem, 1.0, old, old, inner)
        self.assertGreater(float((inner.net.net[0].weight - before).abs().sum()), 0.0)
        self.assertEqual(result["solver_kind"], "neural_coordinate_fd")
        np.testing.assert_allclose(result["multiplier"], result["y"] - result["z"], atol=1e-14)

    def test_neural_smooth_objective_gradient_matches_finite_difference(self):
        torch.manual_seed(4)
        net = CoordinateState(6, 1)
        grid, problem = Grid(8), Problem(source=0.15)
        z = np.full((7, 7), 0.1)
        multiplier = np.full((7, 7), 0.03)
        parameter = net.net[0].weight
        loss = neural_objective(net, grid, problem, z, multiplier, 1.7)
        derivative = float(torch.autograd.grad(loss, parameter)[0][0, 0])
        original = float(parameter[0, 0].detach())
        values = []
        for offset in (-1e-6, 1e-6):
            with torch.no_grad():
                parameter[0, 0] = original + offset
            values.append(float(neural_objective(net, grid, problem, z, multiplier, 1.7).detach()))
        with torch.no_grad():
            parameter[0, 0] = original
        self.assertAlmostEqual((values[1] - values[0]) / 2e-6, derivative, places=6)

    def test_short_neural_budget_does_not_claim_outer_convergence(self):
        result = solve(Config(inner="neural", grid=8, outer_steps=1, inner_steps=1, tolerance=1e-14))
        self.assertFalse(result["converged"])
        self.assertFalse(result["formal_convergence_claim"])
        self.assertEqual(result["solver_kind"], "neural_coordinate_fd")

    def test_invalid_configuration_rejected(self):
        base = Config()
        for key, values in {
            "alpha": (0.0, -1.0, float("inf"), float("nan")),
            "beta": (0.0, -1.0, float("inf"), float("nan")),
            "tolerance": (0.0, -1.0, float("inf"), float("nan")),
            "grid": (3, 8.0, True),
            "outer_steps": (0, -1, 1.5),
            "inner_steps": (0, -1, 1.5),
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    replace(base, **{key: value}).validate()

    def test_fresh_run_reload_and_raw_recovered_metrics(self):
        config = Config(inner="neural", grid=8, outer_steps=2, inner_steps=4, width=6, depth=1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            report = run(config, out)
            model, restored_config, checkpoint = load(out / "best.pt")
            self.assertEqual(restored_config, config)
            self.assertFalse(checkpoint["exact_resume_supported"])
            with np.load(out / "fields.npz", allow_pickle=False) as fields:
                grid = Grid(config.grid)
                x = torch.tensor(grid.points.reshape(-1, 2), dtype=torch.float64)
                with torch.no_grad():
                    raw = model(x).numpy().reshape(7, 7)
                np.testing.assert_allclose(raw, fields["y"], atol=1e-13, rtol=1e-13)
                np.testing.assert_allclose(fields["y_recovered"], grid.solve(fields["u"]), atol=1e-12)
            for key in ("raw_state_violation", "recovered_state_violation", "state_recovery_gap_l2"):
                self.assertIn(key, report["evaluation"])
            self.assertTrue(verify(out)["verified"])
            with self.assertRaises(FileExistsError):
                run(config, out)

    def test_loading_rejects_checkpoint_identity_corruption(self):
        # Removing schema/source/solver-role guards must accept one of these bad files.
        config = Config(inner="exact", grid=8, outer_steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            run(config, out)
            _, restored, checkpoint = load(out / "best.pt")
            self.assertEqual(restored, config)
            bad_identity = copy.deepcopy(checkpoint["source_identity"])
            bad_identity["files"][next(iter(bad_identity["files"]))] = "0" * 64
            cases = (
                ("schema", "unknown-state-admm-inference-schema", "checkpoint schema"),
                ("source_identity", bad_identity, "source identity"),
                ("solver_kind", "neural_coordinate_fd", "solver kind"),
                ("exact_resume_supported", True, "inference-only"),
            )
            for key, value, reason in cases:
                with self.subTest(identity=key):
                    changed = copy.deepcopy(checkpoint)
                    changed[key] = value
                    path = Path(tmp) / (key + ".pt")
                    torch.save(changed, path)
                    with self.assertRaisesRegex(ValueError, reason):
                        load(path)

    def test_verify_rejects_manifest_identity_and_artifact_corruption(self):
        # A stale manifest or any changed output file must not verify successfully.
        config = Config(inner="exact", grid=8, outer_steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            run(config, out)
            self.assertTrue(verify(out)["verified"])
            manifest_path = out / "run_manifest.json"
            original_manifest_bytes = manifest_path.read_bytes()
            manifest = json.loads(original_manifest_bytes)
            bad_identity = copy.deepcopy(manifest["source_identity"])
            bad_identity["files"][next(iter(bad_identity["files"]))] = "0" * 64
            missing_artifact = dict(manifest["artifacts"])
            del missing_artifact["last.pt"]
            cases = (
                ("schema", "unknown-state-admm-inference-schema", "stale or incomplete"),
                ("source_identity", bad_identity, "stale or incomplete"),
                ("complete", False, "stale or incomplete"),
                ("artifacts", missing_artifact, "artifact schema"),
            )
            for key, value, reason in cases:
                with self.subTest(manifest=key):
                    changed = copy.deepcopy(manifest)
                    changed[key] = value
                    try:
                        manifest_path.write_text(json.dumps(changed), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, reason):
                            verify(out)
                    finally:
                        manifest_path.write_bytes(original_manifest_bytes)
            for name in manifest["artifacts"]:
                with self.subTest(artifact=name):
                    path = out / name
                    original = path.read_bytes()
                    try:
                        path.write_bytes(original + b"\n")
                        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                            verify(out)
                    finally:
                        path.write_bytes(original)
            self.assertTrue(verify(out)["verified"])


if __name__ == "__main__":
    unittest.main()
