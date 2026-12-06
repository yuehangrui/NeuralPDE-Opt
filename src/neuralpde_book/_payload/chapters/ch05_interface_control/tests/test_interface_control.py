"""Numerical contracts for Eq. (5.45); execute on the designated server."""

import json
import hashlib
import copy
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chapters.ch05_interface_control import cli
from chapters.ch05_interface_control.model import InterfaceControlNet, kkt_residuals
from chapters.ch05_interface_control.problem import InterfaceControlProblem
from chapters.ch05_interface_control.reference import exact_reference
from chapters.ch05_interface_control.training import (
    _accuracy_targets_met,
    _desired,
    load_config,
    source_identity,
    train_interface_control,
    verify,
)


class InterfaceControlTests(unittest.TestCase):
    def test_manufactured_state_and_adjoint_data_match_independent_polynomials(self):
        """Check the manufactured PDE signs without using exact_reference as oracle."""
        problem = InterfaceControlProblem()
        xi = problem.interface
        xm = torch.tensor([[0.13], [0.37]], dtype=torch.float64)
        xp = torch.tensor([[0.62], [0.91]], dtype=torch.float64)
        zm, zp = xm - xi, xp - xi

        # These coefficients are derived directly from the default endpoint,
        # jump, flux and projection constraints. Keeping the oracle explicit
        # catches a shared sign error between the reference and data builder.
        ym = 0.991 * xm - xm.square()
        yp = 0.2455 + 0.3 + 0.309 * zp - 2.8 * zp.square()
        pm = 0.0045 + 0.004 * (xm - xi) - 0.01 * (xm - xi).square()
        pp = 0.0045 + 0.001 * zp - 0.02 * zp.square()

        self.assertAlmostEqual(problem.forcing("minus"), 2.0, places=14)
        self.assertAlmostEqual(problem.forcing("plus"), 22.4, places=13)
        self.assertTrue(torch.allclose(_desired(problem, xm, "minus"), ym - 0.02))
        self.assertTrue(torch.allclose(_desired(problem, xp, "plus"), yp - 0.16))

        # For the independent polynomials y''=(-2,-5.6), p''=(-0.02,-0.04).
        self.assertAlmostEqual(-problem.beta_minus * -2.0, problem.forcing("minus"), places=14)
        self.assertAlmostEqual(-problem.beta_plus * -5.6, problem.forcing("plus"), places=13)
        self.assertTrue(torch.allclose(-problem.beta_minus * -0.02 * torch.ones_like(pm), ym - (ym - 0.02)))
        self.assertTrue(torch.allclose(-problem.beta_plus * -0.04 * torch.ones_like(pp), yp - (yp - 0.16)))

    def test_reference_satisfies_control_projection_flux_jumps_and_boundaries(self):
        problem = InterfaceControlProblem()
        reference = exact_reference(problem)
        xi = problem.interface
        left = reference["evaluate"](np.array([0.0, xi]), "minus")
        right = reference["evaluate"](np.array([xi, 1.0]), "plus")
        self.assertAlmostEqual(left["state"][0], problem.boundary_left, places=13)
        self.assertAlmostEqual(right["state"][1], problem.boundary_right, places=13)
        self.assertAlmostEqual(right["state"][0] - left["state"][1], problem.value_jump, places=13)
        self.assertAlmostEqual(left["adjoint"][0], 0.0, places=13)
        self.assertAlmostEqual(right["adjoint"][1], 0.0, places=13)
        self.assertAlmostEqual(right["adjoint"][0] - left["adjoint"][1], 0.0, places=13)
        dy_minus = reference["derivative"](np.array([xi]), "minus", "state")[0]
        dy_plus = reference["derivative"](np.array([xi]), "plus", "state")[0]
        dp_minus = reference["derivative"](np.array([xi]), "minus", "adjoint")[0]
        dp_plus = reference["derivative"](np.array([xi]), "plus", "adjoint")[0]
        self.assertAlmostEqual(problem.beta_plus * dy_plus - problem.beta_minus * dy_minus,
                               problem.flux_jump + reference["control"], places=12)
        self.assertAlmostEqual(problem.beta_plus * dp_plus - problem.beta_minus * dp_minus, 0.0, places=12)
        self.assertAlmostEqual(reference["control"], np.clip(
            reference["adjoint_trace"] / problem.alpha, problem.lower, problem.upper), places=14)

    def test_hard_network_embeds_value_traces_and_projects_shared_adjoint_trace(self):
        problem = InterfaceControlProblem()
        model = InterfaceControlNet(problem, width=8, seed=0)
        xi = torch.tensor([[problem.interface]], dtype=torch.float64)
        zero = torch.tensor([[0.0]], dtype=torch.float64)
        one = torch.tensor([[1.0]], dtype=torch.float64)
        ym0, pm0 = model.fields(zero, "minus")["state"], model.fields(zero, "minus")["adjoint"]
        yp1, pp1 = model.fields(one, "plus")["state"], model.fields(one, "plus")["adjoint"]
        ym, pm = model.fields(xi, "minus")["state"], model.fields(xi, "minus")["adjoint"]
        yp, pp = model.fields(xi, "plus")["state"], model.fields(xi, "plus")["adjoint"]
        self.assertAlmostEqual(float(ym0), problem.boundary_left, places=14)
        self.assertAlmostEqual(float(yp1), problem.boundary_right, places=14)
        self.assertAlmostEqual(float(yp - ym), problem.value_jump, places=14)
        self.assertAlmostEqual(float(pm0), 0.0, places=14)
        self.assertAlmostEqual(float(pp1), 0.0, places=14)
        self.assertAlmostEqual(float(pp - pm), 0.0, places=14)
        expected = torch.clamp(model.adjoint_trace / problem.alpha,
                               min=problem.lower, max=problem.upper)
        self.assertTrue(torch.equal(model.fields(xi, "minus")["control"], expected.reshape(1, 1)))

    def test_kkt_residual_shapes_and_nonempty_bulk_contract(self):
        problem = InterfaceControlProblem()
        model = InterfaceControlNet(problem, width=8, seed=1)
        count = 8
        xm = (torch.arange(count, dtype=torch.float64) + 0.5)[:, None] * problem.interface / count
        xp = problem.interface + (torch.arange(count, dtype=torch.float64) + 0.5)[:, None] * problem.right_length / count
        residuals = kkt_residuals(model, problem, xm, xp)
        self.assertEqual(set(residuals), {
            "state_minus", "adjoint_minus", "state_plus", "adjoint_plus",
            "controlled_state_flux_jump", "adjoint_flux_jump", "control_projection",
        })
        for key in ("state_minus", "adjoint_minus", "state_plus", "adjoint_plus"):
            self.assertEqual(tuple(residuals[key].shape), (count, 1))
        with self.assertRaises(ValueError):
            kkt_residuals(model, problem, xm[:0], xp)

    def test_training_reload_and_fresh_evaluation_are_identity_bound(self):
        problem = InterfaceControlProblem()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "case"
            report = train_interface_control(
                problem, output, steps=2, width=8, seed=2,
                points_per_side=8, learning_rate=1e-3,
            )
            self.assertTrue(report["budget_completed"])
            self.assertEqual(
                [item["points_per_side"] for item in report["evaluations"]],
                [257, 513],
            )
            config_path = Path(__file__).resolve().parents[1] / "config.json"
            expected_config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
            self.assertEqual(report["source_identity"]["config.json"], expected_config_hash)
            self.assertEqual(report["config_hash"], expected_config_hash)
            checkpoint = output / "checkpoint.pt"
            checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(
                checkpoint_data["source_identity"]["config.json"], expected_config_hash
            )
            self.assertEqual(checkpoint_data["config_hash"], expected_config_hash)
            verified = verify(output)
            self.assertTrue(verified["verified"])

            changed_identity = dict(source_identity())
            changed_identity["config.json"] = "0" * 64
            with patch(
                "chapters.ch05_interface_control.training.source_identity",
                return_value=changed_identity,
            ):
                with self.assertRaisesRegex(ValueError, "source identity changed"):
                    verify(output)
            with patch(
                "chapters.ch05_interface_control.training.source_identity",
                return_value=source_identity(),
            ), patch(
                "chapters.ch05_interface_control.training.config_hash",
                return_value="0" * 64,
            ):
                with self.assertRaisesRegex(ValueError, "config digest mismatch"):
                    verify(output)

            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            original = checkpoint.read_bytes()
            try:
                checkpoint.write_bytes(original + b"tamper")
                with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                    verify(output)
            finally:
                checkpoint.write_bytes(original)

    def test_cli_evaluate_reports_both_configured_grids(self):
        problem = InterfaceControlProblem()
        output = StringIO()
        called_counts = []
        config = {"evaluation": {"points_per_side": [257, 513]}}

        def evaluate(_model, _problem, *, points_per_side):
            called_counts.append(points_per_side)
            return {"points_per_side": points_per_side, "state_minus_rms": 0.0}

        with patch.object(sys, "argv", ["cli", "evaluate", "--output", "unused"]), \
                patch.object(cli, "load_config", return_value=config), \
                patch.object(cli, "load_model", return_value=(object(), problem, {})), \
                patch.object(cli, "evaluate_interface_control", side_effect=evaluate), \
                patch("sys.stdout", output):
            cli.main()

        report = json.loads(output.getvalue())
        self.assertEqual(called_counts, [257, 513])
        self.assertEqual(
            [item["points_per_side"] for item in report["evaluations"]],
            [257, 513],
        )

    def test_accuracy_gate_values_come_from_frozen_config(self):
        config = load_config()
        evaluation = {
            "state_minus_rms": 0.04,
            "state_plus_rms": 0.04,
            "adjoint_minus_rms": 0.04,
            "adjoint_plus_rms": 0.04,
            "controlled_state_flux_jump_error": 0.009,
            "adjoint_flux_jump_error": 0.009,
            "state_boundary_max": 0.0,
            "adjoint_boundary_max": 0.0,
            "state_value_jump_error": 0.0,
            "adjoint_value_jump_error": 0.0,
            "state_l2_error": 0.009,
            "adjoint_l2_error": 0.009,
            "control_l2_error": 0.009,
            "control_variational_violation": 0.0,
        }
        self.assertTrue(_accuracy_targets_met([evaluation], config))
        tightened = copy.deepcopy(config)
        tightened["evaluation"]["bulk_rms_max"] = 0.03
        self.assertFalse(_accuracy_targets_met([evaluation], tightened))


if __name__ == "__main__":
    unittest.main()
