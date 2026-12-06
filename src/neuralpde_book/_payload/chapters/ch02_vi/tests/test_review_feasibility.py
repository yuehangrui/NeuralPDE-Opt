"""Independent feasibility/profile/artifact regressions; run on the server."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from chapters.ch02_vi.core import NonnegativeVIField, ProximalObjective, VIProblem
from chapters.ch02_vi.training import RunConfig, build_model, load_run, run_one
from neuralpde_ch02.mesh import make_mesh
from neuralpde_ch02.models import CoordinateMLP


class FeasibleVIReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_square_field_is_feasible_with_hard_boundary_and_no_reference_calls(self):
        x = torch.linspace(0., 1., 313, dtype=torch.float64).reshape(-1, 1)
        for kind in ("obstacle", "l1"):
            with self.subTest(kind=kind), \
                    patch.object(VIProblem, "exact", side_effect=AssertionError("exact label leak")), \
                    patch.object(VIProblem, "gradient", side_effect=AssertionError("gradient label leak")):
                torch.manual_seed(31)
                model = build_model(RunConfig(kind=kind, width=7, depth=2,
                                               ansatz="nonnegative_square"))
                self.assertIsInstance(model, CoordinateMLP)
                self.assertIsInstance(model, NonnegativeVIField)
                values = model(x)
                self.assertTrue(bool((values >= 0).all()))
                torch.testing.assert_close(values[[0, -1]], torch.full((2, 1), .09,
                                           dtype=torch.float64), atol=1e-14, rtol=0)
                # Check the formula at training/evaluation points, not an
                # after-the-fact clamp of the original signed neural field.
                root = .3+4*x*(1-x)*model.net(2*x-1)
                torch.testing.assert_close(values, root.square(), atol=1e-14, rtol=0)
                interior = x[1:-1]
                objective = ProximalObjective(VIProblem(kind), interior,
                                               torch.full_like(interior, 1/len(interior)))
                objective(model).backward()
                self.assertTrue(all(parameter.grad is not None and
                                    bool(torch.isfinite(parameter.grad).all())
                                    for parameter in model.parameters()))

    def test_uncertified_l1_nonnegativity_is_refused_but_linear_remains_available(self):
        for alpha in (0., .5, .99):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, "alpha>=1"):
                    RunConfig(kind="l1", alpha=alpha, ansatz="nonnegative_square")
                with self.assertRaisesRegex(ValueError, "certified"):
                    NonnegativeVIField(VIProblem("l1", alpha), 4, 1)
                self.assertIsInstance(build_model(RunConfig(kind="l1", alpha=alpha)), CoordinateMLP)
        RunConfig(kind="l1", alpha=1., ansatz="nonnegative_square")

    def test_l1_energy_truncation_certificate_uses_only_source_and_boundary(self):
        points, weights, _ = make_mesh(1, 97).quadrature(8)
        x = torch.as_tensor(points.reshape(-1, 1), dtype=torch.float64)
        w = torch.as_tensor(weights.reshape(-1, 1), dtype=torch.float64)
        v = .09-2*x*(1-x)
        dv = -2+4*x
        positive = v.clamp_min(0)
        dpositive = torch.where(v > 0, dv, torch.zeros_like(dv))
        for alpha in (1., 2., 3.):
            problem = VIProblem("l1", alpha)
            f = problem.source(x)
            self.assertTrue(bool((f >= -alpha).all()))
            old = (w*(.5*dv.square()-f*v+alpha*v.abs())).sum()
            truncated = (w*(.5*dpositive.square()-f*positive+alpha*positive.abs())).sum()
            self.assertLess(float(truncated), float(old))

    def test_revised_and_preserved_profiles_are_explicit(self):
        configs = Path(__file__).resolve().parents[1]/"configs"
        revised = RunConfig(**json.loads((configs/"representative.json").read_text()))
        original = RunConfig(**json.loads((configs/"representative_linear_v1.json").read_text()))
        self.assertEqual(revised.ansatz, "nonnegative_square")
        self.assertEqual(original.ansatz, "linear")
        for key in ("adam_steps", "lbfgs_steps", "train_n", "quadrature_order",
                    "validation_n", "validation_order", "width", "depth", "tau"):
            self.assertEqual(getattr(revised, key), getattr(original, key))

    def test_square_weights_reload_as_square_and_history_damage_is_rejected(self):
        config = RunConfig(kind="obstacle", ansatz="nonnegative_square", seed=3,
                           width=5, depth=1, train_n=8, quadrature_order=3,
                           validation_n=17, validation_order=4,
                           adam_steps=3, lbfgs_steps=2, log_every=3)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"run"
            report = run_one(config, output)
            loaded, recovered = load_run(output)
            self.assertIsInstance(loaded, NonnegativeVIField)
            self.assertEqual(recovered, config)
            self.assertEqual(report["primal_violation_max"], 0.)
            path = output/"history.json"
            history = json.loads(path.read_text())
            history[0]["loss"] += 1
            path.write_text(json.dumps(history), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint/history identity mismatch"):
                load_run(output)


if __name__ == "__main__":
    unittest.main()
