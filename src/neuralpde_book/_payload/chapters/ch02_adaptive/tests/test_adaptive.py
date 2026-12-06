"""RED contracts for Book §2.3.2 residual-adaptive sampling.

The solver is intentionally absent when this contract is first staged.  Tests
specify a small, independently implemented accumulating RAR workflow; they do
not request an implementation of a cited paper's full algorithm.
"""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


PAYLOAD = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PAYLOAD))


def api():
    name = "chapters.ch02_adaptive.solver"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            raise AssertionError(
                "missing residual-adaptive sampling solver; RED contract is intentional"
            ) from exc
        raise


class AdaptiveSamplingContracts(unittest.TestCase):
    def config(self, **overrides):
        module = api()
        values = dict(
            kind="rar", seed=19, width=8, depth=2, initial_points=5,
            candidate_points=17, points_per_refinement=3, refinement_rounds=2,
            adam_steps_per_round=2, lbfgs_steps=0, learning_rate=1e-3,
            validation_points=65, device="cpu", dtype="float64",
        )
        values.update(overrides)
        return module.RunConfig(**values)

    def test_candidate_pool_is_deterministic_in_domain_and_has_no_duplicates(self):
        module = api()
        config = self.config(candidate_points=23)
        first = module.candidate_pool(config, round_index=1)
        second = module.candidate_pool(config, round_index=1)
        self.assertEqual(first.shape, (23, 1))
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertTrue(torch.all((first > 0) & (first < 1)))
        self.assertEqual(torch.unique(first, dim=0).shape[0], len(first))

    def test_selector_uses_largest_residuals_and_excludes_existing_points(self):
        module = api()
        pool = torch.tensor([[.1], [.2], [.3], [.4], [.5]], dtype=torch.float64)
        residual_abs = torch.tensor([[1.], [9.], [9.], [7.], [8.]], dtype=torch.float64)
        existing = torch.tensor([[.2], [.5]], dtype=torch.float64)
        selected = module.select_new_points(pool, residual_abs, existing, count=3)
        # .2/.5 are unavailable; selected points must be descending residual
        # with a deterministic coordinate tie-break, and never repeat.
        torch.testing.assert_close(selected, torch.tensor([[.3], [.4], [.1]], dtype=torch.float64))
        self.assertEqual(torch.unique(selected, dim=0).shape[0], len(selected))
        self.assertFalse(torch.isin(selected[:, 0], existing[:, 0]).any())

    def test_refinement_appends_without_replacing_or_repeating_collocation_points(self):
        module = api()
        initial = torch.tensor([[.1], [.6], [.9]], dtype=torch.float64)
        additions = [torch.tensor([[.2], [.8]], dtype=torch.float64),
                     torch.tensor([[.4], [.7]], dtype=torch.float64)]
        history = module.append_refinements(initial, additions)
        self.assertEqual(len(history), 3)
        torch.testing.assert_close(history[0], initial)
        torch.testing.assert_close(history[1][:len(initial)], initial)
        self.assertEqual(len(history[-1]), 7)
        self.assertEqual(torch.unique(history[-1], dim=0).shape[0], 7)

    def test_fixed_control_never_refines_but_has_the_same_total_optimizer_budget(self):
        module = api()
        control = self.config(kind="fixed", refinement_rounds=3, adam_steps_per_round=4)
        rar = self.config(kind="rar", refinement_rounds=3, adam_steps_per_round=4)
        control_schedule = module.training_schedule(control)
        rar_schedule = module.training_schedule(rar)
        self.assertEqual(control_schedule["optimizer_steps"], rar_schedule["optimizer_steps"])
        self.assertEqual(control_schedule["refinement_events"], 0)
        self.assertEqual(rar_schedule["refinement_events"], 3)
        self.assertEqual(control_schedule["selection_uses_reference"], False)
        self.assertEqual(rar_schedule["selection_uses_reference"], False)

    def test_train_and_independent_evaluation_keep_reference_out_of_selection_and_training(self):
        module = api()
        config = self.config()
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "rar"
            trained = module.train(config, run_dir)
            evaluated = module.evaluate_run(run_dir, device="cpu")
            self.assertEqual(trained["kind"], "rar")
            self.assertEqual(evaluated["kind"], "rar")
            self.assertEqual(evaluated["config_id"], trained["config_id"])
            self.assertTrue(evaluated["independent_evaluation"])
            self.assertFalse(evaluated["reference_used_for_training"])
            self.assertFalse(evaluated["reference_used_for_selection"])
            self.assertGreater(evaluated["validation_points"], config.candidate_points)
            self.assertEqual(evaluated["training_points"],
                             config.initial_points + config.refinement_rounds * config.points_per_refinement)

    def test_fixed_training_records_one_collocation_set_per_stage(self):
        """The fixed arm has no selections but still executes every stage."""
        module = api()
        config = self.config(kind="fixed", refinement_rounds=2, adam_steps_per_round=1)
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "fixed"
            report = module.train(config, run_dir)
            history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
            collocation = json.loads((run_dir / "collocation.json").read_text(encoding="utf-8"))
            self.assertEqual(len(history), config.refinement_rounds + 1)
            self.assertEqual(len(collocation["history"]), len(history))
            self.assertEqual(len(collocation["selections"]), 0)
            self.assertEqual(report["training_points"], config.initial_points)
            self.assertTrue(report["traceability_passed"])

    def test_artifact_identity_rejects_tampered_config_pool_or_weights(self):
        module = api()
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "rar"
            module.train(self.config(), run_dir)
            for name in ("config.json", "model.pt", "checkpoint.pt", "history.json", "metrics.json",
                         "collocation.json", "artifact_identity.json"):
                self.assertTrue((run_dir / name).is_file(), name)
            identity = json.loads((run_dir / "artifact_identity.json").read_text(encoding="utf-8"))
            self.assertEqual(identity["schema"], "ch02-adaptive-v1")
            self.assertTrue(identity["config_sha256"])
            self.assertTrue(identity["source_sha256"])
            pool = run_dir / "collocation.json"
            pool.write_bytes(pool.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                module.load_run(run_dir, device="cpu")

    def test_representative_training_updates_a_hidden_parameter(self):
        module = api()
        config = self.config(width=10, depth=2, adam_steps_per_round=3)
        torch.manual_seed(config.seed)
        before = module.build_model(config).state_dict()
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "rar"
            module.train(config, run_dir)
            loaded, _ = module.load_run(run_dir, device="cpu")
            changed = [
                key for key in before
                if key.startswith("net.") and not torch.equal(before[key], loaded.state_dict()[key])
            ]
            self.assertTrue(changed, "RAR training must update an actual hidden network parameter")

    def test_device_interface_accepts_cpu_and_rejects_unavailable_cuda(self):
        module = api()
        self.assertEqual(module.resolve_device("cpu").type, "cpu")
        if not torch.cuda.is_available():
            with self.assertRaisesRegex(ValueError, "CUDA.*available"):
                module.resolve_device("cuda")

    def test_paired_gate_accepts_explicit_candidate_pool_exhaustion(self):
        """A RAR arm may add fewer points when its candidate pool is exhausted.

        The frozen protocol accepts that case when the arm records exhaustion;
        the paired-study gate must not reject it solely because the final point
        count is below the requested additions.
        """
        module = api()
        config = self.config(initial_points=5, candidate_points=2,
                             points_per_refinement=3, refinement_rounds=1)

        def fake_train(arm_config, output):
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            (output / "config.json").write_text(
                json.dumps({
                    "kind": arm_config.kind, "seed": arm_config.seed,
                    "width": arm_config.width, "depth": arm_config.depth,
                    "initial_points": arm_config.initial_points,
                    "candidate_points": arm_config.candidate_points,
                    "points_per_refinement": arm_config.points_per_refinement,
                    "refinement_rounds": arm_config.refinement_rounds,
                    "adam_steps_per_round": arm_config.adam_steps_per_round,
                    "lbfgs_steps": arm_config.lbfgs_steps,
                    "learning_rate": arm_config.learning_rate,
                    "validation_points": arm_config.validation_points,
                    "device": arm_config.device, "dtype": arm_config.dtype,
                }), encoding="utf-8")
            (output / "artifact_identity.json").write_text("{}", encoding="utf-8")
            report = {
                "kind": arm_config.kind, "seed": arm_config.seed,
                "config_id": arm_config.kind, "l2_relative": 0.1,
                "h1_seminorm_relative": 0.1,
                "independent_residual_rms": 0.1,
                "optimizer_steps": 2, "optimizer_step_budget": 2,
                "validation_points": 4097,
                # The exhausted candidate pool contributes its two available
                # points, fewer than the requested three.
                "training_points": 7 if arm_config.kind == "rar" else 5,
                "traceability_passed": True,
            }
            if arm_config.kind == "rar":
                report["selected_points"] = [{"pool_exhausted": True}]
            return report

        with tempfile.TemporaryDirectory() as temp, patch.object(module, "train",
                                                                  side_effect=fake_train):
            study = module.paired_study(config, Path(temp) / "study")
        self.assertTrue(study["traceability_gates"]["configured_refinement_points_appended"])


if __name__ == "__main__":
    unittest.main()
