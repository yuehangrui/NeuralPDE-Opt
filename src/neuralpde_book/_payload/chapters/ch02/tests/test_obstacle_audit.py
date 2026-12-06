"""The obstacle audit must reject inconsistent run and reference evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from neuralpde_ch02.obstacle_fem import solve_obstacle, evaluate_p1
from neuralpde_ch02.obstacle_problems import ObstaclePoisson


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "obstacle_supplemental_audit", ROOT / "experiments/ch02_obstacle_v1/audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class ObstacleAuditTests(unittest.TestCase):
    def test_expected_signature_rejects_copied_seed_and_changed_protocol(self):
        expected = dict(config={"adam_steps": 5000}, dim=1, seed=1, tau=.01,
                        source_sha256={"numerics.py": "current"})
        ident = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
        saved = dict(config_id=ident, source_sha256=expected["source_sha256"],
                     dim=1, seed=1, tau=.01)
        self.assertEqual(audit._verify_signature(expected, saved, expected), ident)
        for name, value in [("seed", 0), ("tau", .1), ("config", {"adam_steps": 5})]:
            copied = copy.deepcopy(expected)
            copied[name] = value
            # A copied folder is internally self-consistent; the expected
            # inventory must still reject it as a different formal run.
            copied_metrics = dict(saved, config_id=hashlib.sha256(
                json.dumps(copied, sort_keys=True).encode()).hexdigest())
            with self.subTest(changed=name), self.assertRaisesRegex(ValueError, "expected configuration"):
                audit._verify_signature(copied, copied_metrics, expected)

    def test_checkpoint_must_prove_budget_identity_and_final_weight_equality(self):
        portable = {"net.weight": torch.tensor([[1., 2.]], dtype=torch.float64)}
        config = dict(adam_steps=5, lbfgs_steps=3)
        checkpoint = dict(config_id="correct", progress=self.complete_progress(),
                          model={key: value.clone() for key, value in portable.items()})
        audit._verify_checkpoint(checkpoint, portable, "correct", config)
        changed = copy.deepcopy(checkpoint)
        changed["config_id"] = "other-run"
        with self.assertRaisesRegex(ValueError, "identity"):
            audit._verify_checkpoint(changed, portable, "correct", config)
        changed = copy.deepcopy(checkpoint)
        changed["progress"]["adam_done"] = 4
        changed["progress"]["history"][1]["adam"] = 4
        changed["progress"]["history"][-1]["adam"] = 4
        with self.assertRaisesRegex(ValueError, "budget incomplete"):
            audit._verify_checkpoint(changed, portable, "correct", config)
        changed = copy.deepcopy(checkpoint)
        changed["model"]["net.weight"][0, 0] += .001
        with self.assertRaisesRegex(ValueError, "weights differ"):
            audit._verify_checkpoint(changed, portable, "correct", config)

    @staticmethod
    def complete_progress():
        return dict(adam_done=5, lbfgs_budget_done=3, objective_evaluations=11,
                    training_seconds=2., history=[
                        dict(stage="initial", adam=0, lbfgs_budget=0, seconds=0., loss=1.),
                        dict(stage="adam", adam=5, lbfgs_budget=0, seconds=1., loss=.5),
                        dict(stage="lbfgs", adam=5, lbfgs_budget=3, seconds=2., loss=.1),
                    ])

    def test_audit_rejects_journal_and_counter_corruption_without_repair(self):
        """Derived files cannot replace a checkpoint's committed evidence."""
        config = dict(adam_steps=5, lbfgs_steps=3)
        weights = {"net.weight": torch.tensor([[1., 2.]], dtype=torch.float64)}
        original = dict(config_id="correct", progress=self.complete_progress(), model=weights,
                        lbfgs=dict(param_groups=[dict(params=[0])], state={0: dict(n_iter=2)}))
        original_metrics = dict(objective_evaluations=11, training_seconds=2.,
                                lbfgs_actual_iterations=2)
        cases = ("missing_history", "empty_serialized_history", "malformed_history",
                 "empty_checkpoint_history", "nonmonotone_checkpoint_history",
                 "wrong_checkpoint_evaluations", "nonfinite_checkpoint_time",
                 "checkpoint_tail_mismatch", "wrong_reported_evaluations",
                 "wrong_reported_time", "wrong_actual_lbfgs_iterations")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                checkpoint, saved = copy.deepcopy(original), copy.deepcopy(original_metrics)
                history_path = root / "history.json"
                history_path.write_text(json.dumps(checkpoint["progress"]["history"]), encoding="utf-8")
                if case == "missing_history":
                    history_path.unlink()
                elif case == "empty_serialized_history":
                    history_path.write_text("[]", encoding="utf-8")
                elif case == "malformed_history":
                    history_path.write_text("{", encoding="utf-8")
                elif case == "empty_checkpoint_history":
                    checkpoint["progress"]["history"] = []
                elif case == "nonmonotone_checkpoint_history":
                    checkpoint["progress"]["history"][-1]["seconds"] = .5
                elif case == "wrong_checkpoint_evaluations":
                    checkpoint["progress"]["objective_evaluations"] = -1
                elif case == "nonfinite_checkpoint_time":
                    checkpoint["progress"]["training_seconds"] = float("nan")
                elif case == "checkpoint_tail_mismatch":
                    checkpoint["progress"]["history"][-1]["lbfgs_budget"] = 2
                elif case == "wrong_reported_evaluations":
                    saved["objective_evaluations"] = -1
                elif case == "wrong_reported_time":
                    saved["training_seconds"] += 1.
                else:
                    saved["lbfgs_actual_iterations"] = 3
                before = history_path.read_bytes() if history_path.exists() else None
                rng = torch.get_rng_state().clone()
                with self.assertRaises(ValueError):
                    audit._verify_checkpoint(checkpoint, weights, "correct", config)
                    audit._verify_training_records(root, saved, checkpoint, config)
                self.assertEqual(history_path.read_bytes() if history_path.exists() else None, before)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_valid_training_records_are_read_only_and_zero_budget_is_valid(self):
        for zero_budget in (False, True):
            with self.subTest(zero_budget=zero_budget), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                progress = self.complete_progress()
                config = dict(adam_steps=5, lbfgs_steps=3)
                saved = dict(objective_evaluations=11, training_seconds=2., lbfgs_actual_iterations=2)
                optimizer = dict(param_groups=[dict(params=[0])], state={0: dict(n_iter=2)})
                if zero_budget:
                    config.update(adam_steps=0, lbfgs_steps=0)
                    progress.update(adam_done=0, lbfgs_budget_done=0, objective_evaluations=0,
                                    training_seconds=0., history=progress["history"][:1])
                    saved.update(objective_evaluations=0, training_seconds=0., lbfgs_actual_iterations=0)
                    optimizer["state"] = {}
                weights = {"net.weight": torch.tensor([[1., 2.]], dtype=torch.float64)}
                checkpoint = dict(config_id="correct", progress=progress, model=weights, lbfgs=optimizer)
                path = root / "history.json"
                path.write_text(json.dumps(progress["history"]), encoding="utf-8")
                before, rng = path.read_bytes(), torch.get_rng_state().clone()
                audit._verify_checkpoint(checkpoint, weights, "correct", config)
                audit._verify_training_records(root, saved, checkpoint, config)
                self.assertEqual(path.read_bytes(), before)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_identical_nonfinite_models_do_not_prove_final_weight_equality(self):
        # Equal +inf tensors satisfy torch.equal, but are not valid model evidence.
        weights = {"net.weight": torch.tensor([[float("inf")]], dtype=torch.float64)}
        checkpoint = dict(config_id="correct", progress=self.complete_progress(), model=weights)
        with self.assertRaisesRegex(ValueError, "weights differ"):
            audit._verify_checkpoint(checkpoint, weights, "correct", dict(adam_steps=5, lbfgs_steps=3))

    def test_empty_saved_fem_evidence_does_not_pass_vacuously(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "fem").mkdir()
            (root / "fem/obstacle1d_reference.json").write_text(json.dumps(
                dict(solves=[], differences_to_finest=[])), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "FEM solve levels"):
                audit._verify_reference(root, {"fem_levels": {"1": [4, 8, 16]}}, 1)

    def test_saved_fem_arrays_are_checked_instead_of_trusting_kkt_json(self):
        problem = ObstaclePoisson(1)
        levels = [4, 8, 16]
        config = {"fem_levels": {"1": levels}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fem = root / "fem"
            fem.mkdir()
            solutions, records = [], []
            for n in levels:
                mesh, values, diagnostics = solve_obstacle(problem, n)
                solutions.append((mesh, values))
                records.append(diagnostics)
                np.savez_compressed(fem / f"obstacle1d_n{n}.npz", nodes=mesh.nodes,
                                    elements=mesh.elements, values=values)
            x, w, _ = solutions[-1][0].quadrature(3)
            x, w = x.reshape(-1, 1), w.ravel()
            fy, fg = evaluate_p1(*solutions[-1], x)
            differences = []
            for mesh, values in solutions[:-1]:
                y, g = evaluate_p1(mesh, values, x)
                differences.append(dict(n=mesh.n, fine_n=levels[-1],
                    l2_difference=float(np.sqrt(np.dot(w, (y[:, 0]-fy[:, 0])**2))),
                    h1_semi_difference=float(np.sqrt(np.dot(w, np.sum((g-fg)**2, axis=1))))))
            (fem / "obstacle1d_reference.json").write_text(json.dumps(
                dict(solves=records, differences_to_finest=differences)), encoding="utf-8")
            _, checked = audit._verify_reference(root, config, 1)
            self.assertTrue(checked["kkt_passed"])
            self.assertTrue(checked["refinement_passed"])
            mesh, values = solutions[1]
            corrupt = values.copy()
            corrupt[len(corrupt)//2] -= .001
            # Keep the original successful JSON unchanged: acceptance must
            # depend on the actual reference values used for model metrics.
            np.savez_compressed(fem / "obstacle1d_n8.npz", nodes=mesh.nodes,
                                elements=mesh.elements, values=corrupt)
            with self.assertRaises(AssertionError):
                audit._verify_reference(root, config, 1)


if __name__ == "__main__":
    unittest.main()
