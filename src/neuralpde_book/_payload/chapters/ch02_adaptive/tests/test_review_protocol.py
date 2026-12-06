"""Independent 2026-12-05 regressions for honest RAR execution/integration."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from chapters.ch02_adaptive import solver as api
from neuralpde_ch02.problems import Poisson


class FixedIterationProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_early_return_refills_actual_counter_without_padding(self):
        model = torch.nn.Linear(1, 1).double()
        first = next(model.parameters())

        class EarlyOptimizer:
            def __init__(self):
                self.state = {first: {"n_iter": 0, "func_evals": 0}}
                self.param_groups = [{}]
                self.requests = []

            def step(self, closure):
                requested = self.param_groups[0]["max_iter"]
                self.requests.append(requested)
                actual = min(2, requested)
                for _ in range(actual):
                    closure()
                self.state[first]["n_iter"] += actual
                self.state[first]["func_evals"] += actual

        optimizer = EarlyOptimizer()
        calls = api._fixed_lbfgs_iterations(optimizer, lambda: None, model, 5)
        self.assertEqual(optimizer.requests, [5, 3, 1])
        self.assertEqual([row["actual_iterations"] for row in calls], [2, 2, 1])
        self.assertEqual(sum(row["closure_evaluations"] for row in calls), 5)
        # Counter/attempt accounting must never be advertised as weight changes.
        self.assertTrue(all(row["parameters_changed"] is False for row in calls))

    def test_zero_internal_progress_is_not_fabricated_as_a_step(self):
        model = torch.nn.Linear(1, 1).double()
        first = next(model.parameters())

        class StalledOptimizer:
            state = {first: {"n_iter": 0, "func_evals": 0}}
            param_groups = [{}]

            def step(self, closure):
                closure()

        with self.assertRaisesRegex(RuntimeError, "zero internal progress"):
            api._fixed_lbfgs_iterations(StalledOptimizer(), lambda: None, model, 2)

    def test_real_paired_iterations_and_closure_work_survive_strict_reload(self):
        config = api.RunConfig(seed=2, width=6, depth=1, initial_points=5,
                               candidate_points=17, points_per_refinement=2,
                               refinement_rounds=1, adam_steps_per_round=2,
                               lbfgs_steps=3, validation_points=4097)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"pair"
            study = api.paired_study(config, output)
            self.assertEqual(study["fixed"]["optimizer_steps"], 10)
            self.assertEqual(study["rar"]["optimizer_steps"], 10)
            self.assertTrue(study["traceability_gates"]["equal_total_optimizer_steps"])
            self.assertTrue(api.verify_study(output)["traceability_passed"])
            for arm in ("fixed", "rar"):
                report = study[arm]
                self.assertEqual(report["optimizer_protocol"], api.OPTIMIZER_PROTOCOL)
                self.assertGreaterEqual(report["lbfgs_closure_evaluations"], 6)
                model, recovered = api.load_run(output/arm)
                x = torch.linspace(0., 1., 4097, dtype=torch.float64).reshape(-1, 1)
                error = (model(x).detach()-Poisson(1).exact(x)).square()
                norm = Poisson(1).exact(x).square()
                w = torch.full_like(x, 1/4096)
                w[[0, -1]] *= .5
                expected = torch.sqrt((w*error).sum()/(w*norm).sum()).item()
                self.assertAlmostEqual(report["l2_relative"], expected, places=14)
            # Rebinding a study's own checksum must not authenticate invented
            # metrics when the arm models independently say something else.
            study["fixed"]["l2_relative"] += 1
            path = output/"study.json"
            path.write_text(json.dumps(study), encoding="utf-8")
            identity_path = output/"study_identity.json"
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            identity["study_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            identity_path.write_text(json.dumps(identity), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metrics do not match"):
                api.verify_study(output)
            # A rehashed selection ledger must still agree with the actual
            # appended coordinates and deterministic candidate pools.
            ledger_path = output/"rar/collocation.json"
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            ledger["selections"][0]["selected"][0]["x"] = .123
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
            arm_identity_path = output/"rar/artifact_identity.json"
            arm_identity = json.loads(arm_identity_path.read_text(encoding="utf-8"))
            arm_identity["files"]["collocation.json"] = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
            arm_identity_path.write_text(json.dumps(arm_identity), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "selections do not match"):
                api.evaluate_run(output/"rar")

    def test_invalid_iteration_or_function_counters_fail_closed(self):
        model = torch.nn.Linear(1, 1).double()
        first = next(model.parameters())
        for actual, reported_evaluations in ((3, 1), (1, 2)):
            with self.subTest(actual=actual, reported_evaluations=reported_evaluations):
                class InvalidOptimizer:
                    state = {first: {"n_iter": 0, "func_evals": 0}}
                    param_groups = [{}]

                    def step(self, closure):
                        closure()
                        self.state[first]["n_iter"] += actual
                        self.state[first]["func_evals"] += reported_evaluations

                with self.assertRaisesRegex(RuntimeError, "counter"):
                    api._fixed_lbfgs_iterations(InvalidOptimizer(), lambda: None, model, 2)

    def test_rehashed_call_ledger_must_obey_actual_refill_protocol(self):
        config = api.RunConfig(kind="fixed", seed=2, width=6, depth=1,
                               initial_points=5, candidate_points=17,
                               refinement_rounds=0, adam_steps_per_round=1,
                               lbfgs_steps=3, validation_points=65)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "ledger"
            api.train(config, output)
            path, identity_path = output / "history.json", output / "artifact_identity.json"
            original_bytes, identity_bytes = path.read_bytes(), identity_path.read_bytes()
            original = json.loads(original_bytes)
            first = original[0]["lbfgs_calls"][0]
            changes = (("requested_iterations", first["requested_iterations"] + 1),
                       ("returned_before_iteration_cap", not first["returned_before_iteration_cap"]),
                       ("parameters_changed", 1))
            for key, value in changes:
                with self.subTest(field=key):
                    ledger = copy.deepcopy(original)
                    ledger[0]["lbfgs_calls"][0][key] = value
                    # Actual-iteration and closure sums are unchanged: merely
                    # checking the sums would accept each inconsistent row.
                    path.write_text(json.dumps(ledger), encoding="utf-8")
                    identity = json.loads(identity_bytes)
                    identity["files"]["history.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    identity_path.write_text(json.dumps(identity), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "work ledger"):
                        api.evaluate_run(output)
            path.write_bytes(original_bytes)
            identity_path.write_bytes(identity_bytes)
            self.assertTrue(api.evaluate_run(output)["traceability_passed"])
        # Neither cancelling negative counts nor bool-as-int can certify work.
        valid = dict(requested_iterations=1, actual_iterations=1, closure_evaluations=1,
                     parameters_changed=False, returned_before_iteration_cap=False)
        self.assertTrue(api._lbfgs_ledger_matches([valid], 1, 1))
        for key, value in (("actual_iterations", True), ("actual_iterations", -1),
                           ("closure_evaluations", 0), ("requested_iterations", 0)):
            with self.subTest(field=key, value=value):
                changed = dict(valid, **{key: value})
                self.assertFalse(api._lbfgs_ledger_matches([changed], 1, 1))

    def test_rehashed_root_flags_cannot_replace_recomputed_study_gates(self):
        config = api.RunConfig(seed=2, width=6, depth=1, initial_points=5,
                               candidate_points=17, refinement_rounds=0,
                               adam_steps_per_round=0, lbfgs_steps=0,
                               validation_points=4097)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "valid-pair"
            original = api.paired_study(config, output)
            self.assertTrue(original["traceability_passed"])
            path, identity_path = output / "study.json", output / "study_identity.json"
            original_bytes, identity_bytes = path.read_bytes(), identity_path.read_bytes()
            changes = (
                ("traceability_gates", dict(original["traceability_gates"], equal_total_optimizer_steps=False)),
                ("traceability_gates", dict(original["traceability_gates"], equal_total_optimizer_steps=1)),
                ("traceability_gates", {}),
                ("traceability_passed", False),
                ("traceability_passed", 1),
                ("accuracy_or_superiority_claim", True),
            )
            for key, value in changes:
                with self.subTest(field=key, value=value):
                    altered = copy.deepcopy(original)
                    altered[key] = value
                    path.write_text(json.dumps(altered), encoding="utf-8")
                    identity = json.loads(identity_bytes)
                    identity["study_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    identity_path.write_text(json.dumps(identity), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "traceability"):
                        api.verify_study(output)
            path.write_bytes(original_bytes)
            identity_path.write_bytes(identity_bytes)
            self.assertTrue(api.verify_study(output)["traceability_passed"])
            failed_output = Path(temp) / "genuinely-failed-pair"
            failed = api.paired_study(replace(config, validation_points=65), failed_output)
            self.assertFalse(failed["traceability_gates"]["independent_4097_point_evaluation"])
            self.assertFalse(failed["traceability_passed"])
            with self.assertRaisesRegex(ValueError, "traceability gates failed"):
                api.verify_study(failed_output)

    def test_selector_rejects_nonfinite_scores_and_duplicate_candidates(self):
        pool = torch.tensor([[.1], [.3]], dtype=torch.float64)
        existing = torch.tensor([[.8]], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "finite"):
            api.select_new_points(pool, torch.tensor([1., float("nan")]), existing, 1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            api.select_new_points(pool[:1].repeat(2, 1), torch.ones(2), existing, 1)


if __name__ == "__main__":
    unittest.main()
