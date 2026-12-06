"""Checkpoint metadata must agree with the experiment claimed by an entry."""

import json
from pathlib import Path
import tempfile
import unittest
import torch
from .assessment import load_model
from .protocol import sha, verify_entry


class BindingTests(unittest.TestCase):
    def fixture(self, root, method="rb_state", seed=1, variant="neural"):
        folder = Path(root)
        config = dict(method=method, seed=seed, device="cpu", budget=4000)
        ck = dict(config=config)
        if method == "kkt":
            kind, schema = "pinn", "ch04-instance-v1"
        elif method in ("direct", "alm"):
            kind, schema = "adapted_pinn", "ch04-adaptation-instance-v1"
            ck["refinement"] = dict(blocks=4)
            if variant == "head_selected":
                ck["head_polish"] = dict(head_solves=5)
        elif method.startswith(("fno_", "deeponet_", "fedonet_")):
            kind, schema = "grid_operator", "ch04-operator-adaptation-v2"
            architecture, role = method.rsplit("_", 1)
            config.pop("method")
            config.update(architecture=architecture, role=role)
            ck["stage"] = "neural" if variant == "neural" else "head_polished"
        elif method in ("mimo", "rb_state", "rb_dino"):
            kind, schema = "modal_operator", "ch04-delivery-operator-v1"
            ck["method"] = method
        else:
            kind, schema = "hybrid", "ch04-delivery-hybrid-v1"
            ck["method"] = method
        ck["schema"] = schema
        filename = "neural_best.pt" if kind == "grid_operator" and variant == "neural" else "best.pt"
        entry = dict(
            key=f"{method}_{variant}_s{seed}", method=method, seed=seed,
            variant=variant, kind=kind, directory=str(folder), checkpoint=str(folder / filename),
            track="problem_family" if kind in ("modal_operator", "grid_operator") else "fixed_instance",
        )
        self.save(entry, ck)
        return entry, ck

    def save(self, entry, ck, config=None, run=None):
        folder = Path(entry["directory"])
        torch.save(ck, entry["checkpoint"])
        entry["sha256"] = sha(entry["checkpoint"])
        (folder / "config.json").write_text(json.dumps(ck["config"] if config is None else config))
        (folder / "run.json").write_text(json.dumps(dict(status="completed") if run is None else run))

    def test_valid_declared_stages(self):
        cases = [("kkt", "neural"), ("direct", "neural"), ("alm", "head_selected"),
                 ("fno_state", "neural"), ("deeponet_kkt", "head_polished"),
                 ("rb_dino", "neural"), ("bilevel", "declared_trial")]
        for method, variant in cases:
            with self.subTest(method=method, variant=variant), tempfile.TemporaryDirectory() as tmp:
                entry, ck = self.fixture(tmp, method, variant=variant)
                self.assertEqual(verify_entry(entry), ck)

    def test_copied_seed_is_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry, ck = self.fixture(tmp)
            ck["config"]["seed"] = 0
            self.save(entry, ck)
            for check in (verify_entry, lambda e: load_model(e, "cpu")):
                with self.assertRaisesRegex(ValueError, "seed differs"):
                    check(entry)

    def test_method_and_role_mismatches_are_rejected(self):
        for method in ("kkt", "direct", "rb_state", "bilevel", "fno_state"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                variant = "declared_trial" if method == "bilevel" else "neural"
                entry, ck = self.fixture(tmp, method, variant=variant)
                if method == "fno_state":
                    ck["config"]["role"] = "kkt"
                else:
                    ck["config"]["method"] = "wrong_method"
                self.save(entry, ck)
                with self.assertRaises(ValueError):
                    verify_entry(entry)

    def test_config_and_run_disagreement_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry, ck = self.fixture(tmp)
            changed = dict(ck["config"], budget=12)
            self.save(entry, ck, config=changed)
            with self.assertRaisesRegex(ValueError, "config.json"):
                verify_entry(entry)
            self.save(entry, ck, run=dict(status="completed", config=changed))
            with self.assertRaisesRegex(ValueError, "completed run"):
                verify_entry(entry)

    def test_neural_and_polished_stages_cannot_be_interchanged(self):
        for method, variant in (("fno_state", "neural"), ("direct", "neural"), ("alm", "head_selected")):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                entry, ck = self.fixture(tmp, method, variant=variant)
                if method == "fno_state":
                    ck["stage"] = "head_polished"
                elif method == "direct":
                    ck["head_polish"] = dict(head_solves=1)
                else:
                    ck.pop("head_polish")
                self.save(entry, ck)
                with self.assertRaisesRegex(ValueError, "stage differs"):
                    verify_entry(entry)

    def test_checkpoint_record_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry, ck = self.fixture(tmp)
            ck["unrecorded_mutation"] = True
            torch.save(ck, entry["checkpoint"])
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_entry(entry)


if __name__ == "__main__":
    unittest.main()
