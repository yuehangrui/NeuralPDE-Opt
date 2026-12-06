"""Expected-case audit binding and transactional held-out registration."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import bootstrap
import audit
import heldout
import integrity
import predictors
import registry
from neuralpde_opt.chapter3.operator_training import P1Geometry
from neuralpde_opt.chapter3.reference import save_geometry
from neuralpde_opt.chapter3.reaction_operators import fit_reaction_normalization
from pod import fit_pod, prepare_arrays


SOURCE = bootstrap.ROOT


def bytes_at(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    integrity.dump(path, value)


class ExpectedCaseAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.fixture = Path(cls.temporary.name) / "fixture"
        cls.fixture.mkdir()
        (cls.fixture / "source.py").write_text("fixture source identity\n")
        cls.sources = {"source.py": integrity.sha(cls.fixture / "source.py")}
        cls.row = dict(id="pod__rank_1__s0", family="pod", variant="rank_1", seed=0,
                       path="results/ch03/pod_v1/rank_1/seed_0/run", epochs=2,
                       samples=4, batch=2, dataset="fixed")
        config = integrity.read(SOURCE / "experiments/ch03_pod_v1/config.json")
        config.update(ranks=[1, 2], seeds=[0, 1], epochs=2, batch_size=2,
                      checkpoint_every=1, width=8, depth=1, cpu_threads=1)
        write_json(cls.fixture / "experiments/ch03_pod_v1/config.json", config)
        dataset = cls.fixture / "data/ch03/reaction_v1"
        dataset.mkdir(parents=True)
        save_geometry(dataset / "observation_geometry.npz", 64)
        geometry = P1Geometry(dataset / "observation_geometry.npz")
        t = np.linspace(0, 1, 65)
        field = np.sin(np.pi * t[:, None]) * np.sin(np.pi * t[None, :])
        field[[0, -1], :] = 0
        field[:, [0, -1]] = 0
        data = {}
        for split, amplitudes in (("train", [1., 1.5, 2., 2.5]), ("val", [1.2, 2.2])):
            data[split] = dict(
                c=np.stack([np.full((65, 65), 1 + .1 * index) for index in range(len(amplitudes))]),
                y=np.stack([amplitude * field for amplitude in amplitudes]),
                sample_id=np.asarray([f"reaction-v1:{split}:{index:04d}" for index in range(len(amplitudes))]))
            np.savez_compressed(dataset / (split + ".npz"), **data[split])
        write_json(dataset / "config.json", dict(epsilon=.01))
        write_json(dataset / "manifest.json", {path.name: integrity.sha(path)
                   for path in dataset.iterdir() if path.is_file()})
        for name in ("varmion_v1", "hints_v1"):
            write_json(cls.fixture / f"data/ch03/{name}/manifest.json", {})
        prepared = cls.fixture / "results/ch03/pod_v1"
        prepared.mkdir(parents=True)
        basis = fit_pod(data["train"], geometry, 1)
        norm = fit_reaction_normalization(data["train"], geometry)
        np.savez_compressed(prepared / "basis.npz", **basis)
        write_json(prepared / "normalization.json", norm)
        arrays = prepare_arrays(data, basis, geometry, norm, 1, config["sensor_stride"])
        cls.job = dict(case=cls.row, epochs=2, smoke_only=False, sources=cls.sources)
        for name in ("reaction_v1", "varmion_v1", "hints_v1"):
            cls.job[name] = integrity.sha(cls.fixture / f"data/ch03/{name}/manifest.json")
        run = cls.fixture / cls.row["path"]
        run.parent.mkdir(parents=True)
        write_json(run.parent / "job.json", cls.job)
        trainer = bootstrap.module("workflow_repair_pod_fixture", "experiments/ch03_pod_v1/train.py")
        with contextlib.redirect_stdout(io.StringIO()):
            state = trainer.train_one(run, config, arrays, np.sqrt(basis["eigenvalues"][:1]),
                                      1, 0, cls.job)
            trainer.finish_one(run, state, config, arrays, basis, 1, data, geometry)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "workspace"
        shutil.copytree(self.fixture, self.root)
        self.row = copy.deepcopy(type(self).row)
        self.run = self.root / self.row["path"]
        self.rows = patch.object(audit, "runs", return_value=[self.row]).start()
        self.addCleanup(patch.stopall)
        patch.object(audit, "ROOT", self.root).start()
        patch.object(audit, "source_manifest", return_value=self.sources).start()
        patch.object(predictors, "ROOT", self.root).start()

    def test_untampered_real_pod_fixture_passes_cpu_reload_without_writes(self):
        before = bytes_at(self.root)
        result = audit.audit_run(self.row, reload=True)
        self.assertTrue(result["expected_identity_verified"])
        self.assertEqual(result["seed"], 0)
        self.assertAlmostEqual(result["val_l2"], result["reloaded_val_l2"], places=6)
        self.assertEqual(bytes_at(self.root), before)

    def copied_case(self, row):
        target = self.root / row["path"]
        target.parent.mkdir(parents=True)
        shutil.copytree(self.run, target)
        job = copy.deepcopy(self.job)
        job["case"] = row
        write_json(target.parent / "job.json", job)
        self.rows.return_value = [row]
        integrity.verify(target)
        return target

    def test_certified_seed_copy_is_rejected_before_prediction(self):
        row = dict(self.row, seed=1, id="pod__rank_1__s1",
                   path="results/ch03/pod_v1/rank_1/seed_1/run")
        target = self.copied_case(row)
        before = bytes_at(target)
        with patch.object(audit, "predict") as predict, self.assertRaisesRegex(ValueError, "Checkpoint seed"):
            audit.audit_run(row, reload=True)
        predict.assert_not_called()
        self.assertEqual(bytes_at(target), before)

    def test_certified_other_rank_copy_is_rejected_before_prediction(self):
        row = dict(self.row, variant="rank_2", id="pod__rank_2__s0",
                   path="results/ch03/pod_v1/rank_2/seed_0/run")
        self.copied_case(row)
        with patch.object(audit, "predict") as predict, self.assertRaisesRegex(ValueError, "POD rank"):
            audit.audit_run(row, reload=True)
        predict.assert_not_called()

    def change_identity_and_recertify(self, change):
        for name in ("best.pt", "last.pt"):
            saved = torch.load(self.run / name, map_location="cpu", weights_only=True)
            change(saved["identity"])
            torch.save(saved, self.run / name)
        write_json(self.run / "identity.json", saved["identity"])
        integrity.certify(self.run)
        integrity.verify(self.run)

    def test_coherent_wrong_variant_identity_with_valid_hashes_is_rejected(self):
        self.change_identity_and_recertify(lambda identity: identity["case"].update(variant="rank_2"))
        with patch.object(audit, "predict") as predict, self.assertRaisesRegex(ValueError, "case/configuration"):
            audit.audit_run(self.row, reload=True)
        predict.assert_not_called()

    def test_coherent_wrong_configuration_with_valid_hashes_is_rejected(self):
        self.change_identity_and_recertify(lambda identity: identity["config"].update(learning_rate=.2))
        with self.assertRaisesRegex(ValueError, "case/configuration"):
            audit.audit_run(self.row)

    def test_job_source_change_has_no_legacy_bypass(self):
        job = integrity.read(self.run.parent / "job.json")
        job["sources"] = {"legacy-source.py": "previous"}
        write_json(self.run.parent / "job.json", job)
        with self.assertRaisesRegex(ValueError, "expected case/source/data"):
            audit.audit_run(self.row)

    def test_all_registry_families_use_their_existing_configuration_schema(self):
        names = ["configs/ch03_reaction_training_v1.json"] + [
            f"experiments/{name}/config.json" for name in registry.EXPERIMENTS]
        for name in names:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SOURCE / name, target)
        for row in registry.runs():
            with self.subTest(case=row["id"]):
                config = audit._expected_config(row)
                self.assertEqual(config["epochs"], row["epochs"])
                self.assertEqual(config["batch_size"], row["batch"])


class RegistrationTransactionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "workspace"
        self.root.mkdir()
        (self.root / "source.py").write_text("registered source\n")
        self.sources = {"source.py": integrity.sha(self.root / "source.py")}
        self.rows = registry.runs()
        records = []
        for row in self.rows:
            folder = self.root / row["path"]
            folder.mkdir(parents=True)
            (folder / "best.pt").write_bytes(("selected:" + row["id"]).encode())
            write_json(folder.parent / "job.json", dict(case=row, sources=self.sources))
            integrity.certify(folder)
            records.append(dict(row, best_sha256=integrity.sha(folder / "best.pt"),
                                job_sha256=integrity.sha(folder.parent / "job.json"),
                                expected_identity_verified=True))
        self.audit = self.root / "results/ch03/final_v1_support/training_audit.json"
        write_json(self.audit, dict(passed=True, count=57, runs=records,
                                   sources=self.sources, test_arrays_read=False))
        self.output = self.root / "results/ch03/final_test_v1"
        self.addCleanup(patch.stopall)
        patch.object(heldout, "ROOT", self.root).start()
        patch.object(heldout, "runs", return_value=self.rows).start()
        patch.object(heldout, "source_manifest", return_value=self.sources).start()

    def test_missing_prerequisite_leaves_no_directory_or_byte_changes(self):
        self.audit.unlink()
        before = bytes_at(self.root)
        with self.assertRaises(FileNotFoundError):
            heldout.register(self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(bytes_at(self.root), before)

    def test_failed_or_stale_audit_is_rejected_before_output_creation(self):
        record = integrity.read(self.audit)
        record["sources"] = {"old.py": "old"}
        write_json(self.audit, record)
        before = bytes_at(self.root)
        with self.assertRaisesRegex(ValueError, "Fresh training audit"):
            heldout.register(self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(bytes_at(self.root), before)

    def test_selected_checkpoint_drift_is_rejected_before_output_creation(self):
        folder = self.root / self.rows[0]["path"]
        (folder / "best.pt").write_bytes(b"new selected weights")
        integrity.certify(folder)
        before = bytes_at(self.root)
        with self.assertRaisesRegex(ValueError, "weights or job changed"):
            heldout.register(self.output)
        self.assertEqual(bytes_at(self.root), before)

    def test_protocol_write_failure_cleans_staging_and_retry_succeeds(self):
        original = heldout.dump

        def interrupted(path, value):
            original(path, value)
            if Path(path).name == "protocol.json":
                raise RuntimeError("injected protocol interruption")

        with patch.object(heldout, "dump", interrupted), self.assertRaisesRegex(RuntimeError, "protocol interruption"):
            heldout.register(self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.output.parent.glob(".final_test_v1.register-*")), [])
        self.assertTrue(self.output.with_name(".final_test_v1.register.lock").is_file())
        protocol = heldout.register(self.output)
        self.assertEqual(heldout.protocol_at(self.output), protocol)

    def test_marker_failure_cleans_staging_and_retry_succeeds(self):
        with patch.object(heldout.os, "fsync", side_effect=OSError("injected marker failure")), \
                self.assertRaisesRegex(OSError, "marker failure"):
            heldout.register(self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.output.parent.glob(".final_test_v1.register-*")), [])
        heldout.register(self.output)
        self.assertTrue((self.output / "REGISTERED").is_file())

    def test_concurrent_owner_is_refused_without_committing_or_mutating_output(self):
        with heldout._registration_lock(self.output):
            before = bytes_at(self.root)
            with self.assertRaisesRegex(RuntimeError, "Another process owns"):
                heldout.register(self.output)
            self.assertEqual(bytes_at(self.root), before)
            self.assertFalse(self.output.exists())
        heldout.register(self.output)

    def test_identical_registered_retry_is_read_only(self):
        protocol = heldout.register(self.output)
        before = bytes_at(self.root)
        self.assertEqual(heldout.register(self.output), protocol)
        self.assertEqual(bytes_at(self.root), before)

    def test_unknown_nonempty_directory_is_preserved(self):
        self.output.mkdir()
        (self.output / "summary.md").write_text("unrelated historical summary")
        before = bytes_at(self.root)
        with self.assertRaisesRegex(ValueError, "Unidentified nonempty"):
            heldout.register(self.output)
        self.assertEqual(bytes_at(self.root), before)

    def test_legacy_empty_directory_can_be_recovered(self):
        self.output.mkdir()
        heldout.register(self.output)
        self.assertTrue((self.output / "REGISTERED").is_file())

    def test_registered_source_or_weights_drift_never_rewrites_identity(self):
        heldout.register(self.output)
        before = bytes_at(self.output)
        source = self.root / "source.py"
        source.write_text("changed source\n")
        with self.assertRaises(ValueError):
            heldout.register(self.output)
        self.assertEqual(bytes_at(self.output), before)
        source.write_text("registered source\n")
        (self.root / self.rows[0]["path"] / "best.pt").write_bytes(b"changed weights")
        with self.assertRaisesRegex(ValueError, "Selected weights changed"):
            heldout.register(self.output)
        self.assertEqual(bytes_at(self.output), before)

    def test_real_source_manifest_pins_post_registration_generation_config(self):
        source = self.root / "src/numerical_fixture.py"
        source.parent.mkdir()
        source.write_text("registered numerical fixture\n")
        config_path = self.root / "configs/ch03_reaction_v1.json"
        write_json(config_path, dict(reaction=dict(modes=8, length_scale=.25)))
        # Use the production manifest collector, rather than a manually pinned
        # map, so a future omission of root configs makes this regression fail.
        with patch.object(registry, "ROOT", self.root), \
                patch.object(heldout, "source_manifest", registry.source_manifest):
            sources = registry.source_manifest()
            self.assertIn("configs/ch03_reaction_v1.json", sources)
            receipt = integrity.read(self.audit)
            receipt["sources"] = sources
            for row, record in zip(self.rows, receipt["runs"]):
                job_path = (self.root / row["path"]).parent / "job.json"
                job = integrity.read(job_path)
                job["sources"] = sources
                write_json(job_path, job)
                record["job_sha256"] = integrity.sha(job_path)
            write_json(self.audit, receipt)
            protocol = heldout.register(self.output)
            before = bytes_at(self.output)
            write_json(config_path, dict(reaction=dict(modes=8, length_scale=.4)))
            self.assertNotEqual(protocol["sources"], registry.source_manifest())
            with self.assertRaises(ValueError):
                heldout.protocol_at(self.output)
            with self.assertRaises(ValueError):
                heldout.register(self.output)
            self.assertEqual(bytes_at(self.output), before)

    def test_book_finish_validates_registration_even_when_directory_exists(self):
        spec = importlib.util.spec_from_file_location("workflow_repair_book", SOURCE / "book_ch03.py")
        book = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(book)
        self.output.mkdir()
        with patch.object(book, "ROOT", self.root), patch.object(sys, "argv", ["book_ch03", "finish"]), \
                patch.object(heldout, "generate") as generate, patch("evaluation.run") as evaluate:
            book.main()
        self.assertTrue((self.output / "REGISTERED").is_file())
        generate.assert_called_once_with(self.output)
        evaluate.assert_called_once_with(self.output)


if __name__ == "__main__":
    unittest.main()
