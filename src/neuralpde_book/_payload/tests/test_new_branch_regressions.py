"""Server-only regressions for the newly migrated representative branches.

Put the migrated payload root and its ``src`` directory on PYTHONPATH.  These
tests import the selected payload normally; they do not modify import paths or
run the older local completion tree.  Do not execute them on the local machine.
"""

from pathlib import Path

import pytest
import torch

from chapters.ch04_temporal.temporal import TemporalConfig, TemporalHybrid
from experiments.ch03_strong_operator import strong_operator
from experiments.ch03_strong_operator import workflow as strong_workflow
from experiments.ch03_strong_operator.model import CoordinateDeepONet


def _small_temporal_config(**changes):
    values = {
        "n_elements": 2,
        "time_steps": 1,
        "t_final": 0.125,
        "theta": 1.0,
        "hidden_width": 1,
        "hidden_depth": 1,
        "newton_iterations": 8,
        "newton_tolerance": 1e-5,
        "quadrature_order": 2,
        "dtype": "float64",
    }
    values.update(changes)
    return TemporalConfig(**values)


def _zero_closure(model):
    """Keep checkpoint regressions independent of random Newton initialisation."""
    with torch.no_grad():
        for parameter in model.net.parameters():
            parameter.zero_()


@pytest.mark.parametrize(
    "configured_dtype,effective_dtype",
    [("float64", torch.float32), ("float32", torch.float64)],
)
def test_temporal_checkpoint_preserves_explicit_effective_dtype(
    tmp_path, configured_dtype, effective_dtype
):
    """An explicit dtype must survive save/load instead of reverting to config."""
    problem = TemporalHybrid(
        _small_temporal_config(dtype=configured_dtype), dtype=effective_dtype
    )
    _zero_closure(problem)
    checkpoint = tmp_path / "effective-dtype.pt"
    problem.save_checkpoint(checkpoint, problem.exact_trajectory())

    restored = TemporalHybrid.load_checkpoint(checkpoint)

    assert restored.dtype == effective_dtype
    assert restored.mesh.mass.dtype == effective_dtype
    assert restored.net.pack().dtype == effective_dtype
    torch.testing.assert_close(restored.net.pack(), problem.net.pack(), rtol=0, atol=0)
    assert restored.verify_checkpoint()["passed"]


def test_temporal_builtin_checkpoint_can_be_saved_again_after_reload(tmp_path):
    """Reloading the built-in initial state must retain the checkpoint lifecycle."""
    problem = TemporalHybrid(_small_temporal_config())
    _zero_closure(problem)
    observations = problem.exact_trajectory()
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    problem.save_checkpoint(first, observations)

    restored = TemporalHybrid.load_checkpoint(first)
    restored.save_checkpoint(second, observations)

    reloaded_again = TemporalHybrid.load_checkpoint(second)
    torch.testing.assert_close(
        reloaded_again.net.pack(), problem.net.pack(), rtol=0, atol=0
    )
    assert reloaded_again.verify_checkpoint()["passed"]


@pytest.mark.parametrize("field", ["width", "latent_dim"])
@pytest.mark.parametrize("invalid_size", [1, 3])
def test_strong_config_rejects_sizes_below_the_model_minimum(field, invalid_size):
    """Reject unusable architectures during configuration validation."""
    config_path = Path(strong_operator.__file__).with_name("config_tiny.json")
    config = strong_operator.load_config(config_path)
    config[field] = invalid_size

    with pytest.raises(ValueError, match=field):
        strong_operator.validate_config(config)


def test_strong_config_accepts_the_model_minimum_sizes():
    """The validated lower boundary must build a usable operator."""
    config_path = Path(strong_operator.__file__).with_name("config_tiny.json")
    config = strong_operator.load_config(config_path)
    config.update(width=4, latent_dim=4)
    config = strong_operator.validate_config(config)

    model = CoordinateDeepONet(width=config["width"], latent_dim=config["latent_dim"])
    prediction = model(strong_operator.sample_pde_inputs(1, 2, seed=0))

    assert prediction.shape == (1, 3, 3)
    assert torch.isfinite(prediction).all()


@pytest.fixture
def isolated_strong_payload(tmp_path, monkeypatch):
    """Exercise the real tree hasher against a temporary source/runtime tree."""
    root = tmp_path / "payload"
    source_files = {
        "experiments/ch03_strong_operator/model.py": "MODEL_VERSION = 1\n",
        "experiments/ch03_strong_operator/config.json": '{"width": 8}\n',
        "src/neuralpde_opt/chapter3/data.py": "DATA_PROTOCOL = 1\n",
    }
    for relative, contents in source_files.items():
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(strong_workflow, "_payload_root", lambda: root)
    return root


@pytest.mark.parametrize(
    "runtime_directory",
    ["data", "results", "logs", "verification", "development", ".pytest_cache"],
)
def test_strong_source_identity_ignores_created_and_changed_runtime_artifacts(
    isolated_strong_payload, runtime_directory
):
    """Training outputs and logs must not invalidate the training source hash."""
    baseline = strong_workflow.source_identity()
    artifact = isolated_strong_payload / runtime_directory / "nested" / "runtime.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"step": 1}\n', encoding="utf-8")

    assert strong_workflow.source_identity() == baseline

    artifact.write_text('{"step": 2}\n', encoding="utf-8")
    assert strong_workflow.source_identity() == baseline


@pytest.mark.parametrize(
    "relative_source",
    [
        "experiments/ch03_strong_operator/model.py",
        "experiments/ch03_strong_operator/config.json",
        "src/neuralpde_opt/chapter3/data.py",
    ],
)
def test_strong_source_identity_detects_source_and_protocol_changes(
    isolated_strong_payload, relative_source
):
    """Excluding runtime data must retain real source and configuration binding."""
    baseline = strong_workflow.source_identity()
    source = isolated_strong_payload / relative_source
    original = source.read_text(encoding="utf-8")
    source.write_text(original + "\n", encoding="utf-8")

    assert strong_workflow.source_identity() != baseline


def test_strong_lifecycle_allows_the_payload_results_directory(isolated_strong_payload):
    """The common extension results tree must support train/evaluate/verify."""
    config_path = Path(strong_operator.__file__).with_name("config_tiny.json")
    run = isolated_strong_payload / "results" / "strong-operator-smoke"

    strong_workflow.train_run(config_path, run, seed=0, device="cpu")
    strong_workflow.evaluate_run(run, device="cpu")
    verified = strong_workflow.verify_run(run, device="cpu")

    assert verified["status"] == "identity_verified"
