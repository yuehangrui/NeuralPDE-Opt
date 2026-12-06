"""Train, independently evaluate, reload, and verify a strong-form operator."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
from typing import Mapping

import torch

from .model import CoordinateDeepONet
from .strong_operator import (
    BOUNDARY_QUADRATURE_ID,
    BULK_QUADRATURE_ID,
    load_config,
    sample_pde_inputs,
    strong_objective,
)


RUN_SCHEMA = "ch03-strong-operator-run-v1"
EVALUATION_SCHEMA = "ch03-strong-operator-evaluation-v1"
COMPLETE_SCHEMA = "ch03-strong-operator-complete-v1"
RUNTIME_DIRS = frozenset({"data", "development", "logs", "reports", "results", "verification"})
CACHE_DIRS = frozenset({"__pycache__", ".pytest_cache"})
RUNTIME_FILES = frozenset({"PAYLOAD_MANIFEST.json", "CURRENT_TASK.json", "WORKSPACE.json", ".book-running.lock"})


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _atomic_json(path: Path, value: object) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(_json_bytes(value))
    os.replace(temp, path)


def _atomic_torch_save(path: Path, value: object) -> None:
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def _payload_root() -> Path:
    return Path(__file__).resolve().parents[2]


def source_identity() -> str:
    """Hash payload sources and protocols, excluding declared runtime artifacts."""

    root = _payload_root().resolve()
    entries = {}
    for directory, directories, names in os.walk(root, followlinks=False):
        folder = Path(directory)
        relative = folder.relative_to(root)
        directories[:] = [
            name for name in directories
            if name not in CACHE_DIRS
            and (relative.parts or name not in RUNTIME_DIRS)
        ]
        for name in names:
            if name.endswith((".pyc", ".pyo")) or (not relative.parts and name in RUNTIME_FILES):
                continue
            path = folder / name
            if path.is_file():
                entries[path.relative_to(root).as_posix()] = sha256_file(path)
    canonical = "".join(f"{name}:{entries[name]}\n" for name in sorted(entries))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _device_info(device: torch.device) -> dict[str, object]:
    result: dict[str, object] = {
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }
    if device.type == "cuda":
        result["cuda_device_name"] = torch.cuda.get_device_name(device)
    return result


def _validate_device(device: str | torch.device) -> torch.device:
    result = torch.device(device)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if result.type not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    return result


def _new_model(config: Mapping[str, object], device: torch.device) -> CoordinateDeepONet:
    return CoordinateDeepONet(
        width=int(config["width"]), latent_dim=int(config["latent_dim"])
    ).to(device=device, dtype=torch.float32)


def _move_inputs(inputs: Mapping[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }


def _evaluate_grid(
    model: CoordinateDeepONet,
    config: Mapping[str, object],
    *,
    seed: int,
    count: int,
    n: int,
    device: torch.device,
) -> dict[str, object]:
    batch_size = int(config["eval_batch_size"])
    sums = {"total": 0.0, "bulk": 0.0, "boundary": 0.0, "data": 0.0}
    ids: list[str] = []
    parameters: list[list[float]] = []
    for start in range(0, count, batch_size):
        size = min(batch_size, count - start)
        inputs = sample_pde_inputs(
            size, n, seed=seed, start_index=start, device=device, dtype=torch.float32
        )
        prediction = model(inputs)
        total, bulk, boundary, data = strong_objective(
            prediction,
            inputs,
            epsilon=float(config["epsilon"]),
            boundary_weight=float(config["boundary_weight"]),
            data_weight=float(config["data_weight"]),
            return_data=True,
        )
        values = {
            "total": total,
            "bulk": bulk,
            "boundary": boundary,
            "data": data,
        }
        for name, value in values.items():
            if not torch.isfinite(value):
                raise RuntimeError(f"nonfinite {name} loss during evaluation")
            sums[name] += float(value.detach().cpu()) * size
        ids.extend(inputs["sample_id"])
        parameters.extend(inputs["input_parameters"].detach().cpu().tolist())
    canonical_parameters = _json_bytes(parameters)
    return {
        "grid_n": n,
        "num_inputs": count,
        "sample_ids": ids,
        "sample_ids_sha256": hashlib.sha256(_json_bytes(ids)).hexdigest(),
        "input_parameters_sha256": hashlib.sha256(canonical_parameters).hexdigest(),
        "bulk_l2_squared": sums["bulk"] / count,
        "boundary_l2_squared": sums["boundary"] / count,
        "data_l2_squared": sums["data"] / count,
        "total_objective": sums["total"] / count,
    }


def _run_files(run_dir: Path) -> dict[str, Path]:
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise ValueError("run path must be a real directory, not a symlink")
    names = ("run.json", "COMPLETE", "config.json", "checkpoint.pt", "history.json")
    result = {name: run_dir / name for name in names}
    for name, path in result.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"required run artifact is missing or symlinked: {name}")
    return result


def _load_and_check_run(run_dir: str | Path, device: torch.device):
    root = Path(run_dir).absolute()
    if root.is_symlink():
        raise ValueError("run path must not be a symlink")
    root = root.resolve()
    files = _run_files(root)
    manifest = json.loads(files["run.json"].read_text(encoding="utf-8"))
    if manifest.get("schema") != RUN_SCHEMA or manifest.get("status") != "trained_pending_science":
        raise ValueError("run manifest has an unsupported schema or is not complete")
    certificate = json.loads(files["COMPLETE"].read_text(encoding="utf-8"))
    if certificate != {
        "schema": COMPLETE_SCHEMA,
        "run_manifest_sha256": sha256_file(files["run.json"]),
    }:
        raise ValueError("run completion certificate does not match the manifest")
    if manifest.get("source_identity") != source_identity():
        raise ValueError("run source identity differs from the current experiment code")
    if manifest.get("artifacts") != {
        "config.json": sha256_file(files["config.json"]),
        "checkpoint.pt": sha256_file(files["checkpoint.pt"]),
        "history.json": sha256_file(files["history.json"]),
    }:
        raise ValueError("one or more run artifacts changed after training")
    config = load_config(files["config.json"])
    if config != manifest.get("config"):
        raise ValueError("saved config differs from the run manifest")
    if hashlib.sha256(_json_bytes(config)).hexdigest() != manifest.get("config_identity"):
        raise ValueError("saved configuration identity changed")
    seed = manifest.get("seed")
    if type(seed) is not int or seed not in config["seeds"]:
        raise ValueError("run seed is outside the frozen training seeds")
    refinement_steps=int(config.get("refinement",{}).get("steps",0))
    expected_steps = refinement_steps + int(config["epochs"]) * math.ceil(
        int(config["train_inputs"]) / int(config["batch_size"])
    )
    if manifest.get("optimizer_steps") != expected_steps or manifest.get("epochs_completed") != config["epochs"]:
        raise ValueError("run manifest does not record the frozen optimizer budget")
    history = json.loads(files["history.json"].read_text(encoding="utf-8"))
    if manifest.get("refinement_steps_completed",0)!=refinement_steps:
        raise ValueError("refinement optimizer budget is incomplete")
    if not isinstance(history, list) or len(history) != config["epochs"]+refinement_steps:
        raise ValueError("training history does not cover the frozen epoch budget")
    if any(
        row.get("epoch") != index
        or row.get("optimizer_steps") != min(index,config["epochs"]) * math.ceil(int(config["train_inputs"]) / int(config["batch_size"])) + max(0,index-config["epochs"])
        or row.get("stage") != ("adam" if index<=config["epochs"] else "lbfgs")
        or not math.isfinite(float(row.get("validation_objective", math.nan)))
        for index, row in enumerate(history, start=1)
    ):
        raise ValueError("training history has missing steps or nonfinite validation objectives")
    selected = min(history, key=lambda row: row["validation_objective"])
    if selected["epoch"] != manifest.get("best_epoch") or not math.isclose(
        float(selected["validation_objective"]),
        float(manifest.get("best_validation_objective", math.nan)),
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    ):
        raise ValueError("selected checkpoint does not match validation history")
    validation_inputs = sample_pde_inputs(
        int(config["validation_inputs"]), int(config["grid_n"]),
        seed=int(config["validation_seed"]), device="cpu", dtype=torch.float32,
    )
    expected_validation_ids = hashlib.sha256(
        _json_bytes(validation_inputs["sample_id"])
    ).hexdigest()
    expected_validation_parameters = hashlib.sha256(
        _json_bytes(validation_inputs["input_parameters"].tolist())
    ).hexdigest()
    if (
        manifest.get("validation_sample_ids_sha256") != expected_validation_ids
        or manifest.get("validation_parameters_sha256") != expected_validation_parameters
        or selected.get("validation_sample_ids_sha256") != expected_validation_ids
        or selected.get("validation_parameters_sha256") != expected_validation_parameters
    ):
        raise ValueError("validation input population identity differs from the frozen protocol")
    train_inputs = sample_pde_inputs(
        int(config["train_inputs"]), int(config["grid_n"]), seed=seed,
        device="cpu", dtype=torch.float32,
    )
    if (
        manifest.get("training_sample_ids") != list(train_inputs["sample_id"])
        or manifest.get("training_sample_ids_sha256")
        != hashlib.sha256(_json_bytes(train_inputs["sample_id"])).hexdigest()
        or manifest.get("training_parameters_sha256")
        != hashlib.sha256(_json_bytes(train_inputs["input_parameters"].tolist())).hexdigest()
    ):
        raise ValueError("training input identity differs from the frozen sampler")
    checkpoint = torch.load(files["checkpoint.pt"], map_location=device, weights_only=True)
    expected = {
        "schema": RUN_SCHEMA,
        "source_identity": manifest["source_identity"],
        "config_identity": manifest["config_identity"],
        "seed": manifest["seed"],
        "architecture": manifest["architecture"],
        "best_epoch": manifest["best_epoch"],
    }
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ValueError("checkpoint identity differs from its run manifest")
    model = _new_model(config, device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return root, files, manifest, config, model


def train_run(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int,
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    """Train one frozen seed and write an identity-bound inference checkpoint."""

    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    if type(seed) is not int or seed not in config["seeds"]:
        raise ValueError("seed must be one of the frozen training seeds")
    device = _validate_device(device)
    output = Path(output_dir).absolute()
    if output.is_symlink() or output.exists():
        raise FileExistsError("output directory must be new and must not be a symlink")
    if any(parent.is_symlink() for parent in output.parents):
        raise ValueError("output directory must not traverse a symlink")
    output = output.resolve()
    try:
        relative_output = output.relative_to(_payload_root().resolve())
    except ValueError:
        pass
    else:
        if not relative_output.parts or relative_output.parts[0] != "results":
            raise ValueError("outputs inside the payload must be in its results directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=False)

    source_hash = source_identity()
    shutil.copyfile(config_path, output / "config.json")
    config_identity = hashlib.sha256(_json_bytes(config)).hexdigest()
    train_inputs = sample_pde_inputs(
        int(config["train_inputs"]),
        int(config["grid_n"]),
        seed=seed,
        device=device,
        dtype=torch.float32,
    )
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    # Reinitialize after setting the seed, so the same seed fixes model weights.
    model = _new_model(config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    order_generator = torch.Generator(device="cpu").manual_seed(seed + 17011)
    best_score = math.inf
    best_epoch = 0
    best_state = None
    history: list[dict[str, object]] = []
    train_count = int(config["train_inputs"])
    batch_size = int(config["batch_size"])
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        order = torch.randperm(train_count, generator=order_generator)
        train_total = 0.0
        visits = 0
        for begin in range(0, train_count, batch_size):
            indices = order[begin : begin + batch_size]
            idx = indices.tolist()
            batch_inputs = {
                key: value.index_select(0, indices.to(value.device))
                if isinstance(value, torch.Tensor)
                else tuple(value[i] for i in idx)
                for key, value in train_inputs.items()
            }
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_inputs)
            total, _, _, _ = strong_objective(
                prediction,
                batch_inputs,
                epsilon=float(config["epsilon"]),
                boundary_weight=float(config["boundary_weight"]),
                data_weight=float(config["data_weight"]),
                return_data=True,
            )
            if not torch.isfinite(total):
                raise RuntimeError("nonfinite strong-operator training objective")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, error_if_nonfinite=True)
            optimizer.step()
            train_total += float(total.detach().cpu()) * len(idx)
            visits += len(idx)

        model.eval()
        with torch.no_grad():
            validation = _evaluate_grid(
                model,
                config,
                seed=int(config["validation_seed"]),
                count=int(config["validation_inputs"]),
                n=int(config["grid_n"]),
                device=device,
            )
        row: dict[str, float | int] = {
            "epoch": epoch,
            "stage": "adam",
            "optimizer_steps": math.ceil(train_count / batch_size) * epoch,
            "train_objective": train_total / visits,
            "validation_objective": float(validation["total_objective"]),
            "validation_bulk_l2_squared": float(validation["bulk_l2_squared"]),
            "validation_boundary_l2_squared": float(validation["boundary_l2_squared"]),
            "validation_sample_ids_sha256": validation["sample_ids_sha256"],
            "validation_parameters_sha256": validation["input_parameters_sha256"],
        }
        history.append(row)
        if row["validation_objective"] < best_score:
            best_score = float(row["validation_objective"])
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    refinement=config.get("refinement")
    if refinement:
        # Refine the same label-free physics objective over all training inputs.
        # Validation residual, never the independent reference error, selects weights.
        model.load_state_dict(best_state)
        quasi_newton=torch.optim.LBFGS(
            model.parameters(),lr=refinement["learning_rate"],max_iter=refinement["max_iter"],
            max_eval=refinement["max_eval"],history_size=refinement["history_size"],
            tolerance_grad=refinement["tolerance_grad"],tolerance_change=refinement["tolerance_change"],
            line_search_fn="strong_wolfe")
        evaluations=0
        def closure():
            nonlocal evaluations
            quasi_newton.zero_grad(set_to_none=True)
            total,_,_=strong_objective(model(train_inputs),train_inputs,
                                       epsilon=float(config["epsilon"]),
                                       boundary_weight=float(config["boundary_weight"]))
            if not torch.isfinite(total):
                raise RuntimeError("nonfinite strong-operator refinement objective")
            total.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("nonfinite strong-operator refinement gradient")
            evaluations+=1
            return total
        for step in range(1,refinement["steps"]+1):
            model.train()
            quasi_newton.step(closure)
            model.eval()
            with torch.no_grad():
                train_value=strong_objective(model(train_inputs),train_inputs,epsilon=float(config["epsilon"]),
                                              boundary_weight=float(config["boundary_weight"]))[0]
                validation=_evaluate_grid(model,config,seed=int(config["validation_seed"]),
                    count=int(config["validation_inputs"]),n=int(config["grid_n"]),device=device)
            epoch=int(config["epochs"])+step
            row={"epoch":epoch,"stage":"lbfgs","optimizer_steps":int(config["epochs"])*math.ceil(train_count/batch_size)+step,
                 "closure_evaluations":evaluations,"train_objective":float(train_value.cpu()),
                 "validation_objective":float(validation["total_objective"]),
                 "validation_bulk_l2_squared":float(validation["bulk_l2_squared"]),
                 "validation_boundary_l2_squared":float(validation["boundary_l2_squared"]),
                 "validation_sample_ids_sha256":validation["sample_ids_sha256"],
                 "validation_parameters_sha256":validation["input_parameters_sha256"]}
            history.append(row)
            if row["validation_objective"]<best_score:
                best_score=float(row["validation_objective"])
                best_epoch=epoch
                best_state={name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("training did not produce a finite selected checkpoint")
    expected_steps = int(config["epochs"]) * math.ceil(train_count / batch_size) + int(config.get("refinement",{}).get("steps",0))
    _atomic_json(output / "history.json", history)
    architecture = model.architecture()
    _atomic_torch_save(
        output / "checkpoint.pt",
        {
            "schema": RUN_SCHEMA,
            "source_identity": source_hash,
            "config_identity": config_identity,
            "seed": seed,
            "architecture": architecture,
            "best_epoch": best_epoch,
            "state_dict": best_state,
        },
    )
    manifest = {
        "schema": RUN_SCHEMA,
        "status": "trained_pending_science",
        "branch_id": "ch03_strong_operator",
        "seed": seed,
        "source_identity": source_hash,
        "config_identity": config_identity,
        "config": config,
        "architecture": architecture,
        "best_epoch": best_epoch,
        "best_validation_objective": best_score,
        "validation_sample_ids_sha256": history[best_epoch - 1]["validation_sample_ids_sha256"],
        "validation_parameters_sha256": history[best_epoch - 1]["validation_parameters_sha256"],
        "epochs_completed": int(config["epochs"]),
        "refinement_steps_completed": int(config.get("refinement",{}).get("steps",0)),
        "optimizer_steps": expected_steps,
        "training_sample_ids": list(train_inputs["sample_id"]),
        "training_sample_ids_sha256": hashlib.sha256(_json_bytes(train_inputs["sample_id"])).hexdigest(),
        "training_parameters_sha256": hashlib.sha256(
            _json_bytes(train_inputs["input_parameters"].detach().cpu().tolist())
        ).hexdigest(),
        "runtime": _device_info(device),
        "quadrature": {
            "bulk": BULK_QUADRATURE_ID,
            "boundary": BOUNDARY_QUADRATURE_ID,
        },
        "artifacts": {
            "config.json": sha256_file(output / "config.json"),
            "checkpoint.pt": sha256_file(output / "checkpoint.pt"),
            "history.json": sha256_file(output / "history.json"),
        },
    }
    _atomic_json(output / "run.json", manifest)
    _atomic_json(
        output / "COMPLETE",
        {"schema": COMPLETE_SCHEMA, "run_manifest_sha256": sha256_file(output / "run.json")},
    )
    return manifest


def _fresh_evaluation(manifest: Mapping[str, object], config: Mapping[str, object], model: CoordinateDeepONet, device: torch.device) -> dict[str, object]:
    grid_results = []
    all_ids = None
    all_parameter_hash = None
    for n in config["independent_grids"]:
        result = _evaluate_grid(
            model,
            config,
            seed=int(config["heldout_seed"]),
            count=int(config["heldout_inputs"]),
            n=int(n),
            device=device,
        )
        if all_ids is None:
            all_ids = result["sample_ids"]
            all_parameter_hash = result["input_parameters_sha256"]
        elif result["sample_ids"] != all_ids:
            raise RuntimeError("held-out continuous input IDs changed across grids")
        elif result["input_parameters_sha256"] != all_parameter_hash:
            raise RuntimeError("held-out continuous input parameter hashes changed across grids")
        grid_results.append(result)
    result = {
        "schema": EVALUATION_SCHEMA,
        "branch_id": manifest["branch_id"],
        "seed": manifest["seed"],
        "source_identity": manifest["source_identity"],
        "config_identity": manifest["config_identity"],
        "checkpoint_sha256": manifest["artifacts"]["checkpoint.pt"],
        "run_manifest_sha256": hashlib.sha256(_json_bytes(dict(manifest))).hexdigest(),
        "heldout_seed": int(config["heldout_seed"]),
        "heldout_sample_ids": all_ids,
        "input_distribution": config["input_distribution"],
        "quadrature": {
            "bulk": BULK_QUADRATURE_ID,
            "boundary": BOUNDARY_QUADRATURE_ID,
        },
        "grid_results": grid_results,
    }
    if config.get("scientific_profile"):
        from .scientific import assess_model
        result["accuracy"] = assess_model(model, config, training_seed=int(manifest["seed"]))
    return result


def _reports_match(saved: object, fresh: object, *, tolerance: float = 1.0e-5) -> bool:
    """Compare JSON report trees exactly except for small backend roundoff."""

    if isinstance(saved, bool) or isinstance(fresh, bool):
        return saved is fresh
    if isinstance(saved, (int, float)) and isinstance(fresh, (int, float)):
        return math.isclose(float(saved), float(fresh), rel_tol=tolerance, abs_tol=tolerance)
    if isinstance(saved, dict) and isinstance(fresh, dict):
        return saved.keys() == fresh.keys() and all(
            _reports_match(saved[key], fresh[key], tolerance=tolerance) for key in saved
        )
    if isinstance(saved, list) and isinstance(fresh, list):
        return len(saved) == len(fresh) and all(
            _reports_match(left, right, tolerance=tolerance)
            for left, right in zip(saved, fresh)
        )
    return saved == fresh


def evaluate_run(
    run_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    write: bool = True,
) -> dict[str, object]:
    """Reload the selected checkpoint and evaluate unseen inputs on new grids."""

    device = _validate_device(device)
    root, _, manifest, config, model = _load_and_check_run(run_dir, device)
    with torch.no_grad():
        result = _fresh_evaluation(manifest, config, model, device)
    result["runtime"] = _device_info(device)
    if write:
        _atomic_json(root / "evaluation.json", result)
    return result


def verify_run(run_dir: str | Path, *, device: str | torch.device = "cpu") -> dict[str, object]:
    """Fail closed unless the current source reloads and reproduces evaluation."""

    device = _validate_device(device)
    root, files, manifest, config, model = _load_and_check_run(run_dir, device)
    evaluation_path = root / "evaluation.json"
    if evaluation_path.is_symlink() or not evaluation_path.is_file():
        raise ValueError("independent evaluation artifact is missing or symlinked")
    saved = json.loads(evaluation_path.read_text(encoding="utf-8"))
    expected_manifest_hash = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    expected_fields = {
        "schema": EVALUATION_SCHEMA,
        "branch_id": manifest["branch_id"],
        "seed": manifest["seed"],
        "source_identity": source_identity(),
        "config_identity": manifest["config_identity"],
        "checkpoint_sha256": sha256_file(files["checkpoint.pt"]),
        "run_manifest_sha256": expected_manifest_hash,
        "heldout_seed": config["heldout_seed"],
        "input_distribution": config["input_distribution"],
        "quadrature": {
            "bulk": BULK_QUADRATURE_ID,
            "boundary": BOUNDARY_QUADRATURE_ID,
        },
    }
    if any(saved.get(key) != value for key, value in expected_fields.items()):
        raise ValueError("evaluation identity differs from the current run")
    with torch.no_grad():
        fresh = _fresh_evaluation(manifest, config, model, device)
    fresh["runtime"] = _device_info(device)
    if (
        saved.get("heldout_sample_ids") != fresh.get("heldout_sample_ids")
        or not _reports_match(saved.get("grid_results"), fresh.get("grid_results"))
        or not _reports_match(saved.get("accuracy"), fresh.get("accuracy"), tolerance=1e-10)
    ):
        raise ValueError("saved evaluation differs from fresh checkpoint evaluation")
    return {
        "status": "identity_verified",
        "scientific_acceptance": ("passed" if fresh["accuracy"]["passed"] else "failed")
        if "accuracy" in fresh else "pending",
        "branch_id": manifest["branch_id"],
        "seed": manifest["seed"],
        "source_identity": source_identity(),
        "checkpoint_sha256": sha256_file(files["checkpoint.pt"]),
        "grid_count": len(fresh["grid_results"]),
        "heldout_input_count": int(config["heldout_inputs"]),
        "same_input_ids_across_grids": True,
    }
