"""Read-only audit of all training budgets, selected weights and data semantics."""

import math
import numpy as np
import torch
from bootstrap import ROOT
from integrity import read, require, sha, verify, dump, inventory, check_manifest
from registry import runs, source_manifest
from validation import validate_fields, disjoint
from predictors import array_file, predict
from neuralpde_opt.chapter3.operator_training import P1Geometry, evaluate_arrays


def expected_job_identity(row):
    """Reconstruct the existing unified job schema without accepting aliases."""
    registered = next((item for item in runs() if item["id"] == row.get("id")), None)
    require(registered is not None and row == registered, "Case differs from expected registry row")
    sources = source_manifest()
    check_manifest(ROOT, sources)
    expected = dict(case=row, epochs=row["epochs"], smoke_only=False, sources=sources)
    for name in ("reaction_v1", "varmion_v1", "hints_v1"):
        expected[name] = sha(ROOT / f"data/ch03/{name}/manifest.json")
    return expected


def _expected_config(row):
    family = row["family"]
    relative = ("configs/ch03_reaction_training_v1.json" if family == "baseline" else
                f"experiments/ch03_{family}_v1/config.json")
    if family == "varmion_v2":
        relative = "experiments/ch03_varmion_v2/config.json"
    config = read(ROOT / relative)
    config["epochs"] = row["epochs"]
    seeds = ([config["screen_seed"], *config["confirmation_seeds"]]
             if family == "varmion_v2" else config["seeds"])
    require(config["batch_size"] == row["batch"] and row["seed"] in seeds,
            "Registry budget/seed differs from configured protocol")
    return config


def validate_run_identity(row, path, saved, last):
    """Bind actual checkpoint, job, configuration and data to the expected case."""
    job = expected_job_identity(row)
    require(read(path.parent / "job.json") == job, "Training job differs from expected case/source/data")
    require(saved["identity"] == last["identity"], "Checkpoint identity mismatch")
    identity, config = saved["identity"], _expected_config(row)
    family, variant, seed = row["family"], row["variant"], row["seed"]
    dataset = {"fixed": "reaction_v1", "cf": "varmion_v1", "residual": "hints_v1"}[row["dataset"]]
    with np.load(ROOT / f"data/ch03/{dataset}/train.npz", allow_pickle=False) as arrays:
        train_ids = arrays["sample_id"].tolist()
    require(len(train_ids) == row["samples"], "Training sample inventory differs from registry")
    if family == "baseline":
        from neuralpde_opt.chapter3 import reaction_training
        require(saved.get("seed") == last.get("seed") == seed, "Checkpoint seed differs from registry")
        spec = next((item for item in config["models"] if item["name"] == variant), None)
        require(spec is not None and saved.get("spec") == last.get("spec") == spec,
                "Checkpoint model variant differs from registry/configuration")
        require(saved.get("config") == last.get("config") == config,
                "Checkpoint training configuration differs from current protocol")
        require(saved.get("schema_version") == last.get("schema_version") == reaction_training.SCHEMA,
                "Baseline checkpoint schema differs")
        require(identity.get("sources") == reaction_training.source_identity(),
                "Baseline checkpoint numerical sources changed")
        data_root = ROOT / "data/ch03/reaction_v1"
        with np.load(data_root / "val.npz", allow_pickle=False) as arrays:
            val_ids = arrays["sample_id"].tolist()
        require(identity.get("dataset_manifest_sha256") == job["reaction_v1"]
                and identity.get("dataset_directory") == str(data_root.resolve())
                and identity.get("epsilon") == read(data_root / "config.json")["epsilon"]
                and identity.get("train_sample_ids") == train_ids
                and identity.get("val_sample_ids") == val_ids,
                "Baseline checkpoint data identity differs")
    else:
        require(identity.get("seed") == seed, "Checkpoint seed differs from registry")
        expected = dict(job, config=config, seed=seed)
        if family == "pod":
            rank = int(variant.removeprefix("rank_"))
            require(rank in config["ranks"] and identity.get("rank") == rank,
                    "Checkpoint POD rank differs from registry/configuration")
            expected["rank"] = rank
        else:
            device = identity.get("device")
            require(isinstance(device, str) and device.split(":")[0] in ("cpu", "cuda"),
                    "Checkpoint execution device is invalid")
            expected["device"] = device
            if family == "physics":
                case = next((item for item in config["cases"] if item["name"] == variant), None)
                require(case is not None and identity.get("case") == case,
                        "Checkpoint physics case differs from registry/configuration")
                expected["case"] = case
            elif family == "varmion_v2":
                require(variant in config["variants"] and identity.get("variant") == variant,
                        "Checkpoint variant differs from registry/configuration")
                expected["variant"] = variant
            elif family == "varmion":
                require(variant in ("varmion", "unstructured"), "Unknown VarMiON variant")
            else:
                require(family == "hints" and variant == "residual", "Unknown checkpoint family/variant")
        require(identity == expected, "Checkpoint case/configuration/source/data differs from expected job")
    require(read(path / "identity.json") == identity, "Serialized checkpoint identity differs")
    return job


def audit_run(row, reload=False, device="cpu"):
    path = ROOT / row["path"]
    records = verify(path, strict=False)
    # Baseline v1 used a flat manifest, with source snapshots certified separately.
    extras = set(inventory(path, ["manifest.json", "COMPLETE"])) - set(records)
    for name in extras:
        require(name.startswith("source_snapshot/"), "Unexpected historical artifact: " + name)
        original = ROOT / name.removeprefix("source_snapshot/")
        require(
            original.is_file() and sha(path / name) == sha(original),
            "Historical source snapshot changed",
        )
    saved = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
    validate_run_identity(row, path, saved, last)
    history = read(path / "history.json")
    require(history == last["history"], "Checkpoint and serialized history differ")
    count = row["epochs"]
    require(last["epoch"] == count and len(history) == count, row["id"] + ": incomplete epochs")
    require([h["epoch"] for h in history] == list(range(1, count + 1)), "History epoch gap")
    require(
        all(np.isfinite(h["val_l2"]) and h["val_l2"] >= 0 for h in history),
        "Nonfinite validation score",
    )
    best = min(history, key=lambda r: r["val_l2"])
    require(
        best["epoch"] == saved["best_epoch"] == last["best_epoch"],
        "Earliest validation selection mismatch",
    )
    require(abs(best["val_l2"] - saved["best_score"]) < 1e-12, "Saved selection score mismatch")
    require(saved["identity"] == last["identity"], "Checkpoint identity mismatch")
    steps = count * math.ceil(row["samples"] / row["batch"])
    actual = last.get("optimizer_steps", last.get("steps"))
    optimizer = last.get("optimizer", last.get("optimizer_state"))
    require(
        actual == steps and {int(v["step"]) for v in optimizer["state"].values()} == {steps},
        "Optimizer budget mismatch",
    )
    visits = last.get("sample_visits", last.get("input_visits", last.get("visits")))
    require(visits == count * row["samples"], "Sample exposure mismatch")
    key = "best_model_state" if row["family"] == "baseline" else "best_model"
    selected = saved["best_model_state"] if row["family"] == "baseline" else saved["model"]
    require(
        set(selected) == set(last[key])
        and all(torch.isfinite(selected[k]).all() and torch.isfinite(last[key][k]).all()
                and selected[k].dtype == last[key][k].dtype
                and torch.equal(selected[k], last[key][k]) for k in selected),
        "best.pt differs from last selected weights",
    )
    metric = read(path / "metrics.json")
    require(metric["test_evaluations"] == 0, "Development checkpoint used test")
    if "seed" in metric:
        require(metric["seed"] == row["seed"], "Reported metric seed differs from registry")
    if (path / "verification.json").exists():
        require(
            read(path / "verification.json")["passed"] is True, "Failed historical verification"
        )
    result = dict(
        **row,
        steps=steps,
        visits=visits,
        best_epoch=best["epoch"],
        val_l2=best["val_l2"],
        best_sha256=sha(path / "best.pt"),
        job_sha256=sha(path.parent / "job.json"),
        expected_identity_verified=True,
    )
    if reload and row["family"] != "hints":
        directory = "reaction_v1" if row["dataset"] == "fixed" else "varmion_v1"
        data = array_file(ROOT / f"data/ch03/{directory}/val.npz")
        geometry = P1Geometry(ROOT / f"data/ch03/{directory}/observation_geometry.npz")
        prediction = predict(row, data, geometry.mass, device, 4)
        value = evaluate_arrays(prediction, data["y"], geometry, data["sample_id"])["mean"][
            "relative_l2"
        ]
        # Device/batch change affects float32 accumulation, not checkpoint selection.
        require(abs(value - best["val_l2"]) < 3e-6, "Independent inference/selection mismatch")
        result["reloaded_val_l2"] = value
    return result


def audit_data():
    result = {}
    for name in ["reaction_v1", "varmion_v1"]:
        check_manifest(ROOT / f"data/ch03/{name}", read(ROOT / f"data/ch03/{name}/manifest.json"))
        sets = []
        for split in ["train", "val"]:
            data = array_file(ROOT / f"data/ch03/{name}/{split}.npz")
            config = read(ROOT / f"data/ch03/{name}/config.json")
            groups = config.get(split + "_coefficient_groups")
            forcings = config.get(split + "_forcings_per_group")
            sets.append(validate_fields(data, groups, forcings))
        disjoint(*sets)
        result[name] = dict(train_groups=len(sets[0]), val_groups=len(sets[1]), disjoint=True)
    # Residual metadata must refer to the exact source and Jacobi state, not just valid shapes.
    from physics import P1System

    system = P1System(64, 0.01)
    ii = system.interior
    prepared = ROOT / "results/ch03/varmion_v1"
    check_manifest(prepared, read(prepared / "prepared_manifest.json"))
    phi = array_file(prepared / "basis.npz")["basis"]
    check_manifest(ROOT / "data/ch03/hints_v1", read(ROOT / "data/ch03/hints_v1/manifest.json"))
    worst = 0.0
    total = 0
    for split in ["train", "val"]:
        source = array_file(ROOT / f"data/ch03/varmion_v1/{split}.npz")
        residual = array_file(ROOT / f"data/ch03/hints_v1/{split}.npz")
        require(
            set(read(prepared / "normalization.json")["fit_sample_ids"])
            == set(array_file(ROOT / "data/ch03/varmion_v1/train.npz")["sample_id"]),
            "Normalization fit IDs mismatch",
        )
        indices = residual["source_index"]
        require(
            indices.shape == (len(residual["y"]),)
            and indices.dtype.kind in "iu"
            and indices.min() >= 0
            and indices.max() < len(source["y"]),
            "Invalid residual source indices",
        )
        cached = {}
        for j, index in enumerate(indices):
            require(
                np.array_equal(residual["c"][j], source["c"][index]),
                "Residual coefficient/source mismatch",
            )
            expected = str(source["sample_id"][index]) + f':jacobi:{residual["jacobi_step"][j]:04d}'
            require(
                str(residual["sample_id"][j]) == expected
                and int(residual["jacobi_step"][j]) in [0, 4, 16, 64, 256],
                "Residual state identity mismatch",
            )
            group = str(source["coefficient_group"][index])
            if group not in cached:
                cached[group] = system.assemble(source["c"][index])[0][ii][:, ii]
            error = residual["y"][j].ravel()[ii]
            r = residual["r"][j]
            defect = float(
                np.linalg.norm(cached[group] @ error - r) / max(np.linalg.norm(r), 1e-30)
            )
            require(
                defect < 1e-9 and np.max(abs(phi[ii].T @ r - residual["z"][j])) < 1e-10,
                "Residual equation/load encoding mismatch",
            )
            worst = max(worst, defect)
            total += 1
    result["residuals"] = dict(count=total, max_equation_defect=worst, metadata_verified=True)
    return result


def run(output, reload=True):
    torch.set_num_threads(2)
    sources = source_manifest()
    data = audit_data()
    records = []
    for row in runs():
        records.append(audit_run(row, reload))
        print("AUDITED", row["id"], flush=True)
    require(len(records) == 57, "Scope mismatch")
    require(source_manifest() == sources, "Sources changed during training audit")
    dump(
        output,
        dict(passed=True, runs=records, count=len(records), data=data, test_arrays_read=False,
             sources=sources),
    )
