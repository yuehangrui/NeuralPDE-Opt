"""Consolidate retained development evidence without prediction or training.

The separate HINTS scalar appendix describes an already exposed historical
test. It supplies no new test arrays, checkpoint selection or tuning evidence.
"""
from pathlib import Path
import importlib.util
import sys
import numpy as np

_ALIAS = "_neuralpde_ch03_evidence_common"
if _ALIAS not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_ALIAS, Path(__file__).with_name("common.py"))
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_ALIAS] = _module
    _spec.loader.exec_module(_module)
C = sys.modules[_ALIAS]


def _pin(rt, relative):
    path = (rt.root / relative).resolve()
    C.require(path.is_relative_to(rt.root.resolve()) and path.is_file(),
              "Missing or unsafe retained evidence input: " + relative)
    digest = C.sha(path)
    C.require(relative not in rt.inputs or rt.inputs[relative] == digest,
              "Retained evidence changed: " + relative)
    rt.inputs[relative] = digest
    return path


def _read(rt, relative):
    return C.read(_pin(rt, relative))


def _manifest_file(rt, folder, name, manifest="prepared_manifest.json"):
    records = _read(rt, folder + "/" + manifest)
    path = _pin(rt, folder + "/" + name)
    expected = records[name]
    if isinstance(expected, dict):
        expected = expected["sha256"]
    C.require(C.sha(path) == expected, "Retained manifest differs: " + folder + "/" + name)
    return path


def _splits(metrics):
    value = metrics.get("best", metrics.get("metrics"))
    C.require(isinstance(value, dict) and set(value) == {"train", "val"},
              "Evidence requires retained train/val metrics only")
    return value


def model_parameters(model):
    """Count actual Parameters, never normalization/basis/state-dict buffers."""
    parameters = list(model.parameters())
    return dict(total=sum(p.numel() for p in parameters),
                trainable=sum(p.numel() for p in parameters if p.requires_grad))


def _parameters(rt, row, metrics):
    if "parameter_count" in metrics:
        count = metrics["parameter_count"]
        C.require(type(count) is int and count > 0, "Invalid recorded parameter count")
        return count, None, "retained metrics.parameter_count"
    saved = rt.states[row["id"]]
    # Construct/load only; no forward method, prediction or training is called.
    # Restore CPU RNG so this accounting does not perturb other diagnostics.
    with rt.torch.random.fork_rng(devices=[]):
        if row["family"] == "baseline":
            model = rt.predictors.reaction.model_for(
                saved["spec"], saved["normalization"], saved["identity"]["epsilon"])
            model.load_state_dict(saved["best_model_state"], strict=True)
        elif row["family"] == "hints":
            norm = C.read(_manifest_file(rt, "results/ch03/varmion_v1", "normalization.json"))
            basis = C.arrays(_manifest_file(rt, "results/ch03/varmion_v1", "basis.npz"))
            model = rt.predictors.model_for("varmion", norm, basis["k0"])
            model.load_state_dict(saved["model"], strict=True)
        else:
            return None, None, "missing in retained metrics; not inferred from state tensors"
        count = model_parameters(model)
    return count["total"], count["trainable"], "actual model.parameters; CPU construction/load only"


def _target(row):
    if row["family"] == "hints":
        return "(c, residual load r) -> correction e; A(c)e=r"
    if row["dataset"] == "cf":
        return "(c, variable source f) -> state y"
    return "reaction coefficient c -> state y; fixed source f=1"


def _representation(row):
    family, variant = row["family"], row["variant"]
    if family == "pod":
        return "centered affine POD decoder; learned 289-sensor coefficient MLP"
    if family == "varmion" and variant == "unstructured":
        return "fixed uncentered 64-mode decoder; joint nonlinear coefficient/load MLP"
    if family in ("varmion", "varmion_v2", "hints"):
        return "fixed uncentered 64-mode decoder/load projection; learned conditional inverse-like matrix"
    if variant == "gno":
        return "17x17 internal graph; P1 reconstruction on 65x65 observation grid"
    return "neural operator with hard zero boundary on 65x65 observation grid"


def _case(rt, row):
    C.bind_case(rt, row)
    relative = row["path"]
    metrics = _read(rt, relative + "/metrics.json")
    history = _read(rt, relative + "/history.json")
    C.require(isinstance(history, list) and history and history[-1]["epoch"] == row["epochs"],
              "Incomplete retained training history: " + row["id"])
    C.require(metrics["epochs"] == row["epochs"], "Retained budget mismatch")
    parts = _splits(metrics)
    saved = rt.states[row["id"]]
    identity = saved["identity"]
    config = saved["config"] if row["family"] == "baseline" else identity["config"]
    count, trainable, count_source = _parameters(rt, row, metrics)
    visits = metrics.get("sample_visits", metrics.get("input_visits"))
    C.require(type(visits) is int and visits == row["epochs"] * row["samples"],
              "Retained sample budget differs: " + row["id"])
    expected_steps = row["epochs"] * ((row["samples"] + row["batch"] - 1) // row["batch"])
    C.require(metrics["optimizer_steps"] == expected_steps, "Retained optimizer budget differs")
    label_visits = metrics.get("supervised_label_visits", visits)
    device = identity.get("device", identity.get("runtime", {}).get("device", config.get("device")))
    item = dict(
        id=row["id"], family=row["family"], variant=row["variant"], seed=row["seed"],
        target_map=_target(row), representation=_representation(row),
        training_samples=parts["train"]["count"], validation_samples=parts["val"]["count"],
        epochs=metrics["epochs"], batch_size=row["batch"], optimizer_steps=metrics["optimizer_steps"],
        expected_optimizer_steps=expected_steps,
        input_visits=visits, supervised_label_visits=label_visits,
        physics_input_visits=metrics.get("physics_input_visits", 0),
        operator_visits=metrics.get("operator_visits", 0),
        parameter_count=count, trainable_parameter_count=trainable, parameter_count_source=count_source,
        best_epoch=metrics["best_epoch"],
        selection="earliest minimum validation full-field mean relative P1 L2",
        validation_solution_labels_for_selection=True,
        train_relative_l2=parts["train"]["mean"]["relative_l2"],
        val_relative_l2=parts["val"]["mean"]["relative_l2"],
        train_relative_h1_seminorm=parts["train"]["mean"]["relative_h1_seminorm"],
        val_relative_h1_seminorm=parts["val"]["mean"]["relative_h1_seminorm"],
        elapsed_seconds=metrics["elapsed_seconds"], historical_training_device=device,
        recorded_gpu=identity.get("runtime", {}).get("gpu"),
        recorded_cpu_threads=config.get("cpu_threads"),
        runtime_scope="retained active trainer time; heterogeneous device/objective/evaluation schedules; not pipeline wall time or a speed ranking",
        metric_target="residual-equation correction" if row["family"] == "hints" else "original-PDE state",
    )
    C.require(item["training_samples"] == row["samples"], "Retained training count differs")
    if row["dataset"] in rt.data:
        C.require(item["validation_samples"] == len(rt.data[row["dataset"]]["sample_id"]),
                  "Retained validation count differs")
    curve = [dict(id=row["id"], family=row["family"], variant=row["variant"], seed=row["seed"],
                  epoch=h["epoch"], train_l2=h.get("train_l2"), val_l2=h.get("val_l2")) for h in history]
    return item, metrics, curve


def pod_decomposition(total, projection, coefficient, denominator, sample_ids):
    """Average squared errors per sample, separately from means of norms."""
    values = [np.asarray(v, dtype=float) for v in (total, projection, coefficient, denominator)]
    shape = values[0].shape
    C.require(len(shape) == 1 and shape[0] > 0 and len(sample_ids) == shape[0]
              and len(set(map(str, sample_ids))) == shape[0], "Invalid POD sample inventory")
    C.require(all(v.shape == shape and np.isfinite(v).all() for v in values),
              "Invalid POD decomposition fields")
    total, projection, coefficient, denominator = values
    C.require(all((v >= -1e-14).all() for v in values[:3]) and (denominator > 0).all(),
              "POD squared errors/denominators must be nonnegative/positive")
    defect = np.abs(total - projection - coefficient)
    C.require(defect.max() <= 1e-10, "Retained per-sample POD Pythagoras identity differs")
    result = dict(samples=shape[0], max_absolute_pythagoras_defect=float(defect.max()))
    for name, value in zip(("total", "projection", "coefficient"), values[:3]):
        relative_squared = np.maximum(value, 0) / denominator
        result[name + "_mean_relative_l2"] = float(np.sqrt(relative_squared).mean())
        result[name + "_mean_relative_squared_l2"] = float(relative_squared.mean())
        result[name + "_mean_absolute_squared_l2"] = float(value.mean())
    result["mean_relative_squared_identity_defect"] = abs(
        result["total_mean_relative_squared_l2"] - result["projection_mean_relative_squared_l2"]
        - result["coefficient_mean_relative_squared_l2"])
    return result


def _pod(rt, cases, output):
    basis = C.arrays(_manifest_file(rt, "results/ch03/pod_v1", "basis.npz"))
    eigenvalues = np.asarray(basis["eigenvalues"], dtype=float)
    C.require(eigenvalues.ndim == 1 and np.isfinite(eigenvalues).all()
              and (eigenvalues >= 0).all() and eigenvalues.sum() > 0, "Invalid retained POD spectrum")
    C.require(all(str(s).startswith("reaction-v1:train:") for s in basis["fit_sample_ids"]),
              "POD spectrum was not fitted on the training set")
    captured = np.cumsum(eigenvalues) / eigenvalues.sum()
    spectrum = [dict(mode=i + 1, eigenvalue=float(v), captured_training_variance=float(captured[i]))
                for i, v in enumerate(eigenvalues)]
    geometry = rt.P1Geometry(_pin(rt, "data/ch03/reaction_v1/observation_geometry.npz"))
    denominator = geometry.l2_squared(rt.data["fixed"]["y"])
    rows, samples = [], []
    for row, metrics in cases:
        if row["family"] != "pod":
            continue
        values = C.prediction(rt, row)
        summary = pod_decomposition(values["total_squared"], values["projection_squared"],
                                    values["coefficient_squared"], denominator, values["sample_id"])
        np.testing.assert_allclose(summary["total_mean_relative_l2"],
                                   metrics["best"]["val"]["mean"]["relative_l2"], rtol=1e-10, atol=1e-12)
        rank = int(row["variant"].removeprefix("rank_"))
        rows.append(dict(id=row["id"], rank=rank, seed=row["seed"],
                         captured_training_variance=float(captured[rank - 1]), **summary))
        for i, sid in enumerate(values["sample_id"]):
            samples.append(dict(id=row["id"], rank=rank, seed=row["seed"], sample_id=str(sid),
                denominator_squared_l2=float(denominator[i]),
                total_squared_l2=float(values["total_squared"][i]),
                projection_squared_l2=float(values["projection_squared"][i]),
                coefficient_squared_l2=float(values["coefficient_squared"][i])))
    C.require(len(rows) == 12 and all(sorted(r["seed"] for r in rows if r["rank"] == k) == [0, 1, 2]
              for k in (4, 8, 16, 32)), "Incomplete POD rank/seed evidence")
    C.csv_table(output / "pod_spectrum.csv", spectrum)
    C.csv_table(output / "pod_decomposition.csv", rows)
    C.csv_table(output / "pod_decomposition_per_sample.csv", samples)
    result = dict(spectrum=spectrum, cases=rows,
        decoder="training mean + fixed mass-orthonormal POD modes times learned coefficients (affine)",
        variance="centered training snapshot mass covariance; not variance of unseen solutions",
        pythagoras="total_squared[i]=projection_squared[i]+coefficient_squared[i]; means of relative squared errors preserve the identity, squares of mean relative errors do not",
        oracle="projection uses true validation states and is a representation oracle, not a deployed predictor")
    C.dump(output / "pod_evidence.json", result)
    return result


def _varmion(rt, cases, output):
    representation = C.read(_manifest_file(rt, "results/ch03/varmion_v1", "representation.json"))
    preparation = C.read(_manifest_file(rt, "results/ch03/varmion_v2", "preparation.json"))
    oracle_rows, structures = [], []
    for split in ("train", "val"):
        for kind in ("projection", "reduced_galerkin"):
            data = representation[split][kind]
            oracle_rows.append(dict(split=split, route=kind, samples=data["count"],
                relative_l2=data["mean"]["relative_l2"],
                relative_h1_seminorm=data["mean"]["relative_h1_seminorm"],
                interpretation="true-state representation oracle" if kind == "projection" else "numerically assembled reduced Galerkin oracle"))
    for row, metrics in cases:
        if row["family"] not in ("varmion", "varmion_v2"):
            continue
        structure = metrics["structure"]
        item = dict(id=row["id"], variant=row["variant"], seed=row["seed"],
            zero_load_max=structure.get("zero_load_max"),
            relative_homogeneity_max=structure.get("relative_homogeneity_max"),
            relative_superposition_max=structure.get("relative_superposition_max"),
            structure="unstructured joint MLP" if row["variant"] == "unstructured" else "linear in load for fixed coefficient",
            matrix_constraint="SPD factor product" if row["variant"].startswith("spd") else "no imposed symmetry/positive definiteness")
        for split, data in metrics.get("matrix_diagnostics", {}).items():
            item[split + "_relative_skew_mean"] = data["relative_skew_mean"]
            item[split + "_sym_min_eigenvalue"] = data["sym_min_eigenvalue"]
        structures.append(item)
    C.csv_table(output / "varmion_representation.csv", oracle_rows)
    C.csv_table(output / "varmion_structure.csv", structures)
    result = dict(representation=oracle_rows, structure=structures, v2_preparation=preparation,
        fixed_blocks=["289 coefficient sensors", "uncentered 64-mode mass-orthonormal decoder", "load coordinates z_f=Phi^T M f"],
        trainable_blocks=["coefficient branch c -> inverse-like reduced matrix K_theta(c)"],
        action="beta=K_theta(c) z_f; y_theta=Phi beta; not an inverse coefficient-identification problem",
        limits="SPD is a structural property, not inverse accuracy or a delivered Krylov preconditioner. The unstructured comparison can violate load linearity. Additional assembled operators are information; preparation reports zero additional fine-grid labels.")
    C.dump(output / "varmion_evidence.json", result)
    return result


def hints_groups(records):
    """Aggregate events by total calls; repeated seeds share the same PDEs."""
    rows = []
    for mode in ("jacobi", "fixed", "safeguarded"):
        group = [r for r in records if r["mode"] == mode]
        C.require(group, "Missing historical HINTS mode")
        C.require(all(type(r[k]) is int and r[k] >= 0 for r in group
                      for k in ("neural_calls", "accepted_neural", "rejected_neural",
                                "classical_steps", "matrix_vector_products")),
                  "Invalid historical HINTS event counts")
        calls = sum(r["neural_calls"] for r in group)
        accepted = sum(r["accepted_neural"] for r in group)
        rejected = sum(r["rejected_neural"] for r in group)
        C.require(calls == accepted + rejected, "Historical HINTS event accounting differs")
        item = dict(mode=mode, solves=len(group), unique_equations=len({r["sample_id"] for r in group}),
            seeds=sorted({r["seed"] for r in group if r["seed"] is not None}),
            converged=sum(bool(r["converged"]) for r in group), neural_calls=calls,
            accepted_neural=accepted, rejected_neural=rejected,
            acceptance_rate=accepted / calls if calls else None,
            fallback_rate=rejected / calls if calls else None,
            classical_steps=sum(r["classical_steps"] for r in group),
            matrix_vector_products=sum(r["matrix_vector_products"] for r in group),
            maximum_relative_residual=max(r["relative_residual"] for r in group),
            maximum_accepted_neural_ratio=max(r["max_accepted_neural_ratio"] for r in group))
        for key in ("iterations", "total_seconds", "online_seconds", "assembly_seconds"):
            item["mean_" + key] = float(np.mean([r[key] for r in group]))
        rows.append(item)
    return rows


def _hints(rt, output):
    relative = "results/ch03/final_test_v1/hints_summary.json"
    historical = C.read(_manifest_file(rt, "results/ch03/final_test_v1", "hints_summary.json", "manifest.json"))
    records = historical["records"]
    C.require(len(records) == historical["solves"] == 448
              and len({r["key"] for r in records}) == 448
              and len({r["sample_id"] for r in records}) == historical["sources"] == 64,
              "Unexpected historical HINTS scalar inventory")
    groups = hints_groups(records)
    C.require([r["solves"] for r in groups] == [64, 192, 192], "Historical HINTS repetitions differ")
    C.require(all(r["unique_equations"] == 64 for r in groups)
              and groups[0]["seeds"] == [] and groups[1]["seeds"] == groups[2]["seeds"] == [0, 1, 2],
              "Historical HINTS equation/seed grouping differs")
    for row in groups:
        reported = historical["groups"][row["mode"]]
        C.require(row["solves"] == reported["count"] and row["converged"] == reported["converged"],
                  "Historical HINTS summary count differs")
        for old, new in (("iterations", "mean_iterations"), ("total_seconds", "mean_total_seconds"),
                         ("online_seconds", "mean_online_seconds")):
            np.testing.assert_allclose(row[new], reported[old], rtol=1e-12, atol=1e-14)
    scalar_records = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in records]
    C.csv_table(output / "historical_exposed_test_hints_records.csv", scalar_records)
    C.csv_table(output / "historical_exposed_test_hints_groups.csv", [{**r, "seeds": ",".join(map(str, r["seeds"]))} for r in groups])
    result = dict(origin=relative, split="historical exposed test; descriptive scalar records only",
        used_for_new_selection=False, new_test_arrays_opened=False, records=448, unique_equations=64,
        groups=groups, reported_groups=historical["groups"],
        traces_recorded=any(r.get("residual_history") or r.get("neural_events") for r in records),
        limits="Original trace=False records do not provide iteration curves. Timing excludes model loading and compares only with Jacobi on that historical setup; it is not a new timing run or a general solver speed ranking. Three model seeds share 64 PDEs, rather than supplying 192 independent PDEs.")
    C.dump(output / "historical_exposed_test_hints.json", result)
    return result


def _plots(output, pod, hints):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    spectrum = pod["spectrum"]
    positive = [r for r in spectrum if r["eigenvalue"] > 0]
    ax[0].semilogy([r["mode"] for r in positive], [r["eigenvalue"] for r in positive])
    ax[0].set(xlabel="Mode", ylabel="POD eigenvalue")
    ax[1].plot([r["mode"] for r in spectrum], [r["captured_training_variance"] for r in spectrum])
    ax[1].set(xlabel="Rank", ylabel="Captured centered training variance", ylim=(0, 1.01))
    fig.tight_layout(); C.save_figure(fig, output, "pod_spectrum")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ranks = [4, 8, 16, 32]
    for key, label in (("projection", "Projection oracle"), ("coefficient", "Learned coefficient error"), ("total", "Total prediction error")):
        values = [[r[key + "_mean_relative_l2"] for r in pod["cases"] if r["rank"] == rank] for rank in ranks]
        ax[0].errorbar(ranks, [np.mean(v) for v in values], yerr=[np.std(v) for v in values], marker="o", capsize=3, label=label)
    ax[0].set(xlabel="Rank", ylabel="Mean per-sample relative L2 norm", yscale="log")
    ax[0].legend(fontsize=8)
    components = {k: [np.mean([r[k + "_mean_relative_squared_l2"] for r in pod["cases"] if r["rank"] == rank]) for rank in ranks]
                  for k in ("projection", "coefficient", "total")}
    ax[1].bar(range(4), components["projection"], label="Mean projection squared")
    ax[1].bar(range(4), components["coefficient"], bottom=components["projection"], label="Mean coefficient squared")
    ax[1].plot(range(4), components["total"], "ko", label="Mean total squared")
    ax[1].set(xticks=range(4), xticklabels=ranks, xlabel="Rank", ylabel="Mean per-sample relative squared L2")
    ax[1].legend(fontsize=8); fig.tight_layout(); C.save_figure(fig, output, "pod_error_decomposition")

    fig, ax = plt.subplots(figsize=(10, 3.6)); ax.axis("off")
    boxes = [(0.02, 0.65, "Coefficient c\n289 fixed sensors"), (0.38, 0.65, "TRAINABLE branch\nK_theta(c)"),
             (0.02, 0.12, "Source f\nfixed z_f = Phi^T M f"), (0.38, 0.12, "Linear matrix action\nbeta = K_theta(c) z_f"),
             (0.76, 0.35, "FIXED uncentered basis\ny_theta = Phi beta")]
    for x, y, text in boxes:
        ax.text(x, y, text, transform=ax.transAxes, ha="left", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=.6", fc="#e8f0fb" if "TRAINABLE" in text else "#f4f4f4", ec="#536779"))
    for start, end in (((.24,.65),(.37,.65)), ((.24,.12),(.37,.12)), ((.51,.5),(.51,.26)), ((.64,.12),(.75,.35))):
        ax.annotate("", xy=end, xytext=start, xycoords="axes fraction", arrowprops=dict(arrowstyle="->"))
    ax.text(.02, -.05, "Projection and exact reduced Galerkin solves are representation oracles. SPD structure does not imply inverse accuracy.", transform=ax.transAxes, fontsize=9)
    C.save_figure(fig, output, "varmion_fixed_trainable_blocks")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); groups = hints["groups"]
    names = [g["mode"] for g in groups]
    ax[0].bar(names, [g["mean_iterations"] for g in groups])
    ax[0].set(ylabel="Historical mean iterations", title="64 PDEs; neural modes repeat 3 model seeds")
    ax[1].bar(names, [1e3*g["mean_total_seconds"] for g in groups], label="Assembly + online")
    ax[1].bar(names, [1e3*g["mean_online_seconds"] for g in groups], label="Online only")
    ax[1].set(ylabel="Time (ms); loading excluded")
    ax[1].legend(fontsize=8)
    fig.suptitle("Already exposed historical test: descriptive records, no new solve or selection", fontsize=10)
    fig.tight_layout(); C.save_figure(fig, output, "historical_exposed_test_hints")


def run(rt, output):
    """Write A1--A4 evidence into a precreated independent output directory."""
    output = Path(output).resolve()
    C.require(output.is_dir() and len(rt.rows) == 57, "Expected precreated output and 57 retained cases")
    C.require(not output.is_relative_to(rt.root.resolve()) and not output.is_relative_to(C.SOURCE),
              "Evidence output must remain outside retained assets and source")
    table, cases, curves = [], [], []
    for row in rt.rows:
        item, metrics, history = _case(rt, row)
        table.append(item); cases.append((row, metrics)); curves.extend(history)
    residual = C.arrays(_manifest_file(rt, "data/ch03/hints_v1", "val.npz", "manifest.json"))
    C.require(len(residual["sample_id"]) == 160
              and all(":val:" in str(s) for s in residual["sample_id"]), "Expected 160 development residual corrections")
    C.require(all(r["validation_samples"] == 160 for r in table if r["family"] == "hints"),
              "Residual correction metrics differ from validation archive")
    C.csv_table(output / "training_evidence.csv", table)
    C.csv_table(output / "retained_train_val_history.csv", curves)
    C.dump(output / "training_evidence.json", dict(cases=table,
        counts=dict(training_runs=57, direct_state_models=54, residual_models=3,
                    fixed_source_validation=len(rt.data["fixed"]["sample_id"]),
                    variable_source_validation=len(rt.data["cf"]["sample_id"]), residual_validation=160),
        timing="Active trainer seconds are historical accounting, not a controlled speed ranking; their sum is not pipeline wall time.",
        labels="Zero training-label visits in energy_0 still use solution labels for validation checkpoint selection.",
        parameter_count="Only recorded metric counts or actual model.parameters are used; registered buffers are excluded."))
    pod = _pod(rt, cases, output)
    varmion = _varmion(rt, cases, output)
    hints = _hints(rt, output)
    _plots(output, pod, hints)
    result = dict(training_cases=57, direct_models=54, residual_models=3, pod_rank_seed_cases=12,
        varmion_structure_cases=len(varmion["structure"]), historical_hints_scalar_records=448,
        new_model_forward_calls=0, training_started=False, new_test_arrays_opened=False,
        historical_exposed_test_appendix_separate=True, used_for_selection=False)
    C.dump(output / "EVIDENCE_SUMMARY.json", result)
    return result
