"""Fixed-weight FNO cross-grid validation; no training or test-split access.

The finite self-consistency comparison uses the finest *model* prediction as
its reference. It is a resolution proxy, not a continuum convergence proof.
PDE accuracy instead uses a separately solved finer P1 reaction reference.
"""

import hashlib
import time
from pathlib import Path

import numpy as np

from .common import arrays, bind_case, csv_table, dump, read, require, save_figure, sha


class NestedP1Comparator:
    """Exact L2/H1 comparison on nested uniform SW--NE P1 triangulations.

    Restricting a coarse P1 function to a nested fine triangulation preserves
    the function exactly. Consistent element mass and constant element
    gradients then integrate squared differences without nodal RMS weighting.
    """

    def __init__(self, n):
        from neuralpde_opt.mesh import make_mesh

        require(type(n) is int and n >= 2, "Fine interval count must be an integer >=2")
        self.n = n
        self.mesh = make_mesh(2, n)
        self.area = self.mesh.determinants / 2

    def _norms(self, values):
        local = values.reshape(-1)[self.mesh.elements]
        l2_squared = np.sum(
            self.area * (local.sum(axis=1) ** 2 + (local ** 2).sum(axis=1)) / 12
        )
        gradient = np.einsum("ea,ead->ed", local, self.mesh.gradients)
        h1_squared = np.sum(self.area * (gradient ** 2).sum(axis=1))
        require(np.isfinite([l2_squared, h1_squared]).all(), "Nonfinite integrated P1 norm")
        return np.sqrt(max(0.0, l2_squared)), np.sqrt(max(0.0, h1_squared))

    def compare(self, coarse, n, fine):
        from neuralpde_opt.chapter3.reference import evaluate_p1, RELATIVE_NORM_FLOOR

        require(type(n) is int and n >= 2 and n <= self.n and self.n % n == 0,
                "Comparison requires nested integer coarse <= fine grids")
        coarse, fine = np.asarray(coarse, dtype=np.float64), np.asarray(fine, dtype=np.float64)
        require(coarse.shape == (n + 1, n + 1) and fine.shape == (self.n + 1, self.n + 1),
                "P1 comparison requires one value at each grid node")
        require(np.isfinite(coarse).all() and np.isfinite(fine).all(), "Nonfinite comparison field")
        lifted, _ = evaluate_p1(coarse.reshape(-1), n, self.mesh.nodes)
        error_l2, error_h1 = self._norms(lifted - fine.reshape(-1))
        target_l2, target_h1 = self._norms(fine)
        return dict(
            relative_l2=float(error_l2 / max(target_l2, RELATIVE_NORM_FLOOR)),
            relative_h1_seminorm=float(error_h1 / max(target_h1, RELATIVE_NORM_FLOOR)),
            absolute_l2=float(error_l2), absolute_h1_seminorm=float(error_h1),
            reference_l2=float(target_l2), reference_h1_seminorm=float(target_h1),
        )


def _nodes(n):
    t = np.linspace(0.0, 1.0, n + 1)
    return np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1)


def _state_sha(state):
    """Include buffers and tensor metadata as well as trainable weights."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _pin(rt, relative):
    path = rt.root / relative
    require(path.is_file(), "Missing retained resolution input: " + relative)
    digest = sha(path)
    if relative in rt.inputs:
        require(rt.inputs[relative] == digest, "Resolution input changed: " + relative)
    rt.inputs[relative] = digest
    return path


def _summary(rows, fields, group_fields):
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in group_fields)
        groups.setdefault(key, []).append(row)
    result = []
    for key, group in groups.items():
        item = dict(zip(group_fields, key))
        item["samples"] = len(group)
        for field in fields:
            values = np.asarray([r[field] for r in group])
            item[field + "_mean"] = float(values.mean())
            item[field + "_min"] = float(values.min())
            item[field + "_max"] = float(values.max())
        result.append(item)
    return result


def run(rt, output, indices=(0, 1, 2, 3), grids=(32, 64, 128), reference_n=256, device="cpu"):
    """Evaluate three registered FNO seeds using the frozen train normalizer.

    ``grids`` are interval counts, so the default inputs have 33, 65 and 129
    nodes per axis. The output directory must already exist and be empty.
    """
    from neuralpde_opt.chapter3.reaction import (
        ReactionField, ReactionFEM, draw_reaction, validate_config,
    )

    started = time.perf_counter()
    output = Path(output)
    require(output.is_dir() and not any(output.iterdir()), "Use an empty precreated resolution directory")
    require(str(device) == "cpu", "This bounded diagnostic is CPU-only")
    indices, grids = tuple(indices), tuple(grids)
    require(indices and len(set(indices)) == len(indices)
            and all(type(i) is int and i >= 0 for i in indices), "Invalid validation indices")
    require(grids and tuple(sorted(set(grids))) == grids
            and all(type(n) is int and n >= 2 for n in grids), "Use increasing distinct grid intervals")
    require(type(reference_n) is int and reference_n > max(grids)
            and all(reference_n % n == 0 and max(grids) % n == 0 for n in grids),
            "PDE and model comparison grids must be nested")
    selected = sorted(
        [r for r in rt.rows if r["family"] == "baseline" and r["variant"] == "fno"],
        key=lambda r: r["seed"],
    )
    require(len(selected) == 3 and [r["seed"] for r in selected] == [0, 1, 2],
            "Expected exactly the three registered baseline FNO seeds")
    require(all(r["dataset"] == "fixed" for r in selected), "FNO diagnostic expects the fixed reaction case")

    config_path = _pin(rt, "data/ch03/reaction_v1/config.json")
    reference_path = _pin(rt, "data/ch03/reaction_v1/val_reference.npz")
    manifest = read(rt.root / "data/ch03/reaction_v1/manifest.json")
    for path in (config_path, reference_path):
        require(sha(path) == manifest[path.name], "Dataset manifest differs: " + path.name)
    config = validate_config(read(config_path))
    old_n, observation_n = config["reference_n"], config["observation_n"]
    require(reference_n > old_n and reference_n % old_n == 0,
            "New PDE reference must be finer than and nested with retained labels")
    require(observation_n in grids, "Include the original observation grid")
    retained = arrays(reference_path)
    val = rt.data["fixed"]
    require(set(retained) == {"c_coefficients", "y", "sample_id"}, "Unexpected validation-reference schema")
    require(np.array_equal(retained["sample_id"], val["sample_id"]), "Reference/public validation IDs differ")
    require(len(val["sample_id"]) == config["splits"]["val"] and max(indices) < len(val["sample_id"]),
            "Validation index exceeds the retained development split")
    require(retained["c_coefficients"].shape == (
                len(val["sample_id"]), config["reaction"]["modes"], config["reaction"]["modes"]),
            "Validation coefficient count/shape differs")
    require(retained["y"].shape == (len(val["sample_id"]), old_n + 1, old_n + 1)
            and np.isfinite(retained["y"]).all(), "Invalid retained P1 labels")
    fields = []
    identity_start = time.perf_counter()
    # Check every development coefficient, not just the four plotted samples.
    for index in range(len(val["sample_id"])):
        require(str(val["sample_id"][index]) == f"reaction-v1:val:{index:04d}", "Non-validation sample ID")
        coeff = retained["c_coefficients"][index]
        require(np.array_equal(coeff, draw_reaction(config, "val", index)), "Analytic validation coefficient stream differs")
        field = ReactionField(coeff, config["reaction"])
        require(np.array_equal(field.reaction(_nodes(observation_n)), val["c"][index]),
                "Analytic field does not reproduce retained observation nodes")
        require(np.array_equal(retained["y"][index][::old_n // observation_n, ::old_n // observation_n],
                               val["y"][index]), "Retained coarse/fine label restriction differs")
        if index in indices:
            fields.append((index, field))
    fields = dict(fields)
    fields = [fields[i] for i in indices]
    sample_ids = [str(val["sample_id"][i]) for i in indices]
    identity_seconds = time.perf_counter() - identity_start
    input_fields, input_seconds = {}, {}
    for n in grids:
        stage = time.perf_counter()
        input_fields[n] = np.asarray([field.reaction(_nodes(n)) for field in fields])
        require(np.isfinite(input_fields[n]).all(), "Nonfinite analytic cross-grid coefficients")
        input_seconds[str(n)] = time.perf_counter() - stage

    geometry_start = time.perf_counter()
    # Keep the retained label's assembly order so the 128->256 gap measures
    # mesh refinement, rather than mixing in a quadrature-order change.
    fem = ReactionFEM(reference_n, config["epsilon"], config["quadrature_order"])
    pde_comparator = NestedP1Comparator(reference_n)
    proxy_comparator = NestedP1Comparator(max(grids))
    geometry_seconds = time.perf_counter() - geometry_start
    references, reference_records, gaps = [], [], []
    for position, (index, field) in enumerate(zip(indices, fields)):
        stage = time.perf_counter()
        solution = fem.solve(field)
        reference = solution.values.reshape(reference_n + 1, reference_n + 1)
        weak_residual = fem.independent_weak_residual(field, solution.values)
        gates = config["quality_gates"]
        require(solution.diagnostics["relative_algebraic_residual"] <= gates["relative_algebraic_residual"]
                and solution.diagnostics["relative_energy_identity_defect"] <= gates["relative_energy_identity_defect"]
                and solution.diagnostics["boundary_max"] <= gates["boundary_max"]
                and weak_residual <= gates["independent_weak_residual"],
                "Independent fine PDE reference failed the retained quality thresholds")
        reference_record = dict(sample_index=index, sample_id=sample_ids[position],
                                wall_seconds=time.perf_counter() - stage,
                                independent_weak_residual=weak_residual, **solution.diagnostics)
        references.append(reference)
        reference_records.append(reference_record)
        stage = time.perf_counter()
        gap = pde_comparator.compare(retained["y"][index], old_n, reference)
        gaps.append(dict(sample_index=index, sample_id=sample_ids[position], old_reference_n=old_n,
                         new_reference_n=reference_n, comparison_seconds=time.perf_counter() - stage, **gap))
        print("resolution reference", sample_ids[position], reference_record["wall_seconds"], flush=True)
    references = np.asarray(references)

    accuracy, consistency, model_records, prediction_arrays = [], [], [], {}
    for row in selected:
        stage = time.perf_counter()
        provenance = bind_case(rt, row)
        model, auxiliary = rt.predictors.build(row, "cpu")
        require(auxiliary is None and not model.training, "Expected the retained FNO inference model")
        state_before = _state_sha(model.state_dict())
        saved_state_before = _state_sha(rt.states[row["id"]]["best_model_state"])
        require(state_before == saved_state_before, "Loaded FNO weights/buffers differ from selected checkpoint")
        require(float(rt.states[row["id"]]["identity"]["epsilon"]) == config["epsilon"],
                "Model/dataset diffusion coefficient differs")
        load_seconds = time.perf_counter() - stage
        predictions, inference_seconds = {}, {}
        for n in grids:
            stage = time.perf_counter()
            with rt.torch.inference_mode():
                prediction = model(rt.torch.as_tensor(input_fields[n], dtype=rt.torch.float32, device="cpu"))
                prediction = prediction.detach().double().cpu().numpy()
            inference_seconds[str(n)] = time.perf_counter() - stage
            require(prediction.shape == (len(indices), n + 1, n + 1)
                    and np.isfinite(prediction).all(), "Invalid fixed-weight cross-grid output")
            require(np.max(np.abs(prediction[:, [0, -1], :])) < 1e-12
                    and np.max(np.abs(prediction[:, :, [0, -1]])) < 1e-12,
                    "FNO prediction violates its homogeneous boundary representation")
            predictions[n] = prediction
            prediction_arrays[f"prediction_seed_{row['seed']}_n_{n}"] = prediction
        saved_val_path = _pin(rt, (Path(row["path"]) / "val_predictions.npz").as_posix())
        saved_val = arrays(saved_val_path)
        require(np.array_equal(saved_val["sample_id"], val["sample_id"]), "Saved validation prediction IDs differ")
        require(saved_val["prediction"].shape == val["y"].shape
                and np.isfinite(saved_val["prediction"]).all(), "Invalid saved validation predictions")
        replay_max_difference = float(np.max(np.abs(
            predictions[observation_n] - saved_val["prediction"][list(indices)]
        )))
        for n in grids:
            for position, index in enumerate(indices):
                base = dict(case_id=row["id"], seed=row["seed"], sample_index=index,
                            sample_id=sample_ids[position], intervals=n, nodes_per_axis=n + 1,
                            inference_batch_seconds=inference_seconds[str(n)],
                            inference_batch_samples=len(indices))
                stage = time.perf_counter()
                metric = pde_comparator.compare(predictions[n][position], n, references[position])
                accuracy.append(dict(**base, reference_n=reference_n,
                                     comparison_seconds=time.perf_counter() - stage, **metric))
                stage = time.perf_counter()
                proxy = proxy_comparator.compare(predictions[n][position], n, predictions[max(grids)][position])
                consistency.append(dict(**base, model_reference_n=max(grids),
                                        comparison_seconds=time.perf_counter() - stage, **proxy))
        state_after = _state_sha(model.state_dict())
        saved_state_after = _state_sha(rt.states[row["id"]]["best_model_state"])
        require(state_before == state_after and saved_state_before == saved_state_after,
                "FNO weights or normalization buffers changed during inference")
        require(sha(rt.root / row["path"] / "best.pt") == provenance["best_sha256"],
                "Retained FNO checkpoint changed during inference")
        model_records.append(dict(case_id=row["id"], seed=row["seed"], load_seconds=load_seconds,
            inference_batch_seconds=inference_seconds, state_sha256_before=state_before,
            state_sha256_after=state_after, retained_checkpoint_sha256=provenance["best_sha256"],
            saved_state_unchanged=True, frozen_normalization=rt.states[row["id"]]["normalization"],
            original_grid_saved_prediction_max_difference=replay_max_difference))
        print("resolution model", row["id"], inference_seconds, flush=True)

    metric_fields = ["relative_l2", "relative_h1_seminorm"]
    accuracy_summary = _summary(accuracy, metric_fields, ["seed", "intervals", "nodes_per_axis"])
    proxy_summary = _summary(consistency, metric_fields, ["seed", "intervals", "nodes_per_axis"])
    csv_table(output / "pde_accuracy.csv", accuracy)
    csv_table(output / "finite_self_consistency.csv", consistency)
    csv_table(output / "retained_label_discretization_gap.csv", gaps)
    csv_table(output / "pde_accuracy_summary.csv", accuracy_summary)
    csv_table(output / "finite_self_consistency_summary.csv", proxy_summary)
    np.savez_compressed(output / "selected_validation_predictions.npz",
        sample_id=np.asarray(sample_ids), sample_index=np.asarray(indices),
        c_coefficients=retained["c_coefficients"][list(indices)],
        fine_pde_reference=references, retained_pde_label=retained["y"][list(indices)],
        **{f"coefficient_n_{n}": input_fields[n] for n in grids}, **prediction_arrays)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, rows, ylabel, title in [
        ("pde_accuracy", accuracy_summary, "relative PDE error",
         "Same FNO weights and train normalization on every grid"),
        ("finite_self_consistency", proxy_summary, "relative model difference",
         "Finite self-consistency proxy; no continuum convergence claim"),
    ]:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        for axis, field, label in zip(axes, metric_fields, ["L2", "H1 seminorm"]):
            for seed in (0, 1, 2):
                group = [r for r in rows if r["seed"] == seed]
                axis.plot([r["nodes_per_axis"] for r in group],
                          [r[field + "_mean"] for r in group], marker="o", label=f"seed {seed}")
            if name == "pde_accuracy":
                gap_mean = float(np.mean([r[field] for r in gaps]))
                axis.axhline(gap_mean, color="black", linestyle="--", label=f"old {old_n} to {reference_n} label gap")
                axis.set_yscale("log")
            axis.set_xlabel("Input/output nodes per axis")
            axis.set_ylabel(label + ": " + ylabel)
            axis.set_xticks([n + 1 for n in grids])
            axis.grid(True, alpha=.25)
            axis.legend(fontsize=8)
        figure.suptitle(title)
        figure.tight_layout()
        save_figure(figure, output, name)
    figure, axes = plt.subplots(1, len(grids) + 1, figsize=(3.1 * (len(grids) + 1), 3))
    displayed = [references[0]] + [prediction_arrays[f"prediction_seed_0_n_{n}"][0] for n in grids]
    vmin = min(float(v.min()) for v in displayed)
    vmax = max(float(v.max()) for v in displayed)
    for axis, values, title in zip(axes, displayed, [f"PDE reference n={reference_n}"] + [f"FNO seed 0, n={n}" for n in grids]):
        image = axis.imshow(values.T, origin="lower", extent=(0, 1, 0, 1), vmin=vmin, vmax=vmax)
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=.8)
    figure.suptitle(sample_ids[0] + "; selected by fixed index, not by error")
    save_figure(figure, output, "selected_field")

    for relative, digest in rt.inputs.items():
        require(sha(rt.root / relative) == digest, "Retained input changed: " + relative)
    report = dict(
        schema="ch03-fixed-fno-resolution-v1", passed=True, split="val", sample_indices=list(indices),
        sample_ids=sample_ids, intervals=list(grids), nodes_per_axis=[n + 1 for n in grids],
        independent_pde_reference_n=reference_n, retained_label_n=old_n,
        pde=dict(equation="-epsilon*Delta y + c(x)*y = 1; y|boundary=0", epsilon=config["epsilon"],
                 quadrature_order=config["quadrature_order"], retained_quality_thresholds=config["quality_gates"],
                 references=reference_records),
        comparison="Exact consistent-mass L2 and element-gradient H1 on nested SW--NE P1 grids; relative norm floor 1e-14",
        interpretation="PDE accuracy and finite self-consistency are separate. The finest model output is not a PDE reference or a continuum-limit certificate.",
        policy=dict(training_started=False, test_opened=False, model_selection=False,
                    weights_and_normalization_frozen=True, settings_selected_by_error=False,
                    retained_assets_unchanged=True, device="cpu", numerical_threads=2),
        models=model_records, pde_accuracy=accuracy, finite_self_consistency=consistency,
        retained_label_discretization_gap=gaps, pde_accuracy_summary=accuracy_summary,
        finite_self_consistency_summary=proxy_summary,
        timers=dict(validation_identity_seconds=identity_seconds, analytic_input_seconds=input_seconds,
                    reference_geometry_seconds=geometry_seconds, wall_seconds=time.perf_counter() - started),
    )
    dump(output / "resolution.json", report)
    return report
