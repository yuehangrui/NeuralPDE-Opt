"""CPU online costs and explicitly incomplete historical offline accounting.

These are four fixed validation cases, not an architecture ranking. Classical
LU/CG solve the same analytic-reaction FEM64 system. FNO is assessed both as a
trusted solve and as an approximation at all predeclared error tolerances.
"""

import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import cg, splu

from .common import bind_case, csv_table, dump, read, require, save_figure, sha
from .resolution import _nodes, _pin, _state_sha


RESIDUAL_TOLERANCE = 1e-8
MAX_CG_ITERATIONS = 10000
APPROXIMATION_TOLERANCES = (1e-2, 1e-3, 1e-4)


def distribution(values):
    values = np.asarray(values, dtype=float)
    require(values.ndim == 1 and len(values) and np.isfinite(values).all()
            and np.min(values) >= 0, "Invalid timing samples")
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return dict(count=len(values), median=float(median), q25=float(q25), q75=float(q75),
                iqr=float(q75 - q25), minimum=float(values.min()), maximum=float(values.max()))


def weighted_residual(matrix, x, rhs, weights):
    """True final residual, independently recomputed after the solver returns."""
    residual = matrix @ x - rhs
    weights = np.asarray(weights, dtype=float)
    require(weights.shape == rhs.shape and np.isfinite(weights).all() and np.min(weights) > 0,
            "Positive interior mass weights required")
    require(np.isfinite(residual).all(), "Nonfinite final residual")
    numerator = float(np.linalg.norm(residual / np.sqrt(weights)))
    denominator = max(float(np.linalg.norm(rhs / np.sqrt(weights))), 1e-14)
    return numerator / denominator


def conditional_break_even(offline_lower_bound, classical_online, surrogate_online, eligible):
    """A lower-bound scenario, never a complete historical break-even claim."""
    values = [offline_lower_bound, classical_online, surrogate_online]
    require(np.isfinite(values).all() and min(values) >= 0, "Invalid cost scenario")
    saving = classical_online - surrogate_online
    base = dict(offline_lower_bound_seconds=offline_lower_bound,
                classical_online_seconds=classical_online, surrogate_online_seconds=surrogate_online,
                per_query_saving_seconds=saving, eligibility_passed=bool(eligible),
                formula="C_off/(C_class-C_online)", complete_offline_cost_measured=False)
    if not eligible:
        return dict(**base, finite_threshold=False, threshold_queries=None,
                    nonworse_integer_queries=None, strict_savings_integer_queries=None,
                    reason="Predeclared accuracy/residual gate failed on at least one fixed case")
    if saving <= 0:
        return dict(**base, finite_threshold=False, threshold_queries=None,
                    nonworse_integer_queries=None, strict_savings_integer_queries=None,
                    reason="No positive measured warm per-query saving")
    threshold = offline_lower_bound / saving
    return dict(**base, finite_threshold=True, threshold_queries=threshold,
                nonworse_integer_queries=math.ceil(threshold), strict_savings_integer_queries=math.floor(threshold) + 1,
                reason="Conditional lower bound only; unmeasured offline work can increase it")


def cold_accounting(geometry_seconds, load_seconds, first_query_seconds):
    require(np.isfinite([geometry_seconds, load_seconds, first_query_seconds]).all()
            and min(geometry_seconds, load_seconds, first_query_seconds) >= 0, "Invalid cold timing")
    return dict(geometry_seconds=geometry_seconds, checkpoint_load_seconds=load_seconds,
                first_query_seconds=first_query_seconds,
                cold_total_seconds=geometry_seconds + load_seconds + first_query_seconds,
                warm_query_excludes_geometry_and_load=True)


def classical_query(fem, field, interior, mass_weights, method):
    """Fresh assembly and factor/preconditioner on each one-case online query."""
    begin = time.perf_counter()
    stage = time.perf_counter()
    full, load, _ = fem.assemble(field)
    matrix, rhs = full[interior][:, interior].tocsr(), load[interior]
    assembly_seconds = time.perf_counter() - stage
    stage = time.perf_counter()
    if method == "lu":
        factor = splu(matrix.tocsc())
        setup_seconds = time.perf_counter() - stage
        stage = time.perf_counter()
        x = factor.solve(rhs)
        solve_seconds = time.perf_counter() - stage
        iterations, info = 1, 0
    elif method == "cg_jacobi":
        diagonal = matrix.diagonal()
        require(np.isfinite(diagonal).all() and np.min(diagonal) > 0, "Jacobi diagonal must be positive")
        preconditioner = sparse.diags(1 / diagonal)
        setup_seconds = time.perf_counter() - stage
        count = [0]
        def callback(value):
            count[0] += 1
        stage = time.perf_counter()
        x, info = cg(matrix, rhs, M=preconditioner, x0=np.zeros_like(rhs),
                     rtol=RESIDUAL_TOLERANCE, atol=0.0, maxiter=MAX_CG_ITERATIONS, callback=callback)
        solve_seconds = time.perf_counter() - stage
        iterations = count[0]
    else:
        raise ValueError("Unknown classical route")
    stage = time.perf_counter()
    true_residual = weighted_residual(matrix, x, rhs, mass_weights)
    verification_seconds = time.perf_counter() - stage
    total = time.perf_counter() - begin
    record = dict(method=method, assembly_seconds=assembly_seconds, setup_seconds=setup_seconds,
                  solve_seconds=solve_seconds, residual_verification_seconds=verification_seconds,
                  online_seconds=total, iterations=iterations, scipy_info=int(info),
                  true_weighted_relative_residual=true_residual,
                  converged=bool(info == 0 and true_residual <= RESIDUAL_TOLERANCE))
    return x, matrix, rhs, record


def _mass_error(mass, prediction, reference):
    error, reference = np.asarray(prediction).reshape(-1) - np.asarray(reference).reshape(-1), np.asarray(reference).reshape(-1)
    numerator = np.sqrt(max(0.0, float(error @ (mass @ error))))
    denominator = max(np.sqrt(max(0.0, float(reference @ (mass @ reference)))), 1e-14)
    require(np.isfinite([numerator, denominator]).all(), "Nonfinite exact P1 error norm")
    return float(numerator / denominator)


def _historical(rt):
    training = []
    for row in rt.rows:
        bind_case(rt, row, need_predictions=False)
        relative = (Path(row["path"]) / "metrics.json").as_posix()
        path = _pin(rt, relative)
        manifest_path = _pin(rt, (Path(row["path"]) / "manifest.json").as_posix())
        manifest = read(manifest_path)
        require(manifest["metrics.json"] == sha(path), "Historical metrics manifest differs")
        metrics = read(path)
        require(metrics["test_evaluations"] == 0 and metrics["epochs"] == row["epochs"]
                and metrics["seed"] == row["seed"], "Historical timing case identity differs")
        elapsed = metrics.get("elapsed_seconds")
        require(isinstance(elapsed, (int, float)) and np.isfinite(elapsed) and elapsed >= 0,
                "Missing/invalid retained elapsed timer: " + row["id"])
        training.append(dict(case_id=row["id"], family=row["family"], variant=row["variant"],
                             seed=row["seed"], recorded_elapsed_seconds=elapsed, metrics_sha256=sha(path),
                             scope="Retained per-run elapsed timer; not full preparation plus final independent validation"))
    require(len(training) == 57, "Historical timing inventory must contain 57 runs")
    preparation, partial = [], []
    for name in ("reaction_v1", "varmion_v1", "hints_v1"):
        relative = f"data/ch03/{name}/quality.json"
        path = _pin(rt, relative)
        quality = read(path)
        require(quality.get("passed") is True, "Historical dataset quality did not pass")
        manifest = read(rt.root / f"data/ch03/{name}/manifest.json")
        require(manifest[path.name] == sha(path), "Historical quality checksum differs")
        local = []
        def scan(value, keypath=""):
            if isinstance(value, dict):
                for key, item in value.items():
                    position = keypath + "/" + str(key)
                    if key == "seconds" and isinstance(item, (int, float)):
                        require(np.isfinite(item) and item >= 0, "Invalid historical solver duration")
                        local.append(dict(dataset=name, json_path=position, seconds=float(item)))
                    elif isinstance(item, (dict, list)):
                        scan(item, position)
            elif isinstance(value, list):
                for index, item in enumerate(value):scan(item, keypath + "/" + str(index))
        scan(quality)
        partial.extend(local)
        preparation.append(dict(dataset=name, quality_sha256=sha(path), timed_components=len(local),
                                known_component_sum_seconds=sum(v["seconds"] for v in local),
                                full_preparation_seconds=None, full_preparation_status="UNMEASURED",
                                scope="Individual saved solver timers only; geometry, audits, reloads, exports and other untimed phases excluded"))
    return dict(training=training, preparation=preparation, partial_solver_timers=partial,
                recorded_run_timer_sum_seconds=sum(r["recorded_elapsed_seconds"] for r in training),
                full_offline_wall_seconds=None, complete_offline_cost_measured=False,
                warning="Per-run timers can overlap across concurrent historical jobs and used historical hardware; their sum is not full wall time or a CPU2-normalized cost.",
                unmeasured=["full dataset preparation/quality assurance", "basis and residual-data preparation where untimed",
                            "full independent final validation/reload/audit", "end-to-end historical wall time",
                            "historical hardware-normalized resource cost"])


def run(rt, output, indices=(0, 1, 2, 3), repeats=5, device="cpu"):
    from threadpoolctl import threadpool_info, threadpool_limits

    require(str(device) == "cpu", "This cost diagnostic is CPU-only")
    rt.torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        return _run(rt, output, indices, repeats, threadpool_info())


def _run(rt, output, indices, repeats, threadpools):
    from neuralpde_opt.chapter3.reaction import ReactionField, ReactionFEM, draw_reaction, validate_config

    begin = time.perf_counter()
    output, indices = Path(output), tuple(indices)
    require(output.is_dir() and not any(output.iterdir()), "Use an empty precreated costs directory")
    require(type(repeats) is int and repeats >= 1, "Positive repeat count required")
    require(indices and len(set(indices)) == len(indices) and all(type(i) is int and i >= 0 for i in indices),
            "Invalid fixed validation indices")
    config_path = _pin(rt, "data/ch03/reaction_v1/config.json")
    reference_path = _pin(rt, "data/ch03/reaction_v1/val_reference.npz")
    manifest = read(rt.root / "data/ch03/reaction_v1/manifest.json")
    require(sha(config_path) == manifest[config_path.name] and sha(reference_path) == manifest[reference_path.name],
            "Retained reaction inputs differ from their manifest")
    config = validate_config(read(config_path))
    from .common import arrays
    retained = arrays(reference_path)
    val = rt.data["fixed"]
    require(np.array_equal(retained["sample_id"], val["sample_id"])
            and max(indices) < len(val["sample_id"]), "Cost validation IDs/indices differ")
    n = config["observation_n"]
    require(n == 64, "This retained cost protocol uses the original FEM64 observation grid")
    stage = time.perf_counter()
    nodes = _nodes(n)
    coordinate_seconds = time.perf_counter() - stage
    stage = time.perf_counter()
    fem = ReactionFEM(n, config["epsilon"], config["quadrature_order"])
    geometry_seconds = time.perf_counter() - stage
    stage = time.perf_counter()
    mass_system = rt.P1System(n, config["epsilon"])
    mass_setup_seconds = time.perf_counter() - stage
    interior = fem.mesh.interior
    require(np.array_equal(interior, mass_system.interior), "Cost/audit P1 geometry differs")
    weights = mass_system.lumped[interior]
    fields, sample_ids = [], []
    for index in indices:
        coeff = retained["c_coefficients"][index]
        require(np.array_equal(coeff, draw_reaction(config, "val", index)), "Unexpected validation coefficient stream")
        field = ReactionField(coeff, config["reaction"])
        require(np.array_equal(field.reaction(nodes), val["c"][index]), "Cost analytic/nodal field identity differs")
        require(str(val["sample_id"][index]) == f"reaction-v1:val:{index:04d}", "Non-validation cost case")
        fields.append(field)
        sample_ids.append(str(val["sample_id"][index]))
    try:load_average_before = list(os.getloadavg())
    except (AttributeError, OSError):load_average_before = None

    classical, classical_cold, references, reference_operators = [], [], {}, {}
    for method in ("lu", "cg_jacobi"):
        x, matrix, rhs, first = classical_query(fem, fields[0], interior, weights, method)
        require(first["converged"], "Classical first-call final residual failed")
        classical_cold.append(dict(sample_id=sample_ids[0], **first,
            **cold_accounting(geometry_seconds, 0.0, first["online_seconds"]),
            checkpoint_load_applicable=False))
        for repetition in range(repeats):
            for position, (index, field) in enumerate(zip(indices, fields)):
                x, matrix, rhs, timing = classical_query(fem, field, interior, weights, method)
                require(timing["converged"], "Classical final residual failed the fixed tolerance")
                full = np.zeros((n + 1) ** 2)
                full[interior] = x
                if method == "lu":
                    if index not in references:
                        references[index] = full.reshape(n + 1, n + 1)
                        reference_operators[index] = (matrix, rhs)
                    discrepancy = _mass_error(mass_system.mass, full, references[index])
                else:
                    discrepancy = _mass_error(mass_system.mass, full, references[index])
                classical.append(dict(sample_index=index, sample_id=sample_ids[position], repetition=repetition,
                                      state_relative_l2_vs_direct=discrepancy, **timing))

    selected = sorted([r for r in rt.rows if r["family"] == "baseline" and r["variant"] == "fno"],
                      key=lambda r: r["seed"])
    require(len(selected) == 3 and [r["seed"] for r in selected] == [0, 1, 2], "Expected all three fixed FNO seeds")
    fno, loads, model_records, fno_predictions = [], [], [], {}
    def fno_query(model, field):
        query_begin = time.perf_counter()
        stage = time.perf_counter()
        nodal = field.reaction(nodes)
        analytic_seconds = time.perf_counter() - stage
        stage = time.perf_counter()
        tensor = rt.torch.as_tensor(nodal[None], dtype=rt.torch.float32, device="cpu")
        tensor_seconds = time.perf_counter() - stage
        stage = time.perf_counter()
        with rt.torch.inference_mode():prediction = model(tensor)
        forward_seconds = time.perf_counter() - stage
        stage = time.perf_counter()
        prediction = prediction.detach().double().cpu().numpy()[0]
        export_seconds = time.perf_counter() - stage
        total = time.perf_counter() - query_begin
        require(prediction.shape == (n + 1, n + 1) and np.isfinite(prediction).all(), "Invalid FNO online output")
        return prediction, dict(analytic_input_seconds=analytic_seconds, tensor_seconds=tensor_seconds,
            forward_seconds=forward_seconds, export_seconds=export_seconds, online_seconds=total)
    for row in selected:
        provenance = bind_case(rt, row)
        saved = rt.states[row["id"]]
        require(saved["identity"]["dataset_manifest_sha256"] == rt.inputs["data/ch03/reaction_v1/manifest.json"]
                and float(saved["identity"]["epsilon"]) == config["epsilon"],
                "Cost FNO checkpoint/data problem identity differs")
        saved_sha = _state_sha(saved["best_model_state"])
        retained_model = None
        for repetition in range(repeats):
            stage = time.perf_counter()
            model, auxiliary = rt.predictors.build(row, "cpu")
            load_seconds = time.perf_counter() - stage
            require(auxiliary is None and not model.training and _state_sha(model.state_dict()) == saved_sha,
                    "Loaded FNO differs from its fixed selected checkpoint")
            prediction, timing = fno_query(model, fields[0])
            loads.append(dict(case_id=row["id"], seed=row["seed"], repetition=repetition,
                sample_id=sample_ids[0], **cold_accounting(coordinate_seconds, load_seconds, timing["online_seconds"]),
                **{"first_" + key: value for key, value in timing.items()}))
            if repetition == 0:retained_model = model
        for repetition in range(repeats):
            for position, (index, field) in enumerate(zip(indices, fields)):
                prediction, timing = fno_query(retained_model, field)
                key = (row["seed"], index)
                if key not in fno_predictions:fno_predictions[key] = prediction.copy()
                require(np.array_equal(prediction, fno_predictions[key]), "Warm deterministic FNO output changed")
                stage = time.perf_counter()
                matrix, rhs = reference_operators[index]
                residual = weighted_residual(matrix, prediction.reshape(-1)[interior], rhs, weights)
                relative_l2 = _mass_error(mass_system.mass, prediction, references[index])
                boundary = float(max(np.max(np.abs(prediction[[0, -1], :])), np.max(np.abs(prediction[:, [0, -1]]))))
                audit_seconds = time.perf_counter() - stage
                fno.append(dict(case_id=row["id"], seed=row["seed"], sample_index=index,
                    sample_id=sample_ids[position], repetition=repetition, **timing,
                    state_relative_l2_vs_direct=relative_l2, true_weighted_relative_residual=residual,
                    boundary_max=boundary, diagnostic_accuracy_audit_seconds=audit_seconds,
                    trusted_solve_eligible=bool(residual <= RESIDUAL_TOLERANCE and boundary <= 1e-12)))
        require(_state_sha(retained_model.state_dict()) == saved_sha
                and _state_sha(rt.states[row["id"]]["best_model_state"]) == saved_sha,
                "Weights/normalization/checkpoint state changed during cost measurements")
        require(sha(rt.root / row["path"] / "best.pt") == provenance["best_sha256"], "Retained FNO checkpoint changed")
        model_records.append(dict(case_id=row["id"], seed=row["seed"], frozen_state_sha256=saved_sha,
                                  checkpoint_sha256=provenance["best_sha256"], unchanged=True,
                                  historical_training_runtime=saved["identity"].get("runtime")))

    historical = _historical(rt)
    summaries, eligibility, break_even = [], [], []
    for method in ("lu", "cg_jacobi"):
        records = [r for r in classical if r["method"] == method]
        summaries.append(dict(method=method, **distribution([r["online_seconds"] for r in records])))
    for row in selected:
        records = [r for r in fno if r["seed"] == row["seed"]]
        summaries.append(dict(method=f"fno_seed_{row['seed']}", **distribution([r["online_seconds"] for r in records])))
        gates = [("trusted_solve", RESIDUAL_TOLERANCE,
                  all(r["trusted_solve_eligible"] for r in records), "true_weighted_relative_residual")]
        gates += [("approximation", tolerance,
                   all(r["state_relative_l2_vs_direct"] <= tolerance for r in records), "state_relative_l2_vs_direct")
                  for tolerance in APPROXIMATION_TOLERANCES]
        train_elapsed = next(r["recorded_elapsed_seconds"] for r in historical["training"] if r["case_id"] == row["id"])
        data_partial = next(r["known_component_sum_seconds"] for r in historical["preparation"] if r["dataset"] == "reaction_v1")
        lower_bound = train_elapsed + data_partial
        for role, tolerance, passed, criterion in gates:
            eligibility.append(dict(case_id=row["id"], seed=row["seed"], role=role, tolerance=tolerance,
                criterion=criterion, passed=passed, maximum_observed=max(r[criterion] for r in records),
                scope="Only these fixed validation cases; not a changed historical acceptance gate"))
            for method in ("lu", "cg_jacobi"):
                classical_median = next(s["median"] for s in summaries if s["method"] == method)
                online_median = next(s["median"] for s in summaries if s["method"] == f"fno_seed_{row['seed']}")
                scenario = conditional_break_even(lower_bound, classical_median, online_median, passed)
                break_even.append(dict(case_id=row["id"], seed=row["seed"], role=role, tolerance=tolerance,
                    classical=method, **scenario,
                    offline_scenario="Sequential allocation of this model's retained train elapsed timer plus saved reaction-label solve timers; all untimed preparation/final validation omitted",
                    comparison_scope="Configured high-accuracy LU/CG costs; not minimum-cost classical methods at a loose approximation tolerance",
                    historical_hardware_not_normalized_to_online_cpu2=True))
    per_case = []
    for method in ("lu", "cg_jacobi") + tuple(f"fno_seed_{seed}" for seed in (0, 1, 2)):
        source = classical if method in ("lu", "cg_jacobi") else fno
        for index, sid in zip(indices, sample_ids):
            records = [r for r in source if r["sample_index"] == index
                       and (r["method"] == method if "method" in r else method == f"fno_seed_{r['seed']}")]
            per_case.append(dict(method=method, sample_index=index, sample_id=sid,
                                 **distribution([r["online_seconds"] for r in records])))
    cold_summary = []
    for seed in (0, 1, 2):
        records = [r for r in loads if r["seed"] == seed]
        for field in ("checkpoint_load_seconds", "first_query_seconds", "cold_total_seconds"):
            cold_summary.append(dict(seed=seed, quantity=field, **distribution([r[field] for r in records])))
    observed_diagnostics = []
    for path in sorted(output.parent.glob("*/resolution.json")):
        diagnostic = read(path)
        observed_diagnostics.append(dict(file=str(path), sha256=sha(path),
            reference_solve_and_audit_wall_seconds=sum(r["wall_seconds"] for r in diagnostic["pde"]["references"]),
            diagnostic_wall_seconds=diagnostic["timers"]["wall_seconds"],
            scope="New diagnostic execution only, never historical dataset preparation cost"))
    for relative, digest in rt.inputs.items():
        require(sha(rt.root / relative) == digest, "Retained input changed: " + relative)
    csv_table(output / "classical_online_raw.csv", classical)
    csv_table(output / "classical_cold_first.csv", classical_cold)
    csv_table(output / "fno_warm_online_raw.csv", fno)
    csv_table(output / "fno_load_and_first_call_raw.csv", loads)
    csv_table(output / "warm_online_summary.csv", summaries)
    csv_table(output / "warm_per_case_summary.csv", per_case)
    csv_table(output / "fno_cold_summary.csv", cold_summary)
    csv_table(output / "accuracy_role_eligibility.csv", eligibility)
    csv_table(output / "conditional_break_even_lower_bounds.csv", break_even)
    csv_table(output / "historical_training_timers.csv", historical["training"])
    csv_table(output / "historical_preparation_coverage.csv", historical["preparation"])
    np.savez_compressed(output / "cost_validation_predictions.npz", sample_id=np.asarray(sample_ids),
        direct=np.asarray([references[i] for i in indices]),
        **{f"fno_seed_{seed}": np.asarray([fno_predictions[(seed, i)] for i in indices]) for seed in (0, 1, 2)})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(9, 4))
    values = [s["median"] * 1000 for s in summaries]
    error = np.asarray([[s["median"] - s["q25"] for s in summaries],
                        [s["q75"] - s["median"] for s in summaries]]) * 1000
    axis.bar([s["method"] for s in summaries], values, yerr=error, capsize=4)
    axis.set_ylabel("Warm query time (ms)")
    axis.set_title("CPU2, four fixed validation fields; distinct accuracy roles")
    axis.grid(axis="y", alpha=.25)
    save_figure(figure, output, "warm_online_costs")
    try:load_average_after = list(os.getloadavg())
    except (AttributeError, OSError):load_average_after = None
    report = dict(schema="ch03-cpu-cost-accounting-v1", passed=True, split="val", repeats=repeats,
        source=rt.source,
        sample_indices=list(indices), sample_ids=sample_ids, n=n, epsilon=config["epsilon"],
        problem="-epsilon*Delta y+c(x)*y=1 with zero Dirichlet data; analytic ReactionField at FEM quadrature and FNO input nodes",
        classical_operator="ReactionFEM analytic-coefficient weighted mass, unlike the nodal-P1 coefficient interpolation used by physics/HINTS; LU and CG use identical A_h,b_h",
        comparison_norm="Exact consistent P1 mass L2; independently recomputed interior mass-lumped dual residual",
        gates=dict(trusted_solve_true_weighted_relative_residual=RESIDUAL_TOLERANCE,
            cg_rtol=RESIDUAL_TOLERANCE, cg_atol=0.0, cg_max_iterations=MAX_CG_ITERATIONS,
            approximation_state_relative_l2=list(APPROXIMATION_TOLERANCES), reference="same analytic-reaction FEM64 direct solution, not continuum truth",
            historical_acceptance_gates_changed=False),
        online_scope="One query, includes analytic-field evaluation. Classical includes fresh assembly, restriction, LU factor/solve or Jacobi setup/CG and final residual verification. FNO includes input nodes, dtype conversion, frozen normalization/forward, and output export; independent accuracy audits are measured separately, excluded from online timing.",
        cold_scope="Fresh model object/load or first classical call in the existing process; OS page caches and prior numerical kernels are not forced cold. Shared geometry is reported separately. Warm queries reuse geometry/model but never classical factorizations or preconditioners.",
        geometry=dict(classical_shared_geometry_seconds=geometry_seconds,
                      fno_coordinate_setup_seconds=coordinate_seconds,
                      diagnostic_mass_norm_geometry_seconds=mass_setup_seconds,
                      diagnostic_mass_geometry_excluded_from_online=True),
        hardware=dict(platform=platform.platform(), python=sys.version, processor=platform.processor(),
            cpu_count=os.cpu_count(), torch_threads=rt.torch.get_num_threads(), threadpools=threadpools,
            numpy_version=np.__version__, scipy_version=scipy.__version__, torch_version=str(rt.torch.__version__),
            load_average_before=load_average_before, load_average_after=load_average_after,
            busy_gpu_used=False, concurrent_workload_caveat="Other server jobs may influence CPU/cache/load; these measurements are local observations, not guarantees"),
        policy=dict(training_started=False, test_opened=False, selection=False, frozen_assets_unchanged=True,
                    no_architecture_ranking=True, no_guaranteed_speedup=True),
        models=model_records, classical_raw=classical, classical_first_calls=classical_cold,
        fno_warm_raw=fno, fno_load_and_first_call_raw=loads, warm_summary=summaries,
        per_case_warm_summary=per_case, fno_cold_summary=cold_summary, eligibility=eligibility,
        conditional_break_even_lower_bounds=break_even, historical_offline=historical,
        separately_observed_new_diagnostics=observed_diagnostics, wall_seconds=time.perf_counter() - begin)
    dump(output / "costs.json", report)
    return report
