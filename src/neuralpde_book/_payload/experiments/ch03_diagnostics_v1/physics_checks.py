"""Validation-only discrete P1 physics checks of retained predictions.

The equations here use the *nodal* P1 coefficient/source interpolants on the
public 65 x 65 grid. They are not pointwise strong residuals of the continuous
high-fidelity data-generating equation. No network is built or evaluated.
"""
from pathlib import Path
import hashlib
import importlib.util

import numpy as np
from scipy.sparse.linalg import splu


_SPEC = importlib.util.spec_from_file_location(
    "_neuralpde_ch03_diagnostic_common", Path(__file__).with_name("common.py"))
common = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(common)

NORM_FLOOR = 1e-14


def _finite(value, name):
    result = float(value)
    common.require(np.isfinite(result), "Non-finite or unrepresentable diagnostic: " + name)
    return result


def _norm(values):
    """Scale before squaring so representable tiny norms cannot become zero."""
    values = np.asarray(values, dtype=np.float64)
    common.require(values.size > 0 and np.isfinite(values).all(), "Invalid norm vector")
    scale = float(np.max(np.abs(values)))
    if scale == 0:
        return 0.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = scale * np.sqrt(np.sum((values / scale) ** 2))
    common.require(np.isfinite(result) and result > 0, "Vector norm is not representable")
    return float(result)


def _quadratic_norm(values, matrix):
    values = np.asarray(values, dtype=np.float64)
    common.require(values.ndim == 1 and np.isfinite(values).all(), "Invalid quadratic-norm vector")
    scale = float(np.max(np.abs(values)))
    if scale == 0:
        return 0.
    unit = values / scale
    square = float(unit @ (matrix @ unit))
    common.require(np.isfinite(square) and square > 0, "Invalid positive quadratic norm")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = scale * np.sqrt(square)
    common.require(np.isfinite(result) and result > 0, "Quadratic norm is not representable")
    return float(result)


def _weighted_dual(values, diagonal):
    diagonal = np.asarray(diagonal, dtype=np.float64)
    common.require(np.isfinite(diagonal).all() and np.all(diagonal > 0), "Invalid diagonal metric")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = np.asarray(values, dtype=np.float64) / np.sqrt(diagonal)
    return _norm(scaled)


def _digest(field):
    array = np.ascontiguousarray(field, dtype=np.float64)
    return hashlib.sha256(array.tobytes()).hexdigest()


class DiscreteCache:
    """Reuse matrices by c, loads by f and same-discrete direct solves by (c,f)."""

    def __init__(self, system):
        self.system = system
        axis = np.linspace(0, 1, system.n + 1)
        xx, yy = np.meshgrid(axis, axis, indexing="ij")
        expected_nodes = np.stack((xx.ravel(), yy.ravel()), axis=-1)
        common.require(np.array_equal(system.mesh.nodes, expected_nodes)
                       and system.mass.shape == (system.size, system.size),
                       "P1 grid ordering differs from the retained public-grid convention")
        self.matrices, self.loads, self.solutions = {}, {}, {}

    def get(self, coefficient, source):
        system = self.system
        shape = (system.n + 1, system.n + 1)
        coefficient, source = np.asarray(coefficient, dtype=np.float64), np.asarray(source, dtype=np.float64)
        common.require(coefficient.shape == source.shape == shape
                       and np.isfinite(coefficient).all() and coefficient.min() > 0
                       and np.isfinite(source).all(), "Invalid nodal coefficient/source grid")
        ck, fk = _digest(coefficient), _digest(source)
        if ck not in self.matrices:
            matrix, _ = system.assemble(coefficient)
            interior_matrix = matrix[system.interior][:, system.interior].tocsc()
            diagonal = interior_matrix.diagonal()
            common.require(np.isfinite(matrix.data).all() and np.all(diagonal > 0),
                           "Invalid assembled P1 matrix")
            self.matrices[ck] = dict(matrix=matrix, diagonal=diagonal,
                                     factor=splu(interior_matrix))
        if fk not in self.loads:
            load = np.asarray(system.mass @ source.ravel()).ravel()
            common.require(np.isfinite(load).all(), "Invalid assembled P1 source load")
            self.loads[fk] = load
        pair = ck, fk
        if pair not in self.solutions:
            entry, load = self.matrices[ck], self.loads[fk]
            exact = np.zeros(system.size, dtype=np.float64)
            exact[system.interior] = entry["factor"].solve(load[system.interior])
            residual = (entry["matrix"] @ exact - load)[system.interior]
            direct_residual = _weighted_dual(residual, system.lumped[system.interior])
            load_norm = _weighted_dual(load[system.interior], system.lumped[system.interior])
            relative = _finite(direct_residual / max(load_norm, NORM_FLOOR), "direct residual")
            common.require(relative < 1e-10, "Same-discrete direct solve failed stationarity check")
            self.solutions[pair] = dict(exact=exact, load=load,
                                       direct_relative_lumped_dual_residual=relative, **entry)
        return self.solutions[pair]

    def counts(self):
        return dict(coefficient_matrices=len(self.matrices), source_loads=len(self.loads),
                    coefficient_source_direct_solves=len(self.solutions))


def _checked_dataset(system, data, dataset):
    common.require(dataset in {"fixed", "cf"}, "Unsupported development dataset")
    common.require(all(key in data for key in ("c", "y", "sample_id")), "Missing development arrays")
    coefficient, target, ids = np.asarray(data["c"]), np.asarray(data["y"]), np.asarray(data["sample_id"])
    shape = (system.n + 1, system.n + 1)
    common.require(coefficient.ndim == 3 and len(coefficient) > 0
                   and coefficient.shape[1:] == shape and target.shape == coefficient.shape,
                   "Development coefficient/target/grid shapes differ")
    common.require(coefficient.dtype.kind in "fiu" and target.dtype.kind in "fiu"
                   and np.isfinite(coefficient).all() and coefficient.min() > 0
                   and np.isfinite(target).all(), "Invalid development fields")
    common.require(ids.ndim == 1 and len(ids) == len(coefficient)
                   and len(set(map(str, ids))) == len(ids)
                   and all(":val:" in str(value) for value in ids),
                   "Expected unique explicit validation sample IDs")
    if dataset == "cf":
        common.require("f" in data, "Missing saved CF source")
    source = np.asarray(data["f"]) if "f" in data else np.ones_like(coefficient, dtype=np.float64)
    common.require(source.shape == coefficient.shape and source.dtype.kind in "fiu"
                   and np.isfinite(source).all(), "Invalid development source")
    return coefficient, source, target, ids


def measure_field(cache, entry, values):
    """Measure actual boundary values; never mask a prediction before checking.

    For zero boundary error, E(y)-E(y*)=0.5*e^T*A*e. For a nonzero boundary
    trace the exact algebraic identity also contains e^T*(A*y*-b), which must
    not be hidden by clamping the prediction or calling the raw gap an error.
    """
    system = cache.system
    values = np.asarray(values, dtype=np.float64)
    common.require(values.shape == (system.n + 1, system.n + 1) and np.isfinite(values).all(),
                   "Invalid prediction field")
    y, exact, matrix, load = values.ravel(), entry["exact"], entry["matrix"], entry["load"]
    error = y - exact
    common.require(np.isfinite(error).all(), "Prediction error is not representable")
    residual = (matrix @ y - load)[system.interior]
    lumped = system.lumped[system.interior]
    residual_norm, load_norm = _weighted_dual(residual, lumped), _weighted_dual(load[system.interior], lumped)
    diagonal_norm = _weighted_dual(residual, entry["diagonal"])
    diagonal_load_norm = _weighted_dual(load[system.interior], entry["diagonal"])
    correction = np.zeros(system.size)
    correction[system.interior] = residual / entry["diagonal"]
    error_l2, exact_l2 = _quadratic_norm(error, system.mass), _quadratic_norm(exact, system.mass)
    correction_l2 = _quadratic_norm(correction, system.mass)
    energy = _finite(.5 * y @ (matrix @ y) - load @ y, "energy")
    exact_energy = _finite(.5 * exact @ (matrix @ exact) - load @ exact, "direct energy")
    gap = _finite(energy - exact_energy, "energy gap")
    energy_error = _quadratic_norm(error, matrix)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        half_error = _finite(.5 * np.float64(energy_error) * energy_error, "half energy error squared")
    if energy_error > 0:
        common.require(half_error > 0, "Squared energy error is not representable")
    cross = _finite(error @ (matrix @ exact - load), "boundary/stationarity cross term")
    boundary = float(np.max(np.abs(y[system.boundary])))
    return dict(
        lumped_dual_residual_absolute=residual_norm,
        lumped_dual_residual_relative=_finite(residual_norm / max(load_norm, NORM_FLOOR), "relative residual"),
        jacobi_diagonal_dual_residual_absolute=diagonal_norm,
        jacobi_diagonal_dual_residual_relative=_finite(diagonal_norm / max(diagonal_load_norm, NORM_FLOOR), "Jacobi dual relative"),
        jacobi_correction_p1_l2=correction_l2,
        jacobi_correction_relative_to_discrete_state_l2=_finite(correction_l2 / max(exact_l2, NORM_FLOOR), "relative correction"),
        state_l2_error_to_same_discrete=error_l2,
        state_l2_relative_to_same_discrete=_finite(error_l2 / max(exact_l2, NORM_FLOOR), "relative state error"),
        energy=energy, same_discrete_energy=exact_energy, energy_gap_to_same_discrete=gap,
        half_energy_error_squared=half_error, boundary_stationarity_cross_term=cross,
        uncorrected_energy_identity_defect=_finite(gap - half_error, "uncorrected identity defect"),
        corrected_energy_identity_defect=_finite(gap - half_error - cross, "corrected identity defect"),
        absolute_uncorrected_energy_identity_defect=abs(_finite(gap - half_error, "uncorrected identity defect")),
        absolute_corrected_energy_identity_defect=abs(_finite(gap - half_error - cross, "corrected identity defect")),
        boundary_max=boundary,
        direct_relative_lumped_dual_residual=entry["direct_relative_lumped_dual_residual"],
    )


def measure_predictions(cache, data, prediction, sample_ids, dataset):
    coefficient, source, _, ids = _checked_dataset(cache.system, data, dataset)
    prediction, sample_ids = np.asarray(prediction), np.asarray(sample_ids)
    common.require(prediction.shape == coefficient.shape and prediction.dtype.kind in "fiu"
                   and np.isfinite(prediction).all(), "Prediction/development grid shapes or values differ")
    common.require(np.array_equal(sample_ids, ids), "Prediction/validation sample IDs differ")
    return [dict(sample_id=str(ids[j]), **measure_field(cache, cache.get(c, f), prediction[j]))
            for j, (c, f) in enumerate(zip(coefficient, source))]


def _aggregate(rows):
    columns = [key for key in rows[0] if key != "sample_id"]
    result = {}
    for key in columns:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        result[key] = dict(mean=_finite(values.mean(), "mean " + key),
                           median=_finite(np.median(values), "median " + key),
                           max=_finite(values.max(), "max " + key))
    return result


def run(rt, output):
    """Write diagnostics for the 54 retained non-HINTS validation predictions."""
    output = Path(output)
    common.require(output.is_dir(), "Diagnostic output must already exist")
    selected = [row for row in rt.rows if row["family"] != "hints"]
    common.require(len(selected) == 54 and len({row["id"] for row in selected}) == 54,
                   "Unexpected non-HINTS prediction inventory")
    cache = DiscreteCache(rt.P1System(64, .01))
    target_rows = []
    for dataset in ("fixed", "cf"):
        coefficient, source, target, ids = _checked_dataset(cache.system, rt.data[dataset], dataset)
        common.require(len(ids) == (32 if dataset == "fixed" else 64), "Unexpected validation sample count")
        for j, (c, f) in enumerate(zip(coefficient, source)):
            measured = measure_field(cache, cache.get(c, f), target[j])
            target_rows.append(dict(dataset=dataset, sample_id=str(ids[j]),
                coarse_nodal_equation_lumped_dual_residual_relative=measured["lumped_dual_residual_relative"],
                target_l2_distance_to_same_discrete=measured["state_l2_error_to_same_discrete"],
                target_l2_relative_to_same_discrete=measured["state_l2_relative_to_same_discrete"],
                boundary_max=measured["boundary_max"]))
    sample_rows, case_rows, cases = [], [], []
    for row in selected:
        saved = common.prediction(rt, row)
        measured = measure_predictions(cache, rt.data[row["dataset"]], saved["prediction"],
                                       saved["sample_id"], row["dataset"])
        summary = _aggregate(measured)
        meta = {key: row[key] for key in ("id", "family", "variant", "seed", "dataset")}
        case_rows.append(dict(**meta, samples=len(measured),
            **{key + "_" + stat: value for key, stats in summary.items() for stat, value in stats.items()}))
        sample_rows.extend(dict(**meta, **values) for values in measured)
        bound = common.bind_case(rt, row)
        cases.append(dict(case=row, samples=len(measured), statistics=summary,
            best_sha256=bound["best_sha256"], val_predictions_sha256=bound["val_predictions_sha256"],
            job_sha256=bound["job_sha256"], recorded_training_identity=bound["recorded_training_identity"]))
    common.require(cache.counts()["coefficient_source_direct_solves"] == 96,
                   "Unexpected number of unique retained nodal PDE pairs")
    common.csv_table(output / "physics_samples.csv", sample_rows)
    common.csv_table(output / "physics_cases.csv", case_rows)
    common.csv_table(output / "physics_target_discretization.csv", target_rows)
    report = dict(schema="ch03-validation-discrete-physics/v1", split="val", cases=cases,
        equation="-0.01*Delta y+c_h*y=f_h with homogeneous Dirichlet boundary, continuous P1 on the public grid",
        residual="Interior assembled load residual r=(A*y-b)_I; not a pointwise strong residual",
        lumped_metric="sqrt(r^T D_lumped^{-1} r), D_lumped=diag(M*1)_I; relative denominator is the same norm of b_I",
        jacobi_metric="D_A=diag(A_II); correction is D_A^{-1}r extended by zero on boundary and measured in consistent P1 L2; diagonal-dual residual is also reported",
        energy_identity="E(y)-E(y*)=0.5*e^T*A*e+e^T*(A*y*-b); cross term vanishes for matching homogeneous boundary up to direct-solver roundoff",
        target_discretization_note="Saved high-fidelity targets are restrictions from a finer continuous-coefficient solve. Their coarse nodal-equation defects are reported separately and are not neural model errors or a failure of the high-fidelity reference.",
        norm_floor=NORM_FLOOR, grid=dict(intervals_per_axis=64, nodes_per_axis=65,
            ordering="C-order of saved grids equals P1System.mesh.nodes; SW-NE P1 triangles"),
        source=rt.source, cache=cache.counts(), target_discretization=target_rows,
        training_started=False, model_inference_performed=False, used_for_selection=False,
        overall_family_ranking_claimed=False)
    common.dump(output / "physics_checks.json", report)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    families = list(dict.fromkeys(row["family"] for row in case_rows))
    colors = {family: plt.get_cmap("tab10")(j) for j, family in enumerate(families)}
    for axis, dataset in zip(axes, ("fixed", "cf")):
        for family in families:
            records = [r for r in case_rows if r["dataset"] == dataset and r["family"] == family]
            if records:
                axis.scatter([max(r["state_l2_relative_to_same_discrete_mean"], NORM_FLOOR) for r in records],
                    [max(r["lumped_dual_residual_relative_mean"], NORM_FLOOR) for r in records],
                    label=family, color=colors[family], alpha=.8)
        axis.set(xscale="log", yscale="log", xlabel="Mean relative L2 vs same-discrete solution",
                 title="Fixed source, 32 validation inputs" if dataset == "fixed" else "Variable source, 64 validation inputs")
        axis.grid(True, which="both", alpha=.2)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Mean relative lumped-mass dual residual")
    fig.suptitle("Validation physics diagnostics: distinct datasets, no overall family ranking")
    fig.text(.5, .01, "Each point is one retained case/seed. Plot floor 1e-14; CSV/JSON retain measured values.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .94))
    common.save_figure(fig, output, "physics_comparison")
    return dict(cases=len(cases), per_sample_records=len(sample_rows), target_records=len(target_rows),
                cache=cache.counts(), report="physics_checks.json")
