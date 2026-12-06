# Chapter 3 repair report — 1.0.3.dev4

Date: 2026-12-02 (Asia/Shanghai).

This candidate closes the seven confirmed Chapter 3 findings, C3-R1 through C3-R7, in a separate source version. The changes cover checkpoint recovery, expected-case audit binding, held-out registration, metric conventions, HINTS residual scaling and reference-grid validation. The reviewed implementation's normal numerical behavior is retained within the verified scope below.

No formal training was restarted. No historical model, dataset, metric, audit record or training identity was rewritten. No new held-out test was generated or used for tuning. Repair tests used disposable small fixtures and short optimization trajectories; retained-model comparisons used two existing validation inputs per model. Architectures, formal budgets, selection rules, scientific acceptance thresholds and HINTS parameters remain unchanged.

## Closure of the seven findings

Paths below are relative to the numerical workspace template.

| Finding | Implemented repair | Regression coverage |
|---|---|---|
| C3-R1 — final checkpoint recovery | A validated `last.pt` is the authoritative committed journal. POD, physics FNO, VarMiON v1/v2 and the shared HINTS trainer reconstruct missing/stale derived `best.pt` and `history.json` for an unsealed run, including final-epoch interruptions. Recovery checks identity, counters, model tensors, complete ordered history and earliest validation selection before writing. Finish/certification checks reject incoherent artifacts. Already sealed runs are verified read-only; damaged COMPLETE records cannot be silently repaired and resealed. | `tests/test_ch03_checkpoint_repair.py`: interruptions at both secondary-file boundaries, invalid journals, stale artifacts, strict finish/certifier checks, normal resume and byte/RNG preservation. Shared helper: `src/neuralpde_opt/chapter3/checkpoint_artifacts.py`. |
| C3-R2 — POD initial checkpoint | A new POD run commits an epoch-zero checkpoint before the first optimization epoch. An interruption before the first periodic checkpoint can therefore recover its exact initialized model, optimizer and RNG state under the same current identity. | `tests/test_ch03_checkpoint_repair.py`: interruption before the first periodic commit, followed by comparison with an uninterrupted control. |
| C3-R3 — expected seed/case audit binding | The training audit binds each actual checkpoint and job to the expected registry case, including seed, family, variant/rank, configuration and source/data provenance. A valid certificate for another case no longer establishes the identity of the directory receiving it. | `chapters/ch03/test_workflow_repair.py`: valid copied seed/rank certificates, coherent wrong variants/configurations, source drift and legitimate family schemas. |
| C3-R4 — held-out registration recovery and freeze | Registration validates the training audit, selected checkpoint/job hashes and current sources before committing output. Exclusive ownership and staged atomic registration permit safe retry after failure; a valid registration marker/protocol is required instead of mere directory existence. Identical retries remain read-only, and unknown nonempty directories are retained and rejected. Root configuration files are now included in the frozen source manifest, so later data-generation/training configuration drift invalidates the registration. | `chapters/ch03/test_workflow_repair.py`: missing/stale prerequisites, checkpoint drift, write/marker interruptions, concurrent owners, legacy empty directories, identical retries and post-registration configuration changes. |
| C3-R5 — zero/tiny-reference metrics | Public P1 metrics share a declared reference-norm floor of `1e-14`, retain physical absolute errors and return exact zero for zero prediction/zero target. The independent held-out check keeps its separate element-local mass integration with the same convention. Rescaled norm evaluation and overflow-safe nonnegative means handle extreme finite values; unrepresentable diagnostics raise clearly. ReactionFEM's independent weak residual now handles zero forcing without NaN. | `tests/test_ch03_metric_reference_repair.py`: zero/zero, nonzero/zero, tiny and huge fields, independent physical oracles, aggregation overflow, unrepresentable outputs, zero-source weak residual and equality with ordinary previous arithmetic. |
| C3-R6 — HINTS residual scaling | The ordinary weighted-residual sum is preserved at safe scales. Unsafe squares or weighted terms use a scaled stable norm. Guards include positive subnormal intermediates, which can otherwise distort neural acceptance even before complete underflow. Zero RHS is handled explicitly; nonzero relative residuals use their actual RHS norm, and unrepresentable quantities fail clearly. Invalid neural proposals still fall back in safeguarded mode. | Six tests in `chapters/ch03/test_hybrid_scale_repair.py`: tiny/huge RHS, exact corrections, normal arithmetic, the subnormal acceptance crossover, zero load versus absolute tolerance, and invalid-proposal fallback. |
| C3-R7 — P1 comparison grid contract | `compare_p1` requires positive integer coarse/reference interval counts, coarse no finer than reference, and divisibility into the finer grid. It checks nodal shapes and finite values before interpolation. Nonnested grids are rejected because finer-grid quadrature alone does not resolve their coarse P1 gradient jumps. Normal nested comparisons keep the previous integral arithmetic. | `tests/test_ch03_metric_reference_repair.py`: exact equality with the ordinary nested formula, rejection before interpolation, invalid values/counts and finite zero-reference comparisons. |

The C3-R6 subnormal check was added during independent repair review. A positive rounded square near the smallest representable value could overestimate the initial norm while the next residual switched to the stable path, incorrectly accepting a true residual ratio above `eta`. Both subnormal squares and subnormal weighted terms now trigger the fallback; the sixth regression test exercises this crossover directly.

## Numerical behavior and its limits

For ordinary positive-target fields, metric evaluation retains the previous P1 integration and mean operations. Scaling fallbacks are used only where direct squares or reductions become unsafe. The independent held-out L2 oracle still integrates local P1 values separately; its ordinary absolute consistency tolerance is retained, with a rounding-sized allowance for extreme finite ratios where that absolute tolerance is below one representable increment. Scientific accuracy gates were not changed.

The `1e-14` floor is a **norm** floor, not a squared-norm floor. Below it, a reported relative metric is an error divided by that declared floor rather than by the smaller reference norm. Absolute L2 and gradient-seminorm errors remain available for interpretation. H1 diagnostics denote the gradient seminorm. Detected unrepresentable norms or ratios raise clear errors, and nonfinite metric values cannot reach JSON output.

HINTS continues to use `r=b-A@y`, a `D^-1` weighted residual norm and the existing `atol + rtol*norm(b)` stopping rule. A small nonzero RHS may legitimately satisfy a nonzero absolute tolerance immediately; its reported relative residual is still one at the zero iterate. The safeguard and classical contraction prerequisites are unchanged. These repairs do not establish convergence for arbitrary unsupported systems or improve the learned corrector's approximation accuracy.

Reference comparison supports the shared nested uniform triangulations. It now rejects nonnested inputs instead of claiming a common-refinement integration that it does not implement. The formal dataset configurations were already nested; their reference tables are not reinterpreted as newly computed results.

## Source identity, recovery and retained weights

The repaired `1.0.3.dev4` source/template identity differs from the reviewed `1.0.3.dev3` identity. Modified numerical files, the new checkpoint helper, strengthened audit/registration logic, configuration coverage and added tests receive new hashes. Original training manifests and checkpoint identities remain unchanged. Final package/template hashes belong in the final delivery provenance, including any documentation added after the tested Python snapshot.

Exact recovery applies to an identity-matching committed checkpoint under the corresponding current source, configuration, data and runtime. The epoch-zero POD checkpoint extends that guarantee to newly created runs interrupted before their first periodic save. A legacy directory without `last.pt` cannot supply missing optimizer/RNG state: the supported response is a deterministic restart in a **new** directory, explicitly distinct from exact resume.

Retained inference compatibility remains restricted to the declared checkpoint hashes and complete registered historical/current source profiles. Equivalence verification permits updating the verified inference profile; it does not authorize unknown weights, arbitrary source mismatches, old optimizer recovery under changed code, or rerunning an old scientific audit as though the source identity had not changed. No source guard or checkpoint allowlist was broadly relaxed.

## Verification

The following comparisons have completed:

| Check | Observed result and scope |
|---|---|
| Retained model inference | All **57 models**, on **two existing validation inputs per model**, produced byte-identical old/new prediction arrays on CPU and on NVIDIA A100 separately. This compares old against new within each device; it does not claim CPU and CUDA outputs match each other bit for bit. |
| Short optimization equivalence | Disposable **two-epoch** trajectories for **four CPU trainer families** and **three CUDA trainer families** retained equal model-weight arrays, scientific metrics, histories, selection and step records. Timing/serialization noise was excluded. |
| Ordinary HINTS solver equivalence | Scientific records for **four normal-scale CPU solver cases** matched the previous implementation. |
| Protected originals | **6896** files are checked for preservation; **6896** were confirmed unchanged at the recorded preservation check. |

Final verification receipts:

| Check | Result |
|---|---|
| Whole-book regression | 458 tests, including 237 Chapter 3 tests and 44 added repair tests; zero failures. Seven CUDA-only checks are skipped in the CPU run. |
| A100 core regression | All 164 core tests passed with zero skips, including the seven CUDA-only checks. This is a device rerun of the core suite, not 164 additional distinct tests. |
| Optimized Python | Passed. |
| Final installed wheel | Five installation tests passed at finalization; see `dist/installation_tests.log`. |
| Preservation | 6896 protected files unchanged; rechecked at finalization. |
| Source and delivery identity | See `evidence/PROVENANCE.json` and `MANIFEST.json`; tested Python implementations must remain byte-identical in the final source. |

The 57-model comparison covers the stated validation inputs, not every possible input or a fresh full accuracy study. The short trajectories test numerical preservation and recovery behavior; they are not formal retraining. Existing held-out tests remain exposed historical evidence, and this repair used no test-driven model or parameter selection.

## Delivery boundaries

The package contains source, configurations, documentation and retained third-party provenance/license notices. The installable source does **not** contain original datasets or formal trained weights. The delivery evidence contains only the small validation outputs and disposable trajectory arrays needed to verify the repair. Those assets remain preserved separately; installing this source does not start training or recreate historical outputs automatically.

Python and the documented numerical/runtime dependencies remain required, including NumPy, SciPy, PyTorch and Matplotlib plus the dependencies of the ported implementations. Upstream licenses and notices remain in force; the package is not relicensed under one blanket license. No claim is made that the delivery is a dependency-free or fully offline installation.

All seven repairs change software behavior within the stated contracts. They do not change the Chapter 3 scientific scope, add an algorithm family, establish an architecture ranking, or certify continuum accuracy or a globally optimal learned operator.
