# Chapter 2 repair notes: 1.0.3.dev3

Version `1.0.3.dev3` repairs the nine reproducible software defects identified in the Chapter 2 review. The changes strengthen experiment identity, saved-evidence validation, interruption recovery, configuration checks and derivative edge cases. They belong to a separate source version; historical results and audits retain their original identities. No formal experiment was retrained for these repairs.

The neural architectures, formal default training tau `0.01`, optimization budgets and empirical acceptance thresholds are unchanged. Historical Poisson uses Adam `5000` and nominal L-BFGS `1000`; the six formal obstacle trajectories use Adam `5000` and total nominal L-BFGS `5000`, reached through the recorded `1000 -> 3000 -> 5000` continuations. The separate three-tau study retains three fresh 1D seed-0 runs at training tau `0.003,0.01,0.03`, each with Adam `5000` and nominal L-BFGS `5000`. Actual optimizer iterations and objective evaluations remain separate from nominal budgets.

Current manuscript coverage remains the lower-obstacle projection case in **Section 2.5**, as recorded in [OBSTACLE_SCOPE.json](../OBSTACLE_SCOPE.json). The older `book_scope.json` does not establish the current manuscript's section mapping. These repairs add no gradient-constraint, L1-type VI, adversarial VI or obstacle optimal-control algorithm. See the [reading guide](./CH02_READING_ZH.md) and [experiment overview](./CH02_EXPERIMENTS.md) for the equations and retained results.

## Nine repairs and their regression tests

| ID | Corrected behavior | Implementation and regression coverage |
|---|---|---|
| R1 | A refused Poisson configuration retry preserves the existing suite identity. The audit verifies the suite configuration against each actual run, rejects unresolved failures, and cannot certify mismatched results under a replacement configuration. | [Poisson CLI](../src/neuralpde_ch02/cli.py), [Poisson audit](../book_ch02_audit.py); [test_poisson_delivery_repair.py](../chapters/ch02/tests/test_poisson_delivery_repair.py) |
| R2 | Every Poisson FEM reference level requires its actual arrays as well as its JSON record. Geometry, boundary values, algebraic residuals and error diagnostics are checked. Interrupted array/marker pairs can recover a missing component after validating the retained evidence; corrupt fields are rejected rather than silently overwritten. | [Poisson CLI](../src/neuralpde_ch02/cli.py), [Poisson audit](../book_ch02_audit.py); [test_poisson_delivery_repair.py](../chapters/ch02/tests/test_poisson_delivery_repair.py) |
| R3 | Recovery reconciles `history.json` with the history in a committed optimizer checkpoint, including an interruption after the final checkpoint but before its history write. Completed-run recovery validates identity, budget and final-weight consistency before repairing history. It does not restart optimization or change the final model, recorded metrics or RNG state. | [Poisson training](../src/neuralpde_ch02/training.py), [obstacle training](../src/neuralpde_ch02/obstacle_training.py); [test_training_repair.py](../chapters/ch02/tests/test_training_repair.py) |
| R4 | Invalid progress intervals, budgets, learning rates, quadrature orders and model/mesh settings are rejected before creating outputs or optimizer state. Zero `log_every` or `lbfgs_block` can no longer cause an endless checkpoint loop. Validation reads the supplied configuration without rewriting it. | [validation.py](../src/neuralpde_ch02/validation.py), both training entry points and the tau driver; [test_training_repair.py](../chapters/ch02/tests/test_training_repair.py), [test_tau_driver_repair.py](../chapters/ch02/tests/test_tau_driver_repair.py) |
| R5 | The tau driver acquires the exclusive output lock before committing metadata, rechecks identities under that lock, and writes JSON through an atomic replacement. A failed write preserves the previous committed file. A matching recovery retains the original identity bytes; runtime mismatch does not overwrite existing evidence. | [tau_sensitivity.py](../experiments/ch02_obstacle_v1/tau_sensitivity.py); [test_tau_driver_repair.py](../chapters/ch02/tests/test_tau_driver_repair.py) |
| R6 | Tau `--resume` requires both matching experiment and study-source identities before accepting a nonempty output. An unrelated directory or partial ownership record is rejected without adopting or rewriting its contents. A live writer lock remains an exclusive ownership boundary. | [tau_sensitivity.py](../experiments/ch02_obstacle_v1/tau_sensitivity.py); [test_tau_driver_repair.py](../chapters/ch02/tests/test_tau_driver_repair.py) |
| R7 | Obstacle references require at least three distinct increasing integer levels, with every coarser grid dividing the finest grid. The complete reference plan is validated before any reference solve/write. The independent audit applies the same prerequisite, preventing both underintegration across unresolved coarse gradient jumps and a vacuous two-level refinement pass. | [validation.py](../src/neuralpde_ch02/validation.py), [obstacle CLI](../src/neuralpde_ch02/obstacle_cli.py), [obstacle audit](../experiments/ch02_obstacle_v1/audit.py); [test_training_repair.py](../chapters/ch02/tests/test_training_repair.py), [test_obstacle_contract_repair.py](../chapters/ch02/tests/test_obstacle_contract_repair.py) |
| R8 | Spatially affine and constant fields return the correct zero derivatives, including trainable constants and constant offsets. Zero-valued graph connections preserve their zero parameter gradients. Coordinates must require gradients. The ordinary nonlinear Tanh path retains its previous tensor operations. | [models.py](../src/neuralpde_ch02/models.py); [test_obstacle_contract_repair.py](../chapters/ch02/tests/test_obstacle_contract_repair.py) |
| R9 | New obstacle experiments record the effective dimensions, seeds and taus independently of the unchanged input configuration. CLI overrides, completed status, exact model inventory and audit expectations now agree. Changed selections and missing/unexpected model directories are rejected. Continuation carries the actual selected subset forward. | [obstacle CLI](../src/neuralpde_ch02/obstacle_cli.py), [obstacle audit](../experiments/ch02_obstacle_v1/audit.py), [extend_budget.py](../experiments/ch02_obstacle_v1/extend_budget.py); [test_obstacle_contract_repair.py](../chapters/ch02/tests/test_obstacle_contract_repair.py), [test_continuation_selection_repair.py](../chapters/ch02/tests/test_continuation_selection_repair.py) |

The tests include refused retries with byte-preservation checks, corrupt and interrupted FEM evidence, interruptions during Adam and L-BFGS, final-checkpoint/history disagreement, invalid settings, locked and unrelated tau outputs, affine/constant parameter differentiation, and real disposable CLI/audit/continuation runs. The tiny runs exercise software behavior; their accuracy is not formal experiment evidence.

## Configuration and reference requirements

Progress intervals and quadrature orders must be positive integers. Adam and L-BFGS totals may be zero but must be nonnegative integers. Learning rates must be finite and positive; mesh interval counts must be at least two. The existing zero-hidden-layer network option remains supported. Poisson supports its declared float32/float64 settings; the obstacle protocol remains float64.

For obstacle reference integration, every coarse mesh must be resolved by the finest mesh. For example, `[4,8,16]` and `[4,6,12]` satisfy the divisibility requirement; `[7,10,16]` does not. Requiring three levels supplies two differences to the finest reference, so a refinement trend is actually tested. These are reference-evidence requirements, not changes to the neural acceptance gates.

The obstacle [smoke configuration](../experiments/ch02_obstacle_v1/smoke.json) now uses reference levels `1D: [8,16,32]` and `2D: [4,8,16]`. This adds a coarser level to each former two-level smoke reference plan. Its neural training budgets and finest reference levels are unchanged. Smoke completion remains a functional check, not a new formal result.

## Effective selection, recovery and continuation

The default fresh obstacle command still uses [full_5000.json](../experiments/ch02_obstacle_v1/full_5000.json). A new output's `EXPERIMENT.json` now records `selection={dims,seeds,taus}` alongside its configuration and numerical source hashes. The configuration itself is not rewritten to imitate CLI overrides: each run's signature retains that configuration and records its actual dimension, seed and tau.

Recovery must request the same selection. The CLI rechecks identity under its exclusive output lock, compares the recorded runtime, device and Torch default dtype, and retains matching experiment/environment records unchanged. `RUN_STATUS.json` records the same selection and distinguishes work in progress from completion. An audit of a new selected experiment requires a matching completed status, no active writer lock and exactly the expected model directories. It does not silently ignore extra runs or infer missing selected models from the original configuration.

The explicit continuation utility accepts a completed, consistently identified selected subset. It verifies the parent run signatures, budgets and final/checkpoint weight agreement, copies complete optimizer and saved RNG state to a new destination, and records parent hashes. Only the requested increase in total L-BFGS budget is permitted. The ordinary trainer still rejects a changed configuration; continuation does not disable that guard or alter the original parent output.

Legacy experiment records without `selection` remain auditable under their matching source implementation using explicit dimensions and the configuration's seed/tau inventory. This also preserves the dedicated three-tau driver's config/source-only identity: that driver audits its fixed 1D inventory before writing final completion status. The new general obstacle CLI refuses to retrofit selection metadata into a legacy output during recovery. Keep that output unchanged and use its original implementation or choose a new output for a fresh experiment.

Same-source compact deliveries containing final metrics and finite portable weights still support reporting and completed-run skips without restarting training. A complete scientific audit additionally requires the optimizer checkpoint and the full reference/evidence chain; a weights-only archive cannot prove final checkpoint budgets or optimizer recovery.

## Source identity and preservation

The immutable study workspace that trained the retained three-tau results contained **339 manifest-listed files** and the original **17 Chapter 2 Python modules**. Those bytes and the original result records remain preserved. The repaired Chapter 2 source now contains **18 modules**, including the new shared `validation.py`; repaired module hashes and the source-template manifest therefore differ from the original training identity.

The preserved result families remain historical Poisson **18 neural models plus 8 FEM solves**, formal obstacle **six continued trajectories**, and the separate **three fresh 1D tau-study models**. They are not relabeled as models trained by `1.0.3.dev3`. No original source, model, dataset or audit record is rewritten to make a new source profile appear historical.

Exact recovery or re-auditing of an old experiment requires its original frozen workspace, exact driver/configuration and matching runtime. There is no compatibility bypass that permits a changed numerical source to claim the old run identity. Separately loading retained weights for inference-equivalence checks evaluates the new implementation's behavior; even bitwise-equal predictions do not transfer an old training or optimizer identity to the repaired source.

## Reaction accuracy remains a separate limitation

The review found no sign or scaling error in the saved reaction `q=-Delta y-f`: an independent five-point finite-difference check agreed with autograd to approximately `2.2e-7`. However, independently integrated relative reaction L2 errors for the three fresh 1D models were approximately **20.30%, 22.31% and 27.42%** for tau `0.003,0.01,0.03`, respectively. These are different quantities from the reported negative-reaction norm and complementarity diagnostics.

Small state error and passing feasibility/complementarity gates do not imply an accurate reaction or pointwise second derivative. The repair does not claim to remove the reaction oscillations, improve trained reaction accuracy, select a better tau or tighten/relax a gate. This scientific limitation remains explicit; it is not counted as an additional repaired software defect.

## Verified repair delivery

The repaired snapshot passed **414 whole-book regression tests**, including
**64 Chapter 2 tests** (38 new), optimized-Python checks and five installation
tests. The actual selected-subset continuation was exercised through CLI,
optimizer recovery and independent audit. A complete paired three-tau functional
smoke passed integrity; its tiny budget supplies no new accuracy claim.

All **27 retained Chapter 2 models** produced exactly equal state predictions,
gradients and Laplacians before/after the repair on CPU and A100 CUDA. All eight
tiny optimization trajectories per device also matched, including objective-call
counts, optimizer iterations and final metric values. No formal experiment was
retrained. The final source adds only documentation relative to that tested
snapshot; every Python implementation is checked byte-for-byte at finalization,
and the final wheel repeats the five installation tests.

All **2748 protected files** from the prior source/results/deliveries are checked
again at finalization. The repair delivery has its own source manifest; the
validated source snapshot and verification JSON/logs are included separately.
Historical results and their identities remain unchanged. See the delivery-root
REPAIR_REPORT.md, evidence/VALIDATION.json, evidence/EQUIVALENCE.json and
evidence/PROVENANCE.json for the exact tested/final identities.
