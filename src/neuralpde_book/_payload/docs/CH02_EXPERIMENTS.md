# Chapter 2 experiments and evidence

The [nine Chapter 2 repairs](CH02_REPAIR_NOTES.md) originated in `1.0.3.dev3`; the [current manuscript alignment](CH02_CURRENT_ALIGNMENT.md) records the current section/equation mapping and subsequent journal checks. The historical Poisson, formal obstacle and three-tau measurements in this overview retain their original source identities. Corrected code and verification evidence remain separate from the frozen earlier model/result delivery.

Chapter 2 contains three distinct experiment records: the historical Poisson comparison, the formal lower-obstacle Prox-PINN extension, and a new one-dimensional three-tau sensitivity study. This overview identifies their equations, model counts, budgets and evidence. The new study has completed all three full-budget runs and passed its independent integrity audit. All three models passed every unchanged preset empirical gate.

Read the [unified Chapter 2 guide](./CH02_READING_ZH.md) for the formula-to-code map. The state is `y`, the source is `f`, the lower obstacle is `psi`, and `q=-Delta y-f` is the reaction. The symbol `u` remains reserved for control. In this document, H1 diagnostics always mean the gradient seminorm, not the full H1 norm.

## Experiment identities

| Record | Equation and methods | Neural models | Optimization protocol | Reference and status |
|---|---|---:|---|---|
| Historical Poisson | Unconstrained `-Delta y=f`; strong PINN, direct-energy Deep Ritz and norm-aware finite-test VPINN | `2 dimensions x 3 methods x 3 seeds = 18` | Adam `5000`, nominal L-BFGS `1000`; final iterates | Analytic solutions; 8 additional P1 FEM solves, 4 levels per dimension. Preserved historical evidence. |
| Formal obstacle | Lower-obstacle Poisson; normalized strong pointwise projection residual | `2 dimensions x 1 tau x 3 seeds = 6` | Adam `5000`; continuation of total nominal L-BFGS budgets `1000 -> 3000 -> 5000` | Training `tau=0.01`, seeds `0,1,2`. All six final models passed the recorded empirical gates and independent reload audit. 1D analytic reference; finite P1 reference in 2D. |
| New tau sensitivity | Same obstacle equation and numerical implementation; 1D only | `1 dimension x 3 taus x 1 seed = 3` fresh models | Fresh Adam `5000` and nominal L-BFGS `5000` for every tau | Training `tau=0.003,0.01,0.03`, seed `0`; common evaluation `tau=0.1`. All three completed; independent integrity audit passed; individual empirical gates reported below. |

The eight historical FEM solves belong to the Poisson comparison. The obstacle family has its own reference solves and KKT/refinement evidence. Neither the formal obstacle extension nor the new study is a rerun of the historical 18 neural models.

The six formal obstacle final models came from continued optimizer trajectories. The 1000, 3000 and 5000 stages are not independent replications. At total budget 1000, two 2D models missed the normalized complementarity limit `0.05`. At 3000, five passed and 2D seed 2 recorded `0.05152336`; all six were then continued to 5000. Numerical source and thresholds were unchanged, and the unsuccessful audits are retained. This refinement followed inspection of diagnostics.

The new study trains three fresh trajectories. Its `tau=0.01` model is distinct from the formal `tau=0.01` continuation model. The three tau values are parameter settings, not three independent random-seed replications. No formal default is selected or changed using this study, and the continued formal model is excluded from its comparison.

## Portable delivery layout

All paths in this section are relative to the **extracted follow-up delivery root**, wherever it is placed. They do not depend on the original training machine.

```text
source/package/
    src/neuralpde_book/_payload/
        docs/CH02_READING_ZH.md
        docs/CH02_EXPERIMENTS.md
        experiments/ch02_obstacle_v1/tau_sensitivity.py
        experiments/ch02_obstacle_v1/tau_sensitivity_v1.json
results/tau_sensitivity_v1/
evidence/formal_5000/
evidence/historical_ch02/
```

`source/package` contains the installable source and numerical workspace template. The two documents above are peers in that template. The sibling `results` and `evidence` directories are external delivery artifacts: they are **not included in the wheel**, and `neuralpde-book init` does not copy them into a fresh workspace. The paths above describe the standalone delivery layout, not a promise that these directories exist beside an installed Python package.

The conventional historical training output `results/ch02/full` names the preserved historical experiment. It does not appear automatically when a new workspace is initialized. The `--output` argument below chooses a new external directory; it must not point at the delivered result bundle or any formal/historical evidence directory.

| Delivery-relative location | Evidence it provides | Interpretation |
|---|---|---|
| `evidence/historical_ch02/` | Retained historical Poisson summary and baseline verification evidence | Supports the 18 neural/8 FEM record; it is not a newly executed historical training or audit. |
| `evidence/formal_5000/summary.md` | Six final formal obstacle result rows | Training tau `0.01`; final 5000-budget continuation stage. |
| `evidence/formal_5000/OBSTACLE_AUDIT.json` | Recorded independent reloads, expected signatures, checkpoint/portable-weight matches, empirical gates and FEM checks | Audit evidence for the formal models under its recorded source identity. |
| `evidence/formal_5000/EXPERIMENT.json` and `PROVENANCE.json` | Actual formal configuration, continuation parentage and source identities | Distinguishes the recorded continued models from a fresh `full_5000.json` run. |
| `source/package/src/neuralpde_book/_payload/OBSTACLE_SCOPE.json` | Current manuscript supplement scope | Only the lower-obstacle case in current Section 2.5 is verified here. The inherited `book_scope.json` maps an older manuscript. |
| `results/tau_sensitivity_v1/` | Separate fresh three-tau study artifacts | Completed final results and independent audit; artifact roles are listed below. |

Document/configuration packaging changes have their own source identity. A final delivery manifest must not be presented as though it were the original frozen training manifest. The numerical hashes, runner identity, configurations and audit identities provide the relevant connection between source and each result family.

## Fixed three-tau protocol

The [study configuration](../experiments/ch02_obstacle_v1/tau_sensitivity_v1.json) and [study runner](../experiments/ch02_obstacle_v1/tau_sensitivity.py) describe the new experiment. The runner enforces dimension `1`, seed `0`, training taus `[0.003,0.01,0.03]` and common evaluation tau `0.1`; it does not rely on the generic obstacle CLI's default dimensions.

| Setting | Fixed value |
|---|---|
| Domain and data | Unit interval; `f=-1`, `psi=-1/32`, zero Dirichlet boundary values |
| Analytic reference | Piecewise quadratic state; exact contact interval `[1/4,3/4]` |
| Neural state | `y_theta=G+D*N_theta(2*x-1)`; Tanh MLP, width `32`, depth `3`; float64 training |
| Boundary and obstacle treatment | Hard zero boundary ansatz; obstacle imposed by the projection residual, without output clipping |
| Training objective | Weighted integral of `min((y_theta-psi)/tau,-Delta y_theta-f)^2` |
| Initial conditions | Identical seed-0 model tensors and quadrature for all three tau settings; fresh optimizer state for each model |
| Budgets | Adam `5000`; total nominal L-BFGS `5000`, block size `50`; learning rate `0.001` |
| Integration | Training mesh `n=64`, order `4`; independent validation mesh `n=193`, order `6`, plus refinement checks |
| Reference checks | Separate obstacle FEM levels `64,128,256`; 1D neural solution errors use the analytic reference |
| Reporting rule | Save and report every final iterate; retain failed empirical gates; no best-tau or best-checkpoint selection |

The normalized pointwise residual is

```text
q_theta = -Delta y_theta-f,
r_tau = min((y_theta-psi)/tau,q_theta)
      = (y_theta-max(psi,y_theta-tau*q_theta))/tau.
```

It expresses the lower-obstacle complementarity conditions at zero residual. It is not the abstract H1-metric proximal map. Hard boundary satisfaction does not imply obstacle feasibility. Training losses use different tau scalings, so the study compares the independently evaluated common residual `min((y_theta-psi)/0.1,q_theta)` alongside solution and feasibility diagnostics.

`PREFLIGHT.json` records model-tensor and quadrature digests before training. A temporary, nonmutating save observer then records the **actual initial checkpoint tensors before the first parameter update** in each run's `initial_model.pt` and `INITIALIZATION.json`. It checks those tensors against the preflight digest and delegates the normal save to the original implementation. The observer does not change model tensors, losses, optimizer states or progress counters. This supplies observed initial-weight evidence rather than relying only on an equal seed setting. The saved initial tensors are checked again after each run.

## Fresh reproduction command

From the extracted delivery root, use an environment with the recorded scientific Python dependencies and CUDA support. The following POSIX-shell commands choose unused workspace and output paths. They start new training; installation alone does not.

```sh
python -m pip install ./source/package
neuralpde-book init ./fresh_tau_workspace

CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 \
python -B ./fresh_tau_workspace/experiments/ch02_obstacle_v1/tau_sensitivity.py \
  --workspace ./fresh_tau_workspace \
  --config ./fresh_tau_workspace/experiments/ch02_obstacle_v1/tau_sensitivity_v1.json \
  --output ./fresh_results/tau_sensitivity_v1 \
  --device cuda
```

Treat the initialized workspace as immutable after initialization. The runner verifies its manifest-listed files, pins the configuration and numerical source, records its own digest and the workspace manifest digest, and refuses an incompatible output identity. The external `fresh_results/tau_sensitivity_v1` directory is separate from both the source workspace and the delivered `results/tau_sensitivity_v1` evidence.

For an explicitly reviewed interruption, the same command with `--resume` retains the matching checkpoint's model, optimizer and progress. Do not edit the configuration or numerical source to force acceptance. Inspect the recorded PID and process state before handling an interrupted lock; a lock file alone is not permission to start another writer.

## Three-tau measurements

All entries below are final-iterate measurements, independently reloaded and checked. All three models passed every unchanged preset empirical gate. Relative L2 and relative gradient seminorm errors use the analytic 1D state. Relative maximum penetration is the sampled maximum of `(psi-y_theta)_+` divided by `abs(psi)`. Negative-reaction L2 measures `(-q_theta)_+`; normalized complementarity is the L2 norm of `(y_theta-psi)*q_theta` divided by `abs(psi)`.

| Training tau | Relative L2 | Relative gradient seminorm | Relative max penetration | Negative-reaction L2 | Normalized complementarity | Common residual L2, tau=0.1 | Preset gates |
|---|---|---|---|---|---|---|---|
|0.003|0.00225612|0.024689|0.00570644|0.0131978|0.00845186|0.0158621|PASS|
|0.01|0.00236355|0.0249849|0.00555252|0.00238474|0.00178751|0.00304079|PASS|
|0.03|0.00551859|0.042945|0.0123814|0.0021624|0.00383856|0.00339962|PASS|

The completed study report also records actual Adam steps, nominal L-BFGS budget, actual L-BFGS iterations, objective evaluations and synchronized optimization time. A nominal iteration budget is not an observed optimizer iteration count. Timing excludes reference construction, validation and checkpoint I/O; it supplies no hardware-normalized speedup claim.

## Acceptance and evidence map

The new study retains the **same empirical criteria as the formal obstacle experiment**, including normalized complementarity `0.05`. No threshold is relaxed after viewing a tau result.

| Metric | Maximum accepted value |
|---|---:|
| Relative L2 | `0.03` |
| Relative gradient seminorm | `0.15` |
| Maximum penetration / `abs(psi)` | `0.05` |
| Negative-reaction L2 | `0.15` |
| Complementarity L2 / `abs(psi)` | `0.05` |
| Common projection residual L2 at tau `0.1` | `0.1` |
| Boundary maximum | `1e-12` |
| Quadrature-refinement absolute change in relative L2 | `0.002` |
| Quadrature-refinement absolute change in relative gradient seminorm | `0.01` |
| Quadrature-refinement absolute change in common projection residual L2 | `0.01` |

The formal 2D audit additionally requires `fem_aligned_h1_agreement`: the absolute difference between FEM-aligned and ordinary relative gradient-seminorm errors must be at most `0.01`. That 2D-only gate does not apply to this 1D study; its omission from the table above is not a change to the formal criterion.

For these unit-domain examples, `norm_L2(f)=1`. These gates are demonstration thresholds rather than continuum accuracy or convergence certificates. Contact-set diagnostics depend on their reported gap tolerances. In 1D, a tolerance changes the exact threshold crossings to `1/4-sqrt(2*tol)` and `3/4+sqrt(2*tol)`; those edges must not be reported as the exact free boundary.

The following paths are relative to `results/tau_sensitivity_v1/` in the standalone delivery. They describe the completed, checked output, including full optimizer checkpoints for the new study.

| Artifact | What to check |
|---|---|
| `EXPERIMENT.json` | Full fixed configuration and numerical source hashes |
| `STUDY_SOURCE.json` | Study-runner hash, frozen workspace manifest hash and device |
| `environment.json` | Recorded Python/PyTorch/NumPy/SciPy, hardware and source environment |
| `PREFLIGHT.json` | Equal model-tensor and quadrature digests across the three settings |
| `obstacle1d_tau{tau}_seed0/INITIALIZATION.json` and `initial_model.pt` | Actual observed pre-update tensors match the paired preflight identity |
| `obstacle1d_tau{tau}_seed0/metrics.json`, `model.pt`, `history.json` and `fields.npz` | Final portable model, diagnostic values, optimization history and sampled state/reaction fields for each tau |
| `OBSTACLE_AUDIT.json` | Independent CPU model reload, expected signatures, checkpoint/portable-weight agreement, individual empirical gates and FEM KKT/refinement checks |
| `TAU_STUDY_REPORT.md` and `TAU_STUDY.json` | All three final rows, actual optimization costs, gate failures if any, fixed default tau and study limitations |
| `tau_comparison.png` | State, state-error and reaction plots for the three fresh final models |
| `RUN_STATUS.json` | Completion and integrity status, separately from whether all taus meet empirical gates |

The runner can finish with `integrity_passed=true` while `all_taus_meet_preset_gates=false`. A reloadable, correctly identified model can still miss an empirical accuracy or feasibility gate. Every tau row and its failed values remain part of the result; completion does not justify dropping a row or substituting the formal continuation model.

Current manuscript coverage remains the lower-obstacle projection case in Section 2.5. This study adds parameter evidence for that implementation; it adds no gradient-constraint, L1-type VI, adversarial VI or obstacle optimal-control algorithm. One problem and one initialization cannot establish robustness across seeds, dimensions or problem families.

## Recorded v1.0.3.dev2 delivery checks

The three runs share exact initial tensors and quadrature, verified from actual pre-update checkpoints. All use fresh optimizers and the same full budget. Differences are parameter sensitivity for one 1D instance and one seed. Use the common evaluation residual and physical diagnostics together; own-tau training losses have different scaling. The original formal default remains tau=0.01. This check does not establish a universally optimal tau or robustness across seeds. The fresh tau=0.01 seed-0 model has exactly the same final weight tensors as the previously recorded 1000 -> 3000 -> 5000 continuation (maximum absolute weight difference zero); this checks trajectory consistency for that run, not independent-seed robustness. In this instance, tau=0.003 gives a slightly smaller state L2 error but a larger common residual/negative-reaction violation than tau=0.01; tau=0.03 has a larger state and gradient error. The reaction plots retain visible oscillations in the contact region. Small state error and passing complementarity gates do not establish accurate pointwise second derivatives or reactions.

| Training tau | Adam steps | Nominal L-BFGS budget | Actual L-BFGS iterations | Objective evaluations | Training seconds |
|---|---|---|---|---|---|
|0.003|5000|5000|5000|11374|381.747|
|0.01|5000|5000|5000|11953|386.578|
|0.03|5000|5000|5000|11244|360.557|

The recorded study used the immutable 339-file 1.0.3.dev1 source workspace.
The 1.0.3.dev2 initialized template has a different manifest and supports fresh
reproduction; it must not be used to force delivered checkpoints into a new
source identity. Same-identity recovery requires the archived original study
workspace, the exact driver/configuration and the matching runtime. Changed
workspace/runtime identities are rejected. The archived source is included as
evidence/training_workspace.zip in the standalone delivery.

The recorded v1.0.3.dev2 candidate passed 376 whole-book regressions (including the four supplemental
obstacle-audit tests), optimized-Python checks, five installation tests and a
packaged three-tau functional smoke. The smoke uses only two Adam/two nominal
L-BFGS steps and is not accuracy evidence. Final documentation/wheel assembly
retains identical tested Python implementations and repeats the five installation
tests; see delivery provenance for the final source-template identity.

The independent postflight check verifies all 1422 protected source/result assets,
the complete frozen training manifest, actual initial tensors and losses, optimizer
counters, all saved 1001-point fields, every scalar validation diagnostic, and
report inventories. Historical records and all new trained artifacts are kept
separate. No original training or validation dataset is included in the delivery.
The generic reference-preparation helper also emits 2D FEM files; no 2D neural
training is part of this parameter study, and its independent FEM audit covers 1D.
