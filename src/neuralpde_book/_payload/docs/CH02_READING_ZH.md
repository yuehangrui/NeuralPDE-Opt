> Fusion edition: this guide describes the retained accepted core. Additional representatives and pending scientific acceptance are listed in FUSION_SCOPE.json and the package README; inherited absence statements do not override that supplement.

# Chapter 2 reading guide and experiment map

The Chapter 2 numerical repairs originated in `1.0.3.dev3`; see [Chapter 2 repair notes](CH02_REPAIR_NOTES.md) for the nine reviewed fixes. The [current manuscript alignment](CH02_CURRENT_ALIGNMENT.md) records the verified section and equation mapping and the subsequent read-only journal checks. All numerical result tables below retain their original experiment/source identities. These reviews do not relabel or rerun those formal experiments.

This guide connects the historical Poisson PINN, Deep Ritz and norm-aware VPINN implementations with the current lower-obstacle Prox-PINN extension. The two experiment families have different equations, data and result identities. The 18 historical neural runs and 8 historical FEM solves remain separate from the six formal obstacle runs.

For the current manuscript, the accepted obstacle supplement corresponds to **Section 2.5, "Neural Network Methods for Elliptic Variational Inequalities"**, as recorded in [OBSTACLE_SCOPE.json](../OBSTACLE_SCOPE.json), manuscript SHA-256 `2c29ac1fc2b3329b843f697f06bb7a419c16a4a974d6b33704c12e407964d9cb`. The inherited `book_scope.json` refers to an older manuscript; its section mapping does not establish coverage of the current manuscript. This accepted VI family is the lower-obstacle Poisson problem. Separate new one-dimensional obstacle/L1 VI representatives are indexed in [FUSION_SCOPE.json](../FUSION_SCOPE.json), with current-source formal acceptance pending. General gradient constraints and adversarial VI methods remain absent. The separate WAN solves an unconstrained weak PDE problem, and this forward obstacle supplement does not implement obstacle optimal control.

## Notation and shared neural field

Use `y` for the state, `y_theta` for its neural approximation, `y_h` for a FEM approximation, `f` for the prescribed source and `psi` for the lower obstacle. The symbol `u` is reserved for control in later chapters. In the obstacle problem, `q=-Delta y-f` denotes the reaction and `y-psi` denotes the gap; neither is an extra trainable network.

Read [problems.py](../src/neuralpde_ch02/problems.py) and [models.py](../src/neuralpde_ch02/models.py) first. On `Omega=(0,1)^d`, the common solution ansatz is

```text
y_theta(x) = G(x) + D(x) N_theta(2x-1),
D(x) = product_i 4*x_i*(1-x_i).
```

`G` lifts the prescribed Dirichlet data, and `D` vanishes on the boundary. `model(x)` returns the physical state `y_theta`; `model.net` represents the unconstrained Tanh MLP `N_theta`. Spatial derivatives are taken with respect to physical coordinates `x`, including the input transformation. Exact solutions and FEM fields supply validation data, not solution labels in the training objective. In the obstacle runs, the same ansatz enforces zero Dirichlet conditions; it does **not** enforce `y_theta>=psi`. There is no obstacle clipping or detached projection in the loss.

## Formula, code, configuration and result matrix

All integrals below are realized by weighted quadrature. The weights already include element Jacobians; the objectives sum these weighted terms without taking an additional arithmetic mean. Different objective values measure different quantities and should not be ranked as one shared loss scale.

| Method | Continuous or discrete objective | Implementation | Configuration and recorded evidence |
|---|---|---|---|
| Strong-residual PINN | `J_PINN(y_theta) = integral_Omega (-Delta y_theta-f)^2` | [Objective.__call__, method="pinn"](../src/neuralpde_ch02/objectives.py); [laplacian](../src/neuralpde_ch02/models.py) | Historical [full.json](../chapters/ch02/configs/full.json), `methods=["pinn","ritz","vpinn"]`; [experiment overview](./CH02_EXPERIMENTS.md) |
| Deep Ritz | `E(y_theta) = integral_Omega (0.5*sum_i (partial_i y_theta)^2-f*y_theta)` | [Objective.__call__, method="ritz"](../src/neuralpde_ch02/objectives.py) minimizes the energy directly | Same historical configuration and [experiment overview](./CH02_EXPERIMENTS.md); the energy is not squared as a residual |
| Norm-aware VPINN | `r_j = integral_Omega grad y_theta . grad phi_j - integral_Omega f*phi_j`; `J_VPINN = r^T G_W^{-1} r`, with `(G_W)_ij = integral_Omega grad phi_i . grad phi_j` | [Objective.weak_residual and method="vpinn"](../src/neuralpde_ch02/objectives.py); interior P1 hat test functions; Cholesky solve for the Gram system | Same historical configuration and [experiment overview](./CH02_EXPERIMENTS.md); finite-test dual norm, not WAN or an unweighted residual sum |
| Classical P1 FEM for Poisson | `a(y_h,v_h)=ell(v_h)` for boundary-zero tests after applying the Dirichlet lift | [fem.py](../src/neuralpde_ch02/fem.py) | Historical `fem_levels` in [full.json](../chapters/ch02/configs/full.json); 8 classical solves in the [experiment overview](./CH02_EXPERIMENTS.md) |
| Lower-obstacle Prox-PINN | `q_theta=-Delta y_theta-f`; `r_tau=min((y_theta-psi)/tau,q_theta)`; `J_prox=integral_Omega r_tau^2` | [projected_residual and ObstacleObjective](../src/neuralpde_ch02/obstacle_objectives.py); [obstacle_training.py](../src/neuralpde_ch02/obstacle_training.py) | [full_5000.json](../experiments/ch02_obstacle_v1/full_5000.json); [obstacle README](../experiments/ch02_obstacle_v1/README.md); [experiment overview](./CH02_EXPERIMENTS.md) |
| Classical obstacle FEM reference | Minimize `E(y_h)` over the nodal lower-obstacle constraint | [obstacle_fem.py](../src/neuralpde_ch02/obstacle_fem.py); [reference preparation](../src/neuralpde_ch02/obstacle_cli.py) | Obstacle `fem_levels` in [full_5000.json](../experiments/ch02_obstacle_v1/full_5000.json); KKT and refinement records belong to the obstacle family |
| Three-tau Prox-PINN follow-up | Same normalized projection objective; compare training `tau=0.003,0.01,0.03` at fixed `tau_eval=0.1` | Same obstacle numerical modules; fresh initialization and training for each tau | [tau_sensitivity_v1.json](../experiments/ch02_obstacle_v1/tau_sensitivity_v1.json); [experiment overview](./CH02_EXPERIMENTS.md); three fresh runs completed and independently audited |

For Poisson, the hard boundary construction removes the boundary mismatch term from the PINN objective. The VPINN Gram matrix represents the gradient inner product on the finite test space: solving `G_W z=r` and evaluating `r^T z` computes a discrete dual norm without explicitly forming an inverse. A small residual on that finite test space is not by itself a continuum error certificate.

## Equations and reference data

The historical problems solve

```text
-Delta y = f in Omega,     y = g on boundary(Omega).
1D: y(x) = x+sin(pi*x),       f(x) = pi^2*sin(pi*x),       G(x)=x.
2D: y(x1,x2)=sin(pi*x1)*sin(pi*x2),
    f(x1,x2)=2*pi^2*y(x1,x2),                             G(x)=0.
```

The obstacle extension minimizes the same Poisson energy over

```text
K = {v in H_0^1(Omega): v>=psi a.e.}.
Find y in K such that integral_Omega grad y . grad(v-y)
                      >= integral_Omega f*(v-y),  for every v in K.
```

For a sufficiently regular state, the implemented strong conditions are

```text
y-psi >= 0,     q=-Delta y-f >= 0,     (y-psi)*q=0 a.e.
r_tau = min((y-psi)/tau,q)
      = (y-max(psi,y-tau*q))/tau,       tau>0.
```

The normalized residual divides the pointwise projection difference by `tau`. Its zero set expresses the three complementarity conditions above. The implementation uses `torch.minimum((y-psi)/tau,q)` to avoid subtractive cancellation and retains autograd through both arguments. This is the **strong pointwise** projection residual; it is not an implementation of the abstract `H^1`-metric proximal map. A small sampled value is an empirical diagnostic.

| Obstacle benchmark | Data | Validation reference |
|---|---|---|
| 1D unit interval | `f=-1`, `psi=-1/32`, zero boundary data | Analytic state with contact interval `[1/4,3/4]`; `C^1`, piecewise quadratic and `H^2`. Classical second derivatives at the two free-boundary points are not needed for a.e. residual checks. |
| 2D unit square | `f=-1`, `psi=-0.05`, zero boundary data | Finite P1 obstacle FEM on the finest `n=128` grid, with `n=32,64,128` refinement and KKT checks. The reference is not an exact continuum solution. |

The obstacle FEM solver is a bound-constrained convex QP solved by primal-dual active sets. For these constant obstacles, nodal feasibility also implies elementwise feasibility. Its nodal multipliers `K*y-F` are finite element loads rather than continuum reaction densities. Elementwise P1 Laplacians are not reported as a global strong PDE residual.

## Experiment families and optimization budgets

| Family | Neural run count | Seeds and training tau | Adam / total nominal L-BFGS budget | References and status |
|---|---:|---|---|---|
| Historical Poisson | `2 dimensions x 3 methods x 3 seeds = 18` | Seeds `0,1,2`; no obstacle tau | `5000 / 1000` | Analytic validation; 4 FEM levels per dimension, 8 classical solves; historical records preserved |
| Formal obstacle | `2 dimensions x 1 tau x 3 seeds = 6` | Seeds `0,1,2`; training `tau=0.01` | `5000 / 5000`, reached by continuing total L-BFGS budgets `1000 -> 3000 -> 5000` | Six final models passed the recorded empirical gates and independent reload audit; six obstacle FEM reference solves across the two dimensions |
| New three-tau follow-up | `1 dimension x 3 taus x 1 seed = 3` completed fresh models | 1D only; seed `0`; training `tau=0.003,0.01,0.03` | `5000 / 5000` for each fresh model | Separate parameter-sensitivity experiment; three fresh final models completed; integrity audit passed; all gate outcomes reported below |

The six final formal obstacle models are continuations of the original six runs. The stages are not independent retraining experiments. The first stage had two 2D failures of the preset normalized complementarity gate `0.05`. At total budget 3000, five runs passed and 2D seed 2 had `0.05152336`; all six were then continued uniformly to total budget 5000. The threshold and numerical source were unchanged. Both unsuccessful stages and their audits remain part of the record. This was refinement after viewing diagnostics, not an unseen test.

The initial obstacle `full.json` describes the historical `5000 / 1000` protocol. The package command now defaults to [full_5000.json](../experiments/ch02_obstacle_v1/full_5000.json) for a fresh run with a total L-BFGS budget of 5000. That fresh-run configuration must not be described as the provenance of a separate retraining of the six recorded models. L-BFGS budgets are nominal; actual optimizer iterations, closure/objective calls, final parameter gradient and synchronized training time are recorded separately.

| Setting | Historical 1D | Historical 2D | Formal obstacle 1D | Formal obstacle 2D |
|---|---:|---:|---:|---:|
| Hidden width / depth | `32 / 3` | `64 / 4` | `32 / 3` | `64 / 4` |
| Training mesh `train_n` | 32 | 12 | 64 | 16 |
| Independent validation `validation_n` | 96 | 24 | 193 | 49 |
| Additional historical weak validation `weak_validation_n` | 64 | 24 | Not used | Not used |
| FEM levels, intervals per axis | `16,32,64,128` | `8,16,32,64` | `64,128,256` | `32,64,128` |

The shared recorded numerical settings are float64, learning rate `0.001`, L-BFGS block size `50`, training quadrature order `4` and validation order `6`. Within each historical dimension, the three neural objectives use the same architecture, seeds, quadrature and nominal budgets. A step has a different cost for each formulation. Neural optimization timing and CPU FEM assembly/solve timing do not establish an equal-hardware speedup.

## Recorded historical Poisson results

These values reproduce the preserved historical `results/ch02/full/summary.md`; the [experiment overview](./CH02_EXPERIMENTS.md) identifies the retained evidence. Errors use analytic solutions. Means and sample standard deviations (`ddof=1`) aggregate three seeds.

| Dimension | Method | Relative L2, mean +/- std | Relative H1 gradient seminorm, mean +/- std |
|---|---|---:|---:|
| 1D | PINN | `1.035e-06 +/- 4.82e-07` | `9.558e-06 +/- 4.39e-06` |
| 1D | Deep Ritz | `1.482e-05 +/- 1.15e-05` | `1.685e-04 +/- 1.24e-04` |
| 1D | Norm-aware VPINN | `1.247e-05 +/- 1.16e-05` | `1.444e-04 +/- 1.28e-04` |
| 2D | PINN | `3.804e-06 +/- 1.47e-06` | `1.472e-05 +/- 5.25e-06` |
| 2D | Deep Ritz | `8.491e-05 +/- 1.65e-05` | `3.610e-04 +/- 7.61e-05` |
| 2D | Norm-aware VPINN | `7.787e-05 +/- 1.28e-05` | `3.968e-04 +/- 1.02e-04` |

| Dimension | FEM intervals per axis | Interior DOFs | Relative L2 | Relative H1 gradient seminorm |
|---|---:|---:|---:|---:|
| 1D | 16 | 15 | `2.051e-03` | `5.165e-02` |
| 1D | 32 | 31 | `5.130e-04` | `2.584e-02` |
| 1D | 64 | 63 | `1.283e-04` | `1.292e-02` |
| 1D | 128 | 127 | `3.207e-05` | `6.461e-03` |
| 2D | 8 | 49 | `4.227e-02` | `1.944e-01` |
| 2D | 16 | 225 | `1.075e-02` | `9.793e-02` |
| 2D | 32 | 961 | `2.701e-03` | `4.906e-02` |
| 2D | 64 | 3969 | `6.760e-04` | `2.454e-02` |

## Recorded formal obstacle results

These are final-iterate results for the six `tau_train=0.01` models at total nominal L-BFGS budget 5000. `L2` and `H1` columns are relative errors. The latter is the gradient **seminorm**, `||grad(y_theta-y_ref)||_L2 / ||grad y_ref||_L2`, not the full H1 norm. In 1D, `y_ref` is analytic; in 2D, it is the finite `n=128` P1 obstacle solution. The common projection column uses the evaluation value `tau_eval=0.1` so models with different training tau can be compared on the same diagnostic.

| Dimension | Seed | Relative L2 | Relative H1 gradient seminorm | Max penetration `(psi-y_theta)_+` | Negative-reaction L2 | Common projection residual L2, tau=0.1 |
|---|---:|---:|---:|---:|---:|---:|
| 1D | 0 | `2.36355e-03` | `2.49849e-02` | `1.73516e-04` | `2.38474e-03` | `3.04079e-03` |
| 1D | 1 | `1.80320e-03` | `1.74775e-02` | `1.86361e-04` | `3.96286e-03` | `5.29916e-03` |
| 1D | 2 | `2.42143e-03` | `2.59501e-02` | `1.76020e-04` | `1.96190e-03` | `2.47620e-03` |
| 2D | 0 | `4.80504e-03` | `2.86633e-02` | `6.93116e-04` | `1.48938e-02` | `3.22089e-02` |
| 2D | 1 | `4.17488e-03` | `2.65458e-02` | `6.06758e-04` | `1.54514e-02` | `3.08185e-02` |
| 2D | 2 | `5.41379e-03` | `3.04897e-02` | `6.64009e-04` | `1.59355e-02` | `3.89701e-02` |

All six passed the recorded audit, including independent model reload, checkpoint/portable-weight agreement, expected source/configuration identity, FEM KKT/refinement and the applicable empirical integration checks. Passing does not assert exact obstacle feasibility, exact complementarity or continuum convergence. The penetration column shows that the hard boundary ansatz has not made the state obstacle-feasible by construction.

## Completed three-tau follow-up

All three models passed every unchanged preset empirical gate.

| Training tau | Relative L2 | Relative gradient seminorm | Relative max penetration | Negative-reaction L2 | Normalized complementarity | Common residual L2, tau=0.1 | Preset gates |
|---|---|---|---|---|---|---|---|
|0.003|0.00225612|0.024689|0.00570644|0.0131978|0.00845186|0.0158621|PASS|
|0.01|0.00236355|0.0249849|0.00555252|0.00238474|0.00178751|0.00304079|PASS|
|0.03|0.00551859|0.042945|0.0123814|0.0021624|0.00383856|0.00339962|PASS|

The three runs share exact initial tensors and quadrature, verified from actual pre-update checkpoints. All use fresh optimizers and the same full budget. Differences are parameter sensitivity for one 1D instance and one seed. Use the common evaluation residual and physical diagnostics together; own-tau training losses have different scaling. The original formal default remains tau=0.01. This check does not establish a universally optimal tau or robustness across seeds. The fresh tau=0.01 seed-0 model has exactly the same final weight tensors as the previously recorded 1000 -> 3000 -> 5000 continuation (maximum absolute weight difference zero); this checks trajectory consistency for that run, not independent-seed robustness. In this instance, tau=0.003 gives a slightly smaller state L2 error but a larger common residual/negative-reaction violation than tau=0.01; tau=0.03 has a larger state and gradient error. The reaction plots retain visible oscillations in the contact region. Small state error and passing complementarity gates do not establish accurate pointwise second derivatives or reactions.

## Diagnostics and interpretation

[metrics.py](../src/neuralpde_ch02/metrics.py) and [obstacle_metrics.py](../src/neuralpde_ch02/obstacle_metrics.py) evaluate independent quadrature, with order/grid refinement; the obstacle 2D runs also include integration aligned with the finest reference mesh to resolve FEM gradient jumps. Report solution L2 error, gradient seminorm error, boundary mismatch, obstacle penetration, negative reaction, normalized complementarity, common-tau projection residual, energy and contact-tolerance sensitivity together. The final iterate is saved; labels do not select a best checkpoint. Development diagnostics have been viewed, so these are not claims of unseen generalization for a single-instance solver.

| Formal obstacle empirical gate | Preset limit |
|---|---:|
| Relative L2 | `0.03` |
| Relative H1 gradient seminorm | `0.15` |
| Maximum penetration / `abs(psi)` | `0.05` |
| Negative-reaction L2 | `0.15` |
| Complementarity L2 / `abs(psi)` | `0.05` |
| Projection residual L2 at common tau `0.1` | `0.1` |
| Boundary maximum | `1e-12` |
| Quadrature refinement absolute change in relative L2 | `0.002` |
| Quadrature refinement absolute change in relative H1 gradient seminorm | `0.01` |
| Quadrature refinement absolute change in common projection residual L2 | `0.01` |
| 2D-only audit gate `fem_aligned_h1_agreement`: absolute difference between FEM-aligned and ordinary relative H1 gradient seminorm errors | `0.01` |

For these nondimensional unit-domain obstacle benchmarks, `||f||_L2=1`. These are demonstration acceptance limits, not continuum certificates. Contact classification uses declared gap tolerances. In the 1D exact solution, tolerance `tol` shifts the exact threshold crossings to `1/4-sqrt(2*tol)` and `3/4+sqrt(2*tol)`; those threshold edges are not the exact free boundary.

For Poisson fields with the same essential boundary data, `E(y_theta)-E(y)=0.5*||grad(y_theta-y)||_L2^2`. The obstacle energy identity instead includes the reaction term:

```text
E(y_theta)-E(y) = 0.5*||grad(y_theta-y)||_L2^2
                 + integral_Omega q*(y_theta-y).
```

The obstacle diagnostics retain that term. The unconstrained Poisson identity must not be reused to interpret a nonzero-contact obstacle problem.

## Reproduction and preservation

Use the [package entry point](../README.md) to initialize a new workspace. [training.py](../src/neuralpde_ch02/training.py) manages the historical Adam/L-BFGS schedule; [obstacle_training.py](../src/neuralpde_ch02/obstacle_training.py) additionally pins obstacle resume to the configuration and numerical source identity. The obstacle [README](../experiments/ch02_obstacle_v1/README.md) describes the fresh-run and explicit continuation commands, output protection and audit. New output must be outside the source workspace and must have a distinct experiment identity. A new workspace does not include the historical trained results: `results/ch02/full` is the conventional historical result location, while formal obstacle output is selected explicitly by `--output`. The separate portable follow-up result bundle is linked through [CH02_EXPERIMENTS.md](./CH02_EXPERIMENTS.md); it must not be confused with future output paths inside or beside an initialized workspace. Preserve the frozen training workspace, all historical results, formal obstacle stages, and their source/configuration records.

The [three-tau follow-up configuration](../experiments/ch02_obstacle_v1/tau_sensitivity_v1.json) records seed `0`, `tau=0.003,0.01,0.03`, fresh `5000 / 5000` training and a common evaluation tau of `0.1`. Use the evidence-producing [tau_sensitivity.py driver](../experiments/ch02_obstacle_v1/tau_sensitivity.py) with the [reproduction command in CH02_EXPERIMENTS.md](./CH02_EXPERIMENTS.md#fresh-reproduction-command). The driver enforces 1D, verifies the frozen source, records the actual initial checkpoint tensors and runs the independent audit. Its command takes explicit `--workspace`, `--config`, external `--output` and `--device cuda` arguments with `CUBLAS_WORKSPACE_CONFIG=:4096:8` set.

Each tau starts from the same seed-0 initialization with fresh optimizer state, so the experiment isolates a parameter change rather than an initialization change. The protocol uses every final iterate and does not replace the formal default with a selected best tau.

The follow-up has its own output, summary and audit evidence. Its three settings measure sensitivity to a parameter; they do not add random-seed replications or replace the six formal obstacle runs. In particular, a fresh `tau=0.01` model is distinct from the recorded `tau=0.01` continuation model. All three models passed every unchanged preset empirical gate. The completed measurements and independent audit are retained separately from the formal continuation results.
