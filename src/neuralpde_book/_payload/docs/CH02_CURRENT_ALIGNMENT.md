> Fusion edition 1.1.0.dev1: this is the retained dev6 manuscript-alignment record for the accepted Chapter 2 core, not the complete current source scope. Historical absence statements below apply to that retained core. Added RAR/gPINN, WAN, obstacle/L1 VI and structured representatives, with their scientific boundaries and pending formal acceptance, are listed in [FUSION_SCOPE.json](../FUSION_SCOPE.json) and the [current Chapter 2 map](../CH02_SCOPE.json). Original model/data/result identities and historical conclusions are preserved.

# Chapter 2: retained dev6 manuscript-alignment record

This map uses the current manuscript with SHA-256 `2c29ac1fc2b3329b843f697f06bb7a419c16a4a974d6b33704c12e407964d9cb`. PDF pages include the front matter; printed pages are the manuscript's chapter pagination. The inherited `book_scope.json` belongs to an earlier manuscript. It must not be used to infer the current subsection numbers.

The code supplies representative implementations of strong residual PINN, Deep Ritz, a norm-aware finite-test VPINN and obstacle Prox-PINN. Coverage of a mathematical discussion does not require a separate training experiment for each theorem or every method named in a comparison table. The implemented algorithms and the optional gaps are distinguished below.

| Current subsection | PDF / printed pages | Formula or topic | Code and scope |
|---|---|---|---|
| 2.1 Introduction | 13–14 / 7–8 | Single-instance neural PDE approximation | Chapter 2 entry points and the reading guide introduce the common field and validation protocol. No separate training algorithm. |
| 2.2.1 A Common Numerical Template | 15–16 / 9–10 | (2.1)–(2.6), trial/test discretization | `mesh.py`, `fem.py`, `problems.py`: Poisson is the special case with diffusion 1 and zero advection/reaction; classical reference is P1 FEM. Finite differences, finite volumes and spectral baselines are not implemented here. |
| 2.2.2 Neural Networks as Trainable Representations | 16–17 / 10–11 | (2.7)–(2.8), coordinate MLP | `models.py`: Tanh MLP with differentiable coordinate scaling and a hard Dirichlet lift. |
| 2.3.1 Vanilla PINNs | 18–19 / 12–13 | Poisson (2.11), PINN loss (2.12); sampled variants (2.13)–(2.14) | `Objective(..., method="pinn")`: deterministic weighted quadrature of the strong residual. Hard boundary satisfaction removes the boundary loss; this is not a separate soft-boundary vanilla experiment. |
| 2.3.2 PINN Modifications and Training Issues | 19–21 / 13–15 | Hard ansatz (2.15), gPINN (2.16), Table 2.1 | `models.py`, `training.py`: hard lift, input scaling, smooth activations and Adam/L-BFGS. Gradient-enhanced losses, adaptive sampling and adaptive loss weights are not implemented. |
| 2.3.3 Error Analysis for Residual-Based Neural PDE Solvers | 22–27 / 16–21 | (2.17)–(2.34), stability and error decomposition | `metrics.py`, separate quadrature/reference errors and training history provide empirical diagnostics. The code does not compute a global approximation/optimization infimum or a statistical generalization certificate. |
| 2.4.1 Deep Ritz Methods | 27–29 / 21–23 | Energy (2.35), neural minimization (2.37), identity (2.39) | `Objective(..., method="ritz")`, `metrics.py`: minimize the energy directly. The 1D nonzero boundary lift is a permitted extension of the homogeneous example. The energy identity applies to fields with matching essential boundary data. |
| 2.4.2 Weak and Petrov–Galerkin Neural Residual Methods | 29–31 / 23–25 | Weak residual (2.43), finite Gram dual norm (2.47); WAN (2.49)–(2.50) | `Objective.weak_residual` and `method="vpinn"`: interior P1 hats with a stiffness Gram matrix and Cholesky solve. This is a norm-aware finite-test method. WAN and a verified continuum/discrete inf-sup bound are not implemented. |
| 2.4.3 Comparison with Vanilla PINNs | 32–33 / 26–27 | Figure 2.2, Table 2.2 | `chapters/ch02/configs/full.json`: shared neural representation, quadrature, seeds and nominal budgets for 18 runs, plus 8 FEM solves. Actual closure calls and timing differ across methods; the results are not a general ranking or an equal-hardware speedup. |
| 2.5 Neural Network Methods for Elliptic Variational Inequalities | 33 / 27 | VI (2.51), abstract metric prox (2.52), unscaled abstract residual (2.53), subsequent strong pointwise construction | `obstacle_*.py`, `experiments/ch02_obstacle_v1`: lower-obstacle Poisson with normalized strong pointwise projection residual. It does not implement the abstract H1-metric prox. General gradient constraints, L1-type VIs and WAN remain outside the implemented scope. |
| 2.6.1 Domain Decomposition, Multiscale Features, and Mixed Forms | 34–36 / 28–30 | XPINN (2.54), Fourier features (2.55), mixed system (2.56) | Not implemented as Chapter 2 solver variants. Fourier operations in later operator models do not constitute a Chapter 2 Fourier-feature or XPINN experiment. |
| 2.6.2 Architectures, Regularization, and Training Dynamics | 36–37 / 30–31 | Smooth activations (2.57), residual connections (2.58), parameter penalty (2.59) | Fixed Tanh architecture, repeated seeds, optimizer history and a separate tau sensitivity study provide partial practical coverage. No architecture sweep, SIREN, residual network or parameter-regularization study is claimed. |
| 2.6.3 Data-Augmented Formulations | 37–38 / 31–32 | Observations (2.60), augmented loss (2.61), stability (2.62) | No Chapter 2 noisy-observation or inverse-coefficient training experiment. Analytic and FEM states are validation references and are not used as solution labels in training. |
| 2.7 Concluding Discussion: Advantages and Limitations | 38–40 / 32–34 | Table 2.3 and Algorithm 2.1 | The reading/experiment guides, independent reference diagnostics, training costs and limitations support the implementation workflow. Algorithm 2.1 is a solver-selection workflow rather than another trained model. |

## Symbols and stored names

| Manuscript symbol | Code name | Meaning and convention |
|---|---|---|
| `y`, `y_theta`, `y_h` | `problem.exact`, `model(x)`, FEM nodal values | State, neural state and finite element state. `u` is reserved for controls in later chapters. |
| `N_theta` | `model.net` | Unconstrained coordinate MLP; not the physical state before boundary lifting. |
| `G`, `D` in (2.15) | `problem.lifting`, `problem.boundary_factor` | `y_theta=G+D*N_theta(2*x-1)`. Derivatives use physical `x`, so the coordinate scale is included by autograd. |
| `r_j`, `G_W` in (2.43), (2.47) | `weak_residual`, `gram_cholesky` | P1 test residual and Cholesky factor of the test-space stiffness Gram matrix. The objective is `r^T G_W^{-1} r`, not an unweighted residual sum. |
| Lower obstacle `psi` | `problem.obstacle(x)` | A fixed lower bound, not a trainable network. The hard Dirichlet ansatz does not impose obstacle feasibility. |
| Reaction | `q=-laplacian(y_theta,x)-f` | Positive reaction on the lower-obstacle contact set. FEM nodal forces `K*y-F` are not pointwise continuum reactions. |
| Strong projection parameter `tau` | config/CLI/metric key `tau` | Positive parameter in `r_tau=min((y_theta-psi)/tau,q)`. Dividing by tau preserves the zero set but changes the loss magnitude relative to the abstract unscaled residual (2.53). |
| H1 gradient seminorm | stored `h1_semi_rel` | `||grad(y_theta-y_ref)||_L2/||grad(y_ref)||_L2`; it is not the full H1 norm. |

The Poisson energy-gap identity (2.39) is not reused without modification for the obstacle case: the obstacle identity contains the additional reaction integral. Small state errors, sampled residuals and passed empirical gates do not establish accurate second derivatives, exact complementarity or a continuum certificate.

## Audit and provenance boundary

The independent obstacle audit checks the expected source/configuration/inventory, complete budgets, portable/checkpoint model agreement, finite tensors, the checkpoint's monotone committed journal, exact serialized journal agreement, reported objective-call/time counters and actual L-BFGS iterations. The audit rejects missing or inconsistent records without repairing them. The training recovery path may rebuild `history.json` from a validated committed checkpoint; that intentional recovery operation is separate from auditing evidence.

The read-only progress validator is shared with recovery. It does not update tensors, optimizers, budgets, random state or acceptance thresholds. Reference-only equation corrections and the validator change source hashes. A historical experiment is therefore evaluated using its recorded frozen source, while a current-source full audit correctly rejects its old source identity. Narrow checks of historical journal structure must not be described as a new scientific audit or retraining of the historical models. New experiments use separate output directories.
