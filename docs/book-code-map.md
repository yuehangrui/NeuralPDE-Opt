# Book-code map

The current Chapter 2-5 maps refer to the supplied **128-page manuscript, revised November 30, 2026**, SHA256:

```text
2c29ac1fc2b3329b843f697f06bb7a419c16a4a974d6b33704c12e407964d9cb
```

They preserve all **45 leaf sections**: 14 in Chapter 2, 12 in Chapter 3, 10 in Chapter 4 and nine in Chapter 5. A mapped section can be an explanation, a representative implementation or an explicitly recorded gap. A map row is not a claim that every general algorithm in the section has been implemented and formally trained.

## Chapter reading routes

| Chapter | Start reading | Current machine-readable map | Main source route |
|---|---|---|---|
| 2: neural PDE approximation | [Chapter 2 guide](../src/neuralpde_book/_payload/docs/CH02_READING.md) | [CH02_SCOPE.json](../src/neuralpde_book/_payload/CH02_SCOPE.json) | Problem/mesh -> model/objective -> training -> independent quadrature/FEM audit |
| 3: operator learning and solver components | [Chapter 3 guide](../src/neuralpde_book/_payload/docs/CH03_READING.md) | [CH03_SCOPE.json](../src/neuralpde_book/_payload/CH03_SCOPE.json) | Reaction problem -> operator representation -> train/validation selection -> fixed-model prediction/HINTS |
| 4: smooth optimal control | [Chapter 4 guide](../src/neuralpde_book/_payload/docs/CH04_READING.md) | [CH04_SCOPE.json](../src/neuralpde_book/_payload/CH04_SCOPE.json) | Control problem -> state/adjoint or operator model -> delivery protocol -> reference assessment |
| 5: constrained optimal control | [Chapter 5 guide](../src/neuralpde_book/_payload/docs/CH05_READING.md) | [CH05_SCOPE.json](../src/neuralpde_book/_payload/CH05_SCOPE.json) | Constraint definition -> representation/splitting -> stopping/selection -> independent reference |

Each JSON map records subsection/formula anchors, source paths, implementation scope and limitations. Detailed guides retain physical notation such as state `y`, control `u`, physical adjoint `p` and explicitly distinguished multipliers or scaled adjoints. Historical serialized names remain where changing them would break checkpoint identity.

## Separate supplementary implementations

[FUSION_SCOPE.json](../src/neuralpde_book/_payload/FUSION_SCOPE.json) records additions at 15 of the existing sections. [MERGE_SCOPE.json](../src/neuralpde_book/_payload/MERGE_SCOPE.json) records the selective December 5 integration and optimizer boundary. Read those supplements alongside the retained-core guides: historical absence statements describe their original source version.

| Area | Added source | Scientific limitation |
|---|---|---|
| 2.3.2 | Paired adaptive/fixed sampling and gPINN | One-dimensional representatives; adaptive loss weighting and Nitsche are separate gaps |
| 2.4.2 | Trainable-test WAN | Finite test family and independent weak diagnostics; no general inf-sup certificate |
| 2.5 | Separate obstacle/L1 VI representatives | The accepted 1D/2D lower-obstacle Prox-PINN remains a different experiment; general gradient constraints are absent |
| 2.6 | XPINN/interface, multiscale/mixed and observation examples | Restricted teaching tasks; exact-feature choices do not establish broad architecture superiority |
| 3.4 | Optional weak residual, VarMiON natural-boundary channels and strong-residual coordinate DeepONet | Optional paths preserve historical defaults; general lifting, geometry and mixed-boundary training are not established |
| 4.5.3 | Temporal P1 FEM-NN and discrete adjoint | One-dimensional semilinear manufactured family with fixed-discretization and time-order checks |
| 5 | Sparse, state-ADMM, interface and obstacle-control examples | Distinct constraints and references; finite budgets and lower-state feasibility do not establish global outer optimality |

The registry has **18 variants and 69 method/seed cases**. These are plans for the current source; current-source formal multi-seed acceptance remains pending. Incoming author results are not reclassified as results of this release.

## Mathematical scope to preserve

- Chapter 2's historical core specializes to Poisson examples. The accepted obstacle supplement implements the normalized strong pointwise obstacle residual, not every abstract variational-inequality proximal map.
- Chapter 3's main comparison learns a reaction coefficient to state with fixed diffusion `epsilon=0.01`. It does not learn a variable diffusion operator. VarMiON and HINTS receive different forcing/residual information and need separate interpretations.
- The code's `-epsilon*Delta y+c*y=f_code` corresponds to a unit-diffusion form only after scaling both the reaction coefficient and the source. Renaming the coefficient alone does not preserve the problem.
- Fourier coordinate features, FNO spectral convolution, standard softmax attention and Galerkin attention are different mechanisms. Historical model IDs do not erase those distinctions.
- Chapter 5's control-box constraints and state constraints are different optimization problems. Objective gaps, feasibility, stationarity and complementarity must be read together.
- State ADMM retains the original L-BFGS neural solver and budget. Temporal full BFGS with Armijo is accepted separately. Damped Gauss-Newton is excluded.

The inherited [book_scope.json](../src/neuralpde_book/_payload/book_scope.json), including Chapter 1/6 rows, retains an older manuscript identity. Use the four current chapter maps and their supplements for this manuscript. The manuscript PDF itself is not bundled with this source repository.
