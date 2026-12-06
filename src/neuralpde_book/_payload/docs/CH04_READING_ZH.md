> Fusion edition: this guide describes the retained accepted core. Additional representatives and pending scientific acceptance are listed in FUSION_SCOPE.json and the package README; inherited absence statements do not override that supplement.

# Chapter 4 reading guide: smooth optimal control

Current manuscript Sections 4.1-4.6 (PDF pages 75-100, printed pages 69-94). Start with the [unified delivery entry](../chapters/ch04_delivery/README.md). Historical result workspaces use `results/ch04/unified_delivery_v1/summary.md` and `results/ch04/nonlinear_depth_v1/summary.md`; those result trees are omitted from this source distribution. Consult the manifests of the [historical versioned releases](https://github.com/yuehangrui/NeuralPDE-Opt/releases) to identify available compatible assets, rather than assuming every later study is included in an older archive. The running problem is the linear-quadratic elliptic control problem (4.3):

\[
\min_u J=\tfrac12\|y-y_d\|^2+\tfrac\alpha2\|u\|^2,
\quad -\Delta y=u+f,\quad y|_{\partial\Omega}=0.
\]

The physical adjoint satisfies `-Delta p=y-yd`, giving the reduced gradient `alpha*u+p`, consistent with the KKT system (4.6) and adjoint-gradient formula (4.8). Problem objects use `problem`, file locations use `path`, and predictions use `y_prediction`, reserving `p` for the physical adjoint.

These references use the 2026-11-30 manuscript with SHA256 `2c29ac1fc2b3329b843f697f06bb7a419c16a4a974d6b33704c12e407964d9cb`.

## Methods and reading routes

| Method | From problem to implementation | Notes |
|---|---|---|
| Classical methods and PINN | [problem.py](../chapters/ch04/problem.py) -> [models.py](../chapters/ch04/models.py) -> [training.py](../chapters/ch04/training.py); [fem.py](../chapters/ch04/fem.py) provides references | Direct, KKT, and ALM have distinct objectives; spatial and parameter differentiation are separate |
| Frequency-enriched instance methods | [instance.py](../chapters/ch04_adaptation/instance.py) | Gauss quadrature and full frequency enrichment; neural and head-correction stages separate |
| FNO/DeepONet/FEDONet | [models.py](../chapters/ch04_operator_adaptation/models.py) -> [training.py](../chapters/ch04_operator_adaptation/training.py) | `state` learns the state map; `kkt` learns optimal state/control |
| MIMOONet and RB-DINO | [operator_models.py](../chapters/ch04_adaptation/operator_models.py) -> [operators.py](../chapters/ch04_delivery/operators.py) | Four multiplicative branches and shared trunk; RB-DINO adds derivative supervision |
| Bilevel, Deep Uzawa, ISMO, FEM-NN baselines | [ch04_completion](../chapters/ch04_completion/README.md) -> [hybrids.py](../chapters/ch04_delivery/hybrids.py) | Finite sine-feature baselines and nonlinear surrogates are explained separately |
| Deep Uzawa/FEM-NN extensions | [common.py](../chapters/ch04_depth/common.py) -> [training.py](../chapters/ch04_depth/training.py) -> [assessment.py](../chapters/ch04_depth/assessment.py) | Coordinate networks with trainable hidden layers; sparse/noisy source identification |
| Unified delivery | [cli.py](../chapters/ch04_delivery/cli.py) -> [protocol.py](../chapters/ch04_delivery/protocol.py) -> [assessment.py](../chapters/ch04_delivery/assessment.py) | Training, freezing, independent evaluation, and audits retain separate stage identities |

## Current subsection correspondence

| Current subsection | Formula anchors | Implemented scope |
|---|---|---|
| 4.1 Introduction | (4.1)-(4.2) | General formulation illustrated by the declared elliptic control family |
| 4.2 Representative smooth problems | (4.3)-(4.6) | Poisson control and elliptic source identification; no general material or geometric design workflow |
| 4.3 Classical numerical methods | (4.7)-(4.9) | FEM/spectral references and discrete state/adjoint derivative checks |
| 4.4.1 Instance-wise formulations | (4.10)-(4.16) | Direct penalty, KKT residuals and finite-feature implicit bilevel differentiation |
| 4.4.2 Neural operator methods | (4.17)-(4.26) | State/KKT maps and physics-informed training; reconstruction regularization (4.21)-(4.23) is absent |
| 4.4.3 Comparison across neural strategies | No separate numbered equation | Shared physical diagnostics with explicit representation and budget differences |
| 4.5.1 Structure-informed methods | (4.27)-(4.33) | Deep Uzawa and ALM, including declared nonlinear-network extensions |
| 4.5.2 Neural-enhanced numerical optimization | (4.34)-(4.40) | ISMO enrichment and derivative-informed reduced operators |
| 4.5.3 Hybrid PDE-neural modeling | (4.41)-(4.50) | Retained elliptic FEM-NN source identification; the separate [temporal theta representative](../chapters/ch04_temporal/README.md) adds discrete-adjoint checks, with formal training acceptance pending; no Marchuk-Yanenko splitting |
| 4.6 Discussion | (4.51) | Held-out values/JVPs and true reduced gradients; no complete trajectory-wide surrogate-derivative or amortized-cost comparison |

FEDONet here means a Fourier-enhanced DeepONet trunk. It does not implement the shared encoder, state decoder and input-reconstruction decoder in (4.21), or the reconstruction penalty in (4.22)-(4.23). The online surrogate solver updates 17 sine coefficients directly: it is a fixed sine-head specialization, rather than a general trainable control network in (4.17)/(4.20). It also illustrates the classical reduced-space surrogate use in Section 4.5.2.

## Multipliers, scaling, and residual signs

| Object | Definition and convention |
|---|---|
| Physical adjoint `p` | Solves `-Delta p=y-yd`; used for the true reduced gradient |
| Scaled adjoint `q` / `q_scaled` | Means `p/alpha` only where explicitly defined; not the meaning of every legacy local `q` |
| ALM multiplier | The term `+<lambda,r>` acts on `r=-Delta y-u-f`; at a feasible optimum, `lambda=-p` |
| ALM penalty | Code uses `mu*||r||^2`; manuscript (4.32)-(4.33) uses `beta/2*||r||^2`, so `beta=2mu`; update `lambda+=2mu*r` |
| Deep Uzawa multiplier `z` | Current (4.27)-(4.31), adapted from `f=0` to the known nonzero source: modified objective includes `alpha/4*||u||^2 + alpha/4*||Ay-f||^2 + <z,Ay-u-f>`; control block `u=2z/alpha`; at a feasible optimum `z=-p/2` |
| Legacy spectral local `q` | If defined as `K@y-f`, it is control recovered from the state, not a scaled adjoint |

Raw neural states, states recomputed from controls by a PDE solve, surrogate gradients, and true reduced gradients have separate fields. A low objective does not replace feasibility and stationarity checks.

## Tensors, discretization, and implementation depth

Coordinates have shape `(N,2)`, scalar fields usually `(N,1)`. Problem families use 17 sine modes with vectors `(batch,17)` and MIMO inputs/outputs `(batch,2,17)`. Adapted grid operators take `(batch,2,33,33)`; KKT outputs two channels for state and control, with physical adjoint recovered as `p=-alpha*u`. This baseline FNO layout cannot be directly mixed with channels-last implementations in other chapters.

`head_polished` denotes output-head correction on training data and must not be labeled as native neural accuracy. Modal MIMO, RB-DINO, and the 17-mode output space retain their representation assumptions despite a shared entry point.

In `ch04_depth`, nonlinear means a trainable nonlinear network representation; the base PDE remains linear Poisson. FEM-NN learns the source, FEM solves the state, and quadrature uses the consistent mass matrix. The extended Deep Uzawa trains all hidden layers but retains an analytic control update. The finite-feature bilevel baseline does not thereby become a general deep nonconvex bilevel experiment.

The historical baseline delivery has 48 configurations and 72 stage checkpoints; its nonlinear-depth study adds 12 runs. Original budgets, training-only normalization, and selection of the earliest minimum validation score are retained. Registry and inference checks bind each selected artifact to its declared method, seed, role, configuration and stage. Retained-checkpoint compatibility permits only verified historical inference; it neither changes recorded training provenance nor authorizes exact resume. The separate temporal semilinear representative has a frozen source protocol; current-source formal multi-seed scientific acceptance remains pending.
