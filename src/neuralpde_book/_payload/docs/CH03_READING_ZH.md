> Fusion edition: this guide describes the retained accepted core. Additional representatives and pending scientific acceptance are listed in FUSION_SCOPE.json and the package README; inherited absence statements do not override that supplement.

# Chapter 3 reading guide: from input functions to solutions

Current manuscript: November 30 revision, SHA256
`2c29ac1fc2b3329b843f697f06bb7a419c16a4a974d6b33704c12e407964d9cb`.
The [current subsection map](../CH03_SCOPE.json) covers Sections 3.1-3.6.
Section 3.6 is the concluding discussion; the old implementation section and
old Section 3.7 are not current. The inherited `book_scope.json` remains historical.

The formal problem on the unit square is

\[
-\varepsilon\Delta y+c(x)y=f(x),\qquad y|_{\partial\Omega}=0,\qquad\varepsilon=0.01.
\]

`c` is the reaction coefficient and `epsilon` the fixed diffusion coefficient. The four-operator comparison learns `c -> y` with fixed forcing. VarMiON and HINTS involve variable forcing/residuals; input information and task scope must be described separately.

## Where to start

| Step | Code | Reading focus |
|---|---|---|
| Problem and discretization | [reaction.py](../src/neuralpde_opt/chapter3/reaction.py) | Reaction enters the mass-type matrix; diffusion enters the stiffness matrix |
| Four representations | [reaction_operators.py](../src/neuralpde_opt/chapter3/reaction_operators.py), [upstream_operators.py](../src/neuralpde_opt/chapter3/upstream_operators.py) | Model construction, normalization, hard boundaries; constructors identify ported upstream components |
| Training and selection | [reaction_training.py](../src/neuralpde_opt/chapter3/reaction_training.py) | Training-only statistics, validation selection, best/last checkpoints, and resumption identities |
| POD | [pod.py](../experiments/ch03_pod_v1/pod.py) | Mass-weighted reduction, input encoding, and coefficient reconstruction |
| Physical FNO | [physics.py](../experiments/ch03_physics_v1/physics.py) | Distinctions between energy, weak residual, and supervision |
| VarMiON | [model.py](../experiments/ch03_varmion_v1/model.py), [model_v2.py](../experiments/ch03_varmion_v2/model_v2.py) | Load linearity, matrix branch, SPD parameterization |
| HINTS | [hybrid.py](../chapters/ch03/hybrid.py) | Jacobi steps, neural residual corrections, safeguards, and stopping rules |
| Complete workflow | [registry.py](../chapters/ch03/registry.py), [training.py](../chapters/ch03/training.py), [predictors.py](../chapters/ch03/predictors.py) | 57 formal configurations, unified training, and label-free prediction interfaces |

## Notation and arrays

| Mathematical object | Code name | Meaning |
|---|---|---|
| Predicted solution | `y_prediction` / `y` | Avoids the local `p` that could be confused with an adjoint |
| POD space | `Phi` / `basis` | Columns are basis vectors; the discrete mass inner product is retained |
| Reduced input load \(z_f=\Phi^T M f\) | `load_coordinates` | Manuscript (3.47)-(3.49); the load encoder is (3.47) |
| Reduced solution coefficients \(\beta\) | `beta_coefficients` | Historical array/file keys may still use `alpha`; this is not the control regularization coefficient |
| Reduced map \(K_\theta(c)\) | Matrix-branch output | Inverse-operator-type action on the load, not a stiffness matrix |
| Linear-system residual | `r = rhs - A @ y` | HINTS correction direction, residual (3.51), fixed blending (3.59), and Algorithm 3.1 |

The four operators share a physical interface with reaction coefficients and states of shape `(batch,65,65)`. GNO internally uses 17x17 nodes with P1 reconstruction; this is not the output resolution. POD and VarMiON v2 use 289 sensors; reduced coefficients have shape `(batch,rank)` and the basis matrix `(4225,rank)`. Adapters handle native FNO/Transformer axis conventions individually; a single global transpose is not a substitute.

HINTS receives an assembled load residual and encodes it as `Phi_I.T @ r`; do not multiply by the mass matrix again. Physical training may write the equation residual as `A@y-rhs`. Squared norms agree, but correction directions differ; read the residual together with its update rule.

Fourier-enriched DeepONet coordinates and FNO spectral convolution are different mechanisms. Galerkin integral attention also differs from standard softmax attention. Method IDs and historical weight keys are retained; constructors and formal reports define their meaning.

## Training assets and results

`neuralpde-book prepare` generates and verifies the following assets in a new workspace. Paths are relative to that workspace:

| Path | Purpose |
|---|---|
| `data/ch03/reaction_v1`, `data/ch03/varmion_v1`, `data/ch03/hints_v1` | Train/val data, geometry, and manifests for fixed forcing, variable forcing, and residual learning |
| `results/ch03/pod_v1/basis.npz`, `normalization.json` | POD basis and training statistics |
| `prepared_manifest.json` and its declared files in `results/ch03/varmion_v1` | Bases, normalization, train/val load coordinates; HINTS also needs the same-seed VarMiON initialization weights |
| Preprocessing artifacts in `results/ch03/varmion_v2` | Preprocessed data and operator pools for SPD/joint training |

Start formal training through the unified entry point. POD bases and normalization use training data only. HINTS uses VarMiON newly trained in the same workspace, as specified by the method. Each configuration writes a `run/` directory containing histories, selected weights, and integrity manifests.

New fixed tests are generated after selection is frozen; historical tests do not guide this round of model selection. Physical information, output spaces, and computational costs differ across methods and must be interpreted separately; no architecture-family ranking follows.

## Current book equations and implemented choices

| Current subsection | Book anchors | Implemented route and limit |
|---|---|---|
| 3.1 | Figure 3.1 | Independent preparation, training, prediction and solver-component use; no automatic adaptive enrichment |
| 3.2.1 | (3.1)-(3.5) | Reaction-to-solution example; fixed geometry and homogeneous boundary data |
| 3.2.2 | (3.6)-(3.13), Theorem 3.1 | Reference refinement, P1 metrics and POD diagnostics; no current-model continuum consistency or OOD guarantee |
| 3.3.1 | (3.14)-(3.18) | Branch-trunk learning; formal model is the Fourier4 DeepXDE variant; native query API is separate |
| 3.3.2 | (3.19)-(3.24) | FNO and weighted GNO; formal GNO uses a fully connected 17x17 graph and P1 reconstruction |
| 3.3.3 | (3.25)-(3.37) | Native softmax/query API and formal Galerkin model; Galerkin attention is (3.32)-(3.35) |
| 3.4.1 | (3.38)-(3.39) | Retained P1 energy alternative; a separate [strong-residual coordinate DeepONet](../experiments/ch03_strong_operator/README.md) adds a frozen protocol and independent references, with current-source formal acceptance pending |
| 3.4.2 | (3.40)-(3.43) | Centered mass-POD with a fixed affine decoder; no POD residual-training experiment |
| 3.4.3 | (3.44)-(3.49) | Fixed linear load encoder, nonlinear coefficient branch, fixed POD basis; q=0 and homogeneous Dirichlet data |
| 3.5.1 | (3.50)-(3.56) | Residual correction; no full learned multigrid, Krylov preconditioner, router or Schwarz coupling |
| 3.5.2 | (3.57)-(3.64), Algorithm 3.1 | Fixed HINTS and the public residual safeguard; model-specific spectral diagnostics are separate evidence |
| 3.6 | Table 3.1; reference to (3.8) | Norms, online residual/convergence/cost and amortization limits |

### Reaction coefficient and loss conventions

Book (3.2) uses `-Delta y+a*y=f`. This code uses
`-epsilon*Delta y+c*y=f_code`, with epsilon=0.01. For the same physical y,
the unit-diffusion form has `a=c/epsilon` and `f_book=f_code/epsilon`.
Simply replacing the symbol c by a while keeping the source unchanged would
describe a different numerical problem. The formal baseline varies c in
(0.5,1.5), fixes f_code=1 and learns c to y. VarMiON varies the source too;
HINTS learns a load-residual correction, rather than another full c-to-y model.

The baseline uses a mean of per-sample relative consistent-P1 squared errors,
`||prediction-target||_M^2 / ||target||_M^2`, on strictly positive target norms.
This is a declared adaptation of the book's illustrative absolute risks and
query-weighted losses. It changes the weighting of samples. Evaluation also
retains physical absolute errors and documents a 1e-14 reference-norm floor.

### Energy, POD and variational structure

The physics FNO minimizes the permitted discrete energy route:
`E_h(y)=0.5*y^T*A_h(c)*y-b_h^T*y`; the physics term is `2E_h`.
`energy_0` uses no training solution labels, while still using validation
solutions to select a checkpoint. Raw energy is not a residual norm or an error
certificate; residual stability bounds cannot be applied directly to its value.

Centered POD reconstructs `y_bar+Phi*alpha`, an affine output space. Apply the
book's orthogonal error split (3.42) to `y-y_bar`: projection error and
coefficient-learning error are orthogonal in the mass inner product. VarMiON
uses an uncentered basis so that zero-source and load linearity are preserved.
Book (3.47)-(3.49) explicitly permits prescribed encoders and basis functions;
the fixed encoder/trunk is therefore an implemented allowed case, not a missing
core feature. Stored alpha arrays correspond to book beta and are distinct
from a control regularization coefficient.

### Public HINTS algorithm and historical prototype

Use `chapters/ch03/hybrid.py` for current Algorithm 3.1. Its chosen residual
norm is `sqrt(r^T*D^-1*r)`; the residual transfer is `Phi_I.T*r` and the output
transfer is `Phi_I`. A second mass multiplication would change the residual
being corrected. Classical contraction is certified for the supported
symmetric, strictly diagonally dominant systems, not every SPD system.

`experiments/ch03_hints_v1/solver.py` retains a historical numerical kernel.
It is not the current public implementation and should not be used to infer
the repaired public solver's extreme-scale guarantees. Historical records and
old source/optimizer identities remain separate from this documentation version.

See [the additions inventory](CH03_ADDITIONS.md) for existing evidence that can
be organized without retraining and for diagnostics versus optional new methods.
Historical test sets are exposed; further method development uses train/val.
