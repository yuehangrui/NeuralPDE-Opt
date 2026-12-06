# Chapter 2.5: obstacle Prox-PINN extension

This extension adds the lower-obstacle Poisson VI on the unit interval/square.
It is a new experiment family, not a rerun of the 18 historical Poisson runs.

## Formulation

For y>=psi, q=-Delta y-f, require q>=0 and (y-psi)q=0 a.e.
The normalized pointwise projection residual is
`r_tau=min((y-psi)/tau,q)=(y-max(psi,y-tau*q))/tau`.
Minimize its quadrature-weighted square. This is the strong pointwise realization
of Gao et al., *Prox-PINNs*, arXiv:2505.14430, Section 3 Case 1:
https://arxiv.org/abs/2505.14430 . It is not the H1-metric proximal map in the
abstract Hilbert-space formulation. No general convergence certificate is claimed.
`torch.minimum` retains derivatives through both arguments; no detached projection.
Hard ansatz enforces zero Dirichlet conditions only, not obstacle feasibility.
The obstacle is imposed by the residual, with no extra penalty or output clipping.

1D: f=-1, psi=-1/32, exact contact [1/4,3/4]. The exact solution is C1,
piecewise quadratic, and H2; classical second derivatives at the free boundaries
are not required in pointwise exact checks. 2D: f=-1, psi=-.05, unit square;
nonempty contact and noncontact sets are checked in the FEM tests.
These are illustrative benchmarks, not a claim to reproduce every paper example.

## Run

Install the package, then initialize a NEW workspace:

```sh
python -m pip install .
neuralpde-book init /absolute/path/new-workspace
neuralpde-book obstacle --workspace /absolute/path/new-workspace \
  --config experiments/ch02_obstacle_v1/smoke.json \
  --output /absolute/path/new-smoke-output --device cpu
neuralpde-book obstacle --workspace /absolute/path/new-workspace \
  --config experiments/ch02_obstacle_v1/full_5000.json \
  --output /absolute/path/new-formal-output --device cuda
```

Output must be outside the source workspace. Nonempty unrelated output directories
are refused. Same-identity checkpoints resume; changed config or source refuses.
Interrupted process locks require checking the recorded PID before manual removal.
The default fresh budget is Adam 5000 and L-BFGS 5000 nominal iterations.
The initial historical full.json used L-BFGS 1000; its later continuations are
documented below. Actual L-BFGS iterations,
closure calls, final gradient and elapsed optimization time are reported separately.
Use pilot.json (seed0) only for development; pilot metrics are not held-out evidence.
The fixed formal protocol uses tau=.01, seeds 0/1/2 and final iterates, without
selecting model weights using exact solutions or FEM labels. Accuracy diagnostics
are viewed during development; no unseen generalization claim applies to this
single-instance solver. Historical datasets/weights are not used for training.

## Validation

P1 reference is a bound-constrained convex QP solved by primal-dual active sets.
Constant obstacles imply nodal feasibility is also elementwise feasibility.
Reference levels 32/64/128 in 2D check refinement; nodal multipliers K*y-F are
not continuum reaction densities. No elementwise P1 Laplacian is reported as
a global strong PDE residual. Finest-mesh quadrature resolves nested FEM gradients.
Neural errors use independent nonaligned quadrature plus order/grid refinement;
2D additionally records a finest-FEM-aligned integration check. 2D errors remain
relative to the finite reference, not a continuum exact solution.

Report solution L2/gradient seminorm, penetration, negative reaction, complementarity,
common-tau projection residual, energy and contact-set tolerance sensitivity.
Contact thresholds introduce their own bias: 1D exact threshold crossings are
1/4-sqrt(2*tol), 3/4+sqrt(2*tol). The report compares against these as well;
threshold edges must not be described as exact free boundaries.
The obstacle energy identity includes <q_exact,y-y_exact>; the ordinary
Poisson pure-gradient identity is not reused.

Formal empirical acceptance is declared in full.json before formal runs:
relative L2<=3%, H1 seminorm<=15%, penetration<=5% of obstacle amplitude,
negative-reaction L2<=.15, normalized complementarity<=.05,
common-tau projected residual<=.1, boundary<=1e-12, plus integration checks.
For these nondimensional unit-domain problems ||f||L2=1.
These are demonstration thresholds, not stringent accuracy or continuum certificates.
Audit reloads every final model, checks source/budget identity, criteria and FEM KKT.

```sh
cd /absolute/path/new-workspace
PYTHONPATH=src python -m unittest discover -s chapters/ch02/tests -v
PYTHONPATH=src python experiments/ch02_obstacle_v1/audit.py \
  --output /absolute/path/new-formal-output
```

## Coverage and preservation

Current manuscript Section 2.5 is partially covered: obstacle projection only.
Gradient constraints, L1-type EVIs and adversarial VI methods remain unimplemented
in this extension. The inherited book_scope.json maps an older manuscript;
OBSTACLE_SCOPE.json is the current supplementary mapping. Historical source
identities, checkpoint compatibility and scientific audits are not rewritten.
The extension has its own source identity, output, regression and acceptance record.

## Recorded budget extension

The initial six-run protocol above was evaluated before further development.
Two 2D runs missed the preset normalized complementarity threshold (.05),
although solution, boundary, identity and other gates passed. Spatial diagnostics
localized most of this defect at the square corners. The initial results and
failed audit are retained. An explicit, uniform extension increases only the
numerical L-BFGS budget from 1000 to 3000 for all six runs; thresholds and sources
remain unchanged. This is post-diagnostic refinement, not a new unseen test.

```sh
PYTHONPATH=src python experiments/ch02_obstacle_v1/extend_budget.py \
  --parent /absolute/path/initial-formal-output \
  --output /absolute/path/new-extended-output --lbfgs-steps 3000 --device cuda
```

The opt-in utility verifies all parent signatures, budgets and final weights,
retains Adam/L-BFGS state, counters and saved CPU Torch RNG state, and records
parent checkpoint and metric hashes in the new configuration. There are no
stochastic operations after initialization in this protocol. Default training
continues to reject altered configurations; no source-identity check is disabled.
The tool requires the complete server-side parent checkpoints. Compact delivery
archives omit optimizer checkpoints; server copies are retained for this command.
The original Prox-PINN final delivery dated 2026-12-01 strengthened audit code/tests
relative to its frozen training payload; those numerical module hashes were
identical and were recorded separately. Subsequent source repairs have their own
identities, as explained in the current Chapter 2 guide; they do not rewrite the
source identity of these recorded training stages.

The package-level `obstacle` command defaults to `full_5000.json` for new runs.
`full.json` remains the initial 1000-step protocol for provenance. Recorded final
models use the explicit continuation described above, not an independent retraining.

At budget 3000, five of six runs passed; 2D seed2 had normalized complementarity
.05152336 versus the unchanged .05 criterion. A second uniform continuation to
5000 total L-BFGS budget was then run for all six models. The 1000/3000 stages
and their unsuccessful audits are retained. `full_5000.json` describes the
recommended total budget for fresh runs; recorded final models came from these
explicit continuations, not a separately unobserved retraining experiment.

## Unified guide and paired tau follow-up

Read [the unified Chapter 2 guide](../../docs/CH02_READING_ZH.md) and
[experiment overview](../../docs/CH02_EXPERIMENTS.md). The separate sensitivity
driver uses three fresh 1D seed-0 models, tau=0.003/0.01/0.03, the same initial
weights and quadrature, Adam5000/L-BFGS5000, and common evaluation tau_ref=0.1.
It retains every final iterate, preserves all gate failures, and does not select
a new default tau. The ordinary obstacle CLI does not create the paired initial
checkpoint receipts; use tau_sensitivity.py for the full follow-up evidence.
