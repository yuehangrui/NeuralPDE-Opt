# State-splitting ADMM: book Eq. (5.28)

This executable representative solves the upper-state-constrained distributed
control problem on the unit square, with zero Dirichlet state boundary values,
target `sin(pi*x)*sin(pi*t)`, constant source `f`, objective
`0.5*||y-yd||_h^2 + alpha/2*||u||_h^2`, and state bound `y<=cap`.
The default `alpha=.001, cap=.2, f=0` agrees with the independent state-QP
reference in `chapters.ch05_delivery.reference.state_qp`.

The book's **z-first** ordering is explicit:

1. `z_new = min(y_old + lambda_old/beta, cap)`.
2. With that z fixed, minimize the smooth augmented objective over state and
   control, subject to the discrete state equation `A_h*y=u+f`.
3. `lambda_new = lambda_old + beta*(y_new-z_new)` (unscaled multiplier).

The primal residual is `||y_new-z_new||_h`; the dual residual for this block
order is `beta*||y_new-y_old||_h`. We also test the full-space inner control
stationarity residual. Primal and dual residuals must meet `tolerance`; the
inner control stationarity residual must independently meet `inner_tolerance`
before an iterate is labeled numerically converged. A finite budget alone never qualifies.
`formal_convergence_claim` is false in both modes: these numerical diagnostics
are not a verified continuous convergence theorem.

## Two explicitly different smooth-block solvers

- `--inner exact` is a **classical spectral FD baseline**. It solves
  `((1+beta)*I+alpha*A_h^2)*y=yd+alpha*A_h*f-lambda+beta*z` by DST-I.
  It is not called a network or neural solver.
- `--inner neural` trains every layer of a coordinate Tanh MLP. The output
  `16*x*(1-x)*t*(1-t)*MLP(2*(x,t)-1)` enforces the state boundary values.
  The sampled network state gives `u=A_h*y-f`; a differentiable five-point FD
  action is used inside the augmented objective. This is a **discrete FD
  neural state-space realization**, not a continuous-residual PINN or the
  book's exact inner minimizer. Warm-started network weights get at most the
  declared L-BFGS iteration budget per outer step; the actual optimizer
  iterations and line-search function evaluations are recorded separately.

No reference/optimal state or control labels are used during neural training or
selection. `best.pt` is the first iterate satisfying both outer and inner
tolerances. If none converges within budget, the minimum Euclidean norm of
primal, dual and inner-control residuals (earliest tie) is retained only as a
diagnostic selection. Independent sparse-QP
assessment happens only after that selected checkpoint is saved and reloaded.
`last.pt` retains the final iterate even if the selected iterate is earlier.

## Workspace commands

Run from an initialized workspace on Linux or WSL2, with the workspace root
and its `src/` directory importable. Keep outputs outside the installed package
and choose a fresh output path for every run.

```bash
export PYTHONPATH="$PWD:$PWD/src"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -B -m unittest chapters.ch05_state_admm.test_state_admm -v
python -B -m chapters.ch05_state_admm.cli reference --grid 8
python -B -m chapters.ch05_state_admm.cli run --inner exact --grid 8 --outer-steps 2000 --tolerance 1e-9 --out /tmp/state-admm-exact-01
python -B -m chapters.ch05_state_admm.cli run --inner neural --grid 8 --outer-steps 3 --inner-steps 12 --width 8 --depth 2 --seed 3 --device cpu --out /tmp/state-admm-neural-01
python -B -m chapters.ch05_state_admm.cli verify /tmp/state-admm-neural-01
```

GPU smoke testing uses the same neural command with `--device cuda` and a new
output directory. Tiny runs demonstrate executable behavior and artifact
integrity; they do not establish trained neural accuracy or multi-seed stability.

## Artifacts, evaluation and restart policy

A run requires a new output directory and writes `config.json`, `history.json`,
`best.pt`, `last.pt`, `fields.npz`, `metrics.json` and `run_manifest.json`.
Checkpoints bind the configuration, schema, solver kind and SHA256 of relevant
production/evaluation sources. The completion manifest binds all output file
hashes. `verify` checks these identities, complete work history, best/last
network fields, previous-iterate projection and multiplier equations, native
residuals and independently recomputed selected-state metrics. Each checkpoint
explicitly binds `inner_optimizer=lbfgs_strong_wolfe` for the neural mode.
Source/schema changes fail closed; regenerate a fresh run. No historical
assessment migration or blind cache acceptance is supported.

Both raw selected state and the independently recovered state
`y_recovered=A_h^{-1}(u+f)` are reported. Their equality on the optimization grid
is expected because the control was eliminated with the same declared FD
operator; it is not independent evidence of continuous PDE fidelity. A separate
2x grid evaluates the **fixed interpolated coarse control**, its recovered
state and, for the neural mode, the network state on the refined coordinates.
This exposes discretization/representation differences without retraining or
selecting on the reference. Edge extension during control interpolation imposes
no artificial zero-control boundary condition.

Reference objective gaps for infeasible finite-budget outputs may be negative;
always inspect raw/recovered state violations, stationarity and complementarity
alongside objective error. Neither the coarse nor refined metrics certify
continuous state feasibility.

Checkpoints support **inference reload only**. `exact_resume_supported=false`:
optimizer line-search state, outer continuation and RNG continuation are not
serialized as a supported resume protocol. Existing output paths are rejected.


## December 6 integration boundary

The accepted L-BFGS implementation in `models.py` and all original configuration
budgets are retained byte for byte. The incoming alternative damped
Gauss-Newton optimizer is not included. Solver-independent stopping, selection,
outer-input checkpointing and semantic reload checks are ported separately.
The incoming optimizer's six-seed numerical records are not results for this
L-BFGS source. New-source multi-seed scientific acceptance remains pending;
short regression fixtures establish software contracts only.
