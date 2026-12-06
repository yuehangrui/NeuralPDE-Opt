> Integration scope (2026-12-06): the scientific configuration and acceptance protocol are ported source. This new fusion has not run formal multi-seed training. Author-side December 5 results keep their original source identity and are not acceptance evidence for this source. Disposable regression fixtures are separate from formal experiments.

`tests/test_ch04_fusion_temporal.py` retains the independent element-assembled P1 zero-closure and separated BE/CN time-order tests, effective-dtype/checkpoint lifecycle checks, a multi-DOF directional adjoint check, and final-Newton-tolerance positive/negative controls. The final Newton correction must satisfy the same configured residual tolerance as every earlier iterate; exhausting the budget does not relax it.

# `ch04_temporal`: time-dependent hybrid FEM--NN representative

This standalone branch adds one deliberately small executable design for the
time-dependent hybrid workflow in manuscript equations (4.48)--(4.50). It uses
a one-dimensional P1 FEM space with homogeneous Dirichlet data and a
manufactured diffusion problem. `TemporalHybrid.forward` solves the nonlinear
theta scheme with Newton iterations. The neural closure and time-dependent
source are evaluated at the prescribed stage state and stage time,
`y_theta=(1-theta)y_old+theta*y_new` and
`t_theta=(1-theta)t_old+theta*t_new`. The P1 volume loads use the frozen
elementwise Gauss--Legendre rule `quadrature_order` from `config.json`; both the
source and closure are evaluated at those quadrature points. The discrete
adjoint differentiates that same assembled residual. Public finite-difference
hooks compare the reduced parameter gradient against central differences.

The frozen protocol is in [`config.json`](config.json).  The implementation
is intentionally separate from the static Chapter 4 FEM and FEM--NN baselines:
it does not silently broaden their claims.  It is a representative 1-D
semilinear diffusion closure, not a general nonlinear `F`, arbitrary geometry,
unknown-initial-state inverse problem, or convergence theorem.

## Static interface

```python
from chapters.ch04_temporal import TemporalConfig, TemporalHybrid

cfg = TemporalConfig(theta=0.5, n_elements=8, time_steps=8)
problem = TemporalHybrid(cfg)
states = problem.forward()
report = problem.discrete_adjoint(observations=problem.exact_trajectory())
check = problem.gradient_check(indices=range(4))
next_theta = problem.gradient_step(learning_rate=1e-2)
```

The observations supplied to the loss must have shape
`(time_steps + 1, n_elements - 1)`. The initial state is fixed; observations
are scored at later time levels. The current data term is one restricted,
unregularized instance of manuscript (4.49): it compares every interior P1
nodal value at every future time level, using `0.5 * mean(error**2)` as the
discrete data norm. It omits the `lambda_reg * R_W(W)` term (equivalently,
`lambda_reg = 0`) and does not implement a general observation operator,
sparse observations, or observation weights. The initial-time observations
are required by the full-trajectory shape contract but are not included in the
loss. The quadrature order is part of the frozen configuration and must be
varied explicitly in a quadrature-refinement study.
The adjoint parameter gradient is formed as
`sum_n (dR_n/dW)^T lambda_n`; it is not an automatic derivative through the
Newton iterations. For the residual blocks `A_n=dR_n/dy_n`,
`B_n=dR_n/dy_(n-1)`, and `G_n=dR_n/dW`, the recurrence is
`A_n.T lambda_n = -q_n - B_(n+1).T lambda_(n+1)`, with
`q_n=dJ/dy_n`; the reduced gradient is `sum_n G_n.T lambda_n`.

## Train, save, reload and verify

The CLI uses the manufactured trajectory as synthetic observations, takes a
fresh output path, and saves a checkpoint tied to the current temporal source,
configuration, parameter vector and observation hash:

```bash
python -B -m chapters.ch04_temporal.cli train \
  --config chapters/ch04_temporal/config.json \
  --output /path/to/fresh-temporal-run/checkpoint.pt \
  --epochs 2 --learning-rate 1e-5 --seed 7
python -B -m chapters.ch04_temporal.cli verify \
  --checkpoint /path/to/fresh-temporal-run/checkpoint.pt
python -B -m chapters.ch04_temporal.cli evaluate \
  --checkpoint /path/to/fresh-temporal-run/checkpoint.pt \
  --n-elements 32 --time-steps 64 --quadrature-order 5
```

`verify` reloads the checkpoint, checks source and observation identities, then
recomputes the fixed-grid trajectory and adjoint gradient. It fails closed on a
schema, source, or data-identity mismatch. `evaluate` retains the saved network
parameters and changes only the evaluation mesh/time/quadrature protocol.
`train()` is explicit gradient descent intended to make the lifecycle
executable; its existence does not establish optimizer adequacy or scientific
accuracy. Checkpoint serialization is intentionally limited to the built-in
manufactured forcing and initial condition; arbitrary Python callbacks are not
serialized. Use a new output path for every run because checkpoint writes
refuse to overwrite an existing destination.

## Acceptance boundary

`test_temporal_static.py` checks source/configuration contracts only.
`test_temporal_numerics.py` contains executable nonlinear-stage, quadrature,
and checkpoint/reload tests. The registered temporal suites and independent
cross-checks must provide current-source evidence for:

1. zero-closure reduction to the independent manufactured theta solve;
2. temporal refinement (Crank--Nicolson and backward Euler orders) with spatial
   error separated;
3. independent finite-difference checks of the discrete-adjoint gradient for
   fixed mesh, time grid, observations, and quadrature;
4. fixed-parameter forward/adjoint quadrature refinement across frozen orders;
5. checkpoint/reload trajectory and gradient equality, followed by an
   independent space/time evaluation and any formal multi-seed training.

Consult the current release's regression receipts for actual software-gate
execution. Passing these checks is separate from formal multi-seed training;
current-source formal scientific acceptance remains **pending**.
Marchuk--Yanenko splitting, arbitrary nonlinear operators and general
identifiability/optimality claims remain outside this minimum branch.

The stricter manufactured acceptance profile is documented in
[`SCIENTIFIC_PROTOCOL.md`](SCIENTIFIC_PROTOCOL.md). It declares 200 training
accepted updates as a maximum budget, and separate operator, training-convergence
and prediction gates before the fresh seed runs.
Its production quadrature is order 5; the original order-3 coarse-grid
gradient failure is retained as sensitivity evidence. To run this profile:

```bash
python -B -m chapters.ch04_temporal.cli operators
python -B -m chapters.ch04_temporal.cli train \
  --config chapters/ch04_temporal/scientific_config.json \
  --output /path/to/fresh-scientific-run/checkpoint.pt \
  --epochs 200 --learning-rate 1 --optimizer bfgs-armijo --seed 3
python -B -m chapters.ch04_temporal.cli assess \
  --checkpoint /path/to/fresh-scientific-run/checkpoint.pt
```

Repeat the declared training and assessment for registered seeds 0 through 5. `assess`
returns `accuracy={profile,metrics,criteria,passed}`, checks the original
training observations and evaluates the frozen parameters against analytical
references on a refined mesh and three held-out prescribed inputs. `operators`
returns the independent `operator_correctness` gate. Both commands return a
nonzero exit status on a failed numerical criterion. A reload-only pass does
not pass either scientific gate, and nodal Euclidean errors from `evaluate`
remain diagnostic rather than the integrated-norm acceptance measure.

BFGS with Armijo backtracking uses only the training observations and the
discrete adjoint. Training stops successfully only when loss is at most 1e-9
and the full gradient norm is at most 1e-7. Assessment recomputes these values
from the saved parameters; saved `converged` or `passed` labels cannot replace
the measured conditions. The earlier 200 fixed-gradient updates remain a
diagnostic run and are not the new scientific training profile.

