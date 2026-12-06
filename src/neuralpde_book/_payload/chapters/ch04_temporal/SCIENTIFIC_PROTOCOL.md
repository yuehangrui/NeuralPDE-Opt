# Temporal manufactured-solution acceptance

The supplied manuscript, Section 4.5.3, equations (4.46)--(4.50), is the
reference for this branch. The production residual is the unsplit theta
scheme (4.50), with both the closure and known source evaluated at the stage
state/time and integrated over P1 elements. The implemented adjoint uses
`lambda = -p` relative to (4.46):

```
A_n.T lambda_n = -q_n - B_(n+1).T lambda_(n+1)
gradient_W = sum_n G_n.T lambda_n
```

This is equivalent to the minus sign in (4.47). The observation term is the
unregularized, full-nodal-data instance of (4.49), with the initial state fixed.

## Declared profile and decision rules

`scientific_protocol.json` declares the cases and thresholds before fresh
training. Registered seeds 0 through 5 use a maximum of 200 BFGS updates
with Armijo backtracking and initial step length 1, 16 P1 elements, 16 time steps,
theta=0.5, float64, and Gauss order 5. `scientific_config.json` holds the full
solver configuration. The network sees only nodal observations for
`y(x,t) = sin(pi*x) exp(-t)`; it receives no pointwise closure labels.

The original proposed Gauss order was 3. Before any fresh training, the
independent coarse-grid operator study found relative gradient disagreement
`1.5624488171629867e-6` between orders 3 and 7, exceeding the declared
`1e-6` bound. Order 5 gave `3.5390866327828516e-13`. Revision 2 increases
the production quadrature to 5. It retains the order-3 failure as sensitivity
evidence, keeps all thresholds and held-out cases, and uses orders 5 and 7
for the production quadrature gate. The initial failure log is retained.

The final checkpoint alone is evaluated on 32 elements, 64 time steps and
Gauss order 7. The four analytical cases are:

| Case | Amplitude A | Decay rate r | Used to train? |
| --- | ---: | ---: | --- |
| Refined original input | 1 | 1 | Original input only |
| Low amplitude, fast decay | 0.5 | 1.5 | No |
| High amplitude, slow decay | 1.5 | 0.5 | No |
| Confirmatory low amplitude, slow decay | 0.75 | 0.65 | No |

Each has exact state `A sin(pi*x) exp(-r*t)`, zero closure, initial state
`A sin(pi*x)`, and known source `(pi^2-r) A sin(pi*x) exp(-r*t)`. These
are analytical references at new space/time points, not outputs generated
by the production solver. The saved parameters are never fitted or selected
using these evaluation errors.

At each time level, the evaluator independently interpolates P1 degrees of
freedom inside each element and uses a separate nine-point Gauss rule.
It integrates squared spatial error, then uses the composite trapezoidal rule
over all evaluation times. The reported `space_time_relative_l2` is the
square root of the time-integrated spatial error divided by the same integral
for the analytical reference. `terminal_relative_l2` uses the final spatial
integrals. Thus exact nodal values alone do not incorrectly imply zero P1
spatial error. `closure_rms` is the space/time RMS of the learned closure
along the predicted trajectory, whose reference value is zero.

Every case for every seed must satisfy:

| Metric | Acceptance bound |
| --- | ---: |
| Space/time relative L2 | <= 0.02 |
| Terminal relative L2 | <= 0.02 |
| Closure RMS | <= 0.10 |
| Maximum assembled step residual norm | <= 1e-10 |

The 2% bounds are a declared engineering accuracy target for this smooth,
normalized representative problem. The independent refinement study measures
the discretization behavior beneath this target. The absolute closure bound
adds a separate check on the learned term; a small state error alone does not
identify an arbitrary closure. No threshold may be relaxed after inspecting
held-out results. Failed seeds stay in the record. Changes to a training
budget may use training loss only and require a new recorded protocol.

Revision 3 replaces insufficient fixed-step gradient descent with training-only
BFGS. Both the freshly recomputed training loss (<=1e-9) and full adjoint
gradient norm (<=1e-7) must pass. The maximum accepted iteration budget is 200,
with at most 20 backtracks per iteration. The original failed diagnostic and
all original assessment cases remain; the fourth case was declared before
BFGS training. These four manufactured inputs do not establish general closure
identifiability.

## Independent operator gate

`operator_assessment()` uses a separate gate and does not train a network.

* On a uniform P1 grid the sine mode has generalized eigenvalue
  `lambda_h = 6 (1-cos(pi*h)) / (h^2 (2+cos(pi*h)))`.
  For closure `beta*y`, the exact scalar theta recurrence has amplification
  `(1-(1-theta)*dt*(lambda_h-beta))/(1+theta*dt*(lambda_h-beta))`.
  Both zero and nonzero beta are checked at theta 0, 0.35, 0.5 and 1.
  The maximum absolute trajectory discrepancy must be <= 1e-10.
* Time refinement with 8, 16 and 32 steps compares with the exact
  semidiscrete exponential, separating time and spatial errors. Both observed
  Crank--Nicolson orders must be >= 1.8 and backward-Euler orders >= 0.9.
* Spatial refinement with 8, 16 and 32 elements uses the stationary sine
  solution and requires both integrated spatial L2 orders >= 1.8.
* The complete parameter gradient of a small nonlinear network is compared
  with central finite differences. Relative vector-norm disagreement must be
  <= 1e-5, with a nondegenerate reference gradient. Directional first-order
  Taylor remainders must have successive orders >= 1.8.
* Fixed network parameters and fixed space/time grids are used for quadrature
  orders 3, 5 and 7. The deployed order 5 must agree with order 7 within
  relative state error 1e-7 and relative gradient error 1e-6. The coarse-order
  sensitivity remains explicit in the report.

The numerical operator evidence is distinct from checkpoint reload equality
and from learned-model accuracy. All reports reject nonfinite data and record
the executable source, evaluator, protocol and checkpoint identities. Native
assessment requires the declared training mesh/budget and original training
observations. It cannot accept a two-update smoke checkpoint as scientific
evidence.

## Scope

The manuscript explicitly separates data fitting from identifiability on
page 92. One smooth trajectory does not determine a general function of
`(x,t,y)`. Passing these manufactured cases supports finite-dimensional
solver/gradient correctness and prediction in these specified conditions.
It does not establish global closure identification, arbitrary nonlinear
stability, robustness to noisy or sparse data, or downstream control
optimality. Those questions need further experiments, observations and
appropriate regularization.

The scientific status stays pending until all predeclared seeds, independent
cases, operator checks and identity checks have completed and been recorded.
