# One-dimensional interface-control representative

This independent module implements the interface-control extension of (5.32)
in §5.3.2, printed pp. 110--111 (unnumbered control paragraph). Equation (5.45)
defines the feature phi, not a control law. In the bulk, the control is removed from
the right-hand side: `-beta*y'' = f`.  At the interface, the controlled flux
jump is `[beta*y'] = g1 + u`.  With the book's adjoint sign convention, the
reduced gradient is `alpha*u - p(xi)`, so the scalar control is
`u = clip(p(xi)/alpha, lower, upper)`.

The interface is one point in one dimension.  This representative therefore
uses the zero-dimensional Hausdorff measure of that point as one, and the
interface control is a scalar.  It does not claim to implement a distributed
trace field on a higher-dimensional interface.

The state and adjoint are independent two-sided Tanh networks.  Hard lifting
enforces the external state values, state value jump, external zero adjoint
traces, and a shared adjoint value at the interface.  The learned shared
adjoint trace determines the projected control.  Training minimizes only
one-sided bulk KKT residuals and the controlled state/adjoint flux jumps.
Manufactured `f` and `y_d` define the problem data; the analytic state and
adjoint are used only to construct those data and for independent evaluation,
not as neural labels.

The independent piecewise-quadratic reference is assembled from fixed
curvatures, external traces, value/flux jumps, and the projection relation.
Tests check those constraints directly before comparing the trained network
with the reference.  Training creates a new output directory and stores the
checkpoint, report, and hash manifest.  The frozen `config.json` is part of the
source identity recorded in checkpoints and reports, so changing evaluation
grids or acceptance thresholds invalidates older runs.  Reload checks code and
configuration identity plus artifact hashes; `verify` recomputes independent
diagnostics.  The checkpoint supports inference reload only, not optimizer/RNG
resume.

Run from an initialized workspace on Linux or WSL2:

```bash
OMP_NUM_THREADS=2 PYTHONPATH=src:. python -B -m chapters.ch05_interface_control.cli train --seed 0 --device cpu --output development/interface-control-seed-0
OMP_NUM_THREADS=2 PYTHONPATH=src:. python -B -m chapters.ch05_interface_control.cli evaluate --device cpu --output development/interface-control-seed-0
OMP_NUM_THREADS=2 PYTHONPATH=src:. python -B -m chapters.ch05_interface_control.cli verify --output development/interface-control-seed-0
PYTHONPATH=src:. python -B -m unittest chapters.ch05_interface_control.tests.test_interface_control -v
```

For acceptance, first verify the analytic reference and checkpoint lifecycle,
then train seeds 0, 1, and 2 using the frozen configuration in
[`config.json`](config.json).  The `evaluate` action reads its configured grids
and emits one diagnostic record for each of 257 and 513 offset points per side.
Record each bulk residual, controlled state-flux
jump, adjoint-flux jump, boundary/value trace, state/adjoint/control L2 error,
and box variational-inequality violation.  Accuracy thresholds in the config
are predeclared for this representative and must not be changed after results
are observed.  A tiny run verifies code flow only; it is not scientific
acceptance, a convergence theorem, or a claim of general interface geometry.

The server regression test also checks that the config digest is stored in both
the report and checkpoint, that verification rejects a changed config
identity, and that CLI evaluation produces both configured grids.

The implementation follows the manuscript formulas directly.  No external
implementation code, model weights, or data are copied into this module.


The December 6 integration makes this separation explicit in executable code:
`problem.desired_state` supplies fixed manufactured problem data for training,
while independent state/adjoint reference solutions remain assessment-only.
The loss does not import the assessment oracle. Verification recomputes its
accuracy flag from configured gates and rejects malformed numerical records.
