# 1D obstacle control and S2-FOBA

Representative implementation of the current book §5.4, (5.47), (5.50)–(5.57).
On `(0,1)`, the lower problem has zero boundary values and obstacle zero,
`f=3 sin(2*pi*x)`, `yd=.05 sin(pi*x)`, `sigma=.01`, and control bounds `[-2,2]`.
The independent FD lower reference has both contact and noncontact nodes.

The state `x*(1-x)*N_y(x)^2` and clamped control are actual trainable tanh
coordinate networks. Admissibility alone does not establish lower equilibrium.
The implementation preserves the Moreau difference, uses a state-parameter
tracker, and evaluates the control gradient at the updated state and tracker.
The state and control gradient groups use independent random streams.
Stage 2 trains only lower energy and preserves the learned control bitwise.

From an initialized numerical payload, explicitly run:

```bash
python -m chapters.ch05_obstacle.cli train --output development/obstacle-demo --steps 500 --refine-steps 200 --device cpu
python -m chapters.ch05_obstacle.cli verify --output development/obstacle-demo
```

Each output must be new. Stage 1/2 checkpoints and metrics are separate, with
configuration, source identities, random-generator states, and a parameter
tracker retained. The loader supports inference/verification, not an exact
resume promise. Training does not consume a classical solution or exact labels.

The `ch05-obstacle-s2foba-v2` run manifest binds the exact nine-file artifact set:
`config.json`, `history.json`, `metrics.json`, both stage checkpoints, and all four
stage/grid NPZ exports. Loading either stage first checks the complete safe
filename set, regular-file presence, and every SHA256, including the other stage.
Missing, changed, unexpected, or unsafe artifact members are rejected. The old
v1 schema lacks this complete binding and is rejected with a clear schema error;
use a fresh output for a new run. Historical outputs are never migrated or rewritten.
CLI `verify` checks artifact integrity and replay consistency. Its successful
result does not assert scientific accuracy or training convergence.

Evaluation fixes the learned control and independently solves its lower
obstacle QP. It reports lower-state error, FD energy gap, AD strong VI residual,
complementarity, upper objectives on raw/recovered states, and contact mismatch
at three tolerances on two grids. The reference is a lower-level equilibrium,
not a globally optimal upper-level control. A nonconvex outer optimal-control
reference and a full formal multi-seed replication are not claimed.

The fixed positive step sizes are an explicit demonstration budget. Neither
the weak-convexity/prox uniqueness assumptions nor whole-network convergence
are certified. A short run proves execution and checkpoint integrity only;
scientific accuracy must be read from the independently generated metrics.
The nonsymmetric residual extension and generic geometry are outside this
representative implementation.


## Work accounting and semantic replay

The second-stage `refine_steps` is the requested L-BFGS iteration cap, not a
promise that every iteration is executed. Checkpoint and manifest separately
bind actual internal iterations, closure calls and native function evaluations.
Verification recomputes all metrics and array exports for both stages on both
grids, checks exact array shapes/dtypes, checks lower-energy descent on the
fixed reference quadrature, and requires bitwise unchanged control between
stages. Original output directories and accepted history remain untouched.
New-source formal scientific acceptance is separate from this software merge.
