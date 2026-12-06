# Representative 1D interface control

This independent addition illustrates current book Sections 5.3.1--5.3.2,
equations (5.31)--(5.45), on `(0,1)` with an interface at `.5` and diffusion
`beta_minus=1`, `beta_plus=4`. It is a representative piecewise-constant
distributed-control problem, not a reproduction of general interface geometry,
variable diffusion, interface control, or published multidimensional experiments.

The fixed normal points from minus to plus (`n=+1`). Define `[v]=v_plus-v_minus`
and `[beta*d_n v]=beta_plus*v'_plus-beta_minus*v'_minus`. Both derivatives use
that same normal. State jumps are `g0=.3`, `g1=1.2`, both nonzero. Adjoint jumps
are zero. The bulk equations are `-beta*y''=u+f`, `-beta*p''=y-yd`, and
`u=clip(-p/alpha,-.15,.15)` with `alpha=.1`. Boundary state/adjoint values are zero.
The plus sign appropriate to **interface** control is not used for this
**distributed** control.

Two real Tanh networks learn the state and adjoint, and each is evaluated on both
sides. `soft` uses `(x,side)` inputs and penalizes boundary, value, and weighted
flux errors. `hard` uses exact lifting and the continuous feature
`phi_minus=.5-x`, `phi_plus=0`; it embeds external boundary and value jumps only.
Flux jumps remain in the loss. No polynomial or reference solution is inserted
into either neural head.

`reference.py` solves a separate four-by-four boundary/jump system for each
piecewise quadratic analytic field. It imports neither torch nor neural models.
Public `f/yd` manufacture a KKT-consistent bounded-control case with active and
inactive regions. The reference state, adjoint and control are used only for
evaluation; training minimizes one-sided PDE and interface residuals.

Run from the payload root on the numerical server:

```bash
PYTHONPATH=src:. python -B -m unittest discover -s tests -p 'test_ch05_interface_audit20261201.py' -v
PYTHONPATH=src:. python -B -m chapters.ch05_interface.cli train --formulation hard --steps 2 --output development/interface-hard-smoke
PYTHONPATH=src:. python -B -m chapters.ch05_interface.cli train --formulation soft --steps 2 --output development/interface-soft-smoke
PYTHONPATH=src:. python -B -m chapters.ch05_interface.cli evaluate --output development/interface-hard-smoke
```

Outputs must be fresh directories. Checkpoint and report checksums and numerical
source identity are checked on reload. Independent evaluation uses separate
offset quadrature and reports four bulk residuals, two boundary errors, two value
jump errors, two weighted flux errors, control feasibility and absolute L2 errors
against the analytic reference. `budget_completed` and `accuracy_targets_met`
are separate. Both networks must update hidden parameters as well as produce
nonzero gradients; the report records these checks separately. The accuracy
gates are bulk RMS below `.05`, boundary/value/flux
max errors below `.01`, and state/adjoint/control L2 errors below `.01`.
An executed two-step smoke proves the training/reload path only. Longer-run
accuracy and formal multi-seed training must be reported using actual server
results; no convergence or speedup claim follows from this tiny example.

For a longer server run, choose fresh outputs and limit tiny-network CPU thread
overhead through the environment rather than changing global PyTorch settings:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:. python -B -m chapters.ch05_interface.cli train --formulation hard --steps 3000 --output development/interface-hard-3000
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:. python -B -m chapters.ch05_interface.cli train --formulation soft --steps 3000 --output development/interface-soft-3000
```


## Training and verification profile after the December 6 integration

The native trainer uses at most `min(steps,1000)` Adam warmup updates followed
by one strong-Wolfe L-BFGS call with the remaining requested iteration cap.
Actual internal iterations and function evaluations are distinct; a normal
early return does not certify convergence or full iteration expenditure.
The report stores final training loss/gradient diagnostics, and the loader
recomputes them and the independent evaluation from saved weights. Complete
source maps and the inference-only checkpoint contract are enforced. These
new-source software checks do not import the incoming branch's numerical
acceptance as a result for this source; formal multi-seed accuracy is pending.
