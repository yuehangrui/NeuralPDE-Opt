# Chapter 2 Poisson accuracy protocol, declared 2026-12-05

This protocol is fixed before the confirmation runs with seeds 3, 4 and 5.
It applies separately to gPINN, its vanilla PINN control, the fixed sampling arm
and the accumulating RAR arm. All existing artifact and scientific gates remain.
Small contract-test budgets may fail accuracy. No ratio of RAR to fixed error is
an acceptance criterion. No reference value selects a checkpoint or training point.

The supplied book, printed pages 13–14 and 16–20 (physical pages 19–20 and 22–26),
requires physical quadrature/importance weights, independent residual checks,
and residual stability: equations (2.14), (2.16), (2.20), and (2.33).
The target here is `-u''=pi^2 sin(pi x)`, `u(0)=0`, `u(1)=1`, with
`u=x+sin(pi x)`. For a hard-boundary prediction, `e=v-u` belongs to H1_0.
Integration by parts and Poincare give

```
||e'|| <= ||r||/pi,       ||e|| <= ||r||/pi^2,    r=-v''-f.
||u||^2 = 5/6+2/pi,      ||u'||^2 = 1+pi^2/2,   ||f||^2=pi^4/2.
```

Consequently a 1% relative physical residual is sufficient for both declared
1% relative state/gradient targets for this problem. The book gives the norm
relationship; **1% is our prospective engineering accuracy target**, not a
threshold stated in the book. Boundary error must be at most 1e-12.

Evaluation uses 256- and 512-point Gauss-Legendre integration, with actual
coordinate separation from every training and candidate point checked at 1e-14.
The largest absolute difference between the two relative state, gradient and
residual metrics must be at most 1e-5 (0.1% of the accuracy target). Failure of
separation or refinement is reported as failure, never silently repaired by
selecting a grid based on an outcome.

An independent tridiagonal finite-difference solver uses only prescribed forcing
and Dirichlet data on 128, 256 and 512 cells. Its observed error order must lie
in [1.9,2.1]; its finest relative reference error must be at most 5e-6, and the
prediction must agree with that finest numerical solution within 1%. These are
grid-refinement checks, not a claim to implement the multigrid algorithm.
The 5e-6 reference target is consistent with the central-difference sin mode's
known second-order dispersion error at h=1/512, and is 0.05% of the 1% target.

Physical outward flux is also measured directly. With `p=-u'`, the values
`p*n` at the two ends are `[1+pi, pi-1]`, whose sum is `integral(f)=2*pi`.
These flux and conservation diagnostics do not supply training labels.

The JSON profile freezes every threshold and the confirmation seeds. Its hash is
reported with each evaluation and included in source identities. The result is
`accuracy={profile, metrics, criteria, passed}`, with all criteria required.
Finite-value, coordinate-independence, and refinement checks fail closed.

Training settings are the already supplied representative profiles: gPINN
32x3, 64 training Gauss nodes, gamma=0.1, Adam 2000 at 0.001; RAR/fixed 32x3,
64 initial points, five stages of Adam 500 plus 50 actual L-BFGS iterations,
and RAR four pools of 1025 candidates with 16 permanent additions per pool.
Changing those settings after seeing confirmation outcomes creates a new
exploration profile and requires a new reserved confirmation set.
