> Fusion 1.1.0.dev2: the December 5 improvements below are merged with the accepted fusion guards. New-source formal training/scientific acceptance is pending; incoming historical results retain their original source identity and are not this revision's experiments. Original accepted obstacle/tau assets remain separate.

# Chapter 2 §2.3.2: residual-adaptive refinement

This is a small, independently written strong-form PINN experiment for the
book's one-dimensional Poisson problem. It implements a fixed-collocation
control and an accumulating top-residual RAR-style arm. The implementation
draws no code, model, or data from the cited repositories; the scientific
background and reuse record are in `completion-20261201/research/adaptive-sampling.md`.

Both arms use the same seeded hard-boundary coordinate MLP and the same
configured stage/optimizer budgets. After each RAR stage, the current network's
absolute strong residual is evaluated on a separate deterministic candidate
pool. Previously used coordinates are excluded; ties are resolved by ascending
coordinate. New points are appended permanently, and another training stage
uses the accumulated set. The fixed arm retains only its initial set. Exact
solution and derivative methods are called only after training for the final
independent diagnostics.

The per-arm API is `train(RunConfig, output)`, followed by independent
`evaluate_run(output)` or `verify(output)`. The `study` CLI builds both arms in
separate immutable directories for one seed and records paired metrics and
traceability checks. The representative protocol uses seeds 0, 1, and 2,
candidate pools of 1,025 points, four rounds of 16 additions, and independent
evaluation on 4,097 points. Its reporting gates check finite metrics, equal
optimizer budgets, complete duplicate-free point history, the configured
number of additions (or explicit pool exhaustion), independent evaluation,
and successful artifact reload. These gates do not assert that RAR beats the
fixed control or generalizes to other PDEs.

Each arm contains `config.json`, `model.pt`, `checkpoint.pt`, `history.json`,
`metrics.json`, `collocation.json`, and `artifact_identity.json`. The paired
study adds `study.json` and `study_identity.json`. Hashes bind the source,
configuration, candidate-selection history, neural weights, and reported
metrics; verification recomputes evaluation from the saved model.

Run from an initialized workspace on Linux or WSL2, with its root and `src/`
directory importable:

```sh
python -B -m unittest discover -s chapters/ch02_adaptive/tests -p 'test_*.py' -v
python -B -m chapters.ch02_adaptive.cli study \
  --config chapters/ch02_adaptive/configs/representative.json --seed 0 \
  --output results/ch02_adaptive/seed-0
python -B -m chapters.ch02_adaptive.cli study-verify \
  --output results/ch02_adaptive/seed-0 --device cpu
```

Repeat the `study` command for seeds 1 and 2, each with a new output path.
Tiny configurations are contract checks, not scientific accuracy runs.

The additional `ch02-poisson-accuracy-v1` profile is declared in
`../ch02_gpinn/ACCURACY_PROTOCOL.md` and `../ch02_gpinn/accuracy_profile.json`.
Each arm now reports `accuracy={profile, metrics, criteria, passed}` using a
separate 256/512-node physical quadrature and 128/256/512-cell finite-difference
reference, with predeclared 1% relative state, H1-seminorm and residual targets.
The confirmation seeds are 3, 4 and 5. Coordinate separation includes all
training and candidate points. Traceability alone does not establish accuracy.
The native `evaluate`, `verify` and `study-verify` commands return 2 on failed
accuracy, while `train` and `study` return 0 when artifact production succeeds.
Both arms must pass the same individual accuracy criteria; no RAR superiority
criterion has been added.

## Execution/integration clarification (2026-12-05)

The enriched training objective is the **unweighted empirical mean** on the
current collocation set. It changes that empirical measure and is not claimed
to be an unbiased importance-weighted estimator of the original continuous L2
residual. Book §2.3.2 requires importance weights if preservation of that same
continuous norm is intended. Independent reported L2/H1/residual integrals use a
physical composite trapezoidal rule with half-weight endpoints, and its points
are checked disjoint from training and candidate coordinates.

`fixed-internal-lbfgs-iterations-v2` disables tolerance-based early termination
(zero, not negative, tolerances), refills an interrupted L-BFGS call to its
remaining internal `n_iter` budget, and fails rather than padding a zero-progress
counter. The old single-call cap could terminate early (e.g. 2748 versus 2750
total internal iterations), breaking the frozen paired actual-step gate. That
gate remains unchanged. Each stage now records calls, actual internal iterations,
closure evaluations, whether each call changed parameters, and residual-point
work. Internal iterations are not asserted to be accepted weight updates.
Equal iterations do **not** imply equal FLOPs, residual-point work, closure
counts or wall time: RAR trains on progressively larger sets and also scores
candidate pools. The artifact layout remains v1; the explicit execution protocol
is versioned separately and checked on reload. Old runs are not relabelled.
