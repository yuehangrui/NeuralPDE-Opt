> Fusion 1.1.0.dev2: the December 5 improvements below are merged with the accepted fusion guards. New-source formal training/scientific acceptance is pending; incoming historical results retain their original source identity and are not this revision's experiments. Original accepted obstacle/tau assets remain separate.

# Chapter 2 §2.3.2: fixed-grid gradient-enhanced PINN

This standalone representative adds the spatial derivative of the strong PDE
residual to the existing one-dimensional hard-Dirichlet Poisson PINN objective:

\[
J_{\mathrm{gPINN}}(y_\theta) = \int_0^1 r_\theta(x)^2\,dx
  + \gamma_g\int_0^1 \left|\frac{d r_\theta}{dx}(x)\right|^2\,dx,
\qquad r_\theta=-y_\theta''-f.
\]

Both terms use the same fixed Gauss-Legendre collocation rule. The source is
evaluated on graph-bearing coordinates, so its coordinate derivative is part
of `dr/dx`. Setting `gamma_g=0` returns the existing vanilla PINN residual loss
exactly. The hard-boundary coordinate model enforces Dirichlet data by
construction; no separate boundary penalty is added.

The experiment is intentionally separate from
[`ch02_adaptive`](../ch02_adaptive/README.md). RAR changes the collocation set
using a candidate-pool residual selector. This gPINN keeps its collocation
rule fixed and changes the objective by differentiating the residual. It has
no candidate pool, point selection, refinement rounds, or RAR artifact fields.

Run a tiny lifecycle check from an initialized workspace on Linux or WSL2, at the
root that contains `chapters/`, `src/`, and `book_driver.py`:

```sh
export PYTHONPATH="$PWD:$PWD/src"
python -B -m unittest chapters.ch02_gpinn.tests.test_gpinn -v
python -B -m chapters.ch02_gpinn.cli train \
  --config chapters/ch02_gpinn/configs/tiny.json \
  --output results/ch02_gpinn/tiny
python -B -m chapters.ch02_gpinn.cli verify --output results/ch02_gpinn/tiny
```

For a same-seed, same-grid baseline comparison, train from the same
representative configuration once as gPINN and once as PINN (gamma is zero for
PINN):

```sh
python -B -m chapters.ch02_gpinn.cli train \
  --config chapters/ch02_gpinn/configs/representative.json --seed 0 \
  --method gpinn --gamma-g 0.1 --output results/ch02_gpinn/gpinn-seed-0
python -B -m chapters.ch02_gpinn.cli train \
  --config chapters/ch02_gpinn/configs/representative.json --seed 0 \
  --method pinn --gamma-g 0 --output results/ch02_gpinn/pinn-seed-0
```

Both arms use the same coordinate model, fixed quadrature order, seed,
initialization rule, Adam schedule, and independent higher-order evaluation.
Their objective cost differs because gPINN requires an additional coordinate
derivative. Compare the per-run relative L2/H1-seminorm error, strong-residual
norm, residual-gradient norm, actual configured step count, and wall time;
these quantities do not imply universal gPINN superiority.

Each run stores `config.json`, `model.pt`, `checkpoint.pt`, `history.json`,
`collocation.json`, `metrics.json`, and `artifact_identity.json`. Reload and
verification check the source/configuration/artifact digests, exact fixed
quadrature record, saved model, and independently recomputed metrics. The
manufactured state is used only for final evaluation.

The objective, deterministic tiny lifecycle, exact-identity contracts,
artifact checks, and scope are implemented. Server test execution and
representative numerical acceptance are **pending**; no accuracy or speed
claim is made until that evidence exists.
# Prospective accuracy assessment (2026-12-05)

`ACCURACY_PROTOCOL.md` and `accuracy_profile.json` declare the fixed
`ch02-poisson-accuracy-v1` protocol before confirmation on seeds 3, 4 and 5.
Every native evaluation now includes `accuracy={profile, metrics, criteria,
passed}`. It compares independent physical quadrature at orders 256 and 512,
an independent finite-difference solution on three grids, and the analytic
Poisson stability bounds. Relative state, H1-seminorm and strong residual must
each meet 1%; coordinate overlap, insufficient refinement, or nonfinite values
fail closed. The actual training/validation coordinate distance is checked,
including the shared midpoint of two odd Gauss rules.

`evaluate` and `verify` return exit code 2 when accuracy fails, while a successful
`train` returns 0 after writing complete artifacts. A short training run may be
valid and still fail accuracy. No relative advantage over vanilla PINN is
asserted. The pure-standard-library `accuracy.assess_accuracy(metrics)` function
recomputes every criterion for status tools without importing a numerical runtime.

