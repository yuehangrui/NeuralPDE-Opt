> Integration scope (2026-12-06): the scientific configuration and acceptance protocol are ported source. This new fusion has not run formal multi-seed training. Author-side December 5 results keep their original source identity and are not acceptance evidence for this source. Disposable regression fixtures are separate from formal experiments.

# Chapter 3.4.1: strong-form physics-informed operator

This standalone representative implements the input-distribution objective in
book Eq. (3.38) for one explicit PDE family:

```text
-epsilon * Delta y(x,y) + c(x,y) y(x,y) = 1  in (0,1)^2
y(x,y) = 0                                  on the boundary
```

The implementation is separate from `ch03_physics_v1`, whose FNO is trained
with a discrete P1 energy. It is also separate from the data-only and hybrid
objectives. The loss here contains a discrete strong bulk residual and an
explicit Dirichlet trace residual; no reference solution or label is used for
training (`data_weight=0` is enforced by the frozen protocol).

## Operator and continuous input family

`model.py` implements a compact coordinate DeepONet. A branch MLP encodes the
four parameters of the reaction field; a trunk MLP encodes query coordinates;
their latent product gives the solution value at each grid point. A hard
lifting factor `16*x*(1-x)*y*(1-y)` enforces homogeneous Dirichlet values on
every supported grid.

The continuous reaction coefficient is

```text
c(x,y) = 1.25 + (0.25/4) * sum_{k=1}^4 alpha_k cos(pi*m_k*x) cos(pi*n_k*y),
alpha_k independently uniform on [-1,1],
(m_k,n_k) in {(1,0),(0,1),(1,1),(2,1)}.
```

Thus `1 <= c(x,y) <= 1.5`. `sample_pde_inputs(batch_size, n, seed,
start_index=...)` samples coefficient vectors independently of `n`, then
evaluates the same continuous fields on the requested grid. Reusing the same
seed and index range at `n=32`, `64`, or `128` gives identical coefficient
vectors and sample IDs. These are actual resolution changes of the same heldout
PDE inputs, rather than unrelated nodewise-random coefficient fields.

## Residuals and quadrature

`strong_residuals` uses the five-point central-difference Laplacian on interior
nodes and returns `(-epsilon*Delta_h y + c*y - 1, y-g)` separately. The objective
approximates the squared norms with frozen unit-square quadrature:

* Bulk: nearest-interior-node Voronoi rectangles partition the full unit
  square. Interior-node strips adjacent to a boundary receive width `1.5h`
  in one dimension, and the other interior cells receive width `h`; tensor
  product weights sum to one.
* Boundary: each unique boundary node has weight `h`. At a corner this is the
  combined contribution from its two adjoining edges, each with trapezoid
  endpoint weight `h/2`; the weights sum to the physical perimeter, `4`.
* The outer mean is over PDE input samples and approximates the expectation in
  Eq. (3.38). `boundary_weight` multiplies the physical boundary integral; it
  does not hide a perimeter normalization.

The optional data term remains available in `strong_objective` for analytical
contract checks, but this workflow has no supervised target and rejects any
nonzero configured `data_weight`.

## Train, evaluate, and verify

Run commands from the payload root so the namespace package is importable.
Each training seed needs a new output directory:

```bash
python -m pytest -p no:cacheprovider -q experiments/ch03_strong_operator/test_strong_operator.py

python -m experiments.ch03_strong_operator.cli train \
  --config experiments/ch03_strong_operator/config_tiny.json \
  --seed 0 --device cpu --output ../strong-operator-runs/tiny-seed-0
python -m experiments.ch03_strong_operator.cli evaluate \
  --run ../strong-operator-runs/tiny-seed-0 --device cpu
python -m experiments.ch03_strong_operator.cli verify \
  --run ../strong-operator-runs/tiny-seed-0 --device cpu
```

The tiny configuration is only a lifecycle smoke. The frozen representative
configuration trains seeds `0,1,2` on 64 intervals, selects by a disjoint
validation seed, and evaluates a distinct heldout seed on 32, 64, and 128
intervals. For CUDA acceptance, repeat each command with `--device cuda` in a
fresh run directory. Evaluation reports bulk, boundary, data, and total terms
for every grid and retains the heldout IDs and parameter-vector hash. The same
heldout IDs are required at all resolutions.

Each run stores the source identity, canonical configuration identity,
checkpoint SHA256, training history, environment, and a completion certificate
binding the manifest. `evaluate` reloads the selected checkpoint. `verify`
checks all artifacts against the manifest, checks the current source identity,
then recomputes and compares the independent evaluation. These local hashes
detect accidental mismatch or staleness; they are not a cryptographic
signature against an actor who can rewrite every file. Final server evidence
must separately bind the source-tree hash and archived logs. A successful
`identity_verified` result means only that the run and evaluation identities
are consistent. The original representative and tiny profiles leave numerical
acceptance pending; the new scientific profile below computes a separate verdict.

## Independent scientific profile (December 5, 2026)

`scientific_config.json` declares 800 Adam epochs followed by 60 full-batch
L-BFGS calls (at most 20 internal iterations per call). Both stages minimize
the same Eq. (3.38) residual, with no reference labels. Selection uses only
the disjoint validation input population's physics loss. The history records
the stage, actual optimizer calls, cumulative closure evaluations and selected
validation record. `best_epoch` is the chronological record index across both
stages, while `epochs_completed` counts Adam epochs only.

`scientific_protocol.json` defines project targets, not tolerances stated in
the book: maximum per-input relative L2 error 2%, discrete energy error 5%,
and population residual RMS 5%. It also limits the reference's own refinement
error and linear-system residual. There is no claim of a uniform bound over
all coefficients outside the finite heldout sample.

Scientific evaluation uses 32 unseen coefficient fields on 65 and 129
intervals. These interior nodes are disjoint from the 64-interval training
grid. An independent NumPy/SciPy Kronecker-sum solve on each grid and its
two-times refinement supplies the references. Tests check this solver against
continuous variable-coefficient manufactured data and a separate sine-series
solution. The frozen neural weights are evaluated in float64 to avoid measuring
float32 cancellation from the second differences. No weights change during
assessment or verification.

```bash
python -m experiments.ch03_strong_operator.cli train \
  --config experiments/ch03_strong_operator/scientific_config.json \
  --seed 0 --device cuda --output results/strong-scientific-seed0
python -m experiments.ch03_strong_operator.cli evaluate \
  --run results/strong-scientific-seed0 --device cuda
python -m experiments.ch03_strong_operator.cli verify \
  --run results/strong-scientific-seed0 --device cuda
```

Use a new output directory for every run. Scientific failure remains a failed
verdict even when training and checkpoint reload succeed. Native `evaluate`
and `verify` return exit code 2 for a measured scientific failure and retain
the JSON report; successful scientific evaluation returns 0.

## Literature and scope

The objective follows the book's Eq. (3.38) and its description of PDE-input
sampling and spatial quadrature (Section 3.4.1). The DeepONet branch/trunk
factorization follows the architecture described in [Lu et al., DeepONet
(2019)](https://arxiv.org/abs/1910.03193). The physics-informed operator
objective is consistent with the family of approaches introduced by [Li et
al., PINO (2021)](https://arxiv.org/abs/2111.03794); public implementations
such as [PINO for heat conduction](https://github.com/henriklind246/PINO-heat-conduction)
and the [TensorPILS repository](https://github.com/camlab-ethz/TensorPils)
provide examples of keeping operator predictions, PDE residual terms, and
boundary losses explicit. They informed design choices only. This directory
contains independently written code; it does not vendor or copy those
repositories, checkpoints, or datasets.

The representative is limited to a smooth four-parameter positive reaction
family, fixed source `f=1`, homogeneous Dirichlet data, a uniform square grid,
and the stated finite-difference strong residual. It does not cover Neumann or
irregular boundaries, variable diffusion, general input-function families,
continuous trace certification, all 57 Chapter 3 runs, or a proof of convergence.
The scientific profile adds the explicit accuracy thresholds above for this
finite test population. The original short configuration remains a lifecycle
check. Its finite loss or identity verification alone is not an accuracy claim.
