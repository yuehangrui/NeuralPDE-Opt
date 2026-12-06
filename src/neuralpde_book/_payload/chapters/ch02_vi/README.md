> Fusion 1.1.0.dev2: the December 5 improvements below are merged with the accepted fusion guards. New-source formal training/scientific acceptance is pending; incoming historical results retain their original source identity and are not this revision's experiments. Original accepted obstacle/tau assets remain separate.

# Chapter 2.5: representative elliptic VI solvers

This module adds actual neural training for two one-dimensional manufactured
variational inequalities. It is separate from the 18 frozen Chapter 2 Poisson
runs. It implements pointwise proximal residuals of sufficiently regular strong
inclusions; it does not implement the general Hilbert-metric prox of (2.52), the
regularized-gap minimax method, or gradient-dependent auxiliary-variable VIs.

The common reference is

```
Omega = (0,1), g(0) = g(1) = 0.09
y*(x) = max(abs(x-0.5)-0.2, 0)^2
contact / dead-core region = [0.3,0.7]
```

- Obstacle: `psi=0`, `f=-2`, `lambda=-y''-f >= 0`, `y*lambda=0`.
- L1: `R(y)=alpha*integral |y|`, `alpha=2`, `f=0`. Other nonnegative alpha
  values adjust the manufactured source, so they are different PDE data.

The original (`ansatz=linear`) field is
`0.09+4*x*(1-x)*N_theta(2*x-1)`. The revised representative profile
**feasible-representative-v2** explicitly sets `ansatz=nonnegative_square` and
trains `y_theta=(sqrt(0.09)+4*x*(1-x)*N_theta(2*x-1))^2`. It is nonnegative
throughout training, not clipped or projected only during evaluation. Both
ansatzes retain the same smooth MLP, parameters, physical quadrature and budget.
The original configuration is retained as `configs/representative_linear_v1.json`;
`RunConfig` still defaults to the linear ansatz for compatibility.

For the obstacle, nonnegativity is precisely the primal constraint. For the L1
energy `E(v)=integral(.5*|v'|^2-f*v+alpha*|v|)`, truncation `v -> max(v,0)`
preserves the positive boundary values and, on `{v<0}`, removes the nonnegative
density `.5*|v'|^2-(f+alpha)*v` whenever `f>=-alpha`. Thus truncation cannot
increase energy and its unique minimizer is nonnegative. Here
`f=(alpha-2)*1_outside`, so `alpha>=1` suffices. The square ansatz is explicitly
refused for L1 `alpha<1`, where that certificate no longer applies; the linear
ansatz remains available. No claim of nonnegativity is made for general L1 data.
Neither the ansatz nor the optimizer uses contact geometry or reference labels.

Training reads forcing, boundary and VI parameters, without reference-solution
labels. Adam and optional
L-BFGS minimize the physical quadrature of `|r_tau/tau|^2`. The final iterate is
saved; evaluation does not select a preferred iterate. Obstacle feasibility is
still measured independently. The linear ansatz only enforces the boundary,
whereas the square ansatz enforces the zero lower obstacle by construction.

Run these commands on the numerical server from the payload directory containing
`book_driver.py`, `chapters/` and `src/`. Each output must be new or empty.

```sh
export PYTHONPATH="$PWD:$PWD/src"

# Small CPU path check, not an accuracy experiment.
python -B -m chapters.ch02_vi.cli train --config chapters/ch02_vi/configs/tiny.json --kind obstacle --device cpu --output results/ch02_vi/tiny_cpu_obstacle
python -B -m chapters.ch02_vi.cli train --config chapters/ch02_vi/configs/tiny.json --kind l1 --device cpu --output results/ch02_vi/tiny_cpu_l1

# Small CUDA path check, including independent CPU reload at the end.
python -B -m chapters.ch02_vi.cli train --config chapters/ch02_vi/configs/tiny.json --kind obstacle --device cuda --output results/ch02_vi/tiny_gpu_obstacle
python -B -m chapters.ch02_vi.cli train --config chapters/ch02_vi/configs/tiny.json --kind l1 --device cuda --output results/ch02_vi/tiny_gpu_l1

# Explicit portable reload and fresh fixed-network evaluation.
python -B -m chapters.ch02_vi.cli evaluate --output results/ch02_vi/tiny_gpu_obstacle --device cpu
python -B -m chapters.ch02_vi.cli evaluate --output results/ch02_vi/tiny_gpu_obstacle --device cuda
```

`configs/representative.json` proposes width 32, depth 3, 2,000 Adam updates and
500 nominal L-BFGS iterations, with 128 train intervals and order-6 quadrature.
Its independent evaluation uses 257 intervals/order 8 and a second 515-interval,
order-10 integration. Use both VI kinds and seeds 0, 1, 2 for a representative
study; these are proposed budgets, not claims that they have run or reached an
accuracy target. A reproduced original linear seed-0 run had L2 relative error
0.05387057 (above the unchanged 0.05 gate), with negative contact-region values.
Its training and refined objective integrals agreed closely; merely increasing
quadrature or counting a larger nominal optimizer budget would not fix this
feasibility/optimization defect. The v2 profile addresses the trial constraint,
not an evaluation threshold. All seeds and both kinds still require independent
final verification; no outcome is guaranteed by this architectural change.

```sh
python -B -m chapters.ch02_vi.cli train --config chapters/ch02_vi/configs/representative.json --kind obstacle --seed 0 --device cuda --output results/ch02_vi/representative_obstacle_seed0
python -B -m chapters.ch02_vi.cli train --config chapters/ch02_vi/configs/representative.json --kind l1 --seed 0 --device cuda --output results/ch02_vi/representative_l1_seed0
```

Each run saves `config.json`, `history.json`, `checkpoint.pt`, portable CPU
`model.pt`, and independently recomputed `metrics.json`. The checkpoint binds
configuration, actual solver/shared-dependency source hashes and the serialized
portable model. Reload rejects changed configuration, unknown source identity,
changed portable weights, checkpoint disagreement and incomplete budgets. Source
hashes use relative paths, so copying a complete run alongside the identical
source version does not require the original absolute directory.

Intermediate optimizer states are preserved for inspection, but there is no
exact-resumption command in this representative module. Existing result folders
are refused rather than silently skipped or overwritten. Change the output path
for a new experiment. Final evaluation always reloads the saved weights on CPU;
the `evaluate` command can additionally evaluate that fixed network on CUDA.

Reported diagnostics include L2 and gradient-seminorm error, boundary mismatch,
scaled proximal residual, energy gap/growth slack, obstacle primal/dual violations
and complementarity. Independent refinement and half/double tau checks keep the
weights fixed. An energy growth inequality replaces the Poisson equality: a
feasible VI trial can have a strictly positive
`energy_gap - 0.5*h1_semi_error^2`. A low loss or completed iteration budget alone
is not an accuracy or feasibility certificate.

L-BFGS may stop within a block. Both its nominal budget and actual internal
iterations/objective calls are recorded. Training wall time includes logging and
checkpoint I/O and excludes the final independent evaluation. Do not infer an
equal-hardware speedup from this record.

Run the mathematical and end-to-end regression tests on the server:

```sh
python -B -m unittest discover -s chapters/ch02_vi/tests -p 'test_*.py' -v
python -B -m unittest discover -s chapters/ch02/tests -p 'test_audit_contract.py' -v
```

Tiny runs verify execution and persistence only. Before reporting a scientific
result, independently inspect error, constraint, complementarity, refinement and
tau diagnostics. Non-symmetric operators, two-dimensional VIs, gradient-dependent
terms, contact-geometry convergence and complete paper reproductions remain
separate extensions.

The merged objective retains cancellation-safe normalized proximal residuals for small tau. Complete optimizer/history validation and independent final training-objective replay remain required for both linear and nonnegative-square representations.
