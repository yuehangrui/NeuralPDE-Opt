# Chapter 2.4.2: interval weak adversarial network

This is an independent, float64 CPU implementation of the chapter's 1D
manufactured Poisson example, `-u'' = pi^2 sin(pi*x)` on `(0,1)` with endpoint
values 0 and 1. The solution trial is the package's existing hard-lift tanh
coordinate MLP. The homogeneous test is a trainable Gaussian RBF expansion,
multiplied by `4*x*(1-x)`. Both its centers and widths move during ascent.

At each hidden RBF configuration, the code solves the finite-dimensional linear
head response using an SVD of the weighted derivative matrix. The resulting
Rayleigh quotient is the exact best response in the numerically resolved RBF
span; the SVD rank cutoff removes only directions below float64 resolution, not
a ridge penalty. A safeguarded envelope-gradient step ascends the nonlinear
test features and refreshes the head. The primal step applies line-searched
L-BFGS to the quotient after eliminating the linear head. The hidden RBF stays
fixed during this primal step. Its update history records both stage values and
their signed changes.

Training integrates only the weak PDE residual, the known forcing and the
boundary-compatible network forms. It never queries exact solution or flux
labels. Independent evaluation compares the fixed trained field with the
manufactured solution, computes an energy-orthonormal sine-probe dual norm,
solves a separate second-order finite-difference problem using only the forcing
and boundary data, and measures the trained adversarial quotient on independent
quadrature rules. Those evaluation results never select or update either field.

The profile contract tests are in `tests/test_wan.py`. Run them from an
initialized workspace on Linux or WSL2, in the directory containing
`chapters/`, `src/` and `book_driver.py`:

```sh
export PYTHONPATH="$PWD:$PWD/src"
python -B -m unittest discover -s chapters/ch02_wan/tests -p 'test_*.py' -v
```

Small lifecycle check (execution and persistence only):

```sh
python -B -m chapters.ch02_wan.cli train \
  --config chapters/ch02_wan/configs/tiny.json \
  --output results/ch02_wan/tiny_seed17
python -B -m chapters.ch02_wan.cli evaluate \
  --output results/ch02_wan/tiny_seed17
```

The proposed profile is `configs/representative.json`; its named scientific
checks are defined in `training.py:scientific_acceptance`. Run the
same representative configuration and budgets for seeds 17, 29 and 43, each to
a new output directory:

```sh
for seed in 17 29 43; do
  python -B -m chapters.ch02_wan.cli train \
    --config chapters/ch02_wan/configs/representative.json --seed "$seed" \
    --output "results/ch02_wan/representative_seed${seed}"
done
```

Each result contains both portable CPU state dictionaries, the complete
configuration and stage history, recomputed metrics, and provenance binding
the known source files and artifact bytes. Evaluation rejects a changed source,
configuration, history or model and independently recomputes the diagnostics.
The `scientific_pass` field applies each frozen threshold separately to that
seed; it is not an optimizer stopping rule or a cross-seed average. The exact
solution is also reported alongside the lift-alone L2 error scale `1/sqrt(2)`.

This interval demonstration does not claim to reproduce high-dimensional,
time-dependent or nonlinear WAN experiments. No architecture, examples or
pretrained weights from the authors' implementation are included.
