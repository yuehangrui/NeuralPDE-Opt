> Fusion 1.1.0.dev2: the December 5 improvements below are merged with the accepted fusion guards. New-source formal training/scientific acceptance is pending; incoming historical results retain their original source identity and are not this revision's experiments. Original accepted obstacle/tau assets remain separate.

# Chapter 2: structured neural PDE fields

This standalone example solves

\[
-((1+x)u')'=f,\qquad x\in(0,1),\qquad u(0)=u(1)=0.
\]

It compares four trainable float64 neural field formulations on the same
manufactured problem. The smooth base field is
`x(1-x)(1+0.4x) + 0.18 sin(2 pi x)`; the multiscale field adds
`0.08 sin(12 pi x)`. Manufactured values are confined to the observation
generator and independent evaluation. Physics training receives only `f`
and boundary values. Data training receives its fixed 16-point training split;
the remaining 12 labels are used only to report the held-out diagnostic.

The XPINN has separate left and right fields and penalizes state, oriented
`+x` conormal, and strong-residual jumps at a configurable moving interface.
Multiscale mode uses prescribed Fourier bands through the sixth spatial cycle.
Mixed mode learns `u` and the physical flux `p = -(1+x)u'`, minimizing both
first-order equations. The `data` mode supports deterministic clean and
Gaussian-noisy observation splits. Each field uses independent trainable
Fourier/polynomial feature weights and a small bounded tanh correction network;
XPINN branch parameters are never shared.

Run commands on the numerical server from the payload directory (the directory
containing `chapters/` and `src/`). Results must be placed outside source code.

```sh
export PYTHONPATH="$PWD:$PWD/src"
python -B -m chapters.ch02_structured.cli train \
  --config chapters/ch02_structured/configs/representative.json \
  --mode xpinn --seed 0 --device cpu --output results/ch02_structured/xpinn_seed0
python -B -m chapters.ch02_structured.cli evaluate \
  --output results/ch02_structured/xpinn_seed0 --device cpu --require-scientific
```

Repeat training for each of `xpinn`, `multiscale`, `mixed`, and `data`, with
seeds 0, 1, and 2. For an explicit clean observation run, pass
`--mode data --observation-mode clean`; noisy mode is the default and its
absolute noise standard deviation is configurable with `--noise-sigma`.
Evaluation reloads the saved weights, recomputes diagnostics on an independent
grid with at least 1,025 points, solves a centered-face finite-volume reference,
and writes `scientific_pass`, per-condition `gates`, `mode`, and `seed` to
`metrics.json`. `--require-scientific` exits with status 2 if any frozen gate
fails; it never changes weights or selects a model.

Every run stores `config.json`, `model.pt`, `checkpoint.pt`, `history.json`,
and `metrics.json`. The checkpoint records configuration, model, and source
SHA-256 identities. A fresh evaluation rejects modified configuration, code,
model weights, or incomplete artifacts. Outputs are immutable: choose a new
directory for each seed or configuration.

The predefined scientific gates are frozen in `completion-20261201/research/structured.md`.
Tiny configurations check execution and artifact handling only; they are not
scientific acceptance runs.

The 2026-12-05 revision uses `scipy.integrate.trapezoid` for physical state/flux
integrals. This supports both the declared NumPy 1.24 and NumPy 2.x range;
NumPy 2.4 removed the previously used `np.trapz` spelling. The scientific error
thresholds are unchanged.

`optimizer_progress` now distinguishes actual Adam updates, the requested
L-BFGS cap, PyTorch internal `n_iter`, closure evaluations, and interior/interface/
observation-point work. An L-BFGS tolerance exit is allowed here and is reported,
not padded to the cap. The historical `lbfgs_steps` result field remains a budget
alias; `lbfgs_actual_iterations` is the actual internal count. Adam history loss
is explicitly pre-update, and L-BFGS history loss is after its optimizer call.
Checkpoint metadata binds the complete history byte identity and checked work
ledger, in addition to source/configuration/portable weights. Cached metrics
never replace a fresh fixed-field evaluation. These hashes detect inconsistent
or damaged artifacts; they are not signatures proving who produced a run.

```sh
python -B -m unittest discover -s chapters/ch02_structured/tests -p 'test_*.py' -v
```

The merged loader additionally validates the complete canonical training journal and recomputes the final post-update training objective. The common optimizer work ledger is cross-checked against that canonical record; it does not replace it. Adam rows are pre-update, the L-BFGS row is post-call, and an explicit final post-update row binds the saved weights.
