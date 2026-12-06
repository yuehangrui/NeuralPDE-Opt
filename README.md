# NeuralPDE-Opt

Companion code for *Neural Networks for PDE Approximation and Optimization*, covering Chapters 2-5. This release candidate, **1.1.0rc1**, provides numerical implementations, reproducible experiment protocols and independent checks.

Start with a small CPU example before planning a formal experiment. The repository contains data generators, but does not include training datasets or trained model weights.

## Quick start

Use **Linux or WSL2** for whole-book numerical execution. Native Windows supports installation and the portable launcher; several retained Chapter 3 workflows use POSIX file locks. Full retained configurations also require a compatible CUDA environment. See the [platform and dependency notes](docs/quickstart.md#platforms-and-dependencies).

For the public CPU baseline, run from the repository root in an activated
Python environment:

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements-supported.txt -c requirements-test.txt '.[test]'
neuralpde-book --version
neuralpde-book demo --output ../neuralpde-demo
```

The demo explicitly performs tiny CPU training, saves its model, reloads it and checks the result. Use a fresh output path. It demonstrates the software lifecycle; it is not a formal accuracy study.

To inspect the book experiment plan without training:

```sh
neuralpde-book init ../neuralpde-workspace
neuralpde-book extension-plan --workspace ../neuralpde-workspace
neuralpde-book status --workspace ../neuralpde-workspace
```

`init`, `extension-plan` and `status` start no training. Initialization refuses an existing destination and verifies the complete source inventory. Follow the [quick start](docs/quickstart.md) for regression commands and expected outputs.

## What is implemented?

| Chapter | Main topics | Scope |
|---|---|---|
| 2 | PINN, Deep Ritz, finite-test VPINN, obstacle Prox-PINN; adaptive, gradient-enhanced, adversarial and structured examples | Core Poisson and obstacle studies plus separately identified representative extensions |
| 3 | DeepONet, FNO, GNO, Transformer, POD, physics-informed operators, VarMiON and HINTS | Declared reaction-to-solution and residual-correction tasks, with separate physical objectives and diagnostics |
| 4 | Smooth PDE control, neural optimality systems, operator methods, FEM-NN and temporal hybrid models | Fixed example families, independent references and discrete-adjoint checks |
| 5 | Control/state constraints, sparse control, splitting and interface/obstacle control | Distinct constrained problems with separate references, stopping rules and acceptance criteria |

The [book-code map](docs/book-code-map.md) links the current manuscript's 45 leaf sections to their source maps and explains the remaining limitations. A source implementation, a passing software check and a scientifically accepted training result are different deliverables.

The extension registry contains **18 variants and 69 method/seed cases**. These are planned experiments for the current source. This release has no newly completed formal extension training. Retained historical results and incoming author results keep their own source identities; neither certifies the new source. State ADMM retains **L-BFGS with strong-Wolfe line search**. Damped Gauss-Newton is excluded; temporal full BFGS with Armijo is a separate algorithm.

## Read and run

- [Quick start](docs/quickstart.md): installation, a tiny CPU run and official test entry points.
- [Architecture](docs/architecture.md): launcher, numerical payload, chapter boundaries and runtime files.
- [Book-code map](docs/book-code-map.md): chapter reading routes, current mappings and scientific boundaries.
- [Reproducibility](docs/reproducibility.md): identities, data splits, checkpoints, budgets and acceptance.
- [Results and downloads](docs/results-and-downloads.md): historical assets and how to identify compatible evidence.
- [Contributing](CONTRIBUTING.md): development checks and changes that require new evidence.
- [Changelog](CHANGELOG.md): release scope and the retained numerical boundary.

## Dependencies and attribution

Python 3.11 or newer is required; Python 3.12 is recommended. PyTorch, NumPy, SciPy, Matplotlib, threadpoolctl and pytest remain external dependencies. [requirements-supported.txt](requirements-supported.txt) defines the public baseline. [requirements-tested.txt](requirements-tested.txt) records the archival PyTorch 2.5.1 scientific environment; it is not the recommended public installer. CUDA builds must match the actual GPU and driver. No legacy checkout or upstream repository is needed to run the supplied implementation.

Original project contributions use the [project license](LICENSE). Ported components retain their own licenses and attribution; read [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the [detailed component notice](src/neuralpde_book/_payload/third_party/ch03_upstream/NOTICE.md) before redistribution. Historical `_ZH` guide filenames are retained for stable references; the guide text and new public navigation are English.
