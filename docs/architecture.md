# Architecture and reading order

The package separates the installed launcher from complete numerical source and from generated runtime assets. The nested payload is intentional: an installed distribution can create a self-contained, hash-verified experiment workspace without borrowing a legacy checkout.

```text
repository/
  pyproject.toml                 package metadata and CLI registration
  README.md                     public starting point
  docs/                         public reading and execution guides
  examples/                     small, explicit examples
  tests/                        package and launcher tests
  src/neuralpde_book/
    cli.py                      public command parser
    workspace.py                initialization, verification and dispatch
    _payload/                   complete numerical workspace template
      src/                      retained Chapter 2/3 numerical libraries
      chapters/                 chapter workflows and representative extensions
      experiments/              focused Chapter 2/3 experiment families
      configs/                  retained experiment configurations
      docs/                     detailed mathematical reading guides
      tests/                    cross-cutting numerical regression tests
      third_party/              upstream sources, licenses and provenance
      book_driver.py            retained whole-book lifecycle
      book_extensions.py        independent extension registry and lifecycle
      book_checks.py            registered numerical test suites
      PAYLOAD_MANIFEST.json     immutable source inventory
```

After `neuralpde-book init NEW_DIRECTORY`, the contents of `_payload/` become the workspace root. Generated datasets, results, logs, verification receipts and development fixtures live in declared runtime directories. They are not written into the installed package.

## Three layers to read

1. **Mathematical implementation:** a problem, discretization/model and objective. Start from the relevant chapter guide, then read these files together; a historical variable name alone does not define its physical meaning.
2. **Experiment workflow:** configuration, data generation, training, selection, checkpoint reload and independent evaluation. These stages may use different files and have different acceptance conditions.
3. **Delivery orchestration:** the public CLI, source identity, stage receipts and aggregate reports. This layer checks what ran and which artifacts belong together; it does not change the underlying mathematical accuracy criterion.

The [book-code map](book-code-map.md) provides the preferred route through each chapter. Some sibling directories record successive adaptations or separate scientific tasks. Their names do not imply that they can be merged or their checkpoints exchanged.

## Chapter boundaries

| Area | Principal locations | Boundary |
|---|---|---|
| Chapter 2 core | `_payload/src/neuralpde_ch02`, `_payload/chapters/ch02` | Poisson PINN/Ritz/VPINN and classical references |
| Chapter 2 obstacle supplement | `_payload/experiments/ch02_obstacle_v1`, obstacle modules in `neuralpde_ch02` | Accepted lower-obstacle Prox-PINN, separate from new VI representatives |
| Chapter 2 extensions | `_payload/chapters/ch02_*` | Adaptive, gPINN, WAN, VI and structured representative tasks |
| Chapter 3 core | `_payload/src/neuralpde_opt/chapter3`, `_payload/chapters/ch03` | Reaction-to-solution operators and the unified retained workflow |
| Chapter 3 focused studies | `_payload/experiments/ch03_*` | POD, physics, VarMiON, HINTS, diagnostics and strong-residual learning |
| Chapter 4 | `_payload/chapters/ch04*` | Static control, operator adaptations, nonlinear depth and separate temporal FEM-NN |
| Chapter 5 | `_payload/chapters/ch05*` | Control/state constraints and separate sparse, interface and obstacle-control tasks |

The temporal full-BFGS/Armijo optimizer and state-ADMM L-BFGS inner solver belong to different workflows. Damped Gauss-Newton is not included.

## Public commands and direct modules

Use `neuralpde-book` for initialization and registered lifecycles. The launcher verifies the chosen workspace, sets its import paths and dispatches numerical commands in that workspace. Running from an arbitrary working directory with an unrelated `PYTHONPATH` is not equivalent.

Detailed chapter guides also show direct module commands. Run those from an initialized workspace and follow the guide's import-path instructions. Numerical modules stored as payload data are not advertised as a single installed import API. For the public small example, use `neuralpde-book demo`.

## Tests and maintained identities

Top-level `tests/` checks the package/launcher. The numerical runner registers suites across payload `tests/`, `chapters/` and `experiments/`; it handles retained unittest cases and pytest functions explicitly. See [Contributing](../CONTRIBUTING.md) before adding a new test.

Moving numerical files, consolidating helpers or changing serialization can alter source identities even when a formula appears unchanged. Such refactoring requires a separate compatibility and regression plan. The current public layout preserves tested numerical paths and presents clearer navigation around them.
