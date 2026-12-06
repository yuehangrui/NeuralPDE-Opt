# Contributing

Changes should improve the book-to-code correspondence while preserving clear mathematical definitions and reproducible evidence. Read the [architecture](docs/architecture.md), [book-code map](docs/book-code-map.md) and [reproducibility guide](docs/reproducibility.md) first.

## Development workflow

Use a development checkout for edits and a fresh initialized workspace for experiment execution. Never edit or overwrite frozen historical datasets, checkpoints, results or prior failure records. Keep new outputs outside source and use a distinct path for every experiment.

Install the test extra and run package tests from the repository root:

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements-supported.txt -c requirements-test.txt '.[test]'
python -B scripts/run_launcher_tests.py
```

On Linux/WSL2, run numerical regression from a newly initialized workspace using `neuralpde-book check --workspace WORKSPACE`. The numerical runner supplies the required import paths and registers unittest and pytest selections explicitly. Do not replace it with arbitrary recursive discovery when reporting whole-book coverage. CUDA checks require actual CUDA execution.

## Tests and numerical changes

- Add a test where it can check an independent property, negative case or mathematical oracle. Repeating an implementation expression is not an independent verification.
- Payload tests live in several retained directories. Register new cases in `_payload/book_checks.py` and verify the suite inventory; a new test file is not automatically part of official acceptance.
- Keep package/launcher tests in top-level `tests/`. Check the tiny public demo separately from formal training.
- Preserve shape, dtype, finite-value and identity guards. Cover meaningful failure paths as well as valid inputs.
- Run checks relevant to the changed layer. Broader numerical changes require the applicable registered suites, independent references and compatibility/replay evidence.

Changes to payload files invalidate their previous inventory and source identity. The release process must refresh the manifest and current profile, then validate the new package. Do not bypass identity failures or reuse an old passing receipt to certify changed source.

## Scientific protocols

State equations, norms, split definitions, selection rules, budgets, seeds and acceptance thresholds explicitly. Develop with train/validation data. Do not tune against an exposed test, lower a failed criterion or relabel nominal iterations as actual optimizer work.

Use state `y`, control `u` and physical adjoint `p` consistently with the current manuscript. Explain retained serialized aliases rather than changing checkpoint keys casually. Distinguish physical adjoints, scaled adjoints and optimization multipliers.

The state-ADMM neural inner optimizer remains L-BFGS with strong-Wolfe line search. Damped Gauss-Newton is excluded. Temporal full BFGS with Armijo belongs to its separate declared workflow.

Refactoring numerical paths or common checkpoint/I/O helpers requires a separate compatibility plan. Preserve original source attribution and component licenses. Avoid combining model changes, protocol changes and result relabeling into one opaque revision.

## Review information

Describe the concrete problem, resulting behavior, book/formula mapping, validation performed and remaining limits. Identify which source/data/results changed. Include actual command outcomes and preserve failed attempts when they explain the evidence. Large formal training should be a separately planned action, not a side effect of installation, import or test collection.
