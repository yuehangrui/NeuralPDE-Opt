# Quick start

This path first runs a tiny CPU example, then shows how to inspect and test an independent book workspace. It does not launch the whole-book training plan.

## Platforms and dependencies

- Use Linux or WSL2 for whole-book preparation, numerical regression and retained training. Chapter 3 uses POSIX `fcntl` locks; native Windows installation does not imply that every numerical workflow runs natively on Windows.
- Native Windows supports installation and launcher checks. Use the release's actual validation record for any additional demonstrated Windows execution.
- Python 3.11 or newer is required; Python 3.12 is recommended. Install a PyTorch build appropriate for your CPU/CUDA environment. The full retained formal configuration uses CUDA; a CPU-only run does not establish CUDA acceptance.
- [requirements-supported.txt](../requirements-supported.txt) defines the public baseline, currently PyTorch 2.15.0 with the stated scientific dependency constraints. [requirements-tested.txt](../requirements-tested.txt) is the archival PyTorch 2.5.1 environment record, not the recommended public installer. The package declares dependency ranges in [pyproject.toml](../pyproject.toml). Clean-OS and offline dependency installation are separate from the recorded validation.

## Install

From the repository root on Linux or WSL2:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements-supported.txt -c requirements-test.txt '.[test]'
neuralpde-book --version
neuralpde-book --help
```

On Windows, create the environment with the same first command and activate `.venv\Scripts\Activate.ps1` in PowerShell before installing. The explicit CPU index avoids selecting an unrelated CUDA build. If you need CUDA, choose a compatible PyTorch build for the actual GPU/driver; do not apply the archival environment or the default PyPI CUDA dependencies blindly.

## Run the CPU demo

Choose an output directory that does not exist. The demo does not require an initialized book workspace:

```sh
neuralpde-book demo --output ../neuralpde-demo
```

This command explicitly trains the retained one-dimensional Poisson PINN on the CPU with a small, fixed demo configuration: seed 0, float64, width 16, depth 2, Adam 200 and nominal L-BFGS 100. Those are demo budgets, not replacements for formal book settings. The output must be outside the installed numerical payload and any initialized book workspace.

The command saves the model, reloads it and checks independent quadrature errors and boundary values. The predefined demo criteria are relative L2 at most 5% and boundary error at most `1e-12`; they certify only this small example's stated checks. Repeating the run requires another fresh output path.

| Output | Purpose |
|---|---|
| `CONFIG.json` | Fixed demo configuration |
| `ENVIRONMENT.json` | Actual execution environment |
| `training/poisson1d_pinn_seed0/` | Model, checkpoint, metrics, history and native configuration |
| `RELOAD_AUDIT.json` | Independently reloaded model and quadrature checks |
| `predictions.csv` | Sampled fields for inspection |
| `DEMO_COMPLETE.json` | Demo completion receipt |

Read the printed summary and receipts. The demo demonstrates a training/persistence lifecycle; it does not replace a formal multi-seed study or establish an architecture ranking. No historical model or dataset download is required.

## Initialize and inspect a book workspace

```sh
neuralpde-book init ../neuralpde-workspace
neuralpde-book extension-plan --workspace ../neuralpde-workspace
neuralpde-book status --workspace ../neuralpde-workspace
```

These commands start no training. `init` copies the packaged numerical source into a new workspace, verifies every declared file and writes `WORKSPACE.json`. It refuses to overwrite an existing directory. `extension-plan` prints the registered configurations and seeds. A fresh workspace's status will show pending work; this is expected.

The source inventory is immutable within a reproducible workspace. Runtime outputs go into declared directories such as `data/`, `results/`, `logs/` and `verification/`. Edit a development checkout when changing source, rather than bypassing workspace identity checks.

## Run the official checks

There are two test layers:

| Layer | Run from | Command | What it checks |
|---|---|---|---|
| Package and launcher | Repository root, after installing the package | `python -B scripts/run_launcher_tests.py` | Installed interfaces, workspace rules and launcher behavior |
| Registered numerical regression | Linux/WSL2, using an initialized workspace | `neuralpde-book check --workspace ../neuralpde-workspace` | The declared mixed unittest/pytest suites, mathematical checks and disposable optimizer fixtures |

The numerical command writes its receipt under the workspace's `verification/` directory and retains logs. Inspect passed, failed, skipped and optimized-repeat counts separately. Actual CUDA execution is required for CUDA acceptance. Passing installation tests alone does not establish full numerical or scientific acceptance.

The official numerical runner supplies the required import paths and prevents accidental duplicate registration. A bare recursive `pytest` from an arbitrary directory is not a substitute for that runner. Do not count optimized-mode repeats as additional distinct scientific claims.

## Choose the next task

Read the [book-code map](book-code-map.md), select a chapter and inspect its frozen configuration before formal training. The [reproducibility guide](reproducibility.md) explains stage gates and recovery limits.

`prepare` generates Chapter 3 train/validation assets. `smoke` executes declared small training fixtures after preparation. `train`, `pipeline`, `extension-train` and the Chapter 2 `obstacle` command are training entry points. `pipeline` requests the full retained lifecycle; it is not a quick-start command.

The 18 extension variants and 69 method/seed cases remain a formal experiment plan. Use fresh output directories and keep demo, smoke, historical and formal results separate.
