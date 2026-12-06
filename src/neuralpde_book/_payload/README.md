> Publication candidate, December 6, 2026: the current source has 18 extension variants and 69 planned method/seed cases. Formal extension training remains pending. State ADMM retains L-BFGS; damped Gauss-Newton and its optimizer-specific results are excluded. See [MERGE_SCOPE.json](MERGE_SCOPE.json).

# NeuralPDE-Opt book companion workspace: 1.1.0rc1

This README travels with the numerical payload and the initialized workspace. The installed launcher creates this workspace from a complete verified source inventory. Historical models, data, results and optimizer states remain separate assets with their original source identities; this source distribution does not contain them or claim new formal training.

## Scope and reading paths

The current [Chapter 2](CH02_SCOPE.json), [Chapter 3](CH03_SCOPE.json), [Chapter 4](CH04_SCOPE.json) and [Chapter 5](CH05_SCOPE.json) maps retain all 45 leaf sections (14, 12, 10 and 9) of the supplied 128-page manuscript, SHA256 `2c29ac1fc2b3329b843f697f06bb7a419c16a4a974d6b33704c12e407964d9cb`. [FUSION_SCOPE.json](FUSION_SCOPE.json) records additions at 15 of those sections and states their scientific boundaries. The inherited [book_scope.json](book_scope.json) and five Chapter 1/6 rows retain their historical manuscript provenance.

| Chapter | Added representative source | Boundary |
|---|---|---|
| 2 | RAR, gPINN, WAN, obstacle/L1 VI, XPINN, multiscale/mixed and observation examples | Restricted 1D examples; general gradient-constrained VIs remain absent. Exact-feature examples do not establish architecture rankings. |
| 3 | Optional weak residual, VarMiON boundary-load channels, strong-residual coordinate DeepONet | Default historical objective and inference paths are preserved. Old all-Dirichlet bases and weights are not mixed-boundary trained models. |
| 4 | Temporal P1 theta/Newton hybrid with discrete adjoint | Fixed-discretization, derivative and time-order checks do not establish formal temporal training accuracy. |
| 5 | Sparse control, state ADMM, distributed/interface control, obstacle control/S2-FOBA | Independent references and algorithm checks remain separate from formal multi-seed accuracy and outer optimality. |

The [extension registry](book_extensions.py) contains 18 variants and 69 method/seed cases. These are registered plans, with current-source formal multi-seed scientific acceptance pending. Software/artifact verification, actual optimizer counts, nominal L-BFGS budgets and scientific accuracy are recorded separately. Short optimizer fixtures used for software validation do not become formal results.

Start with the [Chapter 2](docs/CH02_READING.md), [Chapter 3](docs/CH03_READING.md), [Chapter 4](docs/CH04_READING.md) and [Chapter 5](docs/CH05_READING.md) reading routes. Historical `_ZH` filenames remain for stable links; the guide text is English. Historical absence statements in versioned retained-core records do not override the supplementary map.

## Initialize and inspect

Install the supplied `neuralpde-book` package or wheel in a Python environment, then choose a new workspace destination:

```sh
neuralpde-book init /absolute/path/new-workspace
neuralpde-book extension-plan --workspace /absolute/path/new-workspace
neuralpde-book status --workspace /absolute/path/new-workspace
```

These three commands start no training. `init` refuses an existing destination, expands the complete numerical sources/configurations/data generators and verifies the immutable source inventory. After initialization, the installed command uses the chosen workspace rather than an upstream checkout or a fixed server path. Paths in this README resolve from the initialized workspace root as well as this payload directory.

Python >=3.11 is required; Python 3.12 is recommended. PyTorch, NumPy, SciPy, Matplotlib and threadpoolctl are external dependencies. The package's optional `test` extra supplies pytest. Use Linux or WSL2 for whole-book numerical execution because retained Chapter 3 paths use POSIX `fcntl` locks. Native Windows installation/launcher checks are a separate support boundary. Applicable modules support CPU; full retained formal configurations also require CUDA. CUDA acceptance requires actual CUDA execution, with skips reported separately. Clean-OS and offline dependency installation remain separate validation tasks.

Run regression and small-budget checks before any planned formal study. `check` and `smoke` may execute their declared disposable optimizer fixtures. `train`, `pipeline`, `extension-train` and the Chapter 2 `obstacle` command are explicit training entry points. Installation, initialization and inspection do not launch them. Further method development uses train/validation data; exposed historical tests do not guide selection or tuning.

The official numerical regression command is:

```sh
neuralpde-book check --workspace /absolute/path/new-workspace
```

It runs the registered mixed unittest/pytest suites and writes verification receipts/logs. The repository's top-level package/launcher tests are a separate layer. Do not replace the registered numerical runner with recursive test discovery from an arbitrary directory.

For a first small CPU lifecycle, use `neuralpde-book demo --output /absolute/path/fresh-demo`. It explicitly trains, saves, reloads and checks a tiny one-dimensional Poisson example, without requiring an initialized workspace or historical assets. The output must be fresh and outside the installed payload and any initialized book workspace. Demo checks do not establish formal book accuracy. Use the public release's supported dependency baseline; its archival environment record is retained provenance, not the recommended new installation.

## Retained results, budgets and recovery

The historical mainline contains 156 training configurations and 8 FEM solves. Its accepted Chapter 2 supplement has six obstacle models and three tau follow-ups, including retained failed and continued stages. These records keep their original identities and counts and are not relabeled as current-source runs or inserted into the 69-case extension plan. Public historical assets, where available, retain their own archive manifests; see the [historical release list](https://github.com/yuehangrui/NeuralPDE-Opt/releases).

The accepted [obstacle Prox-PINN formulation and recovery guide](experiments/ch02_obstacle_v1/README.md), [scope](OBSTACLE_SCOPE.json) and [experiment overview](docs/CH02_EXPERIMENTS.md) remain available. The public Chapter 2 `obstacle` command is distinct from Chapter 5's `extension-id obstacle` control experiment. Its default [fresh configuration](experiments/ch02_obstacle_v1/full_5000.json) retains Adam 5000 and total nominal L-BFGS 5000. Original configured budgets and scientific thresholds are unchanged; nominal L-BFGS budget is reported separately from actual updates and objective evaluations.

Exact historical recovery and scientific re-auditing require the original frozen runtime, driver, configuration, data and optimizer states. [Checkpoint compatibility](CHECKPOINT_COMPATIBILITY.json) is finite and binds known checkpoint bytes to reviewed inference identities; it does not authorize exact continuation under another source version. Failed and interrupted artifacts remain preserved. The new journal validators reject invalid losses and recompute the final-model training objective without rewriting progress counters or treating cached metrics as evidence.

New Chapter 5 heldout generation uses the explicitly frozen stream. Historical data used a different default despite the old declaration. Keep those original data identities and reported scores separate. Chapter 2 retains its final iterate and uses independent quadrature/FEM validation; Chapters 3-5 freeze selection before generating any newly declared final tests.

## Retained Chapter 3 diagnostics and optional methods

```sh
neuralpde-book ch03-diagnostics --workspace /absolute/path/retained-assets \
  --output /absolute/path/new-external-diagnostics
```

The [retained diagnostics protocol](docs/CH03_ADDITIONS.md) uses fixed validation inputs, preserves model selection and writes into a fresh directory outside source and retained assets. It starts no training and keeps any exposed-test appendix separate. Optional stages cover evidence, physical checks, HINTS traces, resolution and costs; missing full historical offline timings do not become measured amortization results.

The [scientific options guide](docs/CH03_SCIENTIFIC_OPTIONS.md) describes the optional lumped L2-dual weak residual and separate natural-boundary load channels. A zero residual weight retains the original loss expression and history keys. Omitting VarMiON's optional channel retains its historical forward arithmetic and state-dict keys. General lifting, mixed-boundary training and broader PDE/geometry coverage remain separate work.

## Source identities, reports and licenses

[PAYLOAD_MANIFEST.json](PAYLOAD_MANIFEST.json) records the current immutable payload; initialized workspaces bind it through `WORKSPACE.json`. Historical `PORT_MANIFEST.json` records preserve provenance, while new numerical runs record their runtime source identity. [SOURCE_CHANGES.json](SOURCE_CHANGES.json) and [SOURCE_ORIGINS.json](SOURCE_ORIGINS.json) describe the integration and retained origins. Historical provenance is not rewritten as new training evidence.

New stage receipts bind the current payload hash. Old unpinned receipts remain historical records. Report transactions preserve interrupted evidence, validate source/result/data/report bytes, reuse a sealed report only for unchanged inputs and require explicit revisions for changed inputs. Mainline completion with missing or scientifically unaccepted extensions remains `legacy_complete_extensions_pending`; aggregate acceptance requires both extension verification and frozen scientific targets.

Ported components retain their licenses and notices; see the [third-party provenance notice](third_party/ch03_upstream/NOTICE.md). This distribution is not uniformly relicensed or claimed to be entirely original. Representative implementations, completed budgets and passing software checks do not establish uniform accuracy, strict optimality or general architecture-family rankings.
