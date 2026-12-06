# Reproducibility and acceptance

The source, mathematical protocol, generated data, selected model and evaluation evidence have separate identities. A valid checkpoint or a completed optimization budget does not by itself establish scientific accuracy.

## Source and workspace identities

The packaged [PAYLOAD_MANIFEST.json](../src/neuralpde_book/_payload/PAYLOAD_MANIFEST.json) inventories numerical payload files. Initialization verifies that inventory and copies the payload into a fresh workspace. `WORKSPACE.json` binds that workspace to its payload manifest. Current execution also checks the applicable source profile.

The public wrapper version and the payload identity answer different questions. Use the complete release/source provenance when comparing runs. A historical source label or an old receipt does not certify newly edited code.

Keep development changes in a checkout. Within an experiment workspace, preserve numerical source and configurations after a run begins. Use a new output path for a new experiment; do not overwrite a successful, failed or interrupted run to simplify the record.

## Data and model selection

Develop and select using train/validation data. Statistics, normalizations and learned bases use training data where declared. Freeze selection before generating a newly declared final test. An already exposed historical test is not a new unseen test and must not become a tuning set.

Data identities include generation settings, split/sample identifiers and relevant file hashes. In particular, the new Chapter 5 heldout stream differs from the historical default; their results must remain distinct. Different forcing channels, sensors, bases and output spaces also prevent an unqualified architecture-family ranking.

## Budgets and recovery

Read the selected native configuration and protocol before training. Epochs, optimizer calls, accepted updates, internal L-BFGS iterations and objective evaluations are different counters. Nominal budgets must not be relabeled as actual work.

The accepted fresh Chapter 2 obstacle configuration retains Adam 5000 and total nominal L-BFGS 5000. Its failed and continued earlier stages remain historical evidence. State ADMM retains the original L-BFGS strong-Wolfe neural inner solver and original registered budget. The temporal scientific profile uses full BFGS with Armijo and separate loss/gradient stopping gates. Damped Gauss-Newton is excluded.

Recovery support is module-specific. Some retained trainers support checked optimizer/RNG continuation; other extensions support inference reload only. State-ADMM checkpoints explicitly do not provide exact optimizer/outer-loop resume. A restarted or warm-started run must not be described as exact continuation unless its native recovery protocol supports and verifies it.

The finite [checkpoint compatibility map](../src/neuralpde_book/_payload/CHECKPOINT_COMPATIBILITY.json) binds reviewed historical bytes and inference identities. It does not authorize arbitrary cross-version continuation.

## Supported runtime snapshot

[requirements-supported.txt](../requirements-supported.txt) fixes the public
scientific baseline, and [requirements-test.txt](../requirements-test.txt) fixes
the separately patched test runner. The measured Linux x86_64/Python 3.12 CPU
dependency closure is recorded in
[constraints-supported-cpu-linux-py312.txt](../constraints-supported-cpu-linux-py312.txt).
Use that constraint file with `requirements-supported-cpu.txt` to reproduce the
measured CPU runtime. Its local `torch==2.15.0+cpu` build comes from the official
CPU index. This platform-specific record does not establish a matching CUDA
runtime or a different operating system's numerical acceptance.

The archival `requirements-tested.txt` remains unchanged for identifying past
experiments. Upgrading dependencies requires fresh numerical and reload checks;
an old passing receipt does not transfer automatically to a new environment.

## Four kinds of evidence

| Evidence | Establishes | Does not establish |
|---|---|---|
| Package/install checks | The distribution and public interfaces work in the tested environment | Every numerical workflow or clean-OS/offline installation |
| Numerical/software regression | Registered formulas, guards, state transitions and disposable fixtures behave as checked | Formal multi-seed training accuracy |
| Artifact/reload verification | Required files, identities, histories and independently recomputed outputs agree | A passed scientific error/convergence target |
| Scientific acceptance | The declared measured criteria pass for the identified run and reference protocol | General PDE coverage, a convergence theorem or global nonconvex optimality |

`neuralpde-book check --workspace WORKSPACE` is the official numerical regression entry point. Its runner records mixed-framework execution counts and optimized-mode repeats separately. CUDA acceptance requires actual CUDA execution; installation on Windows is a separate claim from Linux whole-book execution.

`extension-verify` distinguishes artifact validity from scientific targets. A scientifically failed run remains a recorded failure even when reload succeeds. Aggregate reports preserve the distinction between completed retained mainline work and pending extensions.

## Planning a formal study

1. Install the identified release and initialize a new workspace.
2. Read the current chapter map, native README, configuration and scientific protocol.
3. Run the applicable regression and declared preparation/smoke gates. Record device and dependencies.
4. Inspect `extension-plan` or the retained chapter inventory. Keep configured seeds, budgets and thresholds fixed.
5. Launch training explicitly. Preserve journals, best/last checkpoints and failed/interrupted attempts according to the native protocol.
6. Freeze selection, perform the declared final evaluation and independently reload/audit the artifacts.
7. Report source/data identities, actual work, error norms, feasibility/stationarity criteria and remaining failures together.

The full `pipeline` command launches the retained training lifecycle after its gates. It is intentionally distinct from installation, initialization, inspection and the tiny CPU demo.

## Historical and current results

The retained mainline has 156 training configurations and eight FEM solves. The accepted obstacle supplement has six final models and three tau follow-ups, with its earlier attempts preserved. These are historical counts, not completed current-source extension cases.

The current 18-variant, 69-case extension registry remains a plan. Incoming author-side verification and earlier integration regression evidence keep their original source identities. Consult [Results and downloads](results-and-downloads.md) before reusing any asset or comparing a published metric.
