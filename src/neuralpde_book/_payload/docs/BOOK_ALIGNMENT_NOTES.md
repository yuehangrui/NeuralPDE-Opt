> Fusion edition 1.1.0.dev1: this is the retained dev6 alignment and repair record for the accepted core, not the complete current source scope. Historical absence statements and conclusions below describe that retained core. Additional representative implementations and their pending formal scientific acceptance are listed in [FUSION_SCOPE.json](../FUSION_SCOPE.json). Original training/data/result identities and the recorded dev6 repairs remain unchanged.

# Chapters 2-5: retained dev6 alignment and repair record

The authoritative manuscript is the November 30 revision, SHA256
`2c29ac1fc2b3329b843f697f06bb7a419c16a4a974d6b33704c12e407964d9cb`.
The four `CH02_SCOPE.json` through `CH05_SCOPE.json` files contain 14,12,10,9
current leaf sections. `book_report.compose_scope` preserves the five inherited
Chapter 1/6 entries with explicit historical provenance. No single manuscript
hash is assigned to that composite checklist.

## Confirmed repairs

- Chapter 2 independent obstacle audits now reuse the trainer's read-only
  journal/counter validator. Missing, empty, inconsistent or nonfinite training
  records and disagreement between portable/checkpoint weights are rejected.
  Training objectives, thresholds, optimizer updates and formal budgets are
  unchanged.
- Chapter 4 registry and inference bind every expected seed, method, role,
  stage, configuration and checkpoint hash. A genuine seed-zero file copied to
  a seed-one directory is not a seed-one result. Control metric inputs must have
  matching real finite `(batch,17)` shapes; accidental broadcasting is rejected.
- Chapter 5 delivery training checks the complete PDE configuration against
  dataset metadata before creating output or building a model. The reference
  projected-gradient solver checks the final allowed update before declaring
  failure. `iterations` retains its historical residual-check-count meaning;
  the additional `gradient_updates` field states the actual update count.
- Current formula pointers and symbol aliases are documented across all four
  chapters. Chapter 5 observation dual `q` corresponds to the historical
  `p_dual`; `q_scaled=p_physical/alpha` is a different variable. Historical
  checkpoint keys are retained.

Fixed-model inference compatibility is finite and explicit. Exact current
source checkpoints remain accepted directly; retained mismatches require a
known checkpoint hash, complete recorded identity and a verified current source
profile. This route does not authorize optimizer resumption or reinterpret an
old scientific audit as an audit of newly trained weights.

## Diagnostic additions and evidence boundary

The [Chapter 3 diagnostic protocol](CH03_ADDITIONS.md) consolidates existing
evidence, checks54 saved direct prediction sets, records fixed HINTS curves,
evaluates three frozen FNOs on three grids and measures explicitly scoped CPU
costs. Every new calculation uses declared validation inputs. Existing exposed
test scalar records remain a separate descriptive appendix. There is no model
selection, basis refitting, formal retraining or test-driven tuning.

Unit/regression, installed-wheel, retained-inference, corruption-probe and
preservation evidence belongs to the separate review delivery. A source package
does not itself claim those runtime checks have been rerun by its installer.
Original successful and unsuccessful stages remain unchanged in their original
workspaces. Historical training/audit source identities are preserved.

## Scope limits

The current code supplies representative book implementations, not every
branch mentioned in the manuscript. Chapter 2 implements lower-obstacle
Prox-PINN, not general gradient/L1 variational inequalities or WAN. Chapter 3
uses an expressly permitted P1 energy route and prescribed VarMiON basis/load
encoder; its resolution and modal probes are finite empirical diagnostics, not
continuum/OOD guarantees. Chapter 4 Fourier trunk features are not the
reconstruction-regularized encoder with input/state decoders in (4.21)-(4.23).
Online optimization of finite control coefficients is a declared specialization.
Chapter 5 deferred state-splitting ADMM, interface and obstacle-control methods
remain absent. The abandoned neural-initialization/CG branch is not restored.

Completing a historical budget does not establish strict optimality, uniform
accuracy or architecture-family rankings. Missing complete historical offline
timing prevents a measured full-cost amortization claim. New optional methods
or large formal retraining require separate scope decisions.
