# Chapter 3 scientific options added during integration

The development baseline remains the reviewed dev6 implementation. The changes
here add explicit scientific options while retaining its checkpoint recovery,
expected-case audits, scale-safe metrics and nested-grid reference checks.
Historical results keep their original source identities and acceptance status.

## Weak-residual objective

`experiments/ch03_physics_v1/physics.py` provides
`TorchP1.weak_residual_loss`. It measures the relative squared **lumped L2-dual**
norm of the interior weak residual. For the fixed source `f=1`, the assembled
load equals the lumped mass vector `m`, giving

```text
sum_i r_i**2/m_i / sum_i m_i**2/m_i.
```

This is a discrete lumped dual norm, not a certified continuous H^-1 norm.
The default supervised/energy objective is unchanged. Its historical call still
returns `(total, data, energy)`. To retrieve the extra diagnostic, call

```python
loss, data, energy, residual = objective(
    prediction, target, label_mask, local_matrix, kernel,
    physics_weight, label_count, total_count,
    residual_weight=1.0, return_residual=True,
)
```

The training case accepts an optional nonnegative `residual_weight` (default
zero). The trainer opts into the four-value diagnostic API explicitly. With
zero weight it uses the original total-loss expression and original history
keys; enabling the term adds `relative_weak_residual_objective`. Train/validation
selection and the reviewed initial/final checkpoint recovery stay in place.
The original declared formal inventory and budgets are unchanged; a new
residual experiment needs a separate declared run/output and scientific review.

## Separate VarMiON load channels

`VariationalMap.forward(c, z, z_q=None)` and
`UnstructuredMap.forward(c, z, z_q=None)` accept a separately encoded natural
boundary load. The existing keyword `z=` remains valid. `MatrixMap.forward`
accepts `boundary_loads=None` as its third argument. Omitting the optional
channel uses the original arithmetic and retains the same state-dict keys;
no new learned parameters or buffers were added. Optional channel tensors must
be finite, floating, and agree in shape, dtype and device.

`experiments/ch03_varmion_v1/load_channels.py` supplies independent P1 assembly
and projection helpers for a top Neumann edge with the other three edges
Dirichlet. The natural load is `q=epsilon*d_n y`, with positive sign in the
weak right-hand side. Both channels must use a basis satisfying the **same
mixed boundary conditions**. The historical all-Dirichlet basis has zero top
trace, so it cannot represent a nonzero top-boundary response. Its old weights
are not a mixed-boundary trained model. These additions are API/assembly
coverage; no new mixed-boundary accuracy acceptance is claimed.

## Strong-form operator representative

`experiments/ch03_strong_operator` is a separate coordinate DeepONet example
for the smooth four-parameter positive reaction family, fixed `f=1`, and `g=0`.
It evaluates the five-point strong residual with explicit bulk and boundary
quadrature, using the same continuous coefficient parameters at each grid.
Its default output is `trained_pending_science`; successful reload verification
is not numerical accuracy acceptance. The example has not been substituted for
the original operator data family or used to upgrade historical completion.

The model rejects nonfinite, integer and complex input fields before casting,
and checks the coefficient field against its continuous parameters. No general
source or boundary-input operator coverage is implied by this restricted example.

## Verification gates

The dedicated suites retain existing recovery tests and add loss/gradient
comparison against the original zero-weight formula, optional-channel state and
forward equality, independent P1 load/dual-norm checks, continuous manufactured
strong-residual convergence and small disposable lifecycle tests. Running the
latter tests performs only their named tiny fixtures; it is not a formal run.

CPU scientific execution and historical checkpoint reloads must be recorded by
the integration audit before delivery. Source-only syntax checks do not establish
scientific acceptance, successful recovery, or trained accuracy.
