# December 5 selective integration, December 6 edition

The accepted fusion 1.1.0.dev1 is the base. Incoming algorithms retain their licenses/provenance. The 18 method registry now plans 69 seed cases. None has been formally trained on this new merged source; the incoming 69 verification records keep their own identities.

## Optimizers

- State ADMM: unchanged neural `models.py`, L-BFGS with strong-Wolfe line search. Original beta 1,20 outer steps,40 inner iterations and width 16 remain the registered defaults. Solver-independent stopping, best/last selection and semantic reload improvements are included. No damped Gauss-Newton, jacrev/SVD optimizer or its tuned budget is used.
- Temporal FEM-NN: full BFGS with Armijo, separately declared training-loss and full-gradient stopping conditions. This optimizer is distinct from Gauss-Newton.
- Strong operator: declared Adam epochs plus full-batch L-BFGS refinement calls, with validation-residual selection. Calls, actual internal iterations and function evaluations are different counters.
- Interface controls: Adam warmup plus the remaining nominal L-BFGS cap; actual work is recorded truthfully.

## Retained guarantees

Cancellation-safe normalized VI residual, complete journals/final-objective replay, historical three-value physics objective, optional VarMiON defaults/guards, original obstacle/tau supplement and all Ch3 diagnostics remain. Historical model/data/result identities and scientific thresholds are not relabeled or relaxed.

New scientific gates remain separate from artifact validity and completed budgets. Current-source reports bind the entire native case tree, not merely the hash-list file. Negative norm diagnostics, booleans masquerading as numerical errors and nonfinite signed energies are rejected. Signed physical energies may legitimately be negative.

The VI representative adds a justified hard-feasible square ansatz; original linear config bytes are retained in `chapters/ch02_vi/configs/representative_linear_v1.json`. Original mainline budgets/configurations remain unchanged. New scientific configs do not overwrite old default/tiny configs.

The original 45 leaf mappings are preserved. General gradient constraints, unrestricted geometry/mixed-boundary training, formal extension accuracy and outer nonconvex/global optimality remain separate limitations. Exact-feature structured examples remain teaching cases, not general architecture rankings.

Explicit matrix launchers are documented in `tools/README.md`; this merge does not execute them. Existing successful or unsuccessful formal results remain at their original locations.
