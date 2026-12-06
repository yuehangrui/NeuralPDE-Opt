"""Independent sparse-reference acceptance for the Eq. (3.38) experiment.

The reference assembles a Kronecker-sum Dirichlet operator in NumPy/SciPy;
it never calls the training residual, quadrature, or coefficient evaluator.
The reference itself is checked against continuous manufactured solutions
and an independently truncated sine series in test_scientific.py.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def protocol():
    return json.loads((HERE / "scientific_protocol.json").read_text(encoding="utf-8"))


def protocol_sha256():
    return hashlib.sha256((HERE / "scientific_protocol.json").read_bytes()).hexdigest()


def _real_array(value, name):
    """Reject complex/non-numeric evidence before any real-valued cast."""
    import numpy as np
    array = np.asarray(value)
    if np.iscomplexobj(array) or not np.issubdtype(array.dtype, np.number):
        raise ValueError(name + " must contain real numeric values")
    return array.astype(np.float64, copy=False)


def coefficient_numpy(parameters, n):
    import numpy as np
    p = _real_array(parameters, "parameters")
    if p.shape != (4,) or not np.isfinite(p).all() or np.any(np.abs(p) > 1):
        raise ValueError("four finite coefficient parameters in [-1,1] are required")
    if type(n) is not int or n < 2:
        raise ValueError("reference grid must be an integer >=2")
    x, y = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
    return 1.25 + 0.0625*(p[0]*np.cos(np.pi*x) + p[1]*np.cos(np.pi*y)
                         + p[2]*np.cos(np.pi*x)*np.cos(np.pi*y)
                         + p[3]*np.cos(2*np.pi*x)*np.cos(np.pi*y))


def _matrix(coefficient, epsilon):
    import numpy as np
    from scipy.sparse import diags, eye, kron
    n = coefficient.shape[0] - 1
    d = diags((-np.ones(n-2), 2*np.ones(n-1), -np.ones(n-2)), (-1,0,1), shape=(n-1,n-1), format="csr")
    identity = eye(n-1, format="csr")
    return (epsilon*n*n*(kron(d,identity)+kron(identity,d))
            + diags(coefficient[1:-1,1:-1].ravel(), format="csr")).tocsr()


def solve_reference(coefficient, source, boundary, *, epsilon):
    """Solve a separately assembled positive-reaction Dirichlet FD system."""
    import numpy as np
    c, f, g = (_real_array(value, name) for name, value in
               (("coefficient", coefficient), ("source", source), ("boundary", boundary)))
    if (c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] < 3
            or f.shape != c.shape or g.shape != c.shape
            or not all(np.isfinite(v).all() for v in (c,f,g)) or np.any(c <= 0)
            or isinstance(epsilon,bool) or not math.isfinite(epsilon) or epsilon <= 0):
        raise ValueError("finite square fields, positive reaction and epsilon are required")
    from scipy.sparse.linalg import spsolve
    n = c.shape[0]-1
    matrix = _matrix(c,epsilon)
    rhs = f[1:-1,1:-1].copy()
    rhs[0,:] += epsilon*n*n*g[0,1:-1]
    rhs[-1,:] += epsilon*n*n*g[-1,1:-1]
    rhs[:,0] += epsilon*n*n*g[1:-1,0]
    rhs[:,-1] += epsilon*n*n*g[1:-1,-1]
    solution = g.copy()
    interior = spsolve(matrix,rhs.ravel())
    if not np.isfinite(interior).all():
        raise RuntimeError("nonfinite independent reference solution")
    solution[1:-1,1:-1] = interior.reshape(n-1,n-1)
    residual = np.linalg.norm(matrix @ interior - rhs.ravel())/max(np.linalg.norm(rhs),1e-300)
    return {"solution":solution, "linear_relative_residual":float(residual)}


def _l2(value):
    import numpy as np
    n=value.shape[0]-1
    weights=np.ones(n+1)
    weights[[0,-1]]=0.5
    return float(np.sqrt(np.einsum("i,ij,j->",weights,value*value,weights)) / n)


def _energy(value, c, epsilon):
    import numpy as np
    # Dirichlet lattice energy: physical h^2 scaling cancels 1/h^2 of differences.
    gradient=np.square(np.diff(value,axis=0)[:,1:-1]).sum()+np.square(np.diff(value,axis=1)[1:-1,:]).sum()
    return float(np.sqrt(epsilon*gradient + _l2(np.sqrt(c)*value)**2))


def grid_metrics(prediction, parameters, *, epsilon, reference=None, refined_reference=None):
    import numpy as np
    pred=_real_array(prediction, "prediction")
    if pred.ndim != 2 or pred.shape[0] != pred.shape[1] or pred.shape[0] < 3 or not np.isfinite(pred).all():
        raise ValueError("a finite square model prediction is required")
    n=pred.shape[0]-1
    c=coefficient_numpy(parameters,n)
    if reference is None:
        reference=solve_reference(c,np.ones_like(c),np.zeros_like(c),epsilon=epsilon)
    if refined_reference is None:
        refined_c=coefficient_numpy(parameters,2*n)
        refined_reference=solve_reference(refined_c,np.ones_like(refined_c),np.zeros_like(refined_c),epsilon=epsilon)
    coarse=_real_array(reference["solution"], "reference solution")
    fine=_real_array(refined_reference["solution"], "refined reference solution")
    if coarse.shape != pred.shape or fine.shape != (2*n+1,2*n+1):
        raise ValueError("reference resolutions must be n and 2n")
    truth=fine[::2,::2]
    boundary_max=float(max(np.abs(pred[[0,-1],:]).max(),np.abs(pred[:,[0,-1]]).max()))
    residual=_matrix(c,epsilon) @ pred[1:-1,1:-1].ravel()-np.ones((n-1)**2)
    # Include nonzero predicted boundary in the independent algebraic residual.
    residual=residual.reshape(n-1,n-1)
    residual[0,:]-=epsilon*n*n*pred[0,1:-1]
    residual[-1,:]-=epsilon*n*n*pred[-1,1:-1]
    residual[:,0]-=epsilon*n*n*pred[1:-1,0]
    residual[:,-1]-=epsilon*n*n*pred[1:-1,-1]
    residual_norm=float(np.linalg.norm(residual)/n)
    # For homogeneous boundary, lambda_min(A)>=min(c). Verify the actual
    # discrete error obeys this coercive bound, independently of accuracy targets.
    discrete_error=_l2(pred-coarse)
    stability=boundary_max <= 1e-12 and discrete_error <= residual_norm/float(c.min()) + 1e-11
    return {
        "grid_n":n,
        "reference_grid_n":2*n,
        "relative_l2":_l2(pred-truth)/_l2(truth),
        "relative_energy":_energy(pred-truth,c,epsilon)/_energy(truth,c,epsilon),
        "relative_residual":residual_norm/((n-1)/n),
        "boundary_max":boundary_max,
        "reference_relative_l2_change":_l2(coarse-truth)/_l2(truth),
        "reference_relative_energy_change":_energy(coarse-truth,c,epsilon)/_energy(truth,c,epsilon),
        "linear_relative_residual":max(reference["linear_relative_residual"],refined_reference["linear_relative_residual"]),
        "discrete_stability_satisfied":bool(stability),
    }


def assess_metrics(rows):
    """Pure-Python fail-closed gates, also usable by cached lifecycle status."""
    p=protocol()
    fields=("relative_l2","relative_energy","relative_residual","boundary_max",
            "reference_relative_l2_change","reference_relative_energy_change","linear_relative_residual")
    valid=isinstance(rows,list) and bool(rows) and all(
        isinstance(row,dict) and all(type(row.get(k)) in (int,float)
          and math.isfinite(row[k]) and row[k]>=0 for k in fields)
        and type(row.get("discrete_stability_satisfied")) is bool for row in rows)
    metrics={}
    criteria={"finite_complete_measurements":bool(valid)}
    if valid:
        for key in fields:
            metrics[key if key == "boundary_max" else key+"_max"]=max(row[key] for row in rows)
        metrics["relative_residual_rms"]=math.sqrt(sum(row["relative_residual"]**2 for row in rows)/len(rows))
        for key in ("relative_l2","relative_energy","boundary","reference_relative_l2_change","reference_relative_energy_change","linear_solve_relative_residual"):
            field={"boundary":"boundary", "linear_solve_relative_residual":"linear_relative_residual"}.get(key,key)
            criteria[key]=metrics[field+"_max"] <= p[key+"_max"]
        criteria["relative_residual_rms"]=metrics["relative_residual_rms"] <= p["relative_residual_rms_max"]
        criteria["discrete_stability"]=all(row["discrete_stability_satisfied"] for row in rows)
    return {"profile":p["profile"],"protocol_sha256":protocol_sha256(),
            "metrics":metrics,"criteria":criteria,"passed":all(criteria.values())}


def accuracy_checks(accuracy):
    """Recompute a cached verdict without importing numerical libraries."""
    if not isinstance(accuracy,dict):
        return {"complete_scientific_report":False}
    p=protocol()
    rows=accuracy.get("grid_metrics")
    computed=assess_metrics(rows)
    checks=dict(computed["criteria"])
    checks["protocol_identity"]=(accuracy.get("profile")==p["profile"]
                                 and accuracy.get("protocol_sha256")==protocol_sha256())
    checks["metrics_recomputed"]=(accuracy.get("metrics")==computed["metrics"])
    expected_ids=[f"smooth_cosine_reaction_k4_uniform_coefficients_v1:seed={p['heldout_seed']}:index={i:06d}"
                  for i in range(p["heldout_inputs"])]
    grid_rows=[] if not isinstance(rows,list) else rows
    checks["heldout_sample_and_grid_coverage"]=(
        len(grid_rows)==len(p["evaluation_grids"])*p["heldout_inputs"]
        and accuracy.get("heldout_sample_ids")==expected_ids
        and all(isinstance(row,dict) for row in grid_rows)
        and all([row.get("sample_id") for row in grid_rows if row.get("grid_n")==n]==expected_ids
                and all(row.get("reference_grid_n")==2*n for row in grid_rows if row.get("grid_n")==n)
                for n in p["evaluation_grids"]))
    checks["independent_inputs_and_coordinates"]=(
        accuracy.get("training_grid")==p["training_grid"]
        and all(math.gcd(n,p["training_grid"])==1 for n in p["evaluation_grids"])
        and type(accuracy.get("training_seed")) is int and accuracy["training_seed"]>=0
        and type(accuracy.get("validation_seed")) is int and accuracy["validation_seed"]>=0
        and p["heldout_seed"] not in (accuracy["training_seed"],accuracy["validation_seed"])
        and accuracy["training_seed"] != accuracy["validation_seed"])
    return checks


def assess_model(model, config, *, training_seed):
    """Evaluate frozen weights on unseen inputs and grids coprime to training."""
    import copy
    import torch
    from .strong_operator import sample_pde_inputs
    p=protocol()
    if (config["grid_n"] != p["training_grid"] or config["epsilon"] != 0.01
            or config["data_weight"] != 0 or config["validation_seed"] == p["heldout_seed"]
            or training_seed == p["heldout_seed"]):
        raise ValueError("scientific assessment requires its declared independent PDE protocol")
    # Use the same learned coefficients, converted to float64, so FD differences
    # at h=1/129 do not measure float32 cancellation error.
    evaluated=copy.deepcopy(model).to(device="cpu",dtype=torch.float64).eval()
    rows=[]
    ids=None
    parameters_hash=None
    with torch.no_grad():
        for n in p["evaluation_grids"]:
            if math.gcd(n,config["grid_n"]) != 1:
                raise ValueError("scientific interior grid must be disjoint from the training grid")
            inputs=sample_pde_inputs(p["heldout_inputs"],n,seed=p["heldout_seed"],dtype=torch.float64)
            current_ids=list(inputs["sample_id"])
            current_hash=hashlib.sha256(inputs["input_parameters"].numpy().tobytes()).hexdigest()
            if ids is not None and (ids != current_ids or parameters_hash != current_hash):
                raise RuntimeError("continuous heldout inputs drifted across independent grids")
            ids,parameters_hash=current_ids,current_hash
            prediction=evaluated(inputs).numpy()
            for index,parameter in enumerate(inputs["input_parameters"].numpy()):
                row=grid_metrics(prediction[index],parameter,epsilon=float(config["epsilon"]))
                row["sample_id"]=current_ids[index]
                rows.append(row)
    result=assess_metrics(rows)
    result["criteria"]["heldout_sample_and_grid_coverage"]=(
        len(rows)==len(p["evaluation_grids"])*p["heldout_inputs"]
        and len(set(ids))==p["heldout_inputs"])
    result["criteria"]["independent_inputs_and_coordinates"]=True
    result["passed"]=all(result["criteria"].values())
    result["grid_metrics"]=rows
    result["heldout_sample_ids"]=ids
    result["parameters_sha256"]=parameters_hash
    result["evaluation_dtype"]="float64_from_frozen_checkpoint_weights"
    result["training_grid"]=int(config["grid_n"])
    result["training_seed"]=training_seed
    result["validation_seed"]=int(config["validation_seed"])
    result["criteria"]=accuracy_checks(result)
    result["passed"]=all(result["criteria"].values())
    return result
