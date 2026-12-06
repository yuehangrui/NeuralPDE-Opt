"""Fresh-output neural training, independent evaluation, and checked reload."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .problem import InterfaceProblem
from .reference import exact_reference
from .model import InterfaceNet, optimality_residuals


SCHEMA = "ch05-interface-representative-v2"
SOURCE_FILES = ("problem.py", "reference.py", "model.py", "training.py")
TRAINING_PROFILE = "ch05-interface-adam1000-then-lbfgs-v1"


def source_identity():
    return {name: _hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def _points(problem, count, device, offset):
    if type(count) is not int or count < 2:
        raise ValueError("At least two collocation points per side are required")
    unit = (torch.arange(count, dtype=torch.float64, device=device)+offset)/count
    return (problem.interface*unit[:, None],
            problem.interface+(1-problem.interface)*unit[:, None])


def evaluate_interface(model, problem, points_per_side=128):
    """Independent offset quadrature; absolute L2 errors versus analytic KKT fields."""
    if model.problem != problem:
        raise ValueError("Evaluation problem must match the model's PDE and control data")
    device = next(model.parameters()).device
    xm, xp = _points(problem, points_per_side, device, .37)
    model.eval()
    with torch.enable_grad():
        raw = optimality_residuals(model, problem, xm, xp)
    result = {name+"_rms": float(raw[name].detach().square().mean().sqrt())
              for name in ("state_minus", "state_plus", "adjoint_minus", "adjoint_plus")}
    for output, key in (("state_boundary_max", "boundary_state"), ("adjoint_boundary_max", "boundary_adjoint"),
                        ("state_value_jump_error", "value_jump_state"), ("adjoint_value_jump_error", "value_jump_adjoint"),
                        ("state_flux_jump_error", "flux_jump_state"), ("adjoint_flux_jump_error", "flux_jump_adjoint")):
        result[output] = float(raw[key].detach().abs().max())
    squared = dict(state=0., adjoint=0., control=0.)
    violation = 0.
    with torch.no_grad():
        for side, points, length in (("minus", xm, problem.interface), ("plus", xp, 1-problem.interface)):
            values = {k: v.cpu().numpy().ravel() for k, v in model.fields(points, side).items()}
            reference = exact_reference(problem, points.cpu().numpy().ravel(), side)
            for key in squared:
                squared[key] += length*float(np.mean((values[key]-reference[key])**2))
            violation = max(violation, float(np.maximum(problem.lower-values["control"],
                                                       values["control"]-problem.upper).max()))
    result.update({key+"_l2_error": math.sqrt(value) for key, value in squared.items()})
    result.update(control_bound_violation=max(0., violation), points_per_side=points_per_side,
                  quadrature="separate uniform subdomain quadrature; offset .37, not training midpoints")
    if any(not math.isfinite(value) for value in result.values() if isinstance(value, (int, float))):
        raise FloatingPointError("nonfinite independent interface evaluation")
    return result


def _accuracy_targets_met(evaluation):
    # These original predeclared gates are intentionally unchanged.
    return (max(evaluation[key] for key in ("state_minus_rms", "state_plus_rms", "adjoint_minus_rms", "adjoint_plus_rms")) < .05
            and max(evaluation[key] for key in ("state_boundary_max", "adjoint_boundary_max", "state_value_jump_error", "adjoint_value_jump_error", "state_flux_jump_error", "adjoint_flux_jump_error")) < .01
            and max(evaluation[key] for key in ("state_l2_error", "adjoint_l2_error", "control_l2_error")) < .01)


def _training_diagnostics(model, problem, xm, xp):
    with torch.enable_grad():
        residuals = optimality_residuals(model, problem, xm, xp)
        loss = sum(value.square().mean() for value in residuals.values())
        gradients = torch.autograd.grad(loss, tuple(model.parameters()))
    if (not bool(torch.isfinite(loss))
            or any(not bool(torch.isfinite(value).all()) for value in gradients)):
        raise FloatingPointError("nonfinite final interface training diagnostic")
    return dict(kkt_loss=float(loss.detach().cpu()),
                parameter_gradient_inf=max(float(value.detach().abs().max().cpu()) for value in gradients))


def train_interface(problem, output, formulation="hard", steps=1000, width=16, seed=0,
                    learning_rate=.002, points_per_side=32, device="cpu"):
    if (type(steps) is not int or steps < 1 or isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("Invalid training budget or learning rate")
    model = InterfaceNet(problem, formulation, width, seed).to(device)
    xm, xp = _points(problem, points_per_side, device, .5)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    initial = {name: [p.detach().cpu().clone() for p in getattr(model, name).parameters()]
               for name in ("state_net", "adjoint_net")}
    history = []
    start = time.perf_counter()
    # A fixed training-only schedule: Adam warms up, then deterministic
    # strong-Wolfe L-BFGS resolves the coupled soft trace/PDE residuals. The
    # network and all soft penalty terms are unchanged; no evaluation data or
    # manufactured solution labels select the iterate or the budget.
    adam_steps = min(steps, 1000)
    lbfgs_budget = steps - adam_steps
    for step in range(1, adam_steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        residuals = optimality_residuals(model, problem, xm, xp)
        loss = sum(value.square().mean() for value in residuals.values())
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite interface KKT loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == adam_steps:
            history.append({"phase": "adam", "step": step, "kkt_loss_before_update": float(loss.detach().cpu())})
    lbfgs_iterations, lbfgs_evaluations = 0, 0
    last_step_inf, last_objective_change = None, None
    if lbfgs_budget:
        optimizer = torch.optim.LBFGS(
            model.parameters(), lr=1., max_iter=lbfgs_budget, max_eval=2*lbfgs_budget,
            history_size=100, tolerance_grad=1e-10, tolerance_change=1e-14,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad(set_to_none=True)
            residuals = optimality_residuals(model, problem, xm, xp)
            loss = sum(value.square().mean() for value in residuals.values())
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite interface L-BFGS KKT loss")
            loss.backward()
            if any(parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
                   for parameter in model.parameters()):
                raise FloatingPointError("nonfinite interface L-BFGS gradient")
            return loss

        optimizer.step(closure)
        state = optimizer.state[next(model.parameters())]
        lbfgs_iterations = int(state.get("n_iter", 0))
        lbfgs_evaluations = int(state.get("func_evals", 0))
        with torch.enable_grad():
            final_residuals = optimality_residuals(model, problem, xm, xp)
            final_loss = sum(value.square().mean() for value in final_residuals.values())
        history.append({"phase": "lbfgs", "step": adam_steps+lbfgs_iterations,
                        "kkt_loss_after_update": float(final_loss.detach().cpu())})
        if torch.is_tensor(state.get("d")) and state.get("t") is not None:
            last_step_inf = float((state["d"] * state["t"]).detach().abs().max().cpu())
        if state.get("prev_loss") is not None:
            last_objective_change = abs(float(final_loss.detach().cpu()) - float(state["prev_loss"]))
    final_training = _training_diagnostics(model, problem, xm, xp)
    gradient_met = final_training["parameter_gradient_inf"] <= 1e-10
    change_met = last_objective_change is not None and last_objective_change < 1e-14
    step_met = last_step_inf is not None and last_step_inf <= 1e-14
    if not lbfgs_budget:
        stopping = "not_requested"
    elif gradient_met:
        stopping = "gradient_tolerance_observed"
    elif lbfgs_iterations >= lbfgs_budget:
        stopping = "iteration_cap"
    elif lbfgs_evaluations >= 2*lbfgs_budget:
        stopping = "function_evaluation_cap"
    elif change_met or step_met:
        stopping = "native_change_tolerance_observed"
    else:
        # PyTorch does not expose a unique termination code (e.g. line-search
        # directional derivative). Do not invent a convergence certificate.
        stopping = "native_early_return_exact_reason_not_exposed"
    schedule = dict(profile=TRAINING_PROFILE,
                    method="Adam warmup then L-BFGS strong-Wolfe on identical training KKT loss",
                    adam_max_steps=adam_steps, adam_steps=adam_steps, adam_function_evaluations=adam_steps,
                    lbfgs_max_iterations=lbfgs_budget, lbfgs_max_function_evaluations=2*lbfgs_budget,
                    lbfgs_iterations=lbfgs_iterations, lbfgs_function_evaluations=lbfgs_evaluations,
                    total_optimizer_function_evaluations=adam_steps+lbfgs_evaluations,
                    lbfgs_tolerance_grad=1e-10, lbfgs_tolerance_change=1e-14,
                    lbfgs_stopping_reason=stopping, final_training=final_training,
                    gradient_tolerance_met=gradient_met, last_step_inf=last_step_inf,
                    last_objective_change=last_objective_change,
                    step_tolerance_observed=step_met, objective_change_tolerance_observed=change_met)
    changed = {name: any(not torch.equal(old, new.detach().cpu())
                         for old, new in zip(initial[name], getattr(model, name).parameters()))
               for name in initial}
    # Each MLP ends in one scalar-output Linear (weight and bias).  Verify a
    # change in earlier hidden parameters, separately from either output head.
    hidden_changed = {name: any(not torch.equal(old, new.detach().cpu())
                                for old, new in zip(initial[name][:-2],
                                                    list(getattr(model, name).parameters())[:-2]))
                      for name in initial}
    sources = source_identity()
    checkpoint = dict(schema=SCHEMA, problem=asdict(problem), formulation=formulation, width=width, seed=seed,
                      steps=steps, learning_rate=learning_rate, points_per_side=points_per_side,
                      model_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                      training_profile=TRAINING_PROFILE, optimizer_schedule=schedule,
                      sources=sources, exact_resume_supported=False)
    torch.save(checkpoint, output/"checkpoint.pt")
    # Assess the reloaded inference checkpoint, not an in-memory surrogate.
    restored = _decode_checkpoint(output/"checkpoint.pt")
    evaluation = evaluate_interface(restored, problem)
    accuracy = _accuracy_targets_met(evaluation)
    report = dict(schema=SCHEMA, scope="representative 1D piecewise-constant distributed control; not general interface geometry",
                  problem=asdict(problem), formulation=formulation, budget_completed=True,
                  budget_completion_semantics="Adam warmup completed and requested L-BFGS call returned normally; not a numerical convergence claim",
                  training_profile=TRAINING_PROFILE,
                  requested_optimizer_steps=steps, optimizer_steps=adam_steps+lbfgs_iterations,
                  optimizer_schedule=schedule, exact_resume_supported=False,
                  state_parameters_changed=changed["state_net"],
                  adjoint_parameters_changed=changed["adjoint_net"],
                  state_hidden_parameters_changed=hidden_changed["state_net"],
                  adjoint_hidden_parameters_changed=hidden_changed["adjoint_net"],
                  accuracy_targets_met=bool(accuracy),
                  formal_training_completed=False, evaluation=evaluation, history=history,
                  elapsed_seconds=time.perf_counter()-start, sources=sources,
                  runtime={"torch": str(torch.__version__), "numpy": np.__version__,
                           "device": str(device), "dtype": "float64", "seed": seed},
                  reference="independent four-by-four piecewise analytic KKT solution; never used as labels")
    _dump(output/"report.json", report)
    _dump(output/"manifest.json", {name: _hash(output/name) for name in ("checkpoint.pt", "report.json")})
    return report


def _decode_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema") != SCHEMA:
        raise ValueError("Unknown interface checkpoint schema")
    # Compare the COMPLETE expected map. Iterating the supplied map allowed an
    # empty/missing-key source map (and arbitrary filenames) to bypass identity.
    if checkpoint.get("sources") != source_identity():
        raise ValueError("Interface numerical source identity changed")
    if checkpoint.get("exact_resume_supported") is not False:
        raise ValueError("Interface checkpoint is not declared inference-only")
    steps = checkpoint.get("steps")
    schedule = checkpoint.get("optimizer_schedule")
    if (type(steps) is not int or steps < 1 or checkpoint.get("training_profile") != TRAINING_PROFILE
            or not isinstance(schedule, dict) or schedule.get("profile") != TRAINING_PROFILE):
        raise ValueError("Interface training profile mismatch")
    adam, lbfgs = min(steps, 1000), max(0, steps-1000)
    expected = dict(adam_max_steps=adam, adam_steps=adam, adam_function_evaluations=adam,
                    lbfgs_max_iterations=lbfgs, lbfgs_max_function_evaluations=2*lbfgs,
                    lbfgs_tolerance_grad=1e-10, lbfgs_tolerance_change=1e-14)
    if any(schedule.get(key) != value for key, value in expected.items()):
        raise ValueError("Interface optimizer schedule differs from declared profile")
    iterations, evaluations = schedule.get("lbfgs_iterations"), schedule.get("lbfgs_function_evaluations")
    if (type(iterations) is not int or not 0 <= iterations <= lbfgs
            or type(evaluations) is not int or evaluations < iterations
            or (not lbfgs and evaluations != 0)
            or schedule.get("total_optimizer_function_evaluations") != adam+evaluations):
        raise ValueError("Invalid interface actual optimizer work record")
    model = InterfaceNet(InterfaceProblem(**checkpoint["problem"]), checkpoint["formulation"],
                         checkpoint["width"], checkpoint["seed"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if any(not bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
        raise ValueError("Nonfinite interface checkpoint parameters")
    return model.eval()


def _assert_replay(saved, fresh, location):
    if isinstance(fresh, dict):
        if not isinstance(saved, dict) or set(saved) != set(fresh):
            raise ValueError("Interface fresh evaluation schema mismatch: " + location)
        for key, value in fresh.items():
            _assert_replay(saved[key], value, location + "." + key)
    elif isinstance(fresh, (int, float)) and not isinstance(fresh, bool):
        if (isinstance(saved, bool) or not isinstance(saved, (int, float))
                or not math.isfinite(saved)
                or not math.isclose(saved, fresh, rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError("Interface fresh evaluation differs: " + location)
    elif saved != fresh:
        raise ValueError("Interface replay mismatch: " + location)


def load_model(output):
    output = Path(output)
    manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {"checkpoint.pt", "report.json"}:
        raise ValueError("Interface artifact member schema mismatch")
    for name in ("checkpoint.pt", "report.json"):
        if manifest[name] != _hash(output/name):
            raise ValueError("Interface checkpoint/report checksum mismatch")
    model = _decode_checkpoint(output/"checkpoint.pt")
    checkpoint = torch.load(output/"checkpoint.pt", map_location="cpu", weights_only=True)
    schedule = checkpoint["optimizer_schedule"]
    report = json.loads((output/"report.json").read_text(encoding="utf-8"))
    for key, fresh in dict(schema=SCHEMA, sources=source_identity(), problem=asdict(model.problem),
                           formulation=model.formulation, exact_resume_supported=False,
                           training_profile=TRAINING_PROFILE,
                           requested_optimizer_steps=checkpoint["steps"],
                           optimizer_steps=schedule["adam_steps"]+schedule["lbfgs_iterations"],
                           optimizer_schedule=schedule).items():
        _assert_replay(report.get(key), fresh, key)
    xm, xp = _points(model.problem, checkpoint["points_per_side"], "cpu", .5)
    training_diagnostics = _training_diagnostics(model, model.problem, xm, xp)
    _assert_replay(schedule.get("final_training"), training_diagnostics, "optimizer_schedule.final_training")
    fresh = evaluate_interface(model, model.problem)
    _assert_replay(report.get("evaluation"), fresh, "evaluation")
    _assert_replay(report.get("accuracy_targets_met"), bool(_accuracy_targets_met(fresh)), "accuracy_targets_met")
    return model


def verify(output):
    """Recompute the saved native assessment, without any optimizer steps."""
    model = load_model(output)
    fresh = evaluate_interface(model, model.problem)
    return dict(verified=True, schema=SCHEMA, evaluation=fresh,
                accuracy_targets_met=bool(_accuracy_targets_met(fresh)), exact_resume_supported=False)
