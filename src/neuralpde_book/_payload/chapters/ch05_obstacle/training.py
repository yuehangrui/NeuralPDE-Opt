"""Recorded two-stage neural runs; all numerical execution belongs on the server."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .core import (ObstacleProblem, initial_parameters, state_field, control_field,
                   upper_objective, lower_energy, s2foba_step, refine_fixed_control,
                   obstacle_reference)


SCHEMA = "ch05-obstacle-s2foba-v2"
BUDGET_COMPLETION_SEMANTICS = (
    "Stage 1 updates completed and one fixed-control L-BFGS call returned normally; "
    "refine_steps is a requested iteration cap, not guaranteed actual iterations or convergence"
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_profile():
    here = Path(__file__).resolve().parent
    return {name: _sha(here/name) for name in ("core.py", "training.py", "cli.py")}


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _artifact_names(evaluation_n):
    if type(evaluation_n) is not int or evaluation_n < 4:
        raise ValueError("invalid obstacle artifact grid identity")
    return ("config.json", "history.json", "metrics.json", "stage1.pt", "stage2.pt",
            *(f"{stage}-grid{n}.npz" for stage in ("stage1", "stage2")
              for n in (evaluation_n, 2*evaluation_n)))


@dataclass(frozen=True)
class Config:
    width: int = 12
    steps: int = 500
    batch: int = 64
    refine_steps: int = 200
    evaluation_n: int = 64
    seed: int = 0
    device: str = "cpu"
    gamma: float = .5
    penalty: float = 1.
    eta: float = .005
    step_y: float = .002
    step_u: float = .02
    refine_lr: float = .3
    sigma: float = .01
    lower: float = -2.
    upper: float = 2.

    def validate(self):
        for key in ("width", "steps", "batch", "refine_steps", "evaluation_n", "seed"):
            value = getattr(self, key)
            minimum = 0 if key == "seed" else (4 if key == "evaluation_n" else 1)
            if type(value) is not int or value < minimum:
                raise ValueError("invalid integer budget: " + key)
        for key in ("gamma", "penalty", "eta", "step_y", "step_u", "refine_lr"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("finite positive parameter required: " + key)
        if not isinstance(self.device, str):
            raise ValueError("invalid torch device")
        if self.device != "cpu" and self.device != "cuda" and not (
            self.device.startswith("cuda:") and self.device[5:].isdigit()
        ):
            raise ValueError("invalid torch device")
        self.problem()
        return self

    def problem(self):
        return ObstacleProblem(self.sigma, self.lower, self.upper)


def evaluate_parameters(state, control, problem, n=64):
    """Independent grid, AD strong residual and a separately solved fixed-u VI."""
    x = (torch.arange(1, n, dtype=torch.float64, device=state.device)/n)[:, None]
    x.requires_grad_(True)
    y = state_field(state, x)
    u = control_field(control, x, problem)
    dy, = torch.autograd.grad(y.sum(), x, create_graph=True)
    ddy, = torch.autograd.grad(dy.sum(), x)
    q = -ddy - problem.source(x) - u
    tau = .1
    residual = (y - torch.clamp(y-tau*q, min=0.))/tau
    ya, ua = y.detach().cpu().numpy()[:, 0], u.detach().cpu().numpy()[:, 0]
    reference = obstacle_reference(ua, problem, n=n)
    target = problem.target(reference["x"])
    full = np.pad(ya, (1, 1))
    energy = float(.5*n*np.sum(np.diff(full)**2)
                   - np.dot(problem.source(reference["x"])+ua, ya)/n)
    upper = lambda values: float((.5*np.sum((values-target)**2)+.5*problem.sigma*np.sum(ua**2))/n)
    result = dict(
        grid=n, lower_reference_l2=float(np.linalg.norm(ya-reference["y"])/np.sqrt(n)),
        vi_residual_scaled_l2=float(torch.linalg.vector_norm(residual.detach()).cpu()/np.sqrt(n)),
        residual_tau=tau, primal_violation=float(np.maximum(-ya, 0).max()),
        dual_violation_l2=float(np.linalg.norm(np.minimum(q.detach().cpu().numpy(), 0))/np.sqrt(n)),
        complementarity_l1=float(np.sum(np.abs(ya*q.detach().cpu().numpy()[:, 0]))/n),
        control_violation=float(max(np.maximum(problem.lower-ua, 0).max(), np.maximum(ua-problem.upper, 0).max())),
        state_energy_fd=energy, lower_reference_energy_fd=reference["energy"],
        lower_energy_gap_fd=energy-reference["energy"],
        upper_on_raw_state=upper(ya), upper_on_recovered_state=upper(reference["y"]),
        lower_reference_kkt={k: reference[k] for k in ("primal_violation", "dual_violation", "stationarity_inf", "complementarity_inf")},
        contact_mismatch={str(delta): float(np.count_nonzero((ya<=delta) != (reference["y"]<=delta))/n)
                          for delta in (1e-3, 3e-3, 1e-2)},
    )
    return result, dict(x=reference["x"], raw_y=ya, control=ua,
                        recovered_y=reference["y"], reaction=reference["reaction"])


def train(output, config):
    config.validate()
    problem = config.problem()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    sources = source_profile()
    _write(output/"config.json", asdict(config))
    state, control = initial_parameters(config.width, config.seed, config.device)
    tracker = state.clone()
    initial_state, initial_control = state.clone(), control.clone()
    sampling = dict(state_seed=1000003+2*config.seed, control_seed=2000003+2*config.seed)
    generators = {key: torch.Generator(device=config.device).manual_seed(value)
                  for key, value in sampling.items()}
    upper = lambda y, u, batch: upper_objective(y, u, batch, problem)
    lower = lambda y, u, batch: lower_energy(y, u, batch, problem)
    history = []
    for step in range(config.steps):
        # Independent random streams are used for the two gradient groups.
        batch_y = torch.rand((config.batch, 1), generator=generators["state_seed"],
                             device=config.device, dtype=torch.float64)
        batch_u = torch.rand((config.batch, 1), generator=generators["control_seed"],
                             device=config.device, dtype=torch.float64)
        update = s2foba_step(state, control, tracker, batch_y, batch_u, upper, lower,
                             gamma=config.gamma, penalty=config.penalty, eta=config.eta,
                             step_y=config.step_y, step_u=config.step_u)
        state, control, tracker = update["state"], update["control"], update["tracker"]
        if step == 0 or (step+1) % 50 == 0 or step+1 == config.steps:
            history.append(dict(step=step+1,
                                tracker_distance_over_gamma=float(torch.linalg.vector_norm(state-tracker).cpu()/config.gamma),
                                sampled_upper=float(upper(state, control, batch_y).detach().cpu()),
                                sampled_lower=float(lower(state, control, batch_y).detach().cpu())))
    first = {key: value.detach().cpu().clone() for key, value in dict(state=state, control=control, tracker=tracker).items()}
    first.update(rng_state={key: value.get_state().cpu() for key, value in generators.items()}, steps=config.steps)
    torch.save(first, output/"stage1.pt")
    # A deterministic midpoint quadrature, separate from both stochastic streams.
    points = (torch.arange(512, dtype=torch.float64, device=config.device)[:, None]+.5)/512
    refined = refine_fixed_control(state, control, points, problem,
                                    steps=config.refine_steps, lr=config.refine_lr)
    torch.save(dict(state=refined["state"].cpu(), control=refined["control"].cpu(),
                    tracker=tracker.cpu(), steps=config.steps,
                    optimizer_progress=refined["optimizer_progress"]), output/"stage2.pt")
    if not torch.equal(refined["control"], control):
        raise RuntimeError("Stage 2 unexpectedly modified the learned control")
    metrics = {}
    for name, parameters in (("stage1", first), ("stage2", refined)):
        metrics[name] = {}
        for n in (config.evaluation_n, 2*config.evaluation_n):
            result, arrays = evaluate_parameters(parameters["state"].to(config.device),
                                                 parameters["control"].to(config.device), problem, n)
            metrics[name][str(n)] = result
            np.savez_compressed(output/f"{name}-grid{n}.npz", **arrays)
    _write(output/"history.json", history)
    _write(output/"metrics.json", metrics)
    manifest = dict(schema=SCHEMA, config=asdict(config), sources=sources, sampling=sampling,
                    artifacts={name: _sha(output/name) for name in _artifact_names(config.evaluation_n)},
                    budget_completed=True, budget_completion_semantics=BUDGET_COMPLETION_SEMANTICS,
                    stage2_optimizer_progress=refined["optimizer_progress"],
                    formal_training_completed=False, global_optimum_certified=False,
                    whole_network_convergence_certified=False,
                    state_parameters_changed=not torch.equal(initial_state.cpu(), first["state"]),
                    control_parameters_changed=not torch.equal(initial_control.cpu(), first["control"]),
                    stage2_control_unchanged=True,
                    refinement=dict(energy_before=refined["energy_before"], energy_after=refined["energy_after"]),
                    seconds=time.time()-started)
    manifest["run_id"] = _digest(dict(config=manifest["config"], sources=sources, sampling=sampling))
    _write(output/"manifest.json", manifest)
    return manifest


def _validate_refinement_progress(progress, config):
    keys = {"protocol", "requested_iteration_cap", "actual_iterations",
            "closure_evaluations", "native_function_evaluations"}
    if (not isinstance(progress, dict) or set(progress) != keys
            or progress.get("protocol") != "obstacle-fixed-control-lbfgs-work-v1"):
        raise ValueError("invalid obstacle stage-2 optimizer progress schema")
    cap, actual = progress["requested_iteration_cap"], progress["actual_iterations"]
    closures, native = progress["closure_evaluations"], progress["native_function_evaluations"]
    if (type(cap) is not int or cap != config.refine_steps
            or type(actual) is not int or not 0 <= actual <= cap
            or type(closures) is not int or closures < max(1, actual)
            or type(native) is not int or native != closures):
        raise ValueError("invalid obstacle stage-2 actual optimizer work")


def load_run(output, stage="stage2", device="cpu"):
    output = Path(output)
    if stage not in ("stage1", "stage2"):
        raise ValueError("unknown stage")
    try:
        manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("obstacle artifact manifest is missing or unreadable") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported obstacle run schema; complete artifact verification requires "
                         + SCHEMA + "; legacy runs require fresh training and are not migrated")
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise ValueError("invalid obstacle artifact configuration identity")
    names = _artifact_names(config.get("evaluation_n"))
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != set(names):
        raise ValueError("obstacle artifact file set must contain exactly the expected safe filenames")
    # Validate every distributed artifact, including the unselected checkpoint,
    # before decoding configuration or deserializing any neural parameters.
    for name in names:
        path = output/name
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("obstacle artifact is missing or is not a regular file: " + name)
            digest = _sha(path)
        except OSError as error:
            raise ValueError("obstacle artifact is unreadable: " + name) from error
        if artifacts[name] != digest:
            raise ValueError("obstacle artifact hash mismatch: " + name)
    if manifest.get("sources") != source_profile():
        raise ValueError("obstacle checkpoint source identity mismatch")
    if json.loads((output/"config.json").read_text(encoding="utf-8")) != config:
        raise ValueError("obstacle checkpoint configuration identity mismatch")
    expected = _digest(dict(config=config, sources=manifest["sources"], sampling=manifest.get("sampling")))
    if expected != manifest.get("run_id"):
        raise ValueError("obstacle checkpoint configuration identity mismatch")
    settings = Config(**config).validate()
    result = torch.load(output/(stage+".pt"), map_location=device, weights_only=True)
    if not isinstance(result, dict):
        raise ValueError("invalid obstacle checkpoint schema")
    for key in ("state", "control", "tracker"):
        value = result.get(key)
        if (not torch.is_tensor(value) or value.dtype != torch.float64
                or tuple(value.shape) != (3 * settings.width + 1,)
                or not bool(torch.isfinite(value).all())):
            raise ValueError("invalid/non-finite obstacle checkpoint parameters")
    if type(result.get("steps")) is not int or result["steps"] != settings.steps:
        raise ValueError("obstacle checkpoint stage-1 update count differs")
    if stage == "stage2":
        _validate_refinement_progress(result.get("optimizer_progress"), settings)
        _validate_refinement_progress(manifest.get("stage2_optimizer_progress"), settings)
        if (manifest["stage2_optimizer_progress"] != result["optimizer_progress"]
                or manifest.get("budget_completion_semantics") != BUDGET_COMPLETION_SEMANTICS):
            raise ValueError("obstacle stage-2 work ledger and manifest disagree")
    result["config"] = manifest["config"]
    return result


def _assert_replay(saved, fresh, location):
    if isinstance(fresh, dict):
        if not isinstance(saved, dict) or set(saved) != set(fresh):
            raise ValueError("obstacle fresh evaluation schema mismatch: " + location)
        for key, value in fresh.items():
            _assert_replay(saved[key], value, location + "." + key)
    elif isinstance(fresh, (int, float)) and not isinstance(fresh, bool):
        if (isinstance(saved, bool) or not isinstance(saved, (int, float))
                or not math.isfinite(saved)
                or not math.isclose(saved, fresh, rel_tol=1e-9, abs_tol=1e-11)):
            raise ValueError("obstacle fresh evaluation differs: " + location)
    elif saved != fresh:
        raise ValueError("obstacle replay mismatch: " + location)


def verify(output, device="cpu"):
    """Recompute every stage/grid metric and exported array at the fixed control.

    Hashes detect accidental corruption; this semantic replay additionally
    rejects a self-consistently rehashed report with invented scientific data.
    """
    output = Path(output)
    saved = {stage: load_run(output, stage, device) for stage in ("stage1", "stage2")}
    config = Config(**saved["stage1"]["config"]).validate()
    if saved["stage2"]["config"] != asdict(config):
        raise ValueError("obstacle stage configurations differ")
    if not torch.equal(saved["stage1"]["control"], saved["stage2"]["control"]):
        raise ValueError("obstacle stage 2 changed the learned control")
    metrics = json.loads((output/"metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    expected = {}
    for stage, parameters in saved.items():
        expected[stage] = {}
        for n in (config.evaluation_n, 2 * config.evaluation_n):
            current, fields = evaluate_parameters(parameters["state"], parameters["control"], config.problem(), n)
            expected[stage][str(n)] = current
            with np.load(output/f"{stage}-grid{n}.npz", allow_pickle=False) as archive:
                if set(archive.files) != set(fields):
                    raise ValueError("obstacle field archive schema mismatch")
                for key, value in fields.items():
                    stored = archive[key]
                    if (stored.shape != value.shape or stored.dtype != value.dtype
                            or not np.allclose(stored, value, rtol=1e-9, atol=1e-11)):
                        raise ValueError("obstacle reloaded field mismatch: " + stage + "." + key)
    _assert_replay(metrics, expected, "metrics")
    points = (torch.arange(512, dtype=torch.float64, device=device)[:, None]+.5)/512
    energy = {}
    for key, stage in (("energy_before", "stage1"), ("energy_after", "stage2")):
        energy[key] = float(lower_energy(saved[stage]["state"], saved[stage]["control"], points, config.problem()).detach().cpu())
    _assert_replay(manifest.get("refinement"), energy, "refinement")
    if energy["energy_after"] > energy["energy_before"] + 1e-12:
        raise ValueError("obstacle saved stage 2 increased lower energy")
    if manifest.get("stage2_control_unchanged") is not True:
        raise ValueError("obstacle stage 2 control preservation flag differs")
    return dict(verified=True, stages=2, metrics=expected, refinement=energy,
                stage2_optimizer_progress=saved["stage2"]["optimizer_progress"],
                budget_completion_semantics=BUDGET_COMPLETION_SEMANTICS,
                stage2_control_unchanged=True, global_optimum_certified=False)
