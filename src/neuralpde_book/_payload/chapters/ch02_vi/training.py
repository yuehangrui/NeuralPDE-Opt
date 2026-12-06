"""Actual Adam/L-BFGS training and strict portable reload for Chapter 2.5.

Each invocation trains a fresh coordinate network in a new result directory.
The final iterate is retained; validation is diagnostic and does not select it.
Interrupted optimizer states are retained, but this module does not promise an
exact-resumption CLI.  This is separate from the frozen Chapter 2 Poisson runs.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import time

import torch

from neuralpde_ch02.mesh import make_mesh
from neuralpde_ch02.models import CoordinateMLP

from .core import NonnegativeVIField, ProximalObjective, VIProblem, _nonnegative
from .metrics import evaluate_vi


PAYLOAD = Path(__file__).resolve().parents[2]
# Float64 CPU/CUDA reload consistency, not scientific-accuracy acceptance.
OBJECTIVE_RELOAD_RTOL = 1e-8
OBJECTIVE_RELOAD_ATOL = 1e-10


@dataclass(frozen=True)
class RunConfig:
    kind: str = "obstacle"
    seed: int = 0
    width: int = 32
    depth: int = 3
    adam_steps: int = 2000
    lbfgs_steps: int = 300
    lbfgs_block: int = 25
    learning_rate: float = .001
    train_n: int = 80
    quadrature_order: int = 6
    validation_n: int = 157
    validation_order: int = 8
    tau: float = .1
    alpha: float = 2.
    log_every: int = 100
    device: str = "cpu"
    ansatz: str = "linear"

    def __post_init__(self):
        problem = VIProblem(self.kind, self.alpha)
        object.__setattr__(self, "alpha", problem.alpha)
        if self.ansatz not in ("linear", "nonnegative_square"):
            raise ValueError("ansatz must be linear or nonnegative_square")
        if self.ansatz == "nonnegative_square" and self.kind == "l1" and self.alpha < 1:
            raise ValueError("nonnegative L1 ansatz is certified here only for alpha>=1")
        for key, minimum in (("seed", 0), ("width", 1), ("depth", 1),
                             ("adam_steps", 0), ("lbfgs_steps", 0),
                             ("lbfgs_block", 1), ("train_n", 2),
                             ("quadrature_order", 1), ("validation_n", 2),
                             ("validation_order", 1), ("log_every", 1)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(key+" must be an integer >= "+str(minimum))
        for key in ("tau", "learning_rate"):
            object.__setattr__(self, key, _nonnegative(getattr(self, key), key, positive=True))
        object.__setattr__(self, "alpha", _nonnegative(self.alpha, "alpha"))
        try:
            parsed = torch.device(self.device)
        except (TypeError, RuntimeError) as error:
            raise ValueError("invalid training device") from error
        if parsed.type not in ("cpu", "cuda"):
            raise ValueError("this representative solver supports cpu/cuda")


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity():
    """Hash the actual VI solver and its shared numerical dependencies."""
    paths = ["chapters/ch02_vi/"+name for name in ("core.py", "metrics.py", "training.py", "cli.py")]
    paths += ["src/neuralpde_ch02/models.py", "src/neuralpde_ch02/mesh.py"]
    return {name: _sha(PAYLOAD/name) for name in paths}


def _config_id(config):
    return hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()


def _device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("this representative solver supports cpu/cuda")
    return device


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _portable_weights(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _write_torch(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def build_model(config):
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    field = CoordinateMLP if config.ansatz == "linear" else NonnegativeVIField
    return field(VIProblem(config.kind, config.alpha), config.width, config.depth).double()


def run_one(config, output):
    """Train a real fresh network, save final weights, then verify CPU reload."""
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    device = _device(config.device)
    output = Path(output).resolve()
    if output == PAYLOAD or any(base == output or base in output.parents
                                for base in (PAYLOAD/"chapters", PAYLOAD/"src")):
        raise ValueError("choose a results directory outside the source tree")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("VI output must be a new or empty directory: "+str(output))
    output.mkdir(parents=True, exist_ok=True)
    config_id, sources = _config_id(config), source_identity()
    _write_json(output/"config.json", asdict(config))
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    problem = VIProblem(config.kind, config.alpha)
    model = build_model(config).to(device=device, dtype=torch.float64)
    points, weights, _ = make_mesh(1, config.train_n).quadrature(config.quadrature_order)
    objective = ProximalObjective(
        problem, torch.as_tensor(points.reshape(-1, 1), dtype=torch.float64, device=device),
        torch.as_tensor(weights.reshape(-1, 1), dtype=torch.float64, device=device), tau=config.tau)
    adam = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=config.lbfgs_block,
                              max_eval=3*config.lbfgs_block, history_size=50,
                              tolerance_grad=1e-11, tolerance_change=1e-14,
                              line_search_fn="strong_wolfe")
    progress = dict(adam_done=0, lbfgs_done=0, objective_evaluations=0, config_id=config_id)
    history = []

    def loss_value():
        progress["objective_evaluations"] += 1
        loss = objective(model)
        if not bool(torch.isfinite(loss)) or bool(loss < 0):
            raise FloatingPointError("VI training loss must be finite and nonnegative")
        return loss

    def persist(model_sha256=None):
        _write_json(output/"history.json", history)
        _write_torch(output/"checkpoint.pt", dict(
            config_id=config_id, source_sha256=sources, model_sha256=model_sha256,
            model=_portable_weights(model), adam=adam.state_dict(), lbfgs=lbfgs.state_dict(),
            progress=dict(progress), history=list(history), history_sha256=_sha(output/"history.json")))

    def log(stage):
        loss = float(loss_value().detach().cpu())
        history.append(dict(stage=stage, **progress, loss=loss))
        print(f"VI {config.kind} {stage} Adam={progress['adam_done']} "
              f"LBFGS_budget={progress['lbfgs_done']} loss={loss:.6e}", flush=True)
        persist()

    log("initial")
    _sync(device)
    started = time.perf_counter()
    for step in range(config.adam_steps):
        adam.zero_grad(set_to_none=True)
        loss = loss_value()
        loss.backward()
        if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
               for parameter in model.parameters()):
            raise FloatingPointError("nonfinite VI parameter gradient")
        adam.step()
        progress["adam_done"] = step+1
        if (step+1) % config.log_every == 0 or step+1 == config.adam_steps:
            log("adam")
    while progress["lbfgs_done"] < config.lbfgs_steps:
        count = min(config.lbfgs_block, config.lbfgs_steps-progress["lbfgs_done"])
        lbfgs.param_groups[0]["max_iter"] = count
        lbfgs.param_groups[0]["max_eval"] = 3*count

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            loss = loss_value()
            loss.backward()
            return loss

        lbfgs.step(closure)
        progress["lbfgs_done"] += count
        log("lbfgs")
    _sync(device)
    progress["training_wall_seconds"] = time.perf_counter()-started
    first = next(iter(model.parameters()))
    progress["lbfgs_actual_iterations"] = int(lbfgs.state.get(first, {}).get("n_iter", 0))
    _write_torch(output/"model.pt", _portable_weights(model))
    persist(model_sha256=_sha(output/"model.pt"))
    # Reconstruct from the files on CPU, so reported final metrics already
    # exercise the same strict portable reload used by independent evaluation.
    result = evaluate_run(output, device="cpu")
    _write_json(output/"metrics.json", result)
    return result


def _validate_completed_journal(output, config, checkpoint):
    """Check the required journal and actual optimizer counters at completion."""
    try:
        history = json.loads((output/"history.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("missing or invalid VI history") from error
    if (not isinstance(history, list) or history != checkpoint.get("history")
            or checkpoint.get("history_sha256") != _sha(output/"history.json")):
        raise ValueError("VI checkpoint/history identity mismatch")
    progress = checkpoint.get("progress")
    if not isinstance(progress, dict):
        raise ValueError("invalid VI progress")
    for key, expected in (("adam_done", config.adam_steps), ("lbfgs_done", config.lbfgs_steps)):
        if type(progress.get(key)) is not int or progress[key] != expected:
            raise ValueError("VI training budget is incomplete: "+key)
    expected_schedule = [("initial", 0, 0)]
    expected_schedule += [("adam", min(end, config.adam_steps), 0)
                          for end in range(config.log_every, config.adam_steps+config.log_every,
                                           config.log_every)]
    expected_schedule += [("lbfgs", config.adam_steps, min(end, config.lbfgs_steps))
                          for end in range(config.lbfgs_block, config.lbfgs_steps+config.lbfgs_block,
                                           config.lbfgs_block)]
    if len(history) != len(expected_schedule):
        raise ValueError("incomplete VI history schedule")
    previous_evaluations = -1
    for row, (stage, adam_step, lbfgs_budget) in zip(history, expected_schedule):
        if (not isinstance(row, dict) or row.get("stage") != stage
                or type(row.get("adam_done")) is not int or row["adam_done"] != adam_step
                or type(row.get("lbfgs_done")) is not int or row["lbfgs_done"] != lbfgs_budget
                or row.get("config_id") != checkpoint["config_id"]
                or isinstance(row.get("loss"), bool) or not isinstance(row.get("loss"), (int, float))
                or not math.isfinite(row["loss"]) or row["loss"] < 0):
            raise ValueError("invalid VI history schedule or diagnostic")
        evaluations = row.get("objective_evaluations")
        if type(evaluations) is not int or evaluations <= previous_evaluations:
            raise ValueError("invalid VI history evaluation counter")
        previous_evaluations = evaluations
    if progress.get("objective_evaluations") != previous_evaluations:
        raise ValueError("VI final evaluation counter differs from history")
    adam, lbfgs = checkpoint.get("adam"), checkpoint.get("lbfgs")
    if not isinstance(adam, dict) or not isinstance(lbfgs, dict):
        raise ValueError("missing VI optimizer states")
    try:
        adam_ids = [key for group in adam["param_groups"] for key in group["params"]]
        lbfgs_ids = [key for group in lbfgs["param_groups"] for key in group["params"]]
        if len(adam_ids) != len(checkpoint["model"]) or adam_ids != lbfgs_ids:
            raise ValueError("VI optimizer parameter inventory differs")
        expected_state = set(adam_ids) if config.adam_steps else set()
        if set(adam["state"]) != expected_state:
            raise ValueError("VI Adam state inventory differs")
        for key in expected_state:
            if float(adam["state"][key]["step"]) != config.adam_steps:
                raise ValueError("VI actual Adam step counter differs")
        lbfgs_state = lbfgs["state"].get(lbfgs_ids[0], {})
        iterations = lbfgs_state.get("n_iter", 0)
        evaluations = lbfgs_state.get("func_evals", 0)
    except (KeyError, IndexError, TypeError, OverflowError) as error:
        raise ValueError("invalid VI optimizer counter state") from error
    if (type(iterations) is not int or not 0 <= iterations <= config.lbfgs_steps
            or type(evaluations) is not int or evaluations < iterations
            or type(progress.get("lbfgs_actual_iterations")) is not int
            or progress["lbfgs_actual_iterations"] != iterations
            or progress["objective_evaluations"] != config.adam_steps+evaluations+len(history)):
        raise ValueError("VI actual optimizer counters disagree with history")
    seconds = progress.get("training_wall_seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid VI training time")


def _training_objective_value(model, config):
    """Recompute the saved final model on the original training quadrature.

    This is outside the optimizer closure and does not increment the persisted
    training evaluation counters. No reference labels or cached metrics are read.
    """
    device = next(model.parameters()).device
    points, weights, _ = make_mesh(1, config.train_n).quadrature(config.quadrature_order)
    problem = VIProblem(config.kind, config.alpha)
    objective = ProximalObjective(
        problem, torch.as_tensor(points.reshape(-1, 1), dtype=torch.float64, device=device),
        torch.as_tensor(weights.reshape(-1, 1), dtype=torch.float64, device=device), tau=config.tau)
    with torch.enable_grad():
        value = float(objective(model).detach().cpu())
    if not math.isfinite(value) or value < 0:
        raise ValueError("recomputed VI training objective must be finite and nonnegative")
    return value


def _final_objective_audit(model, config, checkpoint):
    recorded = checkpoint["history"][-1]["loss"]
    recomputed = _training_objective_value(model, config)
    if not math.isclose(recomputed, recorded, rel_tol=OBJECTIVE_RELOAD_RTOL,
                        abs_tol=OBJECTIVE_RELOAD_ATOL):
        raise ValueError("VI final training objective differs from the post-update history loss")
    return dict(recorded=recorded, recomputed=recomputed,
                absolute_difference=abs(recomputed-recorded),
                relative_tolerance=OBJECTIVE_RELOAD_RTOL, absolute_tolerance=OBJECTIVE_RELOAD_ATOL,
                evaluation="post_update_on_training_quadrature", verified=True)


def _load(output, device, *, return_objective_audit=False):
    output = Path(output).resolve()
    if not all((output/name).is_file() for name in ("config.json", "checkpoint.pt", "model.pt", "history.json")):
        raise ValueError("incomplete VI run: config, checkpoint, portable model and history are required")
    try:
        config = RunConfig(**json.loads((output/"config.json").read_text(encoding="utf-8")))
    except (TypeError, ValueError) as error:
        raise ValueError("invalid VI run configuration") from error
    try:
        checkpoint = torch.load(output/"checkpoint.pt", map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError("invalid VI checkpoint") from error
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("progress"), dict):
        raise ValueError("invalid VI checkpoint schema")
    config_id = _config_id(config)
    if checkpoint.get("config_id") != config_id or checkpoint["progress"].get("config_id") != config_id:
        raise ValueError("VI configuration identity changed")
    if checkpoint.get("source_sha256") != source_identity():
        raise ValueError("VI source identity changed")
    if checkpoint.get("model_sha256") != _sha(output/"model.pt"):
        raise ValueError("VI portable model identity changed")
    if checkpoint["progress"]["adam_done"] != config.adam_steps or checkpoint["progress"]["lbfgs_done"] != config.lbfgs_steps:
        raise ValueError("VI training budget is incomplete")
    _validate_completed_journal(output, config, checkpoint)
    weights = torch.load(output/"model.pt", map_location="cpu", weights_only=True)
    if set(weights) != set(checkpoint["model"]):
        raise ValueError("VI checkpoint model keys disagree")
    for key, value in weights.items():
        if not bool(torch.isfinite(value).all()) or not torch.equal(value, checkpoint["model"][key]):
            raise ValueError("VI checkpoint and portable weights disagree")
    model = build_model(config)
    try:
        model.load_state_dict(weights)
    except RuntimeError as error:
        raise ValueError("VI model architecture and weights disagree") from error
    model.to(device=_device(device))
    model.eval()
    audit = _final_objective_audit(model, config, checkpoint)
    if return_objective_audit:
        return model, config, checkpoint, audit
    return model, config, checkpoint


def load_run(output, device="cpu"):
    """Reject changed source/config/weights and return a portable neural field."""
    model, config, _ = _load(output, device)
    return model, config


def evaluate_run(output, device="cpu"):
    """Reload and independently recompute metrics; never read cached metrics."""
    model, config, checkpoint, objective_audit = _load(output, device, return_objective_audit=True)
    problem = VIProblem(config.kind, config.alpha)
    result = evaluate_vi(model, problem, n=config.validation_n,
                         order=config.validation_order, tau=config.tau)
    refined = evaluate_vi(model, problem, n=2*config.validation_n+1,
                          order=config.validation_order+2, tau=config.tau)
    for label, key in (("l2", "l2_abs"), ("h1", "h1_semi_abs")):
        result["quadrature_"+label+"_relative_change"] = abs(refined[key]-result[key])/max(result[key], 1e-14)
    result["quadrature_energy_absolute_change"] = abs(refined["energy"]-result["energy"])
    result["quadrature_prox_relative_change"] = abs(refined["prox_residual_scaled_l2"]-result["prox_residual_scaled_l2"])/max(result["prox_residual_scaled_l2"], 1e-14)
    result["tau_checks_scaled_l2"] = {
        str(tau): evaluate_vi(model, problem, n=config.validation_n,
                             order=config.validation_order, tau=tau)["prox_residual_scaled_l2"]
        for tau in (config.tau/2, config.tau*2)}
    result.update(
        source_sha256=checkpoint["source_sha256"],
        model_sha256=checkpoint["model_sha256"], seed=config.seed, alpha=config.alpha,
        n_params=sum(parameter.numel() for parameter in model.parameters()), ansatz=config.ansatz,
        training_device=config.device, evaluation_device=str(next(model.parameters()).device),
        dtype="float64", final_training_loss=objective_audit["recomputed"],
        final_training_loss_recorded=objective_audit["recorded"], training_objective_audit=objective_audit,
        **checkpoint["progress"],
    )
    if not all(math.isfinite(value) for value in result.values() if isinstance(value, (int, float))):
        raise ValueError("nonfinite VI evaluation")
    return result
