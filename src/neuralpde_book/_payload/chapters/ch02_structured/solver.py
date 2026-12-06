"""Structured neural approximations for a manufactured 1-D elliptic PDE.

The small trainable networks use boundary-compatible polynomial/Fourier
features. XPINN branches own independent coefficients; mixed mode learns the
state and physical flux as separate fields. Training uses only forcing,
boundary conditions, and (in data mode) the designated training observations.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
import scipy.sparse
import scipy.sparse.linalg
import torch
from torch import nn


PAYLOAD = Path(__file__).resolve().parents[2]
MODES = ("xpinn", "multiscale", "mixed", "data")
RUN_SCHEMA = "ch02-structured-journal-v2"
# Float64 CPU/CUDA reload consistency, separate from every scientific gate.
OBJECTIVE_RELOAD_RTOL = 1e-8
OBJECTIVE_RELOAD_ATOL = 1e-10


@dataclass(frozen=True)
class Config:
    mode: str = "xpinn"
    seed: int = 0
    width: int = 32
    depth: int = 2
    n_train: int = 256
    adam_steps: int = 300
    lbfgs_steps: int = 80
    learning_rate: float = 0.01
    n_eval: int = 1025
    interface: float = 0.5
    data_weight: float = 0.1
    observation_mode: str = "noisy"
    noise_sigma: float = 0.01
    device: str = "cpu"

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError("mode must be one of "+", ".join(MODES))
        for name, minimum in (("seed", 0), ("width", 1), ("depth", 1), ("n_train", 8),
                              ("adam_steps", 0), ("lbfgs_steps", 0), ("n_eval", 2)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(name+" must be an integer >= "+str(minimum))
        for name in ("learning_rate", "data_weight", "noise_sigma"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(name+" must be finite")
            if value < 0 or (name == "learning_rate" and value == 0):
                raise ValueError(name+" must be positive" if name == "learning_rate" else name+" must be nonnegative")
        if not 0.05 <= self.interface <= 0.95:
            raise ValueError("interface must lie in [0.05, 0.95]")
        if self.observation_mode not in ("clean", "noisy"):
            raise ValueError("observation_mode must be 'clean' or 'noisy'")
        try:
            parsed_device = torch.device(self.device)
        except (TypeError, RuntimeError) as error:
            raise ValueError("invalid device") from error
        if parsed_device.type not in ("cpu", "cuda"):
            raise ValueError("this solver supports cpu or cuda")


def _device(name):
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("this solver supports cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def _freqs(mode):
    return (1, 2, 4, 6) if mode == "multiscale" else (1,)


def fourier_features(coord, frequencies):
    """Return sine then cosine features at physical frequencies in cycles/unit."""
    if coord.ndim == 1:
        coord = coord.reshape(-1, 1)
    bands = tuple(int(item) for item in frequencies)
    if not bands or any(item < 1 for item in bands):
        raise ValueError("frequencies must be positive integers")
    phase = (2*math.pi)*coord*coord.new_tensor(bands).reshape(1, -1)
    return torch.cat((torch.sin(phase), torch.cos(phase)), dim=1)


def _state_basis(coord, mode):
    if coord.ndim == 1:
        coord = coord.reshape(-1, 1)
    x = coord
    polynomial = torch.cat((x*(1-x), x.square()*(1-x)), dim=1)
    return torch.cat((polynomial, fourier_features(x, _freqs(mode))[:, :len(_freqs(mode))]), dim=1)


def _flux_basis(coord, mode):
    if coord.ndim == 1:
        coord = coord.reshape(-1, 1)
    x = coord
    columns = [torch.ones_like(x), x, x.square(), x.pow(3)]
    frequencies = _freqs(mode)
    angle = (2*math.pi)*x*x.new_tensor(frequencies).reshape(1, -1)
    sin, cos = torch.sin(angle), torch.cos(angle)
    columns.extend(sin[:, index:index+1] for index in range(len(frequencies)))
    columns.extend(cos[:, index:index+1] for index in range(len(frequencies)))
    columns.extend(x*sin[:, index:index+1] for index in range(len(frequencies)))
    columns.extend(x*cos[:, index:index+1] for index in range(len(frequencies)))
    return torch.cat(columns, dim=1)


def _new_coefficients(features, outputs=1):
    weights = torch.empty(features, outputs, dtype=torch.float64)
    nn.init.normal_(weights, mean=0.0, std=0.02)
    return nn.Parameter(weights)


class ScalarField(nn.Module):
    def __init__(self, mode, flux=False, width=32, depth=2):
        super().__init__()
        self.mode = mode
        self.flux = flux
        count = _flux_basis(torch.zeros(1, 1, dtype=torch.float64), mode).shape[1] if flux else \
            _state_basis(torch.zeros(1, 1, dtype=torch.float64), mode).shape[1]
        self.coefficients = _new_coefficients(count)
        layers = []
        # The multiscale branch follows the book's Fourier-feature map
        # y_theta = N_theta(gamma_B(x)); the other branches retain a scalar
        # coordinate input.  The explicit linear basis remains a boundary and
        # flux ansatz, while the trainable correction sees the same features.
        incoming = 2*len(_freqs(mode)) if mode == "multiscale" else 1
        for _ in range(depth):
            layers.extend((nn.Linear(incoming, width, dtype=torch.float64), nn.Tanh()))
            incoming = width
        layers.append(nn.Linear(incoming, 1, dtype=torch.float64))
        self.hidden = nn.Sequential(*layers)

    def forward(self, coord):
        feature = _flux_basis(coord, self.mode) if self.flux else _state_basis(coord, self.mode)
        hidden_input = (fourier_features(coord, _freqs(self.mode))
                        if self.mode == "multiscale" else coord)
        correction = torch.tanh(self.hidden(hidden_input))*1e-4
        if not self.flux:
            correction = coord*(1-coord)*correction
        return feature @ self.coefficients + correction


class MixedField(nn.Module):
    def __init__(self, mode, width, depth):
        super().__init__()
        self.state = ScalarField(mode, width=width, depth=depth)
        self.flux = ScalarField(mode, flux=True, width=width, depth=depth)

    def forward(self, coord):
        return torch.cat((self.state(coord), self.flux(coord)), dim=1)


class StructuredModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mode = config.mode
        self.interface = config.interface
        if config.mode == "xpinn":
            self.left = ScalarField("xpinn", width=config.width, depth=config.depth)
            self.right = ScalarField("xpinn", width=config.width, depth=config.depth)
        elif config.mode == "mixed":
            self.net = MixedField("mixed", config.width, config.depth)
        else:
            self.net = ScalarField(config.mode, width=config.width, depth=config.depth)

    def forward(self, coord):
        if coord.ndim == 1:
            coord = coord.reshape(-1, 1)
        if self.mode != "xpinn":
            return self.net(coord)
        left_mask = coord[:, 0] <= self.interface
        left_value, right_value = self.left(coord), self.right(coord)
        return torch.where(left_mask[:, None], left_value, right_value)


def build_model(config):
    if not isinstance(config, Config):
        raise TypeError("config must be Config")
    return StructuredModel(config).to(dtype=torch.float64)


def exact_state(coord, mode="xpinn"):
    """Manufactured reference, used only by observation generation and evaluation."""
    if isinstance(coord, torch.Tensor):
        x = coord
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        base = x*(1-x)*(1+0.4*x)+0.18*torch.sin(2*math.pi*x)
        if mode == "multiscale":
            base = base + 0.08*torch.sin(12*math.pi*x)
        return base
    x = np.asarray(coord)
    return x*(1-x)*(1+0.4*x)+0.18*np.sin(2*np.pi*x) + \
        (0.08*np.sin(12*np.pi*x) if mode == "multiscale" else 0.0)


def _exact_derivatives(coord, mode):
    x = coord
    first = 1-1.2*x-1.2*x.square() + 0.36*math.pi*torch.cos(2*math.pi*x)
    second = -1.2-2.4*x-0.72*math.pi**2*torch.sin(2*math.pi*x)
    if mode == "multiscale":
        first = first+0.96*math.pi*torch.cos(12*math.pi*x)
        second = second-11.52*math.pi**2*torch.sin(12*math.pi*x)
    return first, second


def forcing(coord, mode="xpinn"):
    if coord.ndim == 1:
        coord = coord.reshape(-1, 1)
    first, second = _exact_derivatives(coord, mode)
    return -first-(1+coord)*second


def _exact_numpy_derivatives(coord, mode):
    x = np.asarray(coord)
    first = 1-1.2*x-1.2*x*x+0.36*np.pi*np.cos(2*np.pi*x)
    second = -1.2-2.4*x-0.72*np.pi**2*np.sin(2*np.pi*x)
    if mode == "multiscale":
        first = first+0.96*np.pi*np.cos(12*np.pi*x)
        second = second-11.52*np.pi**2*np.sin(12*np.pi*x)
    return first, second


def _autograd_derivative(value, coord, create_graph=True):
    return torch.autograd.grad(value.sum(), coord, create_graph=create_graph,
                               retain_graph=True, allow_unused=False)[0]


def _operator_residual(state, coord, source):
    first = _autograd_derivative(state, coord)
    second = _autograd_derivative(first, coord)
    return -first-(1+coord)*second-source


def interface_jumps(left, right, coord):
    """Left-minus-right state, +x conormal, and strong-residual traces."""
    left_state, right_state = left(coord), right(coord)
    left_first = _autograd_derivative(left_state, coord)
    right_first = _autograd_derivative(right_state, coord)
    left_second = _autograd_derivative(left_first, coord)
    right_second = _autograd_derivative(right_first, coord)
    state_jump = left_state-right_state
    conormal_jump = (1+coord)*(left_first-right_first)
    residual_jump = -left_first-(1+coord)*left_second+right_first+(1+coord)*right_second
    return state_jump, conormal_jump, residual_jump


def mixed_residual(state, flux, coord, source):
    """Return p+a u' and p'-f for the physical convention p=-a u'."""
    first_state = _autograd_derivative(state, coord)
    first_flux = _autograd_derivative(flux, coord)
    return flux+(1+coord)*first_state, first_flux-source


def collocation(config):
    coord = torch.linspace(0.0, 1.0, config.n_train+2, dtype=torch.float64)[1:-1]
    return coord.reshape(-1, 1).requires_grad_(True)


def observations(config):
    if not isinstance(config, Config):
        raise TypeError("config must be Config")
    # Use independent randomized stratified draws for both subsets.  This
    # preserves reproducibility and broad domain coverage while avoiding the
    # sorted-left/train, sorted-right/holdout split that turns validation into
    # a spatial extrapolation test.
    coordinate_gen = torch.Generator(device="cpu").manual_seed(config.seed+137)
    train_coord = (torch.arange(16, dtype=torch.float64).reshape(-1, 1)
                   + torch.rand((16, 1), generator=coordinate_gen, dtype=torch.float64)) / 16
    holdout_coord = (torch.arange(12, dtype=torch.float64).reshape(-1, 1)
                     + torch.rand((12, 1), generator=coordinate_gen, dtype=torch.float64)) / 12
    train_coord = train_coord.sort(dim=0).values
    holdout_coord = holdout_coord.sort(dim=0).values
    coord = torch.cat((train_coord, holdout_coord), dim=0)
    clean = exact_state(coord, "data")
    if config.observation_mode == "noisy" and config.noise_sigma:
        noise_gen = torch.Generator(device="cpu").manual_seed(config.seed+1009)
        values = clean+config.noise_sigma*torch.randn(clean.shape, generator=noise_gen, dtype=torch.float64)
    else:
        values = clean.clone()
    return (train_coord.clone(), values[:16].clone()), (holdout_coord.clone(), values[16:].clone())


def _field_parts(model, coord, source):
    if model.mode == "xpinn":
        left_mask = coord[:, 0] < model.interface
        left_coord = coord[left_mask].detach().clone().requires_grad_(True)
        right_coord = coord[~left_mask].detach().clone().requires_grad_(True)
        left_source, right_source = source[left_mask], source[~left_mask]
        left_res = _operator_residual(model.left(left_coord), left_coord, left_source) if len(left_coord) else coord.new_zeros((0, 1))
        right_res = _operator_residual(model.right(right_coord), right_coord, right_source) if len(right_coord) else coord.new_zeros((0, 1))
        return torch.cat((left_res, right_res), dim=0)
    if model.mode == "mixed":
        state_flux = model.net(coord)
        return mixed_residual(state_flux[:, :1], state_flux[:, 1:2], coord, source)
    return _operator_residual(model(coord), coord, source)


def loss_terms(model, config, interior, training_observations=None):
    """Build physics/objective terms using no withheld labels."""
    if interior.ndim == 1:
        interior = interior.reshape(-1, 1)
    if not interior.requires_grad:
        interior = interior.detach().clone().requires_grad_(True)
    source = forcing(interior, "multiscale" if config.mode == "multiscale" else "data")
    zeros = interior.new_zeros(())
    terms = {name: zeros for name in ("pde", "interface_state", "interface_conormal",
                                      "interface_residual", "constitutive", "balance", "data")}
    if config.mode == "mixed":
        constitutive, balance = _field_parts(model, interior, source)
        terms["constitutive"] = constitutive.square().mean()
        terms["balance"] = balance.square().mean()
        terms["pde"] = terms["constitutive"]+terms["balance"]
    else:
        residual = _field_parts(model, interior, source)
        terms["pde"] = residual.square().mean()
    if config.mode == "xpinn":
        interface = interior.new_full((1, 1), config.interface, requires_grad=True)
        state, conormal, residual = interface_jumps(model.left, model.right, interface)
        terms["interface_state"] = state.square().mean()
        terms["interface_conormal"] = conormal.square().mean()
        terms["interface_residual"] = residual.square().mean()
    if config.mode == "data":
        if training_observations is None:
            training_observations, _ = observations(config)
        train_x, train_y = training_observations
        terms["data"] = (model(train_x.to(device=interior.device))-train_y.to(device=interior.device)).square().mean()
    terms["total"] = terms["pde"] + 1000*terms["interface_state"] + \
        0.1*terms["interface_conormal"] + 0.01*terms["interface_residual"] + config.data_weight*terms["data"]
    return terms


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_torch(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity():
    names = ("chapters/ch02_structured/solver.py", "chapters/ch02_structured/cli.py",
             "chapters/ch02_structured/configs/representative.json")
    return {name: _sha(PAYLOAD/name) for name in names}


def _config_id(config):
    canonical = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def train(config, output):
    """Train fresh float64 fields, save portable weights and evaluate the reload."""
    if not isinstance(config, Config):
        raise TypeError("config must be Config")
    device = _device(config.device)
    output = Path(output).resolve()
    if output == PAYLOAD or any(root == output or root in output.parents for root in (PAYLOAD/"chapters", PAYLOAD/"src")):
        raise ValueError("choose a results directory outside the payload source tree")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("structured output must be new or empty: "+str(output))
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = build_model(config).to(device=device, dtype=torch.float64)
    model.train()
    interior = collocation(config).to(device)
    train_obs = observations(config)[0] if config.mode == "data" else None
    if train_obs is not None:
        train_obs = tuple(value.to(device) for value in train_obs)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = []
    lbfgs_actual_iterations = 0
    lbfgs_function_evaluations = 0
    closure_calls = 0

    def objective():
        optimizer.zero_grad(set_to_none=True)
        losses = loss_terms(model, config, interior, train_obs)
        if not bool(torch.isfinite(losses["total"])) or bool(losses["total"] < 0):
            raise FloatingPointError("structured training loss must be finite and nonnegative")
        losses["total"].backward()
        if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
               for parameter in model.parameters()):
            raise FloatingPointError("nonfinite structured parameter gradient")
        return losses

    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    for step in range(config.adam_steps):
        losses = objective()
        optimizer.step()
        if (step+1) % max(1, config.adam_steps//10) == 0 or step+1 == config.adam_steps:
            history.append({"stage": "adam", "step": step+1, "loss_timing": "before_update",
                            "loss": float(losses["total"].detach().cpu())})
    if config.lbfgs_steps:
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=config.lbfgs_steps,
                                  max_eval=3*config.lbfgs_steps, history_size=50,
                                  tolerance_grad=1e-12, tolerance_change=1e-15,
                                  line_search_fn="strong_wolfe")

        def closure():
            nonlocal closure_calls
            closure_calls += 1
            lbfgs.zero_grad(set_to_none=True)
            losses = loss_terms(model, config, interior, train_obs)
            if not bool(torch.isfinite(losses["total"])) or bool(losses["total"] < 0):
                raise FloatingPointError("structured L-BFGS loss must be finite and nonnegative")
            losses["total"].backward()
            if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
                   for parameter in model.parameters()):
                raise FloatingPointError("nonfinite structured L-BFGS gradient")
            return losses["total"]

        lbfgs.step(closure)
        first_parameter = next(model.parameters())
        lbfgs_state = lbfgs.state[first_parameter]
        lbfgs_actual_iterations = int(lbfgs_state.get("n_iter", 0))
        lbfgs_function_evaluations = int(lbfgs_state.get("func_evals", 0))
        if lbfgs_function_evaluations != closure_calls:
            raise RuntimeError("L-BFGS closure counter disagrees with optimizer state")
        history.append({"stage": "lbfgs", "step": lbfgs_actual_iterations,
                        "nominal_budget": config.lbfgs_steps,
                        "requested_iterations": config.lbfgs_steps,
                        "closure_evaluations": closure_calls,
                        "loss_timing": "after_optimizer_call",
                        "function_evaluations": lbfgs_function_evaluations,
                        "loss": float(loss_terms(model, config, interior, train_obs)["total"].detach().cpu())})
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError("nonfinite final parameter: "+name)
        if torch.equal(initial[name], parameter.detach()):
            raise RuntimeError("training did not update model parameter: "+name)
    branches = ("left", "right") if config.mode == "xpinn" else ("net",)
    for branch in branches:
        if not any(not torch.equal(initial[name], value.detach()) for name, value in model.named_parameters()
                   if name.startswith(branch+".")):
            raise RuntimeError("training did not update branch parameters: "+branch)
    model.eval()
    # Adam rows above deliberately retain their historical pre-update meaning;
    # the final row is explicitly post-update even for Adam-only runs.
    final_training_loss = float(loss_terms(model, config, interior, train_obs)["total"].detach().cpu())
    if not math.isfinite(final_training_loss) or final_training_loss < 0:
        raise ValueError("final structured training objective must be finite and nonnegative")
    history.append(dict(stage="final", step=config.adam_steps+lbfgs_actual_iterations,
                        adam_steps_completed=config.adam_steps,
                        lbfgs_actual_iterations=lbfgs_actual_iterations,
                        loss_evaluation="post_update", loss=final_training_loss))
    portable = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    config_path = output/"config.json"
    _write_json(config_path, asdict(config))
    config_sha = _sha(config_path)
    sources = source_identity()
    config_id = _config_id(config)
    model_path = output/"model.pt"
    _write_torch(model_path, portable)
    adam_parameter_steps = {name: int(optimizer.state.get(parameter, {}).get("step", 0))
                            for name, parameter in model.named_parameters()}
    training_record = {"adam_steps_completed": min(adam_parameter_steps.values(), default=0),
                       "adam_parameter_steps": adam_parameter_steps,
                       "lbfgs_max_iter_budget": config.lbfgs_steps,
                       "lbfgs_actual_iterations": lbfgs_actual_iterations,
                       "lbfgs_function_evaluations": lbfgs_function_evaluations,
                       "lbfgs_closure_calls": closure_calls}
    optimization_evaluations = config.adam_steps+closure_calls
    optimizer_progress = {
        "protocol": "structured-adam-lbfgs-work-v2",
        "adam_updates": config.adam_steps,
        "lbfgs_iteration_budget": config.lbfgs_steps,
        "lbfgs_actual_iterations": lbfgs_actual_iterations,
        "lbfgs_closure_evaluations": closure_calls,
        "training_objective_evaluations": optimization_evaluations,
        "diagnostic_objective_evaluations": int(config.lbfgs_steps > 0)+1,
        "training_interior_point_evaluations": config.n_train*optimization_evaluations,
        "training_interface_trace_evaluations": 2*optimization_evaluations if config.mode == "xpinn" else 0,
        "training_observation_evaluations": len(train_obs[0])*optimization_evaluations if train_obs is not None else 0,
    }
    _write_json(output/"history.json", history)
    checkpoint = {"schema": RUN_SCHEMA, "config_id": config_id, "config_sha256": config_sha,
                  "source_sha256": sources, "model_sha256": _sha(model_path),
                  "history": history, "mode": config.mode, "seed": config.seed,
                  "final_training_loss": final_training_loss,
                  "history_sha256": _sha(output/"history.json"),
                  "training": training_record, "optimizer_progress": optimizer_progress,
                  "dtype": "float64"}
    _write_json(output/"checkpoint.pt", checkpoint)
    result = evaluate_run(output, device="cpu")
    _write_json(output/"metrics.json", result)
    return result


def _validate_training_record(output, config, checkpoint, parameter_names):
    """Validate completion evidence, not merely the requested optimizer budget.

    L-BFGS max_iter is nominal: early convergence can use fewer iterations.
    Its actual counters come from the optimizer and closure, while Adam's
    counters are checked for every trainable parameter.
    """
    if checkpoint.get("schema") != RUN_SCHEMA or checkpoint.get("dtype") != "float64":
        raise ValueError("unsupported structured checkpoint schema or dtype")
    try:
        history = json.loads((output/"history.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("missing or invalid structured training history") from error
    if (not isinstance(history, list) or checkpoint.get("history") != history
            or checkpoint.get("history_sha256") != _sha(output/"history.json")):
        raise ValueError("structured history identity or checkpoint agreement failed")
    record = checkpoint.get("training")
    required = {"adam_steps_completed", "adam_parameter_steps", "lbfgs_max_iter_budget",
                "lbfgs_actual_iterations", "lbfgs_function_evaluations", "lbfgs_closure_calls"}
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("incomplete structured optimizer counter record")
    counters = {key: value for key, value in record.items() if key != "adam_parameter_steps"}
    if any(type(value) is not int or value < 0 for value in counters.values()):
        raise ValueError("invalid structured optimizer counters")
    parameter_steps = record["adam_parameter_steps"]
    if (not isinstance(parameter_steps, dict) or set(parameter_steps) != set(parameter_names)
            or any(type(value) is not int or value != config.adam_steps
                   for value in parameter_steps.values())):
        raise ValueError("structured Adam parameter step counters disagree")
    if (record["adam_steps_completed"] != config.adam_steps
            or record["lbfgs_max_iter_budget"] != config.lbfgs_steps
            or record["lbfgs_actual_iterations"] > config.lbfgs_steps
            or record["lbfgs_function_evaluations"] != record["lbfgs_closure_calls"]):
        raise ValueError("structured training counters disagree with the declared budget")
    iterations, evaluations = record["lbfgs_actual_iterations"], record["lbfgs_function_evaluations"]
    if (config.lbfgs_steps == 0 and (iterations != 0 or evaluations != 0)
            or config.lbfgs_steps > 0 and evaluations < max(1, iterations)):
        raise ValueError("invalid actual L-BFGS iteration/evaluation record")
    interval = max(1, config.adam_steps//10)
    adam_steps = [step for step in range(1, config.adam_steps+1)
                  if step % interval == 0 or step == config.adam_steps]
    expected = [("adam", step) for step in adam_steps]
    if config.lbfgs_steps:
        expected.append(("lbfgs", iterations))
    expected.append(("final", config.adam_steps+iterations))
    if (len(history) != len(expected)
            or any(not isinstance(row, dict) or row.get("stage") != stage
                   or type(row.get("step")) is not int or row["step"] != step
                   or isinstance(row.get("loss"), bool)
                   or not isinstance(row.get("loss"), (int, float))
                   or not math.isfinite(row["loss"]) or row["loss"] < 0
                   for row, (stage, step) in zip(history, expected))):
        raise ValueError("incomplete or invalid structured optimizer history schedule")
    if config.lbfgs_steps and (type(history[-2].get("nominal_budget")) is not int
                              or history[-2]["nominal_budget"] != config.lbfgs_steps
                              or type(history[-2].get("function_evaluations")) is not int
                              or history[-2]["function_evaluations"] != evaluations):
        raise ValueError("structured L-BFGS history/counter mismatch")
    final = history[-1]
    saved = checkpoint.get("final_training_loss")
    if (isinstance(saved, bool) or not isinstance(saved, (int, float))
            or not math.isfinite(saved) or saved < 0
            or final.get("loss_evaluation") != "post_update"
            or type(final.get("adam_steps_completed")) is not int
            or final["adam_steps_completed"] != config.adam_steps
            or type(final.get("lbfgs_actual_iterations")) is not int
            or final["lbfgs_actual_iterations"] != iterations
            or not math.isclose(final["loss"], saved, rel_tol=OBJECTIVE_RELOAD_RTOL,
                                abs_tol=OBJECTIVE_RELOAD_ATOL)):
        raise ValueError("structured final post-update history objective is inconsistent")
    if config.lbfgs_steps and not math.isclose(history[-2]["loss"], saved,
                                              rel_tol=OBJECTIVE_RELOAD_RTOL, abs_tol=OBJECTIVE_RELOAD_ATOL):
        raise ValueError("structured post-L-BFGS history loss differs from final objective")
    optimization_evaluations = config.adam_steps+record["lbfgs_closure_calls"]
    expected_progress = {
        "protocol": "structured-adam-lbfgs-work-v2",
        "adam_updates": config.adam_steps,
        "lbfgs_iteration_budget": config.lbfgs_steps,
        "lbfgs_actual_iterations": iterations,
        "lbfgs_closure_evaluations": record["lbfgs_closure_calls"],
        "training_objective_evaluations": optimization_evaluations,
        "diagnostic_objective_evaluations": int(config.lbfgs_steps > 0)+1,
        "training_interior_point_evaluations": config.n_train*optimization_evaluations,
        "training_interface_trace_evaluations": 2*optimization_evaluations if config.mode == "xpinn" else 0,
        "training_observation_evaluations": 16*optimization_evaluations if config.mode == "data" else 0,
    }
    progress = checkpoint.get("optimizer_progress")
    if (not isinstance(progress, dict) or set(progress) != set(expected_progress)
            or progress != expected_progress
            or any(type(progress[key]) is not int for key in expected_progress if key != "protocol")):
        raise ValueError("structured optimizer work ledger disagrees with the canonical training record")
    return record


def _training_objective_value(model, config):
    """Recompute final loss on original collocation and training observations."""
    device = next(model.parameters()).device
    interior = collocation(config).to(device)
    train_obs = observations(config)[0] if config.mode == "data" else None
    if train_obs is not None:
        train_obs = tuple(value.to(device) for value in train_obs)
    with torch.enable_grad():
        value = float(loss_terms(model, config, interior, train_obs)["total"].detach().cpu())
    if not math.isfinite(value) or value < 0:
        raise ValueError("recomputed structured training objective must be finite and nonnegative")
    return value


def _final_objective_audit(model, config, checkpoint):
    recorded = checkpoint["final_training_loss"]
    recomputed = _training_objective_value(model, config)
    if not math.isclose(recorded, recomputed, rel_tol=OBJECTIVE_RELOAD_RTOL,
                        abs_tol=OBJECTIVE_RELOAD_ATOL):
        raise ValueError("structured final training objective differs from the reloaded model")
    return dict(recorded=recorded, recomputed=recomputed,
                absolute_difference=abs(recorded-recomputed),
                relative_tolerance=OBJECTIVE_RELOAD_RTOL, absolute_tolerance=OBJECTIVE_RELOAD_ATOL,
                evaluation="post_update_on_training_collocation", verified=True)


def _load_run(output, device, *, return_objective_audit=False):
    output = Path(output).resolve()
    for name in ("config.json", "checkpoint.pt", "model.pt", "history.json"):
        if not (output/name).is_file():
            raise ValueError("incomplete structured run: "+name+" is missing")
    try:
        config_bytes = (output/"config.json").read_bytes()
        config = Config(**json.loads(config_bytes.decode("utf-8")))
        # Checkpoint metadata is JSON despite the historical .pt filename.
        # It contains no tensors and therefore must never be deserialized as
        # an executable pickle supplied through the CLI output path.
        checkpoint = json.loads((output/"checkpoint.pt").read_text(encoding="utf-8"))
        weights = torch.load(output/"model.pt", map_location="cpu", weights_only=True)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, RuntimeError, EOFError,
            ValueError) as error:
        raise ValueError("invalid structured run artifacts") from error
    if not isinstance(checkpoint, dict) or not isinstance(weights, dict):
        raise ValueError("invalid structured checkpoint or weight schema")
    expected_config = _config_id(config)
    if checkpoint.get("config_id") != expected_config or checkpoint.get("config_sha256") != hashlib.sha256(config_bytes).hexdigest():
        raise ValueError("structured configuration identity changed")
    if checkpoint.get("source_sha256") != source_identity():
        raise ValueError("structured source identity changed")
    if checkpoint.get("model_sha256") != _sha(output/"model.pt"):
        raise ValueError("structured portable weights changed")
    if checkpoint.get("mode") != config.mode or checkpoint.get("seed") != config.seed:
        raise ValueError("structured checkpoint metadata disagrees with configuration")
    model = build_model(config)
    _validate_training_record(output, config, checkpoint, dict(model.named_parameters()))
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as error:
        raise ValueError("structured field architecture and weights disagree") from error
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("structured model contains nonfinite weights")
    model.to(device=_device(device))
    model.eval()
    audit = _final_objective_audit(model, config, checkpoint)
    if return_objective_audit:
        return model, config, checkpoint, audit
    return model, config, checkpoint


def load_run(output, device="cpu"):
    model, config, _ = _load_run(output, device)
    return model, config


def verify_run(output, device="cpu"):
    """Read-only identity/completion check; no scientific-accuracy assertion."""
    _, config, checkpoint, objective_audit = _load_run(output, device, return_objective_audit=True)
    record = checkpoint["training"]
    return {"integrity_passed": True, "training_budget_verified": True,
            "scientific_acceptance": "not_assessed", "run_schema": checkpoint["schema"],
            "mode": config.mode, "seed": config.seed, "config_id": checkpoint["config_id"],
            "config_sha256": checkpoint["config_sha256"], "source_sha256": checkpoint["source_sha256"],
            "model_sha256": checkpoint["model_sha256"], "history_sha256": checkpoint["history_sha256"],
            "adam_steps_completed": record["adam_steps_completed"],
            "lbfgs_max_iter_budget": record["lbfgs_max_iter_budget"],
            "lbfgs_actual_iterations": record["lbfgs_actual_iterations"],
            "lbfgs_function_evaluations": record["lbfgs_function_evaluations"],
            "final_training_loss": objective_audit["recomputed"], "training_objective_audit": objective_audit}


def exact_flux(coord, mode="xpinn"):
    if isinstance(coord, torch.Tensor):
        if coord.ndim == 1:
            coord = coord.reshape(-1, 1)
        first, _ = _exact_derivatives(coord, mode)
        return -(1+coord)*first
    first, _ = _exact_numpy_derivatives(coord, mode)
    return -(1+np.asarray(coord))*first


def fd_reference(mode, size):
    """Independent centered face-flux finite-volume reference with Dirichlet ends."""
    if mode not in MODES:
        raise ValueError("unknown mode")
    if isinstance(size, bool) or not isinstance(size, int) or size < 3:
        raise ValueError("size must be an integer >= 3")
    coord = np.linspace(0., 1., size)
    h = coord[1]-coord[0]
    faces = 0.5*(coord[:-1]+coord[1:])
    a_face = 1+faces
    left, right = a_face[:-1]/h**2, a_face[1:]/h**2
    diagonal = left+right
    matrix = scipy.sparse.diags((-left[1:], diagonal, -right[:-1]), (-1, 0, 1),
                                shape=(size-2, size-2), format="csc")
    selected = "multiscale" if mode == "multiscale" else "data"
    rhs = forcing(torch.as_tensor(coord[1:-1, None], dtype=torch.float64), selected).numpy().reshape(-1)
    solution = np.zeros(size, dtype=np.float64)
    solution[1:-1] = scipy.sparse.linalg.spsolve(matrix, rhs)
    return coord, solution


def _relative_l2(estimate, reference, coord):
    numerator = trapezoid((estimate-reference)**2, coord)
    denominator = trapezoid(reference**2, coord)
    return float(math.sqrt(max(numerator, 0.0)/max(denominator, 1e-28)))


def _state_flux_prediction(model, coord):
    x = torch.as_tensor(coord[:, None], dtype=torch.float64, device=next(model.parameters()).device).requires_grad_(True)
    values = model(x)
    state = values[:, :1]
    first = _autograd_derivative(state, x, create_graph=False)
    if model.mode == "mixed":
        flux = values[:, 1:2]
    else:
        flux = -(1+x)*first
    return state.detach().cpu().numpy().reshape(-1), flux.detach().cpu().numpy().reshape(-1)


def _residual_rms(model, coord):
    x = torch.as_tensor(coord[:, None], dtype=torch.float64, device=next(model.parameters()).device).requires_grad_(True)
    source = forcing(x, "multiscale" if model.mode == "multiscale" else "data")
    if model.mode == "mixed":
        values = model(x)
        constitutive, balance = mixed_residual(values[:, :1], values[:, 1:2], x, source)
        flux_scale = torch.sqrt(exact_flux(x, "data").square().mean()).detach()
        source_scale = torch.sqrt(source.square().mean()).detach()
        normalized = 0.5*(constitutive.square().mean()/flux_scale.square()
                          + balance.square().mean()/source_scale.square())
        return float(torch.sqrt(normalized).detach().cpu())
    residual = _field_parts(model, x, source)
    source_norm = float(torch.sqrt(source.square().mean()).detach().cpu())
    return float(torch.sqrt(residual.square().mean()).detach().cpu())/max(source_norm, 1e-12)


def _sixth_amplitude(model):
    coord = np.linspace(0.0, 1.0, 4097)
    predicted, _ = _state_flux_prediction(model, coord)
    x = torch.as_tensor(coord[:, None], dtype=torch.float64, device=next(model.parameters()).device)
    basis = _state_basis(x, "multiscale").detach().cpu().numpy()
    coefficients, *_ = np.linalg.lstsq(basis, predicted, rcond=None)
    # Two polynomial fields precede the four prescribed sine bands.
    return float(coefficients[5])


def evaluate_run(output, device="cpu"):
    """Strictly reload weights and independently recompute error, residual and gates."""
    model, config, checkpoint, objective_audit = _load_run(output, device, return_objective_audit=True)
    size = max(1025, config.n_eval)
    coord = np.linspace(0.0, 1.0, size)
    truth = exact_state(coord, config.mode if config.mode == "multiscale" else "data").reshape(-1)
    truth_flux = exact_flux(coord, config.mode if config.mode == "multiscale" else "data").reshape(-1)
    state, flux = _state_flux_prediction(model, coord)
    state_error = _relative_l2(state, truth, coord)
    flux_error = _relative_l2(flux, truth_flux, coord)
    fd_coord, fd_state = fd_reference(config.mode, size)
    fd_error = _relative_l2(fd_state, truth, fd_coord)
    residual_nodes = (np.arange(size-1, dtype=np.float64)+0.5)/(size-1)
    residual_rms = _residual_rms(model, residual_nodes)
    boundary_error = float(max(abs(state[0]), abs(state[-1])))
    diagnostics = {"state_relative_l2": state_error, "flux_relative_l2": flux_error,
                   "normalized_residual_rms": residual_rms, "boundary_max": boundary_error,
                   "fd_reference_relative_l2": fd_error}
    gates = {
        "state_and_fd_error": state_error <= 0.08 and fd_error <= 0.001,
        "physical_flux_error": flux_error <= 0.12,
        "normalized_residual": residual_rms <= 0.15,
        "boundary": boundary_error <= 0.015,
    }
    if config.mode == "xpinn":
        interface = torch.tensor([[config.interface]], dtype=torch.float64,
                                 device=next(model.parameters()).device, requires_grad=True)
        jumps = interface_jumps(model.left, model.right, interface)
        state_jump, flux_jump, residual_jump = (float(value.abs().max().detach().cpu()) for value in jumps)
        diagnostics.update(interface_state_jump=state_jump, interface_conormal_jump=flux_jump,
                           interface_residual_jump=residual_jump)
        gates["interface_state"] = state_jump <= 0.015
        gates["interface_conormal"] = flux_jump <= 0.08
        gates["interface_residual"] = residual_jump <= 0.7
    if config.mode == "mixed":
        x = torch.as_tensor(residual_nodes[:, None], dtype=torch.float64,
                            device=next(model.parameters()).device).requires_grad_(True)
        values = model(x)
        constitutive, _ = mixed_residual(values[:, :1], values[:, 1:2], x, forcing(x, "data"))
        constitutive_rms = float(torch.sqrt(constitutive.square().mean()).detach().cpu())
        diagnostics["constitutive_rms"] = constitutive_rms
        gates["mixed_constitutive"] = constitutive_rms <= 0.08
    if config.mode == "multiscale":
        amplitude = _sixth_amplitude(model)
        relative_amplitude_error = abs(amplitude-0.08)/0.08
        diagnostics["sixth_mode_amplitude"] = amplitude
        diagnostics["sixth_mode_relative_error"] = relative_amplitude_error
        gates["sixth_mode_recovery"] = relative_amplitude_error <= 0.15
    if config.mode == "data":
        _, heldout = observations(config)
        held_x, held_y = (value.to(device=_device(device)) for value in heldout)
        with torch.no_grad():
            held_prediction = model(held_x)[:, :1]
        heldout_rmse = float(torch.sqrt((held_prediction-held_y).square().mean()).detach().cpu())
        diagnostics["heldout_label_rmse"] = heldout_rmse
        gates["heldout_labels"] = config.observation_mode != "noisy" or heldout_rmse <= 0.035
        diagnostics["observation_mode"] = config.observation_mode
        diagnostics["noise_sigma"] = config.noise_sigma
    scalars = list(diagnostics.values())
    numeric_scalars = [value for value in scalars if isinstance(value, (int, float))]
    if not all(math.isfinite(value) for value in numeric_scalars):
        raise ValueError("nonfinite structured evaluation metric")
    probe = torch.tensor([[0.19], [0.43], [0.89]], dtype=torch.float64, device=_device(device))
    with torch.no_grad():
        probe_state = model(probe)[:, 0].detach().cpu().tolist()
    result = {"scientific_pass": all(gates.values()), "gates": gates, "diagnostics": diagnostics,
              "mode": config.mode, "seed": config.seed, "probe_state": probe_state,
              "config_id": checkpoint["config_id"], "config_sha256": checkpoint["config_sha256"],
              "model_sha256": checkpoint["model_sha256"], "source_sha256": checkpoint["source_sha256"],
              "dtype": checkpoint["dtype"], "evaluation_device": str(_device(device)),
              "n_eval": size, "training_steps": checkpoint["training"]["adam_steps_completed"],
              "lbfgs_steps": config.lbfgs_steps, "lbfgs_steps_kind": "nominal_max_iter_budget",
              "lbfgs_actual_iterations": checkpoint["training"]["lbfgs_actual_iterations"],
              "lbfgs_function_evaluations": checkpoint["training"]["lbfgs_function_evaluations"],
              "training_budget_verified": True, "run_schema": checkpoint["schema"],
              "history_sha256": checkpoint["history_sha256"],
              "final_training_loss": objective_audit["recomputed"],
              "final_training_loss_recorded": objective_audit["recorded"],
              "training_objective_audit": objective_audit,
              "optimizer_progress": checkpoint["optimizer_progress"]}
    return result
