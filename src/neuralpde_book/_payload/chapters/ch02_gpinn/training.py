"""Deterministic fixed-grid training and fail-closed artifact lifecycle."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from neuralpde_ch02.models import CoordinateMLP
from neuralpde_ch02.problems import Poisson
from .metrics import evaluate_model
from .objective import GPINNObjective, quadrature_rule


PAYLOAD = Path(__file__).resolve().parents[2]
SCHEMA = "ch02-gpinn-v1"
RUN_FILES = ("config.json", "model.pt", "checkpoint.pt", "history.json",
             "collocation.json", "metrics.json")
SOURCE_FILES = (
    "chapters/ch02_gpinn/__init__.py",
    "chapters/ch02_gpinn/cli.py",
    "chapters/ch02_gpinn/objective.py",
    "chapters/ch02_gpinn/training.py",
    "chapters/ch02_gpinn/metrics.py",
    "chapters/ch02_gpinn/accuracy.py",
    "chapters/ch02_gpinn/accuracy_profile.json",
    "chapters/ch02_gpinn/provenance.json",
    "src/neuralpde_ch02/models.py",
    "src/neuralpde_ch02/problems.py",
)


@dataclass(frozen=True)
class RunConfig:
    """Configuration for one 1-D Poisson PINN or gPINN run."""

    method: str = "gpinn"
    seed: int = 0
    width: int = 32
    depth: int = 3
    train_order: int = 32
    validation_order: int = 128
    adam_steps: int = 2000
    learning_rate: float = 1e-3
    gamma_g: float = 0.1
    device: str = "cpu"
    dtype: str = "float64"

    def __post_init__(self):
        if self.method not in ("pinn", "gpinn"):
            raise ValueError("method must be 'pinn' or 'gpinn'")
        for name, minimum in (("seed", 0), ("width", 1), ("depth", 1),
                              ("train_order", 2), ("validation_order", 3),
                              ("adam_steps", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(name + " must be an integer >= " + str(minimum))
        if self.validation_order <= self.train_order:
            raise ValueError("validation_order must exceed train_order")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if isinstance(self.gamma_g, bool) or not isinstance(self.gamma_g, (int, float)) or \
                not math.isfinite(float(self.gamma_g)) or self.gamma_g < 0:
            raise ValueError("gamma_g must be finite and nonnegative")
        if self.method == "pinn" and self.gamma_g != 0:
            raise ValueError("PINN mode requires gamma_g=0")
        if self.method == "gpinn" and self.gamma_g <= 0:
            raise ValueError("gPINN mode requires gamma_g>0")
        if self.device != "cpu":
            raise ValueError("the deterministic gPINN representative supports CPU only")
        if self.dtype != "float64":
            raise ValueError("the gPINN representative uses float64")


def build_model(config):
    """Build the shared hard-boundary coordinate model deterministically."""
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        return CoordinateMLP(Poisson(1), config.width, config.depth).to(dtype=torch.float64)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _config_id(config):
    serialized = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"),
                            allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def source_identity():
    """Hash the objective, lifecycle, provenance and reused mathematical APIs."""
    return {name: _sha(PAYLOAD / name) for name in SOURCE_FILES}


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _collocation_record(config):
    points, weights = quadrature_rule(config.train_order)
    return {
        "schema": SCHEMA,
        "rule": "Gauss-Legendre on (0,1)",
        "points": points.reshape(-1).tolist(),
        "weights": weights.reshape(-1).tolist(),
    }


def _evaluate(model, config, config_id, sources):
    return evaluate_model(model, config, config_id, sources)


def _reports_match(saved, actual):
    if isinstance(saved, dict) and isinstance(actual, dict):
        return set(saved) == set(actual) and all(
            _reports_match(saved[key], actual[key]) for key in saved
        )
    if isinstance(saved, list) and isinstance(actual, list):
        return len(saved) == len(actual) and all(
            _reports_match(left, right) for left, right in zip(saved, actual)
        )
    if isinstance(saved, (int, float)) and not isinstance(saved, bool) and \
            isinstance(actual, (int, float)) and not isinstance(actual, bool):
        return math.isclose(saved, actual, rel_tol=1e-10, abs_tol=1e-12)
    return saved == actual


def _write_run(config, output):
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("gPINN output must be new or empty: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    sources = source_identity()
    config_data = asdict(config)
    config_id = _config_id(config)
    _write_json(output / "config.json", config_data)

    points, weights = quadrature_rule(config.train_order)
    _write_json(output / "collocation.json", _collocation_record(config))
    objective = GPINNObjective(Poisson(1), points, weights, gamma_g=config.gamma_g)
    model = build_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = []
    for step in range(1, config.adam_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        terms = objective.components(model)
        if not bool(torch.isfinite(terms.total_loss)):
            raise FloatingPointError("nonfinite gPINN training loss")
        terms.total_loss.backward()
        if any(parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
               for parameter in model.parameters()):
            raise FloatingPointError("nonfinite gPINN parameter gradient")
        optimizer.step()
        history.append({
            "step": step,
            "total_loss": float(terms.total_loss.detach().cpu()),
            "pinn_loss": float(terms.pinn_loss.detach().cpu()),
            "residual_gradient_loss": float(terms.residual_gradient_loss.detach().cpu()),
        })

    model.eval()
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    torch.save(state, output / "model.pt")
    torch.save({
        "schema": SCHEMA,
        "config_id": config_id,
        "config": config_data,
        "source_sha256": sources,
        "model_sha256": _sha(output / "model.pt"),
        "optimizer": "Adam",
        "optimizer_steps": config.adam_steps,
        "optimizer_state": optimizer.state_dict(),
        "dtype": config.dtype,
    }, output / "checkpoint.pt")
    _write_json(output / "history.json", history)
    _write_json(output / "metrics.json", _evaluate(model, config, config_id, sources))
    _write_json(output / "artifact_identity.json", {
        "schema": SCHEMA,
        "config_sha256": _sha(output / "config.json"),
        "config_id": config_id,
        "source_sha256": sources,
        "files": {name: _sha(output / name) for name in RUN_FILES},
    })
    return load_run(output, device="cpu")[2]


def _load_checked(output, device="cpu"):
    if device != "cpu":
        raise ValueError("the deterministic gPINN representative supports CPU only")
    output = Path(output).resolve()
    identity_path = output / "artifact_identity.json"
    try:
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        config_bytes = (output / "config.json").read_bytes()
        config = RunConfig(**json.loads(config_bytes.decode("utf-8")))
        checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
        state = torch.load(output / "model.pt", map_location="cpu", weights_only=True)
        collocation = json.loads((output / "collocation.json").read_text(encoding="utf-8"))
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        saved_metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, RuntimeError,
            EOFError, ValueError) as error:
        raise ValueError("invalid gPINN artifacts") from error

    if not isinstance(identity, dict) or not isinstance(checkpoint, dict) or \
            not isinstance(state, dict) or not isinstance(collocation, dict) or \
            not isinstance(history, list) or not isinstance(saved_metrics, dict):
        raise ValueError("invalid gPINN artifact schema")
    expected_files = set(RUN_FILES)
    if not isinstance(identity.get("files"), dict) or \
            identity.get("schema") != SCHEMA or set(identity["files"]) != expected_files:
        raise ValueError("gPINN artifact schema mismatch")
    if identity.get("config_sha256") != hashlib.sha256(config_bytes).hexdigest():
        raise ValueError("gPINN configuration identity changed")
    config_id = _config_id(config)
    sources = source_identity()
    if identity.get("config_id") != config_id or identity.get("source_sha256") != sources:
        raise ValueError("gPINN configuration or source identity changed")
    for name, digest in identity["files"].items():
        if not (output / name).is_file() or _sha(output / name) != digest:
            raise ValueError("gPINN artifact identity changed: " + name)
    if checkpoint.get("schema") != SCHEMA or checkpoint.get("config_id") != config_id or \
            checkpoint.get("config") != asdict(config) or \
            checkpoint.get("source_sha256") != sources or \
            checkpoint.get("model_sha256") != _sha(output / "model.pt") or \
            checkpoint.get("optimizer_steps") != config.adam_steps or \
            not isinstance(checkpoint.get("optimizer_state"), dict):
        raise ValueError("gPINN checkpoint identity mismatch")
    if len(history) != config.adam_steps or \
            not all(isinstance(row, dict) for row in history) or \
            [row.get("step") for row in history] != list(range(1, config.adam_steps + 1)):
        raise ValueError("gPINN training history is incomplete")
    if collocation != _collocation_record(config):
        raise ValueError("gPINN fixed quadrature record changed")

    model = build_model(config)
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError("gPINN model weights do not match the configured model") from error
    if any(not bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
        raise ValueError("gPINN model contains nonfinite weights")
    model.eval()
    actual_metrics = _evaluate(model, config, config_id, sources)
    if not _reports_match(saved_metrics, actual_metrics):
        raise ValueError("gPINN cached metrics do not match independent reloaded evaluation")
    return model, config, actual_metrics


def train(config, output):
    """Train a fixed-grid PINN/gPINN run and verify its saved artifacts."""
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    torch.set_num_threads(1)
    return _write_run(config, output)


def load_run(output, device="cpu"):
    """Load only verified artifacts; return model, config and fresh metrics."""
    return _load_checked(output, device=device)


def evaluate_run(output, device="cpu"):
    """Recompute independent diagnostics from the verified saved model."""
    return load_run(output, device=device)[2]


def verify(output, device="cpu"):
    """Read-only verification alias for the saved run."""
    report = evaluate_run(output, device=device)
    report["verified"] = True
    return report
