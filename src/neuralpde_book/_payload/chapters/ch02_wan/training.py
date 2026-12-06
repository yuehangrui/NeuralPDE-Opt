"""Reproducible WAN training, portable artifacts and strict fixed-field reload."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch

from neuralpde_ch02.models import CoordinateMLP
from neuralpde_ch02.problems import Poisson

from .core import RBFAdversary, ascent_step, descent_step, refresh_head, weak_quotient
from .metrics import evaluate_pair, gauss_rule


PAYLOAD = Path(__file__).resolve().parents[2]
ARTIFACT_SCHEMA = "ch02-wan-variable-projection-v1"


@dataclass(frozen=True)
class RunConfig:
    seed: int = 17
    width: int = 24
    depth: int = 3
    test_width: int = 8
    train_points: int = 96
    eval_points: int = 257
    fd_cells: int = 1024
    rounds: int = 16
    ascent_steps: int = 3
    descent_steps: int = 25
    ascent_rate: float = .03
    probe_count: int = 16

    def __post_init__(self):
        for key, minimum in (("seed", 0), ("width", 1), ("depth", 1),
                             ("test_width", 1), ("train_points", 2),
                             ("eval_points", 2), ("fd_cells", 4), ("rounds", 1),
                             ("ascent_steps", 1), ("descent_steps", 1), ("probe_count", 1)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(key+" must be an integer >= "+str(minimum))
        if self.train_points <= self.test_width:
            raise ValueError("training quadrature must have more points than test features")
        if self.eval_points <= self.probe_count:
            raise ValueError("evaluation quadrature must resolve the independent probes")
        if isinstance(self.ascent_rate, bool) or not math.isfinite(self.ascent_rate) or self.ascent_rate <= 0:
            raise ValueError("ascent_rate must be positive and finite")


def make_pair(config):
    """Seed and construct the actual hard-lift tanh trial and nonlinear test."""
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    # Isolate initialization from callers' random streams, and do not use labels.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        trial = CoordinateMLP(Poisson(1), config.width, config.depth).double()
        adversary = RBFAdversary(config.test_width).double()
    return trial, adversary


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity():
    """Relative identities cover this solver and every shared numerical source."""
    paths = ["chapters/ch02_wan/"+name for name in
             ("__init__.py", "core.py", "metrics.py", "training.py", "cli.py")]
    paths += ["src/neuralpde_ch02/"+name for name in ("models.py", "problems.py")]
    return {name: _sha(PAYLOAD/name) for name in paths}


def _write_json(path, content):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(content, sort_keys=True, indent=2, allow_nan=False)+"\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def _write_weights(path, model):
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save({key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, temporary)
    os.replace(temporary, path)


def run_one(config, output):
    """Train the final iterate and persist both fields before strict evaluation."""
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    output = Path(output).resolve()
    if output == PAYLOAD or any(base == output or base in output.parents
                                for base in (PAYLOAD/"chapters", PAYLOAD/"src")):
        raise ValueError("choose an artifact directory outside the source tree")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("WAN output must be a new or empty directory: "+str(output))
    output.mkdir(parents=True, exist_ok=True)
    sources = source_identity()
    _write_json(output/"config.json", asdict(config))
    trial, adversary = make_pair(config)
    points, weights = gauss_rule(config.train_points)
    history = []
    started = time.perf_counter()
    for round_index in range(config.rounds):
        before = float(weak_quotient(trial, adversary, points, weights).detach())
        ascents = [ascent_step(trial, adversary, points, weights, rate=config.ascent_rate)
                   for _ in range(config.ascent_steps)]
        after_ascent = float(weak_quotient(trial, adversary, points, weights).detach())
        descent = descent_step(trial, adversary, points, weights, iterations=config.descent_steps)
        # Record the descent against precisely the saved ascent-stage direction.
        after_descent = float(weak_quotient(trial, adversary, points, weights).detach())
        history.append(dict(round=round_index+1, before_ascent=before,
                            after_ascent=after_ascent, after_descent=after_descent,
                            ascent_change=after_ascent-before,
                            descent_change=after_descent-after_ascent,
                            reduced_after_descent=descent["after"], ascents=ascents,
                            descent=descent))
        _write_json(output/"history.json", history)
    # Make the persisted final test the final trial's best linear response; this
    # is part of training, never part of independent evaluate/reload.
    final_game_value = refresh_head(trial, adversary, points, weights)
    training_seconds = time.perf_counter()-started
    _write_weights(output/"model.pt", trial)
    _write_weights(output/"adversary.pt", adversary)
    artifact_names = ("config.json", "history.json", "model.pt", "adversary.pt")
    provenance = dict(schema=ARTIFACT_SCHEMA, source_sha256=sources,
                      artifact_sha256={name: _sha(output/name) for name in artifact_names},
                      dtype="float64", device="cpu", completed_rounds=len(history),
                      final_game_value=final_game_value, training_wall_seconds=training_seconds,
                      torch_version=str(torch.__version__))
    _write_json(output/"provenance.json", provenance)
    result = evaluate_run(output)
    _write_json(output/"metrics.json", result)
    return result


def _load(output):
    output = Path(output).resolve()
    required = ("config.json", "history.json", "model.pt", "adversary.pt", "provenance.json")
    if not all((output/name).is_file() for name in required):
        raise ValueError("incomplete WAN artifact")
    try:
        provenance = json.loads((output/"provenance.json").read_text(encoding="utf-8"))
        if provenance.get("schema") != ARTIFACT_SCHEMA:
            raise ValueError("unknown WAN artifact schema")
        if provenance.get("source_sha256") != source_identity():
            raise ValueError("WAN source identity changed")
        expected_names = {"config.json", "history.json", "model.pt", "adversary.pt"}
        digests = provenance.get("artifact_sha256", {})
        if set(digests) != expected_names or any(_sha(output/name) != digests[name] for name in expected_names):
            raise ValueError("WAN artifact identity changed")
        config = RunConfig(**json.loads((output/"config.json").read_text(encoding="utf-8")))
        history = json.loads((output/"history.json").read_text(encoding="utf-8"))
        if len(history) != config.rounds or provenance.get("completed_rounds") != config.rounds:
            raise ValueError("WAN training budget is incomplete")
        if [record["round"] for record in history] != list(range(1, config.rounds+1)):
            raise ValueError("WAN history is incomplete")
        trial, adversary = make_pair(config)
        for filename, model in (("model.pt", trial), ("adversary.pt", adversary)):
            state = torch.load(output/filename, map_location="cpu", weights_only=True)
            if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor)
                                                     and bool(torch.isfinite(value).all())
                                                     for value in state.values()):
                raise ValueError("invalid WAN weights")
            model.load_state_dict(state, strict=True)
            model.eval()
    except (KeyError, TypeError, RuntimeError, OSError, json.JSONDecodeError) as error:
        raise ValueError("invalid WAN artifact") from error
    return trial, adversary, config, provenance


def load_run(output):
    """Return both reconstructed fields after source/byte-level integrity checks."""
    trial, adversary, config, _ = _load(output)
    return trial, adversary, config


def scientific_acceptance(report):
    """Frozen per-seed scientific criteria; never used for optimizer selection."""
    return dict(l2=report["l2_rel"] <= .01, h1_seminorm=report["h1_semi_rel"] <= .03,
                boundary=report["boundary_max"] <= 1e-12,
                fd_l2=report["fd_l2_rel"] <= .011,
                # The independent finite-difference reference is itself a
                # numerical object.  A network agreeing with a coarse FD
                # solve must not pass while that reference is inaccurate.
                fd_reference=report["fd_reference_l2_abs"] <= 1e-3,
                quadrature=report["quadrature_gap"] <= 1e-6)


def evaluate_run(output):
    """Strict reload and fresh independent metrics; cached metrics are not read."""
    trial, adversary, config, provenance = _load(output)
    report = evaluate_pair(trial, adversary, train_points=config.train_points,
                           eval_points=config.eval_points, fd_cells=config.fd_cells,
                           probe_count=config.probe_count)
    report.update(seed=config.seed, dtype="float64", device="cpu", rounds=config.rounds,
                  trial_parameters=sum(parameter.numel() for parameter in trial.parameters()),
                  test_parameters=sum(parameter.numel() for parameter in adversary.parameters()),
                  source_sha256=provenance["source_sha256"],
                  artifact_sha256=provenance["artifact_sha256"],
                  training_wall_seconds=provenance["training_wall_seconds"])
    report["scientific_checks"] = scientific_acceptance(report)
    report["scientific_pass"] = all(report["scientific_checks"].values())
    return report
