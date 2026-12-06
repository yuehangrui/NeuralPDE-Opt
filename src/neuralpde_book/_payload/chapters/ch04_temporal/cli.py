"""Command-line lifecycle for the time-dependent FEM--NN representative."""

from __future__ import annotations

import argparse
from dataclasses import fields, replace
import json
from pathlib import Path

import torch

from .temporal import TemporalConfig, TemporalHybrid


DEFAULT_CONFIG = Path(__file__).with_name("config.json")


def _read_config(path: str | Path) -> TemporalConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(TemporalConfig)}
    values = {key: value for key, value in raw.items() if key in allowed}
    return TemporalConfig(**values).validate()


def _train(args: argparse.Namespace) -> dict:
    model = TemporalHybrid(_read_config(args.config))
    observations = model.exact_trajectory()
    if args.optimizer == "bfgs-armijo":
        from .optimization import train_bfgs
        training = train_bfgs(
            model, observations, max_iterations=args.epochs,
            initial_step=args.learning_rate, seed=args.seed,
            loss_tolerance=args.loss_tolerance, gradient_tolerance=args.gradient_tolerance,
        )
    else:
        training = model.train(
            observations, epochs=args.epochs, learning_rate=args.learning_rate, seed=args.seed,
        )
    saved = model.save_checkpoint(args.output, observations, training=training)
    return {"training": training, "checkpoint": saved}


def _evaluate(args: argparse.Namespace) -> dict:
    source = TemporalHybrid.load_checkpoint(args.checkpoint)
    config = replace(
        source.config,
        n_elements=(source.config.n_elements if args.n_elements is None else args.n_elements),
        time_steps=(source.config.time_steps if args.time_steps is None else args.time_steps),
        quadrature_order=(
            source.config.quadrature_order
            if args.quadrature_order is None
            else args.quadrature_order
        ),
    ).validate()
    model = TemporalHybrid(config)
    model._set_parameters(source.net.pack().detach())
    states = model.forward()
    reference = model.exact_trajectory()
    error = states - reference
    return {
        "source_tree_sha256": source._checkpoint_record["source_identity"]["tree_sha256"],
        "evaluation_config": {
            "n_elements": config.n_elements,
            "time_steps": config.time_steps,
            "quadrature_order": config.quadrature_order,
            "theta": config.theta,
        },
        "trajectory_relative_l2": float(
            torch.linalg.vector_norm(error) / torch.linalg.vector_norm(reference).clamp_min(1e-14)
        ),
        "trajectory_max_abs_error": float(error.abs().max()),
        "states_shape": list(states.shape),
    }


def _verify(args: argparse.Namespace) -> dict:
    result = TemporalHybrid.verify_saved_checkpoint(args.checkpoint)
    if not result["passed"]:
        raise RuntimeError("checkpoint trajectory/gradient verification failed")
    return result


def _assess(args: argparse.Namespace) -> dict:
    from .scientific import assess_checkpoint
    return assess_checkpoint(args.checkpoint)


def _operators(args: argparse.Namespace) -> dict:
    from .scientific import operator_assessment
    return operator_assessment()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="fit the closure and save an identity-bound checkpoint")
    train.add_argument("--config", default=str(DEFAULT_CONFIG))
    train.add_argument("--output", required=True)
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--learning-rate", type=float, default=1e-2)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--optimizer", choices=("gradient-descent", "bfgs-armijo"), default="gradient-descent")
    train.add_argument("--loss-tolerance", type=float, default=1e-9)
    train.add_argument("--gradient-tolerance", type=float, default=1e-7)
    train.set_defaults(handler=_train)

    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint on a chosen space/time grid")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--n-elements", type=int)
    evaluate.add_argument("--time-steps", type=int)
    evaluate.add_argument("--quadrature-order", type=int)
    evaluate.set_defaults(handler=_evaluate)

    verify = commands.add_parser("verify", help="recompute saved trajectory and gradient")
    verify.add_argument("--checkpoint", required=True)
    verify.set_defaults(handler=_verify)

    assess = commands.add_parser("assess", help="independent predeclared manufactured-solution acceptance")
    assess.add_argument("--checkpoint", required=True)
    assess.set_defaults(handler=_assess)

    operators = commands.add_parser("operators", help="independent discrete-operator correctness checks")
    operators.set_defaults(handler=_operators)

    args = parser.parse_args(argv)
    result = args.handler(args)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    gates = [result[name]["passed"] for name in ("accuracy", "operator_correctness") if name in result]
    return 0 if all(gates) else 1


if __name__ == "__main__":
    raise SystemExit(main())
