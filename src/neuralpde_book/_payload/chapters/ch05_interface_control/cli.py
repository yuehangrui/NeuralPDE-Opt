"""Train, freshly evaluate, or verify the interface-control representative."""

import argparse
import json

from .training import (
    config_hash,
    evaluate_interface_control,
    load_config,
    load_model,
    problem_from_config,
    train_interface_control,
    verify,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "verify"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--points-per-side", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "train":
        report = train_interface_control(
            problem_from_config(), args.output, steps=args.steps, width=args.width,
            seed=args.seed, learning_rate=args.learning_rate,
            points_per_side=args.points_per_side, device=args.device,
        )
    elif args.action == "evaluate":
        config = load_config()
        model, problem, _ = load_model(args.output, device=args.device)
        report = {
            "config_hash": config_hash(),
            "evaluations": [
                evaluate_interface_control(model, problem, points_per_side=count)
                for count in config["evaluation"]["points_per_side"]
            ],
        }
    else:
        report = verify(args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if args.action == "verify" and not report.get("verified"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
