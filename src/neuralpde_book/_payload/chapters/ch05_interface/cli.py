"""Explicit standalone interface run; no existing chapter results are consumed."""

import argparse
import json
from pathlib import Path

from .problem import InterfaceProblem
from .training import train_interface, evaluate_interface, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formulation", choices=("soft", "hard"), default="hard")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "train":
        result = train_interface(InterfaceProblem(), args.output, formulation=args.formulation,
                                 steps=args.steps, width=args.width, seed=args.seed, device=args.device)
    else:
        model = load_model(args.output).to(args.device)
        result = evaluate_interface(model, model.problem, points_per_side=257)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
