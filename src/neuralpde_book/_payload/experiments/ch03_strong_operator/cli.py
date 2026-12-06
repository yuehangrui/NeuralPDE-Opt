"""Command-line interface for the Chapter 3 strong-operator representative."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .workflow import evaluate_run, train_run, verify_run


HERE = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train one frozen seed")
    train.add_argument("--config", type=Path, default=HERE / "config.json")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    evaluate = sub.add_parser("evaluate", help="reload and evaluate unseen PDE inputs")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    verify = sub.add_parser("verify", help="verify identities and reproduce evaluation")
    verify.add_argument("--run", type=Path, required=True)
    verify.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        result = train_run(args.config, args.output, seed=args.seed, device=args.device)
    elif args.command == "evaluate":
        result = evaluate_run(args.run, device=args.device)
    else:
        result = verify_run(args.run, device=args.device)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    if args.command != "train" and (
        result.get("scientific_acceptance") == "failed"
        or ("accuracy" in result and result["accuracy"].get("passed") is not True)
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
