"""Command line for the fixed-grid Chapter 2 PINN/gPINN representative."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from .training import RunConfig, evaluate_run, train, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--method", choices=("pinn", "gpinn"))
    train_parser.add_argument("--gamma-g", type=float)
    for name in ("evaluate", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--output", required=True)
        command.add_argument("--device", choices=("cpu",), default="cpu")
    args = parser.parse_args(argv)
    if args.action == "train":
        values = json.loads(Path(args.config).read_text(encoding="utf-8"))
        config = RunConfig(**values)
        overrides = {
            key: value for key, value in
            (("seed", args.seed), ("method", args.method), ("gamma_g", args.gamma_g))
            if value is not None
        }
        if overrides:
            config = replace(config, **overrides)
        result = train(config, args.output)
    elif args.action == "verify":
        result = verify(args.output, device=args.device)
    else:
        result = evaluate_run(args.output, device=args.device)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), flush=True)
    if args.action in ("evaluate", "verify") and not result.get("accuracy", {}).get("passed", False):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
