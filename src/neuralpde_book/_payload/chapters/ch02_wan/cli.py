"""Fresh WAN training and strict, fixed-network independent evaluation."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .training import RunConfig, evaluate_run, run_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="train a fresh primal and adversarial network")
    train.add_argument("--config", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--seed", type=int, help="override the configured initialization seed")
    evaluate = actions.add_parser("evaluate", help="reload both fields and recompute diagnostics")
    evaluate.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "train":
        config = RunConfig(**json.loads(Path(args.config).read_text(encoding="utf-8")))
        if args.seed is not None:
            config = replace(config, seed=args.seed)
        report = run_one(config, args.output)
    else:
        report = evaluate_run(args.output)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
    # Training keeps the report available for exploratory/tiny runs.  An
    # explicit independent evaluation is an acceptance operation, so make a
    # failed scientific gate visible to batch runners through its exit code.
    if args.action == "evaluate" and report.get("scientific_pass") is not True:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
