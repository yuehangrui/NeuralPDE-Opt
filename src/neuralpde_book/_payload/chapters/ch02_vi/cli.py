"""Explicit fresh-training and fixed-network evaluation entry points for VI."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .training import RunConfig, evaluate_run, run_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="train a fresh neural VI model")
    train.add_argument("--config", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--device", help="override configured cpu/cuda device")
    train.add_argument("--kind", choices=["obstacle", "l1"], help="override VI kind")
    train.add_argument("--seed", type=int, help="override initialization seed")
    evaluate = actions.add_parser("evaluate", help="strict reload and independent diagnostics")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "train":
        config = RunConfig(**json.loads(Path(args.config).read_text(encoding="utf-8")))
        overrides = {key: getattr(args, key) for key in ("device", "kind", "seed")
                     if getattr(args, key) is not None}
        result = run_one(replace(config, **overrides), args.output)
    else:
        result = evaluate_run(args.output, device=args.device)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
