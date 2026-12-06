"""Fresh training and fixed-artifact evaluation for chapter 2 structured PDEs."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .solver import Config, evaluate_run, train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    train_parser = actions.add_parser("train", help="fit a fresh structured neural PDE model")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--mode", choices=("xpinn", "multiscale", "mixed", "data"))
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--device", choices=("cpu", "cuda"))
    train_parser.add_argument("--observation-mode", choices=("clean", "noisy"))
    train_parser.add_argument("--noise-sigma", type=float)
    train_parser.add_argument("--output", required=True)
    evaluate_parser = actions.add_parser("evaluate", help="reload one fixed model and recompute all gates")
    evaluate_parser.add_argument("--output", required=True)
    evaluate_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluate_parser.add_argument("--require-scientific", action="store_true",
                                 help="return exit status 2 when any frozen acceptance gate fails")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.action == "train":
        raw_config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        config = Config(**raw_config)
        overrides = {key: getattr(args, key) for key in
                     ("mode", "seed", "device", "observation_mode", "noise_sigma")
                     if getattr(args, key) is not None}
        result = train(replace(config, **overrides), args.output)
    else:
        result = evaluate_run(args.output, device=args.device)
        if args.require_scientific and not result["scientific_pass"]:
            print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
            return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
