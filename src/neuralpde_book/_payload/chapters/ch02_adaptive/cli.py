"""Command-line entry points for fixed-sampling and accumulating RAR runs."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .solver import RunConfig, evaluate_run, paired_study, train, verify, verify_study


def _config(path, seed=None, kind=None, device=None):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    # The representative file also documents the paired-seed schedule.
    values.pop("seeds", None)
    config = RunConfig(**values)
    overrides = {name: value for name, value in
                 (("seed", seed), ("kind", kind), ("device", device)) if value is not None}
    return replace(config, **overrides) if overrides else config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("train", "study"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--seed", type=int)
        command.add_argument("--kind", choices=("fixed", "rar"))
        command.add_argument("--device", choices=("cpu", "cuda"))
        command.add_argument("--output", required=True)
    for name in ("evaluate", "verify", "study-verify"):
        command = commands.add_parser(name)
        command.add_argument("--output", required=True)
        command.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.action in ("train", "study"):
        config = _config(args.config, args.seed, args.kind, args.device)
        result = train(config, args.output) if args.action == "train" else paired_study(config, args.output)
    elif args.action == "study-verify":
        result = verify_study(args.output, device=args.device)
    elif args.action == "verify":
        result = verify(args.output, device=args.device)
    else:
        result = evaluate_run(args.output, device=args.device)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), flush=True)
    if args.action == "study-verify":
        if not result.get("traceability_passed", False) or not all(
                result.get(arm, {}).get("accuracy", {}).get("passed", False)
                for arm in ("fixed", "rar")):
            return 2
    elif args.action in ("evaluate", "verify"):
        if not result.get("traceability_passed", False) or not result.get("accuracy", {}).get("passed", False):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
