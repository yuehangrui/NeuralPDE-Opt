"""Command-line entry points for fresh sparse-control runs and verification."""

import argparse
import json

from .workflow import Config, study, train, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "study"):
        sub = commands.add_parser(command)
        sub.add_argument("--output", required=True)
        sub.add_argument("--seed", type=int, default=11,
                         help="training seed; study always runs the frozen seeds 11,29,47")
        sub.add_argument("--train-n", type=int, default=64)
        sub.add_argument("--eval-n", type=int, nargs="+", default=[96, 192])
        sub.add_argument("--iterations", type=int, default=140)
        sub.add_argument("--width", type=int, default=16)
        if command == "train":
            sub.add_argument("--device", default="cpu", help="training device: cpu, cuda, or cuda:N")
    check = commands.add_parser("verify")
    check.add_argument("--output", required=True)
    check.add_argument("--device", default="cpu", help="inference device: cpu, cuda, or cuda:N")
    check.add_argument("--require-pass", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "verify":
        result = verify(args.output, device=args.device)
        require_pass = args.require_pass
    else:
        config = Config(seed=args.seed, train_n=args.train_n, eval_n=tuple(args.eval_n),
                        iterations=args.iterations, width=args.width)
        result = (train(args.output, config, device=args.device)
                  if args.command == "train" else study(args.output, config))
        require_pass = args.command == "study"
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 2 if require_pass and not result["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
