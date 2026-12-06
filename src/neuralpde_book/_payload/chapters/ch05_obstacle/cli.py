"""Explicit fresh-output two-stage obstacle-control training and verification."""
import argparse
import json

from .training import Config, train, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("train")
    run.add_argument("--output", required=True)
    for name, default in (("width",12), ("steps",500), ("batch",64), ("refine-steps",200),
                          ("evaluation-n",64), ("seed",0)):
        run.add_argument("--"+name, type=int, default=default)
    run.add_argument("--device", default="cpu")
    check = sub.add_parser("verify")
    check.add_argument("--output", required=True)
    check.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "train":
        config = Config(**{key: value for key, value in vars(args).items() if key not in ("action","output")})
        print(json.dumps(train(args.output, config), indent=2))
    else:
        print(json.dumps(verify(args.output, args.device), indent=2))


if __name__ == "__main__":
    main()
