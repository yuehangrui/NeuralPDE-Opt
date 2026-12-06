"""Executable minimum state-splitting experiment; fresh output is mandatory."""

import argparse
from dataclasses import asdict
import json
from .problem import Config
from .reference import reference
from .training import run, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("run", help="fresh finite-budget run and independent post-selection evaluation")
    train.add_argument("--out", required=True)
    defaults = asdict(Config())
    for key, value in defaults.items():
        flag = "--" + key.replace("_", "-")
        if key == "inner":
            train.add_argument(flag, choices=("neural", "exact"), default=value)
        else:
            train.add_argument(flag, type=type(value), default=value)
    check = commands.add_parser("verify", help="verify saved inference/artifact identities without training")
    check.add_argument("out")
    ref = commands.add_parser("reference", help="independent classical upper-state QP only")
    for key in ("grid", "alpha", "cap", "source"):
        ref.add_argument("--" + key, type=type(defaults[key]), default=defaults[key])
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "run":
        out = args.pop("out")
        report = run(Config(**args), out)
    elif command == "verify":
        report = verify(args["out"])
    else:
        config = Config(**args).validate()
        _, report = reference(config.problem(), config.grid)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
