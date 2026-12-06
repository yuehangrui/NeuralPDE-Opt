"""Run the installed public CPU example from any working directory."""
import argparse
from neuralpde_book.workspace import run_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    return run_demo(parser.parse_args().output)


if __name__ == '__main__':
    raise SystemExit(main())
