"""One experiment entry point for the paper's frozen study."""

import argparse
import sys


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="wolfbench")
    parser.add_argument("command", choices=["society"], help="prepare, plan, run, analyze or trace")
    parser.parse_args(args[:1])
    from .society.cli import main as society

    return society(args[1:])
