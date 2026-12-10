"""Entrypoint for `python -m pdf_parser`."""

import sys

from pdf_parser.driving.cli.commands import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
