"""Module entrypoint for `python -m jd_parser`."""

from jd_parser.driving.cli.commands import main

if __name__ == "__main__":
    raise SystemExit(main())
