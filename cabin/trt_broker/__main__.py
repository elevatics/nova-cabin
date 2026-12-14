"""``python -m cabin.trt_broker``: run the engine daemon without the rest of the application."""
from __future__ import annotations

import argparse
from pathlib import Path

from cabin.config import ROOT, Settings
from cabin.trt_broker.daemon import add_arguments, main_from_args


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cabin.trt_broker", description="Nova engine daemon")
    ap.add_argument("--env", type=Path, default=ROOT / ".env", help="path to .env file")
    add_arguments(ap)
    args = ap.parse_args(argv)
    return main_from_args(args, Settings.load(args.env if args.env.is_file() else None))


if __name__ == "__main__":
    raise SystemExit(main())
