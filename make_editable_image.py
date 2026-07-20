#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from editable_image.cli import main  # noqa: E402


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if not arguments:
        arguments = ["convert", "--help"]
    elif arguments[0] not in {"convert", "models"}:
        arguments.insert(0, "convert")
    raise SystemExit(main(arguments))
