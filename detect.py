"""Detect waste in an image and print the sorting-bin decision.

Usage:
    python detect.py [image] [--model PATH] [--conf 0.25] [--save] [--json FILE]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from smart_waste_sorter.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["detect", *sys.argv[1:]]))
