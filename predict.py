"""Environment/model check (``doctor``), or detect if an image is given.

Usage:
    python predict.py            # doctor: versions + model classes
    python predict.py image.jpg  # same as detect.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from smart_waste_sorter.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    raise SystemExit(main(argv if argv else ["doctor"]))
