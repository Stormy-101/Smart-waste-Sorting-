"""Fine-tune YOLO on the waste dataset (see configs/data.yaml).

Usage:
    python train.py [--epochs 50] [--imgsz 640] [--batch 16] [--device 0]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from smart_waste_sorter.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
