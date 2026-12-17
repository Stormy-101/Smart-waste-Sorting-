# Smart Waste Sorter

YOLO-based waste sorter prototype: detect waste in an image and decide which
bin it belongs to (biodegradable, cardboard, cloth, glass, metal, paper,
plastic).

## Current status — read this first

| Piece | State |
|---|---|
| Detection code | Works (`detect.py` / CLI below) |
| Dataset | Roboflow *general-waste* v4, 32 classes, 14,648 train / 2,098 valid / 1,042 test images (local only, git-ignored) |
| Model weights | **Stock `yolo11n.pt` (COCO classes)** — not trained on waste yet, so bin decisions are a demo only. Train a waste model (below) and copy it to `models/best.pt`. |

The 32 fine classes overlap (e.g. `GLASS` vs `GLASS bottle`, `METAL paper`
looks mislabelled). `src/smart_waste_sorter/bins.py` collapses them to sorter
bins. For a v2 model consider training directly on the 7 coarse bins.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .          # ultralytics + torch, Pillow, PyYAML
```

Dataset (optional, needed for training): download
<https://universe.roboflow.com/mcl2/general-waste-data/dataset/4> and unzip to
`datasets/raw/general-waste/` so `train/images`, `valid/images`, `test/images`
exist there. `configs/data.yaml` is the tracked, corrected config.

## Usage

```powershell
# Environment + model classes (formerly predict.py)
python predict.py

# Detect + sorting decision (default image: datasets/test_images/waste.jpg)
python detect.py
python detect.py path\to\image.jpg --conf 0.4 --save --json result.json

# Train a waste model, then use it automatically
python train.py --epochs 50            # add --device 0 for GPU
copy runs\train\waste-yolo11n\weights\best.pt models\best.pt
python detect.py path\to\image.jpg     # now picks models/best.pt
```

Equivalent module/CLI forms: `python -m smart_waste_sorter detect ...`,
`smart-waste-sorter detect ...`. Exit codes: `0` ok, `2` missing
image/model/dataset (message on stderr, no traceback).

## Tests

```powershell
pip install -e ".[dev]"
python -m pytest        # or: python -m unittest discover -s tests
```

## Layout

```
detect.py / predict.py / train.py   thin root wrappers (kept for compatibility)
src/smart_waste_sorter/
  bins.py       32 fine classes -> 7 sorter bins (+ COCO fallback)
  detector.py   WasteSorter: detections + bin decision (summed confidence)
  cli.py        detect / doctor / train commands, cwd-independent paths
  train.py      validates configs/data.yaml, then fine-tunes YOLO
configs/data.yaml   canonical dataset config
models/             fine-tuned weights (git-ignored; best.pt auto-detected)
datasets/           raw data + test images (git-ignored)
tests/              unit tests (fake model, no weights download needed)
```

## Next steps

1. Train v1 on the 32 classes, evaluate per-class AP on `valid/`, then
   retrain on the 7 coarse bins.
2. Add a camera/Conveyor input and actuator control keyed off
   `SortResult.decision` in `detector.py`.
3. Export to ONNX for deployment (`model.export(format="onnx")`).
