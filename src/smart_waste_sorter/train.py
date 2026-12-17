"""Fine-tune a base YOLO model on the 32-class waste dataset."""

from __future__ import annotations

import sys
from pathlib import Path

from .cli import project_root


def _load_data_yaml(data_path: Path) -> dict:
    import yaml

    with data_path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def validate_dataset(data_path: Path) -> Path:
    """Check the dataset yaml and splits exist; return the dataset root.

    The previous yaml pointed at ``../train/images`` (i.e. outside the
    dataset folder), which Ultralytics cannot find. This validates the
    configured splits up front so training fails fast with a clear message
    instead of mid-run.
    """
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset config not found: {data_path}. "
            "Copy the Roboflow export to datasets/raw/general-waste/ (see README)."
        )
    cfg = _load_data_yaml(data_path)
    root = Path(cfg.get("path", data_path.parent))
    if not root.is_absolute():
        root = (data_path.parent / root).resolve()
    missing = []
    for split in ("train", "val"):
        key = "val" if split == "val" else "train"
        rel = cfg.get(key)
        if not rel or not (root / rel).is_dir() or not any((root / rel).glob("*")):
            missing.append(f"{key}: {rel} (under {root})")
    if missing:
        raise FileNotFoundError("Dataset splits missing/empty: " + "; ".join(missing))
    return root


def run_training(*, data: str | None = None, base: str = "yolo11n.pt", epochs: int = 50, imgsz: int = 640, batch: int = 16, device: str | None = None, name: str = "waste-yolo11n") -> int:
    root = project_root()
    data_path = Path(data) if data else root / "configs" / "data.yaml"
    if not data_path.is_absolute():
        data_path = root / data_path
    base_path = Path(base)
    if not base_path.is_absolute():
        base_path = root / base_path

    try:
        dataset_root = validate_dataset(data_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not base_path.is_file():
        print(f"error: base weights not found: {base_path}", file=sys.stderr)
        return 2

    print(f"Dataset: {dataset_root}")
    print(f"Training {base_path.name} for {epochs} epochs -> runs/train/{name}/weights/best.pt")
    from ultralytics import YOLO

    model = YOLO(str(base_path))
    kwargs: dict = {
        "data": str(data_path),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "project": str(root / "runs" / "train"),
        "name": name,
    }
    if device is not None:
        kwargs["device"] = device
    model.train(**kwargs)
    print("\nDone. Copy runs/train content to models/best.pt to use the fine-tuned model by default.")
    return 0
