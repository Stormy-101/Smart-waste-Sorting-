"""Command-line interface: detect, doctor and train."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .detector import WasteSorter


def project_root() -> Path:
    """Repo root, independent of the current working directory."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "data.yaml").exists() or (parent / "yolo11n.pt").exists():
            return parent
    return Path.cwd()


def resolve_model(explicit: str | None) -> Path:
    """Prefer an explicit path, then a fine-tuned models/best.pt, then yolo11n.pt."""
    root = project_root()
    if explicit:
        return Path(explicit) if Path(explicit).is_absolute() else root / explicit
    fine_tuned = root / "models" / "best.pt"
    if fine_tuned.is_file():
        return fine_tuned
    return root / "yolo11n.pt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smart-waste-sorter", description="Smart Waste Sorter")
    sub = parser.add_subparsers(dest="command", required=True)

    detect = sub.add_parser("detect", help="Detect waste in an image and pick a bin")
    detect.add_argument("image", nargs="?", default="datasets/test_images/waste.jpg", help="Image path (default: datasets/test_images/waste.jpg)")
    detect.add_argument("--model", default=None, help="Model weights (default: models/best.pt if present, else yolo11n.pt)")
    detect.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    detect.add_argument("--device", default=None, help="Device, e.g. cpu or 0 for GPU (default: auto)")
    detect.add_argument("--save", action="store_true", help="Save annotated image under runs/detect")
    detect.add_argument("--json", dest="json_out", default=None, help="Also write machine-readable results to this file")

    sub.add_parser("doctor", help="Print environment/model info (former predict.py)")

    train = sub.add_parser("train", help="Fine-tune YOLO on the waste dataset in configs/data.yaml")
    train.add_argument("--data", default=None, help="data.yaml (default: configs/data.yaml)")
    train.add_argument("--base", default="yolo11n.pt", help="Base weights to fine-tune from")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--device", default=None, help="e.g. cpu or 0 (default: auto)")
    train.add_argument("--name", default="waste-yolo11n")
    return parser


def _cmd_detect(args: argparse.Namespace) -> int:
    root = project_root()
    image = Path(args.image)
    if not image.is_absolute():
        image = root / image
    if not image.is_file():
        print(f"error: image not found: {image}", file=sys.stderr)
        print("Place an image there or pass one: python detect.py path/to/image.jpg", file=sys.stderr)
        return 2

    model_path = resolve_model(args.model)
    if not model_path.is_file():
        print(f"error: model weights not found: {model_path}", file=sys.stderr)
        print("Run `pip install -e .` and ensure yolo11n.pt (or models/best.pt) exists; see README.", file=sys.stderr)
        return 2

    sorter = WasteSorter(model_path, conf=args.conf, device=args.device)
    is_fine_tuned = model_path.name == "best.pt"
    if not is_fine_tuned:
        print("note: using stock yolo11n.pt (COCO classes) - sorting is a demo only until a waste model is trained (`python train.py`).")

    result = sorter.predict_image(image, save=args.save, project=root / "runs" / "detect" if args.save else None)
    print("\nDETECTION RESULTS")
    print("-" * 40)
    if not result.detections:
        print(f"No objects above confidence {args.conf:.0%}. Try a lower --conf.")
    for det in result.detections:
        print(f"Object: {det.class_name} | Confidence: {det.confidence:.2%} | Bin: {det.bin_name}")

    if result.decision:
        print(f"\nSorting decision: {result.decision.upper()} (summed confidence {result.decision_confidence:.2%})")
    elif result.detections:
        print("\nSorting decision: none - no detected item maps to a sorter bin (stock COCO model? train a waste model with `python train.py`).")
    if args.save:
        print("Annotated image saved under runs/detect/.")
    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = root / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        print(f"Results written to {out}")
    return 0


def _cmd_doctor() -> int:
    import torch
    import ultralytics

    model_path = resolve_model(None)
    print("SMART WASTE SORTER")
    print("-" * 40)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not model_path.is_file():
        print(f"error: model weights not found: {model_path}", file=sys.stderr)
        return 2
    sorter = WasteSorter(model_path)
    print(f"\nModel: {model_path}")
    print(f"Model classes: {len(sorter.names)}")
    print("\nAvailable classes:")
    for class_id, class_name in sorter.names.items():
        print(f"{class_id}: {class_name}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .train import run_training

    return run_training(
        data=args.data,
        base=args.base,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "detect":
        return _cmd_detect(args)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "train":
        return _cmd_train(args)
    return 2


def entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
