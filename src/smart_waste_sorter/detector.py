"""Detection + sorting decision on top of an Ultralytics YOLO model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bins import UNKNOWN_BIN, bin_for_class


@dataclass(frozen=True)
class Detection:
    class_name: str
    class_id: int
    confidence: float
    bbox: tuple[float, float, float, float] | None = None

    @property
    def bin_name(self) -> str:
        return bin_for_class(self.class_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "class": self.class_name,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 4),
            "bin": self.bin_name,
            "bbox": list(self.bbox) if self.bbox is not None else None,
        }


@dataclass
class SortResult:
    image: str
    detections: list[Detection] = field(default_factory=list)
    decision: str | None = None
    decision_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "detections": [d.to_dict() for d in self.detections],
            "decision": self.decision,
            "decision_confidence": round(self.decision_confidence, 4),
        }


def decide_bin(detections: list[Detection]) -> tuple[str | None, float]:
    """Pick a bin by summed confidence per bin (not just the top box).

    Detections that map to no known bin (``general``, e.g. COCO ``person``
    from the stock model) never win when a mappable item is present, and
    yield no decision on their own. Returns ``(bin, summed_confidence)``
    or ``(None, 0.0)``.
    """
    if not detections:
        return None, 0.0
    totals: dict[str, float] = defaultdict(float)
    for det in detections:
        if det.bin_name != UNKNOWN_BIN:
            totals[det.bin_name] += det.confidence
    if not totals:
        return None, 0.0
    best_bin, best_total = max(totals.items(), key=lambda item: item[1])
    return best_bin, best_total


def _bbox_of(box: Any) -> tuple[float, float, float, float] | None:
    xyxy = getattr(box, "xyxy", None)
    if xyxy is None or len(xyxy) == 0:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in xyxy[0].tolist())
    except (TypeError, AttributeError, ValueError):
        return None
    return (x1, y1, x2, y2)


class WasteSorter:
    """Wraps a YOLO model and turns detections into a bin decision.

    ``model`` may be injected (used by tests to avoid loading weights);
    otherwise an Ultralytics ``YOLO`` instance is created from
    ``model_path`` lazily on first use.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        conf: float = 0.25,
        device: str | None = None,
        model: Any = None,
    ) -> None:
        if not 0.0 < conf <= 1.0:
            raise ValueError(f"conf must be in (0, 1], got {conf}")
        self.model_path = Path(model_path) if model_path is not None else None
        self.conf = conf
        self.device = device
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            if self.model_path is None:
                raise ValueError("model_path is required when no model is injected")
            self._model = YOLO(str(self.model_path))
        return self._model

    @property
    def names(self) -> dict[int, str]:
        return dict(self.model.names)

    def predict_image(
        self,
        image_path: str | Path,
        *,
        save: bool = False,
        project: str | Path | None = None,
        name: str | None = None,
    ) -> SortResult:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path} "
                "(pass an existing image path, e.g. datasets/test_images/waste.jpg)"
            )
        kwargs: dict[str, Any] = {"source": str(image_path), "conf": self.conf, "save": save, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device
        if project is not None:
            kwargs["project"] = str(project)
        if name is not None:
            kwargs["name"] = name

        detections: list[Detection] = []
        for result in self.model.predict(**kwargs):
            for box in result.boxes or []:
                if box.cls is None or box.conf is None:
                    continue
                try:
                    if len(box.cls) == 0 or len(box.conf) == 0:
                        continue
                except TypeError:
                    pass
                class_id = int(box.cls[0])
                detections.append(
                    Detection(
                        class_name=self.names.get(class_id, f"class_{class_id}"),
                        class_id=class_id,
                        confidence=float(box.conf[0]),
                        bbox=_bbox_of(box),
                    )
                )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        decision, decision_confidence = decide_bin(detections)
        return SortResult(
            image=str(image_path),
            detections=detections,
            decision=decision,
            decision_confidence=decision_confidence,
        )
