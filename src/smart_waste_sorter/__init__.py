"""Smart Waste Sorter: YOLO waste detection with a bin-sorting decision."""

from .bins import UNKNOWN_BIN, WASTE_CLASS_TO_BIN, bin_for_class
from .detector import Detection, SortResult, WasteSorter, decide_bin

__version__ = "0.2.0"

__all__ = [
    "UNKNOWN_BIN",
    "WASTE_CLASS_TO_BIN",
    "Detection",
    "SortResult",
    "WasteSorter",
    "bin_for_class",
    "decide_bin",
]
