"""Map fine-grained detector classes to coarse sorter bins.

The Roboflow general-waste dataset (see configs/data.yaml) has 32 overlapping
fine classes (e.g. ``GLASS`` and ``GLASS bottle``). A sorter only needs a bin
decision, so every class is mapped to one of a small set of bins here. The
mapping is explicit for the 32 dataset classes, falls back to a prefix rule
for ``<MATERIAL> ...`` names, and covers the few unambiguous COCO classes the
stock ``yolo11n.pt`` can report (used only until a waste model is trained).
"""

UNKNOWN_BIN = "general"

# Exact mapping for the 32 classes in configs/data.yaml (order there matters
# for label files; this dict is keyed by name only).
WASTE_CLASS_TO_BIN: dict[str, str] = {
    "BIODEGRADABLE": "biodegradable",
    "CARDBOARD": "cardboard",
    "CLOTH": "cloth",
    "GLASS": "glass",
    "GLASS bottle": "glass",
    "GLASS bowl": "glass",
    "GLASS broken": "glass",
    "GLASS cap": "glass",
    "GLASS jar": "glass",
    "GLASS plate": "glass",
    "GLASS water": "glass",
    "METAL": "metal",
    "METAL Jar": "metal",
    "METAL cane": "metal",
    "METAL cap": "metal",
    "METAL knife": "metal",
    "METAL paper": "metal",
    "METAL plate": "metal",
    "METAL scissor": "metal",
    "METAL sheet": "metal",
    "METAL spoon": "metal",
    "PAPER": "paper",
    "PAPER cup": "paper",
    "PLASTIC": "plastic",
    "PLASTIC bag": "plastic",
    "PLASTIC bottle": "plastic",
    "PLASTIC can": "plastic",
    "PLASTIC cane": "plastic",
    "PLASTIC cap": "plastic",
    "PLASTIC cup": "plastic",
    "PLASTIC plate": "plastic",
    "PLASTIC wrapper": "plastic",
}

# Unambiguous COCO (yolo11n.pt) classes, from the base pretrained model.
COCO_CLASS_TO_BIN: dict[str, str] = {
    "banana": "biodegradable",
    "apple": "biodegradable",
    "sandwich": "biodegradable",
    "orange": "biodegradable",
    "broccoli": "biodegradable",
    "carrot": "biodegradable",
    "hot dog": "biodegradable",
    "pizza": "biodegradable",
    "donut": "biodegradable",
    "cake": "biodegradable",
    "cup": "plastic",
    "backpack": "cloth",
    "handbag": "cloth",
    "tie": "cloth",
    "suitcase": "cloth",
}

MATERIAL_PREFIX_TO_BIN: dict[str, str] = {
    "GLASS": "glass",
    "METAL": "metal",
    "PLASTIC": "plastic",
    "PAPER": "paper",
}


def bin_for_class(class_name: str) -> str:
    """Return the sorter bin for a detector class name."""
    if class_name in WASTE_CLASS_TO_BIN:
        return WASTE_CLASS_TO_BIN[class_name]
    if class_name in COCO_CLASS_TO_BIN:
        return COCO_CLASS_TO_BIN[class_name]
    prefix = class_name.split()[0].upper() if class_name.split() else ""
    return MATERIAL_PREFIX_TO_BIN.get(prefix, UNKNOWN_BIN)
