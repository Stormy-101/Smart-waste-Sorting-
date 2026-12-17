"""Tests for class->bin mapping (no model weights needed)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from smart_waste_sorter.bins import UNKNOWN_BIN, WASTE_CLASS_TO_BIN, bin_for_class


class TestBinMapping(unittest.TestCase):
    def test_all_32_dataset_classes_mapped(self):
        self.assertEqual(len(WASTE_CLASS_TO_BIN), 32)
        for name in WASTE_CLASS_TO_BIN:
            self.assertNotEqual(bin_for_class(name), UNKNOWN_BIN, name)

    def test_material_groups(self):
        cases = {
            "BIODEGRADABLE": "biodegradable",
            "CARDBOARD": "cardboard",
            "CLOTH": "cloth",
            "GLASS bottle": "glass",
            "METAL spoon": "metal",
            "PAPER cup": "paper",
            "PLASTIC bag": "plastic",
        }
        for name, expected in cases.items():
            self.assertEqual(bin_for_class(name), expected, name)

    def test_unseen_material_prefix_fallback(self):
        self.assertEqual(bin_for_class("GLASS shard"), "glass")
        self.assertEqual(bin_for_class("PLASTIC whatever"), "plastic")

    def test_coco_fallback_and_unknown(self):
        self.assertEqual(bin_for_class("banana"), "biodegradable")
        self.assertEqual(bin_for_class("person"), UNKNOWN_BIN)
        self.assertEqual(bin_for_class(""), UNKNOWN_BIN)


if __name__ == "__main__":
    unittest.main()
