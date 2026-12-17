"""CLI tests that must not load model weights."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from smart_waste_sorter.cli import build_parser, main, resolve_model


class TestCli(unittest.TestCase):
    def test_missing_image_exits_2_without_traceback(self):
        self.assertEqual(main(["detect", "no-such-image.jpg"]), 2)

    def test_parser_defaults(self):
        args = build_parser().parse_args(["detect"])
        self.assertEqual(args.conf, 0.25)
        self.assertFalse(args.save)

    def test_resolve_model_prefers_explicit(self):
        self.assertEqual(resolve_model("weights/custom.pt").name, "custom.pt")


if __name__ == "__main__":
    unittest.main()
