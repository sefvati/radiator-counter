"""Tests for the visual YOLO dataset review gallery."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from ai.model_qa.visualize_dataset import build_gallery, read_boxes


class VisualizeDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.label = self.root / "sample.txt"

    def tearDown(self):
        self.temp.cleanup()

    def test_reads_only_valid_radiator_boxes(self):
        self.label.write_text(
            "0 0.5 0.5 0.4 0.4\n"
            "1 0.5 0.5 0.2 0.2\n"
            "0 nan 0.5 0.2 0.2\n"
            "0 0.1 0.5 0.4 0.4\n",
            encoding="utf-8",
        )
        boxes = read_boxes(self.label, (100, 80), ["radiator"])
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0], (0, 30, 24, 70, 56, "radiator"))

    def test_builds_gallery_and_summary(self):
        image_dir = self.root / "dataset" / "images" / "train"
        label_dir = self.root / "dataset" / "labels" / "train"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        Image.new("RGB", (100, 80), "white").save(image_dir / "one.jpg")
        (label_dir / "one.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        output = self.root / "review"
        summary = build_gallery(self.root / "dataset", output, ["train"], ["radiator"])
        self.assertEqual(summary["images"], 1)
        self.assertEqual(summary["boxes_rendered"], 1)
        self.assertTrue((output / "index.html").is_file())
        self.assertTrue((output / "train" / "one.jpg").is_file())
        self.assertIn("کادرهای نمایش‌داده‌شده: 1", (output / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
