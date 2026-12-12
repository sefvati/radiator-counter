"""Unit tests for the YOLO dataset audit utility."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ai.model_qa.audit_dataset import audit_split, main


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for split in ("train", "val"):
            (self.root / "images" / split).mkdir(parents=True)
            (self.root / "labels" / split).mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def add_image(self, split, name="sample.jpg", color=(20, 40, 60)):
        path = self.root / "images" / split / name
        Image.new("RGB", (64, 48), color).save(path)
        return path

    def add_label(self, split, name, content):
        path = self.root / "labels" / split / Path(name).with_suffix(".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def add_positive(self, split, name="positive.jpg", color=(20, 40, 60)):
        self.add_image(split, name, color)
        self.add_label(split, name, "0 0.5 0.5 0.4 0.6\n")

    def test_valid_box_and_empty_negative_label(self):
        self.add_positive("train")
        self.add_image("train", "negative.jpg", (90, 100, 110))
        self.add_label("train", "negative.jpg", "")
        result = audit_split(self.root, "train", 1)
        self.assertEqual(result["images"], 2)
        self.assertEqual(result["positive_images"], 1)
        self.assertEqual(result["negative_images"], 1)
        self.assertEqual(result["images_with_valid_boxes"], 1)
        self.assertEqual(result["boxes"], 1)
        self.assertEqual(result["issues"], [])

    def test_invalid_boxes_are_not_counted_and_class_error_is_single(self):
        self.add_image("train")
        self.add_label("train", "sample.jpg",
                       "0 nan 0.5 0.2 0.2\n0 0.5 0.5 0 0.2\n1 0.5 0.5 0.2 0.2\n")
        result = audit_split(self.root, "train", 1)
        self.assertEqual(result["boxes"], 0)
        self.assertEqual(result["images_with_valid_boxes"], 0)
        self.assertEqual(sum("class id" in issue for issue in result["issues"]), 1)
        self.assertTrue(any("finite numbers" in issue for issue in result["issues"]))
        self.assertTrue(any("positive" in issue for issue in result["issues"]))

    def test_box_crossing_image_boundary_is_rejected(self):
        self.add_image("train")
        self.add_label("train", "sample.jpg", "0 0.1 0.5 0.4 0.4\n")
        result = audit_split(self.root, "train", 1)
        self.assertEqual(result["boxes"], 0)
        self.assertTrue(any("extends outside image" in issue for issue in result["issues"]))

    def test_malformed_line_does_not_make_image_valid(self):
        self.add_image("train")
        self.add_label("train", "sample.jpg", "0 0.5 0.5 0.3\n")
        result = audit_split(self.root, "train", 1)
        self.assertEqual(result["positive_images"], 0)
        self.assertEqual(result["images_with_valid_boxes"], 0)
        self.assertEqual(result["boxes"], 0)

    def test_missing_label_is_reported(self):
        self.add_image("train")
        result = audit_split(self.root, "train", 1)
        self.assertTrue(any("Missing label file" in issue for issue in result["issues"]))

    def test_exact_duplicate_across_splits_blocks_training(self):
        self.add_positive("train", "sample.jpg")
        source = self.root / "images" / "train" / "sample.jpg"
        target = self.root / "images" / "val" / "copy.jpg"
        target.write_bytes(source.read_bytes())
        self.add_label("val", "copy.jpg", "0 0.5 0.5 0.4 0.4\n")
        output = self.root / "audit.json"
        with patch("sys.argv", ["audit_dataset.py", str(self.root), "--output", str(output)]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main()
        self.assertEqual(raised.exception.code, 1)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["train_val_exact_duplicate_count"], 1)
        self.assertFalse(report["ready_for_training"])

    def test_within_split_duplicates_and_orphan_labels_are_reported(self):
        self.add_positive("train", "first.jpg")
        first = self.root / "images" / "train" / "first.jpg"
        duplicate = self.root / "images" / "train" / "duplicate.jpg"
        duplicate.write_bytes(first.read_bytes())
        self.add_label("train", "duplicate.jpg", "0 0.5 0.5 0.4 0.4\\n")
        self.add_label("train", "missing-image.jpg", "0 0.5 0.5 0.4 0.4\\n")
        result = audit_split(self.root, "train", 1)
        self.assertEqual(result["exact_duplicate_count"], 1)
        self.assertTrue(any("Exact duplicate images within train" in issue
                            for issue in result["issues"]))
        self.assertTrue(any("Orphan label has no matching image" in issue
                            for issue in result["issues"]))

    def test_all_negative_validation_split_blocks_training(self):
        self.add_positive("train")
        self.add_image("val", "negative.jpg")
        self.add_label("val", "negative.jpg", "")
        output = self.root / "audit.json"
        with patch("sys.argv", ["audit_dataset.py", str(self.root), "--output", str(output)]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main()
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(raised.exception.code, 1)
        self.assertFalse(report["ready_for_training"])
        self.assertTrue(any("val split contains no image" in issue for issue in report["issues"]))

    def test_valid_dataset_reports_split_and_total_counts(self):
        self.add_positive("train")
        self.add_image("train", "negative.jpg", (90, 100, 110))
        self.add_label("train", "negative.jpg", "")
        self.add_positive("val", "val-positive.jpg", (80, 90, 100))
        output = self.root / "audit.json"
        with patch("sys.argv", ["audit_dataset.py", str(self.root), "--output", str(output)]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main()
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(raised.exception.code, 0)
        self.assertTrue(report["ready_for_training"])
        self.assertEqual(report["totals"]["images"], 3)
        self.assertEqual(report["totals"]["positive_images"], 2)
        self.assertEqual(report["totals"]["negative_images"], 1)
        self.assertEqual(report["totals"]["valid_boxes"], 2)
        self.assertEqual(report["totals"]["average_boxes_per_positive_image"], 1.0)


if __name__ == "__main__":
    unittest.main()
