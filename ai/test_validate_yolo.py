"""Unit tests for early YOLO validation argument checks."""

import tempfile
import unittest
from pathlib import Path

from ai.validate_yolo import validate_options


class ValidateOptionsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "best.pt"
        self.data = self.root / "dataset.yaml"
        self.model.write_bytes(b"checkpoint")
        self.data.write_text("names: [radiator]\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_accepts_existing_inputs_and_valid_dimensions(self):
        validate_options(self.model, self.data, 640, 8)

    def test_rejects_missing_model(self):
        with self.assertRaises(SystemExit):
            validate_options(self.root / "missing.pt", self.data, 640, 8)

    def test_rejects_missing_dataset_yaml(self):
        with self.assertRaises(SystemExit):
            validate_options(self.model, self.root / "missing.yaml", 640, 8)

    def test_rejects_too_small_image_size(self):
        with self.assertRaises(SystemExit):
            validate_options(self.model, self.data, 16, 8)

    def test_rejects_non_positive_batch(self):
        with self.assertRaises(SystemExit):
            validate_options(self.model, self.data, 640, 0)


if __name__ == "__main__":
    unittest.main()
