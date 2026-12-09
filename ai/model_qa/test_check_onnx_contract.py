#!/usr/bin/env python3
"""Unit tests for the ONNX deployment contract checker."""

import unittest

from ai.model_qa.check_onnx_contract import validate_contract


class OnnxContractTests(unittest.TestCase):
    def setUp(self):
        self.inputs = [
            {"name": "images", "shape": [1, 3, 640, 640], "type": "tensor(float)"}
        ]
        self.outputs = [
            {"name": "output0", "shape": [1, 1000, 6], "type": "tensor(float)"}
        ]
        self.metadata = {
            "task": "detect",
            "names": "{0: 'radiator'}",
            "imgsz": "[640, 640]",
        }

    def test_accepts_expected_yolo26_contract(self):
        self.assertEqual(
            validate_contract(self.inputs, self.outputs, self.metadata), []
        )

    def test_rejects_wrong_input_size(self):
        inputs = [
            {"name": "images", "shape": [1, 3, 320, 320], "type": "tensor(float)"}
        ]
        errors = validate_contract(inputs, self.outputs, self.metadata)
        self.assertTrue(any("input" in error.lower() for error in errors))

    def test_rejects_raw_yolo_output(self):
        outputs = [
            {"name": "output0", "shape": [1, 5, 8400], "type": "tensor(float)"}
        ]
        errors = validate_contract(self.inputs, outputs, self.metadata)
        self.assertTrue(any("NMS-free" in error for error in errors))

    def test_rejects_wrong_class_names(self):
        metadata = dict(self.metadata, names="{0: 'person'}")
        errors = validate_contract(self.inputs, self.outputs, metadata)
        self.assertTrue(any("radiator" in error for error in errors))

    def test_rejects_multiple_classes(self):
        metadata = dict(self.metadata, names="{0: 'radiator', 1: 'pipe'}")
        errors = validate_contract(self.inputs, self.outputs, metadata)
        self.assertTrue(any("single class" in error for error in errors))

    def test_rejects_non_detection_task(self):
        metadata = dict(self.metadata, task="segment")
        errors = validate_contract(self.inputs, self.outputs, metadata)
        self.assertTrue(any("task" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
