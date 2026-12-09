#!/usr/bin/env python3
"""Inspect an ONNX detector's graph inputs and outputs."""
import argparse
import json
from pathlib import Path

import onnx
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    onnx.checker.check_model(str(args.model))
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    report = {
        "model": str(args.model),
        "onnx_checker": "passed",
        "providers": session.get_providers(),
        "inputs": [
            {"name": x.name, "shape": x.shape, "type": x.type}
            for x in session.get_inputs()
        ],
        "outputs": [
            {"name": x.name, "shape": x.shape, "type": x.type}
            for x in session.get_outputs()
        ],
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
