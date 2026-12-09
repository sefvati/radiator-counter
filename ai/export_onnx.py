#!/usr/bin/env python3
"""Export a trained radiator detector to a fixed-size ONNX model."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Trained best.pt checkpoint.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, default=Path("ai/artifacts"))
    parser.add_argument(
        "--precision", choices=("fp32", "fp16"), default="fp32",
        help="Export precision. FP16 must be validated on the target runtime.",
    )
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        raise SystemExit(f"Model checkpoint not found: {model_path}")
    if args.imgsz < 32:
        raise SystemExit("imgsz must be at least 32.")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install dependencies with: pip install -r ai/requirements-train.txt") from exc

    model = YOLO(str(model_path))
    options = {
        "format": "onnx",
        "imgsz": args.imgsz,
        "dynamic": False,
        "simplify": False,
        "nms": False,
        "quantize": 16 if args.precision == "fp16" else 32,
    }

    exported = Path(model.export(**options)).resolve()
    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "radiator_detector.onnx"
    if exported != destination:
        shutil.copy2(exported, destination)
    print(f"ONNX export created: {destination}")
    print("Export alone does not prove browser decoder compatibility or mobile performance.")
    print("Run the model QA scripts and test the exact preprocessing/decoder before deployment.")


if __name__ == "__main__":
    main()
