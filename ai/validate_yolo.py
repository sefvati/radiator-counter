#!/usr/bin/env python3
"""Evaluate a trained radiator detector on the dataset validation split."""

from __future__ import annotations

import argparse
from pathlib import Path


def validate_options(model_path: Path, data_path: Path, imgsz: int, batch: int) -> None:
    """Fail early on invalid paths and inference dimensions."""
    if not model_path.is_file():
        raise SystemExit(f"Model checkpoint not found: {model_path}")
    if not data_path.is_file():
        raise SystemExit(f"Dataset YAML not found: {data_path}")
    if imgsz < 32:
        raise SystemExit("imgsz must be at least 32.")
    if batch < 1:
        raise SystemExit("batch must be at least 1.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Trained best.pt checkpoint.")
    parser.add_argument("--data", type=Path, default=Path("ai/dataset.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    data_path = args.data.expanduser().resolve()
    validate_options(model_path, data_path, args.imgsz, args.batch)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install dependencies with: pip install -r ai/requirements-train.txt") from exc

    model = YOLO(str(model_path))
    options = {
        "data": str(data_path),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "split": args.split,
        "plots": True,
        "verbose": True,
    }
    if args.device:
        options["device"] = args.device
    metrics = model.val(**options)

    box = getattr(metrics, "box", None)
    if box is None:
        print("Validation completed; inspect the Ultralytics output directory for metrics.")
        return
    print("\nRadiator detector validation metrics")
    print(f"Precision:       {float(box.mp):.4f}")
    print(f"Recall:          {float(box.mr):.4f}")
    print(f"mAP@0.50:        {float(box.map50):.4f}")
    print(f"mAP@0.50:0.95:   {float(box.map):.4f}")
    print("\nThese metrics are only meaningful if validation images are independent and correctly annotated.")


if __name__ == "__main__":
    main()
