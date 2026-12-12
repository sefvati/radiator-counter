#!/usr/bin/env python3
"""Export a trained radiator detector to a fixed-size ONNX model."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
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
        "half": args.precision == "fp16",
    }

    exported = Path(model.export(**options)).expanduser().resolve()
    if not exported.is_file() or exported.stat().st_size == 0:
        raise SystemExit(f"Ultralytics did not produce a non-empty ONNX file: {exported}")

    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "radiator_detector.onnx"
    if exported != destination:
        shutil.copy2(exported, destination)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise SystemExit(f"ONNX export destination is missing or empty: {destination}")

    print(f"ONNX export created: {destination} ({destination.stat().st_size} bytes)")
    checker = Path(__file__).parent / "model_qa" / "check_onnx_contract.py"
    if not checker.is_file():
        raise SystemExit(f"ONNX contract checker is missing: {checker}")
    print("Checking the exported file against the web inference contract...")
    check = subprocess.run([sys.executable, str(checker), str(destination), "--imgsz", str(args.imgsz)])
    if check.returncode != 0:
        raise SystemExit(
            "The ONNX file does not satisfy the current web inference contract. "
            "Do not deploy it; review the checker output and use a compatible export."
        )
    print("ONNX deployment contract passed.")
    print("Contract compatibility does not prove detection accuracy or mobile performance.")


if __name__ == "__main__":
    main()
