#!/usr/bin/env python3
"""Run an ONNX model on images and audit raw output tensors (not mAP)."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def input_shape(meta):
    dims = []
    for i, dim in enumerate(meta.shape):
        if isinstance(dim, int) and dim > 0:
            dims.append(dim)
        elif i == 0:
            dims.append(1)
        elif i == 1:
            dims.append(3)
        else:
            dims.append(640)
    return dims


def preprocess(path, shape):
    # Supports the common NCHW RGB float32 input convention.
    _, channels, height, width = shape
    if channels != 3:
        raise ValueError(f"Expected NCHW with 3 channels; got {shape}")
    image = Image.open(path).convert("RGB").resize((width, height))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.transpose(array, (2, 0, 1))[None, ...]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--output", type=Path, default=Path("model_output_audit.json"))
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    if not args.images.is_dir():
        parser.error(f"Image directory not found: {args.images}")

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    meta = session.get_inputs()[0]
    shape = input_shape(meta)
    image_paths = sorted(
        p for p in args.images.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not image_paths:
        parser.error("No supported images found")

    rows = []
    for path in image_paths:
        try:
            tensor = preprocess(path, shape)
            outputs = session.run(None, {meta.name: tensor})
            output_info = []
            for index, value in enumerate(outputs):
                arr = np.asarray(value)
                output_info.append({
                    "index": index,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "all_finite": bool(np.isfinite(arr).all()),
                    "min": float(np.min(arr)) if arr.size else None,
                    "max": float(np.max(arr)) if arr.size else None,
                })
            rows.append({"image": str(path), "status": "ok", "outputs": output_info})
        except Exception as exc:
            rows.append({"image": str(path), "status": "error", "error": str(exc)})

    report = {
        "model": str(args.model),
        "images_seen": len(rows),
        "successful": sum(row["status"] == "ok" for row in rows),
        "failed": sum(row["status"] == "error" for row in rows),
        "warning": "Raw tensor audit only. This does not calculate precision, recall, or mAP; a labeled ground-truth dataset and matching decoder are required.",
        "results": rows,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    print(f"Detailed report: {args.output}")


if __name__ == "__main__":
    main()
