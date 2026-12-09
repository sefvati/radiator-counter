#!/usr/bin/env python3
"""Measure raw ONNX inference latency using a synthetic zero input."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def make_shape(meta):
    shape = []
    for i, dim in enumerate(meta.shape):
        if isinstance(dim, int) and dim > 0:
            shape.append(dim)
        elif i == 0:
            shape.append(1)
        elif i == 1:
            shape.append(3)
        else:
            shape.append(640)
    return shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be >= 1 and --warmup >= 0")

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    meta = session.get_inputs()[0]
    tensor = np.zeros(make_shape(meta), dtype=np.float32)
    feed = {meta.name: tensor}
    for _ in range(args.warmup):
        session.run(None, feed)

    samples = []
    for _ in range(args.runs):
        start = time.perf_counter()
        session.run(None, feed)
        samples.append((time.perf_counter() - start) * 1000)

    samples.sort()
    median = float(np.median(samples))
    p95 = float(np.percentile(samples, 95))
    print(json.dumps({
        "model": str(args.model),
        "input_name": meta.name,
        "input_shape": tensor.shape,
        "runs": args.runs,
        "warmup": args.warmup,
        "latency_ms_median": round(median, 3),
        "latency_ms_p95": round(p95, 3),
        "approx_fps_from_median": round(1000 / median, 2) if median else None,
        "note": "Synthetic CPU benchmark only; not device FPS or detection accuracy."
    }, indent=2))


if __name__ == "__main__":
    main()
