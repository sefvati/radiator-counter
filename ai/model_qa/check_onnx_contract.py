#!/usr/bin/env python3
"""Check that an ONNX file matches the radiator web inference contract."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any


def _class_names(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return None
    if isinstance(value, dict):
        try:
            return [str(value[key]) for key in sorted(value, key=lambda item: int(item))]
        except (ValueError, TypeError, KeyError):
            return None
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return None


def validate_contract(
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    metadata: dict[str, str],
    imgsz: int = 640,
) -> list[str]:
    """Return all contract violations; an empty list means the metadata is compatible."""
    errors: list[str] = []
    if len(inputs) != 1:
        errors.append(f"Expected exactly one input, found {len(inputs)}.")
    else:
        item = inputs[0]
        if item.get("name") != "images":
            errors.append(f"Expected input name 'images', found {item.get('name')!r}.")
        if item.get("type") != "tensor(float)":
            errors.append(f"Expected float32 input tensor, found {item.get('type')!r}.")
        shape = item.get("shape")
        if shape != [1, 3, imgsz, imgsz]:
            errors.append(f"Expected fixed NCHW input [1, 3, {imgsz}, {imgsz}], found {shape!r}.")

    if len(outputs) != 1:
        errors.append(f"Expected exactly one detection output, found {len(outputs)}.")
    else:
        item = outputs[0]
        if item.get("type") != "tensor(float)":
            errors.append(f"Expected float32 output tensor, found {item.get('type')!r}.")
        shape = item.get("shape")
        if not (
            isinstance(shape, list)
            and len(shape) == 3
            and shape[0] == 1
            and isinstance(shape[1], int)
            and shape[1] > 0
            and shape[2] == 6
        ):
            errors.append(
                "Expected NMS-free detection output [1, max_det, 6], "
                f"found {shape!r}."
            )

    task = metadata.get("task")
    if task and task.lower() != "detect":
        errors.append(f"Expected task 'detect', found {task!r}.")

    names = _class_names(metadata.get("names"))
    if names is None:
        errors.append("Missing or unreadable ONNX 'names' metadata.")
    elif len(names) != 1 or names[0].strip().lower() != "radiator":
        errors.append(f"Expected the single class ['radiator'], found {names!r}.")

    raw_imgsz = metadata.get("imgsz")
    if raw_imgsz:
        try:
            model_imgsz = ast.literal_eval(raw_imgsz)
        except (ValueError, SyntaxError):
            errors.append(f"Unreadable ONNX 'imgsz' metadata: {raw_imgsz!r}.")
        else:
            if model_imgsz not in (imgsz, [imgsz, imgsz], (imgsz, imgsz)):
                errors.append(
                    f"Expected model imgsz {imgsz} or [{imgsz}, {imgsz}], "
                    f"found {model_imgsz!r}."
                )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32.")

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "ONNX Runtime is missing. Install: pip install onnxruntime"
        ) from exc

    session = ort.InferenceSession(
        str(args.model), providers=["CPUExecutionProvider"]
    )
    inputs = [
        {"name": item.name, "shape": item.shape, "type": item.type}
        for item in session.get_inputs()
    ]
    outputs = [
        {"name": item.name, "shape": item.shape, "type": item.type}
        for item in session.get_outputs()
    ]
    metadata = session.get_modelmeta().custom_metadata_map
    errors = validate_contract(inputs, outputs, metadata, args.imgsz)
    report = {
        "model": str(args.model),
        "inputs": inputs,
        "outputs": outputs,
        "metadata": metadata,
        "compatible": not errors,
        "errors": errors,
    }
    print(json.dumps(report, indent=2, default=str))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
