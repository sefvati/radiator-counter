#!/usr/bin/env python3
"""Train the single-class radiator detector with Ultralytics YOLO."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("ai/dataset.yaml"),
                        help="Dataset YAML (copy ai/dataset.yaml.example first).")
    parser.add_argument("--model", default="yolo26n.pt",
                        help="Pretrained checkpoint or model YAML.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="",
                        help="Ultralytics device, e.g. 0, cpu, or mps.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default="runs/radiator")
    parser.add_argument("--name", default="train")
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.imgsz < 32 or args.batch < 1:
        raise SystemExit("epochs, batch and imgsz must be positive (imgsz >= 32).")
    if args.workers < 0 or args.patience < 0:
        raise SystemExit("workers and patience must be zero or greater.")
    data = args.data.expanduser().resolve()
    if not data.is_file():
        raise SystemExit(
            f"Dataset YAML not found: {data}\n"
            "Copy ai/dataset.yaml.example to ai/dataset.yaml and prepare ./dataset."
        )

    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is missing; install ai/requirements-train.txt first.") from exc

    try:
        dataset_config = yaml.safe_load(data.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise SystemExit(f"Could not read dataset YAML {data}: {exc}") from exc

    if not isinstance(dataset_config, dict):
        raise SystemExit("Dataset YAML must contain a mapping of dataset settings.")
    names = dataset_config.get("names")
    try:
        if isinstance(names, dict):
            normalized_names = [
                str(names[key]) for key in sorted(names, key=lambda item: int(item))
            ]
        elif isinstance(names, list):
            normalized_names = [str(name) for name in names]
        else:
            normalized_names = []
    except (TypeError, ValueError):
        normalized_names = []
    if len(normalized_names) != 1 or normalized_names[0].strip().lower() != "radiator":
        raise SystemExit(
            "Dataset YAML must define exactly one class named 'radiator' (class id 0)."
        )

    expected_splits = {"train": "images/train", "val": "images/val"}
    for split_name, expected_path in expected_splits.items():
        configured_split = Path(str(dataset_config.get(split_name, "")))
        if configured_split.as_posix().rstrip("./") != expected_path:
            raise SystemExit(
                f"Dataset YAML '{split_name}' must be '{expected_path}' so the "
                "pre-training audit checks the exact folders used by YOLO."
            )

    configured_root = dataset_config.get("path") or data.parent
    dataset_root = Path(configured_root).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = (data.parent / dataset_root).resolve()
    audit_report = data.parent / "dataset_audit_pretrain.json"
    audit_script = Path(__file__).parent / "model_qa" / "audit_dataset.py"
    print(f"Auditing dataset before training: {dataset_root}")
    audit = subprocess.run(
        [
            sys.executable, str(audit_script), str(dataset_root),
            "--classes", "1", "--output", str(audit_report),
        ],
        check=False,
    )
    if audit.returncode != 0:
        raise SystemExit(
            f"Dataset audit failed (exit {audit.returncode}); training was not started. "
            f"Review {audit_report} and fix all reported issues."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is missing. Install: pip install -r ai/requirements-train.txt"
        ) from exc

    model = YOLO(args.model)
    train_args = {
        "data": str(data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "patience": args.patience,
        "seed": args.seed,
        "cache": args.cache,
        "plots": True,
        "save": True,
    }
    if args.device:
        train_args["device"] = args.device

    results = model.train(**train_args)
    save_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    best = save_dir / "weights" / "best.pt"
    print(f"Training finished. Best checkpoint expected at: {best.resolve()}")
    print("Do not deploy until the held-out validation and device tests pass.")


if __name__ == "__main__":
    main()
