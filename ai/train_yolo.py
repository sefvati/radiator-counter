#!/usr/bin/env python3
"""Train the single-class radiator detector with Ultralytics YOLO."""

from __future__ import annotations

import argparse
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
    data = args.data.expanduser().resolve()
    if not data.is_file():
        raise SystemExit(
            f"Dataset YAML not found: {data}\n"
            "Copy ai/dataset.yaml.example to ai/dataset.yaml and prepare ./dataset."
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
