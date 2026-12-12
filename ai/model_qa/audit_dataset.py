#!/usr/bin/env python3
"""Audit a YOLO detection dataset before training."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_split(root, split, class_count):
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    result = {
        "split": split, "images": 0, "positive_images": 0,
        "negative_images": 0, "images_with_valid_boxes": 0,
        "boxes": 0, "issues": [], "hashes": {},
        "exact_duplicate_count": 0,
    }
    if not image_dir.is_dir():
        result["issues"].append(f"Missing directory: {image_dir}")
        return result
    if not label_dir.is_dir():
        result["issues"].append(f"Missing directory: {label_dir}")
        return result

    images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    result["images"] = len(images)
    image_relatives = {p.relative_to(image_dir).with_suffix(".txt") for p in images}

    for image_path in images:
        relative = image_path.relative_to(image_dir)
        label_path = (label_dir / relative).with_suffix(".txt")
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                image.verify()
            if width < 2 or height < 2:
                raise ValueError("Image dimensions are too small")
        except Exception as exc:
            result["issues"].append(f"Unreadable image {relative}: {exc}")
            continue

        digest = sha256(image_path)
        result["hashes"].setdefault(digest, []).append(str(relative))
        if len(result["hashes"][digest]) == 2:
            result["exact_duplicate_count"] += 1
            result["issues"].append(
                f"Exact duplicate images within {split}: "
                f"{result['hashes'][digest][0]} / {relative}"
            )

        if not label_path.is_file():
            result["issues"].append(f"Missing label file: {label_path}")
            continue

        try:
            lines = [
                line.strip()
                for line in label_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, UnicodeError) as exc:
            result["issues"].append(f"Unreadable label file {label_path}: {exc}")
            continue

        if not lines:
            result["negative_images"] += 1
            continue

        valid_boxes_in_image = 0
        for line_no, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                result["issues"].append(
                    f"{label_path}:{line_no}: expected 5 values, got {len(parts)}"
                )
                continue
            try:
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                result["issues"].append(f"{label_path}:{line_no}: non-numeric label")
                continue

            valid = True
            if cls < 0 or cls >= class_count:
                result["issues"].append(
                    f"{label_path}:{line_no}: class id {cls} outside 0..{class_count-1}"
                )
                valid = False
            values = (x, y, w, h)
            if not all(math.isfinite(v) for v in values):
                result["issues"].append(
                    f"{label_path}:{line_no}: coordinates must be finite numbers"
                )
                valid = False
            elif not all(0.0 <= v <= 1.0 for v in values):
                result["issues"].append(
                    f"{label_path}:{line_no}: normalized values must be within 0..1"
                )
                valid = False
            if w <= 0 or h <= 0:
                result["issues"].append(
                    f"{label_path}:{line_no}: box width and height must be positive"
                )
                valid = False
            if all(math.isfinite(v) for v in values) and w > 0 and h > 0:
                if (
                    x - w / 2 < -1e-6 or y - h / 2 < -1e-6
                    or x + w / 2 > 1 + 1e-6 or y + h / 2 > 1 + 1e-6
                ):
                    result["issues"].append(
                        f"{label_path}:{line_no}: box extends outside image"
                    )
                    valid = False
            if valid:
                result["boxes"] += 1
                valid_boxes_in_image += 1

        if valid_boxes_in_image:
            result["images_with_valid_boxes"] += 1

    for label_path in sorted(label_dir.rglob("*.txt")):
        relative = label_path.relative_to(label_dir)
        if relative not in image_relatives:
            result["issues"].append(
                f"Orphan label has no matching image: {label_path}"
            )

    result["positive_images"] = result["images_with_valid_boxes"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="YOLO dataset root with images/ and labels/")
    parser.add_argument("--classes", type=int, default=1, help="Number of classes (radiator dataset: 1)")
    parser.add_argument("--output", type=Path, default=Path("dataset_audit.json"))
    args = parser.parse_args()
    if args.classes < 1:
        parser.error("--classes must be >= 1")

    splits = [audit_split(args.dataset, name, args.classes) for name in ("train", "val")]
    train_hashes = set(splits[0]["hashes"])
    val_hashes = set(splits[1]["hashes"])
    overlap = train_hashes & val_hashes
    issues = [
        f"Exact duplicate image appears in train and val: "
        f"{splits[0]['hashes'][h][0]} / {splits[1]['hashes'][h][0]}"
        for h in sorted(overlap)
    ]
    issues.extend(issue for split in splits for issue in split["issues"])

    for split in splits:
        if split["images"] == 0:
            issues.append(f"{split['split']} split contains no readable dataset images.")
        if split["images_with_valid_boxes"] == 0:
            issues.append(
                f"{split['split']} split contains no image with a valid radiator bounding box."
            )

    summary_splits = []
    for split in splits:
        summary_splits.append({
            key: value for key, value in split.items() if key != "hashes"
        })
    total_images = sum(split["images"] for split in splits)
    total_boxes = sum(split["boxes"] for split in splits)
    positive_images = sum(split["images_with_valid_boxes"] for split in splits)
    report = {
        "dataset": str(args.dataset),
        "class_count": args.classes,
        "splits": summary_splits,
        "totals": {
            "images": total_images,
            "positive_images": positive_images,
            "negative_images": sum(split["negative_images"] for split in splits),
            "valid_boxes": total_boxes,
            "average_boxes_per_positive_image": (
                round(total_boxes / positive_images, 3) if positive_images else 0
            ),
        },
        "train_val_exact_duplicate_count": len(overlap),
        "within_split_exact_duplicate_count": sum(
            split["exact_duplicate_count"] for split in splits
        ),
        "issues": issues,
        "ready_for_training": not issues,
        "note": (
            "This checks file/label integrity and exact duplicate images; "
            "it cannot verify that boxes correctly cover every radiator or detect near-duplicates."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "issues"},
                     indent=2, ensure_ascii=False))
    print(f"Issues: {len(issues)} | report: {args.output}")
    raise SystemExit(1 if issues else 0)


if __name__ == "__main__":
    main()
