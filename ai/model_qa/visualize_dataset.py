#!/usr/bin/env python3
"""Render YOLO dataset labels over images and build a browsable HTML gallery."""
import argparse
import html
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_boxes(label_path, image_size, class_names):
    width, height = image_size
    boxes = []
    if not label_path.is_file():
        return boxes
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if not parts or len(parts) != 5:
            continue
        try:
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            continue
        if class_id < 0 or class_id >= len(class_names):
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            continue
        left, top = round((x - w / 2) * width), round((y - h / 2) * height)
        right, bottom = round((x + w / 2) * width), round((y + h / 2) * height)
        if left < 0 or top < 0 or right > width or bottom > height:
            continue
        boxes.append((class_id, left, top, right, bottom, class_names[class_id]))
    return boxes


def render_image(image_path, label_path, output_path, class_names):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(12, image.width // 70))
    except OSError:
        font = ImageFont.load_default()
    boxes = read_boxes(label_path, image.size, class_names)
    for class_id, left, top, right, bottom, name in boxes:
        draw.rectangle((left, top, right, bottom), outline=(0, 220, 80), width=max(2, image.width // 500))
        label = f"{name} [{class_id}]"
        bounds = draw.textbbox((left, top), label, font=font)
        label_top = max(0, top - (bounds[3] - bounds[1]) - 5)
        draw.rectangle((left, label_top, left + bounds[2] - bounds[0] + 8,
                        label_top + bounds[3] - bounds[1] + 5), fill=(0, 130, 50))
        draw.text((left + 4, label_top + 2), label, fill="white", font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=90)
    return len(boxes)


def build_gallery(dataset, output, splits, class_names):
    cards = []
    summary = {"images": 0, "images_with_boxes": 0, "boxes_rendered": 0, "missing_labels": 0}
    for split in splits:
        image_dir, label_dir = dataset / "images" / split, dataset / "labels" / split
        if not image_dir.is_dir():
            continue
        for image_path in sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
            relative = image_path.relative_to(image_dir)
            label_path = (label_dir / relative).with_suffix(".txt")
            target_rel = Path(split) / relative.with_suffix(".jpg")
            count = render_image(image_path, label_path, output / target_rel, class_names)
            summary["images"] += 1
            summary["boxes_rendered"] += count
            summary["images_with_boxes"] += int(count > 0)
            summary["missing_labels"] += int(not label_path.is_file())
            src = html.escape(target_rel.as_posix(), quote=True)
            title = html.escape(f"{split}/{relative.as_posix()}")
            status = f"{count} کادر" if count else ("بدون کادر" if label_path.is_file() else "فایل برچسب مفقود")
            cards.append(f'<article><a href="{src}" target="_blank"><img loading="lazy" src="{src}" alt="{title}"></a><p>{title}</p><small>{status}</small></article>')
    output.mkdir(parents=True, exist_ok=True)
    summary_text = (f"تصاویر: {summary['images']} | تصاویر دارای کادر: {summary['images_with_boxes']} | "
                    f"کادرهای نمایش‌داده‌شده: {summary['boxes_rendered']} | برچسب مفقود: {summary['missing_labels']}")
    page = """<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>بازبینی بصری دیتاست رادیاتور</title>
<style>body{font-family:Tahoma,Arial,sans-serif;margin:24px;background:#f5f6f7;color:#202124}
header{position:sticky;top:0;background:#fff;padding:14px;border:1px solid #ddd;border-radius:10px;z-index:2}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px;margin-top:18px}
article{background:white;border:1px solid #ddd;border-radius:10px;padding:10px;overflow:hidden}
img{display:block;width:100%;height:220px;object-fit:contain;background:#222}
p{font-size:13px;overflow-wrap:anywhere}small{color:#555}</style>
<header><h2>بازبینی بصری دیتاست رادیاتور</h2><p>هر کادر سبز باید دقیقاً یک رادیاتور قابل مشاهده را پوشش دهد. تصاویر بدون کادر و برچسب‌های مفقود را جداگانه بررسی کنید.</p>
<div id="summary">""" + html.escape(summary_text) + """</div></header><main>""" + "".join(cards) + """</main></html>"""
    (output / "index.html").write_text(page, encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="YOLO dataset root")
    parser.add_argument("--output", type=Path, default=Path("dataset_visual_review"))
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=("train", "val"))
    parser.add_argument("--names", nargs="+", default=("radiator",), help="Class names in class-id order")
    args = parser.parse_args()
    summary = build_gallery(args.dataset, args.output, args.splits, args.names)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Open: {args.output / 'index.html'}")


if __name__ == "__main__":
    main()
