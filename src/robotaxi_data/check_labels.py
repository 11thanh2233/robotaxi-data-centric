"""Fast label check before zipping a dataset (the notebook's Step 2 report is the full version).

    python -m robotaxi_data.check_labels data/processed/coco

Errors (exit code 1): class id outside 0..10, odd coordinate count, fewer than 3 points, coordinate outside [0, 1],
label without image. Info: instances per class, masks below 64 px at 640 scale (the scorer ignores those).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .classes import CLASSES, MIN_GT_AREA_PX, NC
from .yolo_seg import area_at_640, rasterize
from .geometry import parse_polygon

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TOL = 1e-3


def check_dir(root: Path) -> tuple[list[str], Counter, int]:
    errors, counts, small = [], Counter(), 0
    images = {}
    for p in (root / "images").rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            key = p.relative_to(root / "images").with_suffix("").as_posix()
            if key in images:
                errors.append(f"duplicate image basename: {key}")
            images[key] = p
    if not images:
        errors.append("dataset has no images")
    for key in images:
        if not (root / "labels" / (key + ".txt")).is_file():
            errors.append(f"missing label: {key}")
    for lab in sorted((root / "labels").rglob("*.txt")):
        img = images.get(lab.relative_to(root / "labels").with_suffix("").as_posix())
        if img is None:
            errors.append(f"{lab}: no image with the same name")
            continue
        try:
            with Image.open(img) as im:
                w, h = im.size
                im.verify()
        except Exception as exc:
            errors.append(f"{img}: invalid image: {exc}")
            continue
        for n, line in enumerate(lab.read_text(encoding="utf-8").splitlines(), 1):
            v = line.split()
            if not v:
                continue
            where = f"{lab}:{n}"
            cls, points, issue = parse_polygon(line)
            if issue:
                errors.append(f"{where}: {issue}")
                continue
            try:
                cls, xy = int(v[0]), np.asarray(v[1:], dtype=np.float64)
            except ValueError:
                errors.append(f"{where}: not numbers")
                continue
            if not 0 <= cls < NC:
                errors.append(f"{where}: class id {cls} outside 0..{NC - 1}")
            if len(xy) % 2 or len(xy) < 6:
                errors.append(f"{where}: needs >= 3 (x, y) points, got {len(xy)} numbers (box labels are not allowed)")
                continue
            if xy.min() < -TOL or xy.max() > 1 + TOL:
                errors.append(f"{where}: coordinate outside [0, 1]")
            counts[cls] += 1
            if area_at_640(float(rasterize([xy.reshape(-1, 2) * (w, h)], w, h).sum()), w, h) < MIN_GT_AREA_PX:
                small += 1
    return errors, counts, small


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="folder with images/ and labels/")
    args = ap.parse_args(argv)
    errors, counts, small = check_dir(args.root)
    for i, name in enumerate(CLASSES):
        print(f"  {i:>2} {name:<14} {counts[i]}")
    print(f"masks < {MIN_GT_AREA_PX:.0f} px at 640 (ignored by the scorer): {small}")
    for e in errors[:50]:
        print("ERROR", e)
    print(f"{len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
