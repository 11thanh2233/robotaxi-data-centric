"""Import reviewed team-pool labels into a traceable YOLO-seg dataset.

The annotation pool is arranged as ``nguoi_1`` ... ``nguoi_5`` folders. Images
may receive labels next to the image, under ``<worker>/labels/``, or under a
shared ``labels/<worker>/`` folder. The importer copies only reviewed pairs and
keeps the source worker and filename in ``manifest.csv``.

Strict import::

    python -m robotaxi_data.convert_team_pool \
        --source gan_nhan_tong --out data/processed/team_pool

Audit an unfinished pool without writing files::

    python -m robotaxi_data.convert_team_pool --source gan_nhan_tong --report-only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

from .classes import CLASSES, NC

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
WORKER_PREFIX = "nguoi_"


@dataclass(frozen=True)
class PoolItem:
    """One source image and its optional YOLO-seg label."""

    worker: str
    image: Path
    label: Path | None
    relative: Path


class PoolImportError(ValueError):
    """Raised when a pool cannot be imported without silently losing data."""


def _worker_dirs(source: Path, selected: Iterable[str] | None = None) -> list[Path]:
    selected_set = set(selected) if selected is not None else None
    return sorted(
        (
            p
            for p in source.iterdir()
            if p.is_dir()
            and p.name.startswith(WORKER_PREFIX)
            and (selected_set is None or p.name in selected_set)
        ),
        key=lambda p: p.name,
    )


def _label_candidates(source: Path, worker_dir: Path, image: Path) -> list[Path]:
    relative = image.relative_to(worker_dir).with_suffix(".txt")
    return [
        image.with_suffix(".txt"),
        worker_dir / "labels" / relative,
        worker_dir / "labels" / image.with_suffix(".txt").name,
        source / "labels" / worker_dir.name / relative,
        source / "labels" / f"{worker_dir.name}__{image.stem}.txt",
    ]


def scan_pool(source: str | Path, workers: Iterable[str] | None = None) -> list[PoolItem]:
    """Find pool images and their labels without changing the source tree."""
    source = Path(source)
    if not source.is_dir():
        raise PoolImportError(f"source directory does not exist: {source}")
    worker_dirs = _worker_dirs(source, workers)
    if not worker_dirs:
        raise PoolImportError(f"no {WORKER_PREFIX}* directories found under {source}")

    items: list[PoolItem] = []
    for worker_dir in worker_dirs:
        for image in sorted(
            (p for p in worker_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.as_posix(),
        ):
            label = next((p for p in _label_candidates(source, worker_dir, image) if p.is_file()), None)
            items.append(PoolItem(worker_dir.name, image, label, image.relative_to(worker_dir)))
    if not items:
        raise PoolImportError(f"no images found under {source}")
    return items


def _label_errors(text: str, name: str) -> list[str]:
    errors: list[str] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        values = line.split()
        if not values:
            continue
        where = f"{name}:{line_number}"
        if len(values) < 7 or len(values) % 2 == 0:
            errors.append(f"{where}: expected class plus at least 3 polygon points")
            continue
        try:
            cls = int(values[0])
            coordinates = [float(value) for value in values[1:]]
        except ValueError:
            errors.append(f"{where}: label contains a non-numeric value")
            continue
        if not math.isfinite(cls) or not all(math.isfinite(value) for value in coordinates):
            errors.append(f"{where}: label contains NaN or Inf")
            continue
        if not 0 <= cls < NC:
            errors.append(f"{where}: class id {cls} outside 0..{NC - 1}")
        if any(value < 0.0 or value > 1.0 for value in coordinates):
            errors.append(f"{where}: coordinate outside [0, 1]")
    from .geometry import parse_polygon
    for line_number, line in enumerate(text.splitlines(), 1):
        if line.strip():
            _, _, issue = parse_polygon(line)
            if issue:
                errors.append(f"{name}:{line_number}: {issue}")
    return errors


def _source_metadata(source: Path) -> dict[tuple[str, str], dict[str, str]]:
    path = source / "danh_sach.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        return {
            (row.get("thu_muc", ""), row.get("file", "")): row
            for row in rows
            if row.get("thu_muc") and row.get("file")
        }


def _validate_items(items: list[PoolItem]) -> tuple[list[str], Counter[int]]:
    errors: list[str] = []
    counts: Counter[int] = Counter()
    for item in items:
        try:
            with Image.open(item.image) as image:
                image.verify()
        except Exception as exc:  # noqa: BLE001 - report every corrupt source image
            errors.append(f"invalid image {item.image}: {exc}")
        if item.label is None:
            errors.append(f"missing label: {item.worker}/{item.image.name}")
            continue
        try:
            text = item.label.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"invalid label encoding {item.label}: {exc}")
            continue
        errors.extend(_label_errors(text, str(item.label)))
        for line in text.splitlines():
            values = line.split()
            if values:
                try:
                    counts[int(values[0])] += 1
                except ValueError:
                    pass
    return errors, counts


def _output_stem(item: PoolItem) -> str:
    """Build a collision-resistant, source-traceable output stem."""
    relative_stem = "__".join(item.relative.with_suffix("").parts)
    return f"team_pool__{item.worker}__{relative_stem}"


def import_pool(
    source: str | Path, out: str | Path, workers: Iterable[str] | None = None
) -> dict[str, object]:
    """Import a complete, validated pool into ``out/images`` and ``out/labels``.

    The destination must not exist. This prevents stale files from silently
    mixing with a newly reviewed annotation batch.
    """
    source, out = Path(source), Path(out)
    if out.exists():
        raise PoolImportError(f"output already exists; choose a new path or remove it explicitly: {out}")
    items = scan_pool(source, workers)
    errors, counts = _validate_items(items)
    output_stems = [_output_stem(item) for item in items]
    if len(output_stems) != len(set(output_stems)):
        duplicates = sorted(stem for stem, count in Counter(output_stems).items() if count > 1)
        errors.append(f"duplicate output filename stem(s): {', '.join(duplicates)}")
    if errors:
        preview = "\n".join(errors[:20])
        more = f"\n... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise PoolImportError(f"pool validation failed with {len(errors)} errors:\n{preview}{more}")

    metadata = _source_metadata(source)
    images_out, labels_out = out / "images", out / "labels"
    images_out.mkdir(parents=True)
    labels_out.mkdir()
    manifest_rows: list[dict[str, str]] = []
    for item in items:
        stem = _output_stem(item)
        image_name = f"{stem}{item.image.suffix.lower()}"
        shutil.copyfile(item.image, images_out / image_name)
        shutil.copyfile(item.label, labels_out / f"{stem}.txt")
        source_row = metadata.get((item.worker, item.image.name), {})
        manifest_rows.append(
            {
                "file": image_name,
                "worker": item.worker,
                "source_file": item.image.name,
                "group": item.image.stem.split("__", 1)[0],
                "source": source_row.get("nguon", ""),
                "license_author": source_row.get("giay_phep_tac_gia", ""),
            }
        )

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["file", "worker", "source_file", "group", "source", "license_author"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    (out / "stats.json").write_text(
        json.dumps(
            {"images": len(items), "instances": {CLASSES[i]: counts[i] for i in range(NC)}},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"images": len(items), "instances": dict(counts), "output": str(out)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, type=Path, help="folder containing nguoi_1 ... nguoi_5")
    parser.add_argument("--out", type=Path, help="new output folder with images/ and labels/")
    parser.add_argument("--report-only", action="store_true", help="audit the pool without writing output files")
    parser.add_argument("--worker", action="append", help="audit/import one worker folder; repeat for several workers")
    args = parser.parse_args(argv)
    if not args.report_only and args.out is None:
        parser.error("--out is required unless --report-only is used")

    items = scan_pool(args.source, args.worker)
    errors, counts = _validate_items(items)
    missing = sum(item.label is None for item in items)
    print(f"images: {len(items)}; labeled: {len(items) - missing}; missing labels: {missing}")
    for index, name in enumerate(CLASSES):
        print(f"  {index:>2} {name:<14} {counts[index]}")
    for error in errors[:50]:
        print(f"ERROR {error}")
    if errors:
        return 1
    if args.report_only:
        return 0
    result = import_pool(args.source, args.out, args.worker)
    print(f"imported {result['images']} images to {result['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())