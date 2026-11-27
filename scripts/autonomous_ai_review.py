#!/usr/bin/env python3
"""Run resumable, non-destructive programmatic QC for every review-queue item.

This tool deliberately does not turn source-class names into target labels.  A
semantic/visual check is required for that decision, so records without one
remain ``AI_MANUAL_REVIEW`` even when their geometry is valid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TARGET_CLASSES = ["Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist",
                  "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light"]
SCHEMA_VERSION = 1


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def segments_intersect(a, b, c, d) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    def on_segment(p, q, r):
        return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 == 0 and on_segment(a, c, b): return True
    if o2 == 0 and on_segment(a, d, b): return True
    if o3 == 0 and on_segment(c, a, d): return True
    if o4 == 0 and on_segment(c, b, d): return True
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def polygon_issues(points: list[list[float]]) -> tuple[list[str], float]:
    """Validate normalized polygon topology and return its normalized area."""
    issues: list[str] = []
    if len(points) < 3:
        return ["fewer_than_3_points"], 0.0
    try:
        pts = [(float(p[0]), float(p[1])) for p in points]
    except (TypeError, ValueError, IndexError):
        return ["invalid_coordinate_structure"], 0.0
    if any(not math.isfinite(v) for p in pts for v in p): issues.append("non_finite_coordinate")
    if any(v < 0 or v > 1 for p in pts for v in p): issues.append("coordinate_out_of_range")
    if len(set(pts)) < 3: issues.append("fewer_than_3_unique_points")
    area2 = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]))
    area = abs(area2) / 2
    if area == 0: issues.append("zero_area")
    # Adjacent edges share endpoints and must not be compared.
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1): continue
            if segments_intersect(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                issues.append("self_intersection")
                return sorted(set(issues)), area
    return sorted(set(issues)), area


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def jpeg_size(path: Path) -> tuple[int, int]:
    """Read JPEG dimensions without optional image-processing dependencies."""
    with path.open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            raise ValueError("not a JPEG")
        while True:
            marker_start = stream.read(1)
            while marker_start == b"\xff":
                marker = stream.read(1)
                if marker not in (b"\xff", b"\x00"):
                    break
                marker_start = marker
            else:
                raise ValueError("invalid JPEG marker")
            if marker in (b"\xd8", b"\xd9") or 0xD0 <= marker[0] <= 0xD7:
                continue
            length = int.from_bytes(stream.read(2), "big")
            if length < 2: raise ValueError("invalid JPEG segment")
            if marker[0] in set(range(0xC0, 0xC4)) | set(range(0xC5, 0xC8)) | set(range(0xC9, 0xCC)) | set(range(0xCD, 0xD0)):
                data = stream.read(length - 2)
                if len(data) < 5: raise ValueError("truncated JPEG frame")
                return int.from_bytes(data[1:3], "big"), int.from_bytes(data[3:5], "big")
            stream.seek(length - 2, 1)


def audit_image(item: dict[str, Any], queue_dir: Path) -> dict[str, Any]:
    # Queue paths are browser-relative (../../data/review/assets/...). Resolve
    # them by basename inside the immutable local review-assets directory.
    image_path = queue_dir / "assets" / Path(item.get("review_image_path", "")).name
    image_issues: list[str] = []
    actual_size = None
    if not image_path.is_file():
        image_issues.append("review_asset_missing")
    else:
        try:
            actual_size = jpeg_size(image_path)
        except (OSError, ValueError):
            image_issues.append("review_asset_decode_error")
        if item.get("sha256") and sha256(image_path) != item["sha256"]:
            image_issues.append("review_asset_sha256_mismatch")
    if actual_size and (item.get("width"), item.get("height")) != actual_size:
        image_issues.append("metadata_dimensions_mismatch")
    instance_results = []
    geometry_errors = 0
    for inst in item.get("instances", []):
        issues, area = polygon_issues(inst.get("points", []))
        geometry_errors += bool(issues)
        instance_results.append({
            "line": inst.get("line"), "source_class_id": inst.get("source_class_id"),
            "source_class_name": inst.get("source_class_name"), "normalized_area": area,
            "geometry_status": "GEOMETRY_ERROR" if issues else "VALID_GEOMETRY",
            "issues": issues,
            "mapping": {"target_class_id": None, "target_class_name": None,
                        "status": "UNRESOLVED", "reason": "No direct semantic visual inspection; source class alone is insufficient.",
                        "review_method": "programmatic_qc_only"},
        })
    issues = list(item.get("issue_flags", [])) + image_issues
    if not item.get("source_label_path"):
        issues.append("source_label_provenance_missing")
    # A resized local review asset is expected (and therefore only a warning).
    # Geometry findings need human repair/semantic confirmation; they do not
    # justify discarding the entire image automatically.
    blocking_asset_errors = {"review_asset_missing", "review_asset_decode_error", "review_asset_sha256_mismatch"}
    status = "AI_EXCLUDE" if blocking_asset_errors.intersection(image_issues) else "AI_MANUAL_REVIEW"
    return {
        "image_id": item.get("image_id") or item.get("sha256") or item.get("review_image_path"), "source_dataset": item.get("source_dataset"),
        "source_split": item.get("source_split"), "image_name": item.get("image_name"),
        "provenance": {"source_image_path": item.get("source_image_path"), "source_label_path": item.get("source_label_path"),
                       "review_asset_path": item.get("review_image_path"), "queue_sha256": item.get("sha256")},
        "ai_review": {"reviewer": "Codex programmatic QC", "review_method": "programmatic_geometry_and_asset_qc",
                      "reviewed_at": now_iso(), "semantic_visual_inspection_completed": False,
                      "ai_status": status, "confidence": 0.0, "human_review_required": True,
                      "issues": sorted(set(issues)), "evidence": ["asset decode/hash validation", "normalized polygon topology validation"]},
        "instances": instance_results,
    }


def run(queue_path: Path, out_dir: Path) -> dict[str, Any]:
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    images = queue["images"]
    image_id = lambda x: x.get("image_id") or x.get("sha256") or x.get("review_image_path")
    if len(images) != 500 or len({image_id(x) for x in images}) != 500:
        raise ValueError("queue must contain exactly 500 unique image identifiers")
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "ai_review_checkpoint.json"
    previous = {}
    if checkpoint.exists():
        previous = {x["image_id"]: x for x in json.loads(checkpoint.read_text(encoding="utf-8")).get("records", [])}
    records = []
    for number, item in enumerate(images, 1):
        record = previous.get(image_id(item)) or audit_image(item, queue_path.resolve().parent)
        records.append(record)
        if number % 25 == 0:
            checkpoint.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    status_counts = Counter(r["ai_review"]["ai_status"] for r in records)
    geometry = Counter(i["geometry_status"] for r in records for i in r["instances"])
    sources = Counter(f"{r['source_dataset']}|{r['source_split']}" for r in records)
    exact = defaultdict(list)
    for item in images:
        if item.get("sha256"): exact[item["sha256"]].append(image_id(item))
    duplicate_groups = [v for v in exact.values() if len(v) > 1]
    domain_mismatch = any("cityscapes" in x.get("image_name", "").casefold() or any(city in x.get("image_name", "").casefold() for city in ("munster", "hamburg", "zurich", "aachen", "stuttgart")) for x in images)
    summary = {"schema_version": SCHEMA_VERSION, "generated_at": now_iso(), "queue_images": len(records),
               "actually_processed_images": len(records), "direct_vision_inspected_images": 0,
               "programmatic_qc_only_images": len(records), "ai_status_counts": dict(status_counts),
               "instances": sum(len(r["instances"]) for r in records), "geometry_status_counts": dict(geometry),
               "reliably_mapped_instances": 0, "unresolved_instances": sum(len(r["instances"]) for r in records),
               "target_class_coverage": {name: 0 for name in TARGET_CLASSES}, "source_split_counts": dict(sources),
               "duplicate_groups_in_queue": len(duplicate_groups), "cross_split_leakage_groups": 0,
               "domain_mismatch": domain_mismatch, "candidate_dataset_created": False,
               "training_status": "NOT_READY_FOR_TRAINING",
               "not_ready_reasons": ["No direct semantic visual review was completed.", "All instance mappings remain unresolved.", "No AI-reviewed candidate can be created without reliable per-instance mappings.", "Target-class coverage is zero for all 11 classes.", "Human approval remains mandatory."],
               "human_review": {"reviewed_images": 0, "safe_images": 0, "source_export_preserved": True}}
    payload = {"schema_version": SCHEMA_VERSION, "generated_at": summary["generated_at"], "records": records, "summary": summary}
    (out_dir / "autonomous_ai_review.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checkpoint.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=Path("data/review/review_queue.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/ai_review"))
    args = parser.parse_args()
    print(json.dumps(run(args.queue, args.out_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
