#!/usr/bin/env python3
"""Inventory and safely gate the Team 45 600-image segmentation delivery.

This script is deliberately non-destructive: it reads the raw source folders,
does not copy or alter images, and never creates labels from filenames.  It
emits a resumable inventory/QC checkpoint and provenance manifest.  A ZIP is
only permitted after every source image has a semantically reviewed valid YOLO
segmentation label, which this script does not claim to provide.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

FOLDERS = tuple(f"nguoi_{i}" for i in range(1, 6))
PRIORITY = ("dem", "mua", "bagac", "xetai", "dau_keo", "xichlo", "xedap", "xebuyt")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_NAMES = ("Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist", "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def image_size(path: Path) -> tuple[int, int]:
    """Read JPEG/PNG dimensions without an optional image package."""
    with path.open("rb") as stream:
        header = stream.read(32)
        if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 24:
            return struct.unpack(">II", header[16:24])
        if not header.startswith(b"\xff\xd8"):
            raise ValueError("unsupported image format")
        stream.seek(2)
        while True:
            byte = stream.read(1)
            while byte == b"\xff":
                byte = stream.read(1)
            if not byte:
                raise ValueError("truncated JPEG")
            marker = byte[0]
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            length_bytes = stream.read(2)
            if len(length_bytes) != 2:
                raise ValueError("truncated JPEG segment")
            length = int.from_bytes(length_bytes, "big")
            if length < 2:
                raise ValueError("invalid JPEG segment")
            if marker in set(range(0xC0, 0xC4)) | set(range(0xC5, 0xC8)) | set(range(0xC9, 0xCC)) | set(range(0xCD, 0xD0)):
                data = stream.read(length - 2)
                if len(data) < 5:
                    raise ValueError("truncated JPEG frame")
                return int.from_bytes(data[3:5], "big"), int.from_bytes(data[1:3], "big")
            stream.seek(length - 2, 1)


def group_rank(name: str) -> tuple[int, str]:
    group = name.split("__", 1)[0]
    if group in PRIORITY:
        return (PRIORITY.index(group), name)
    if group.startswith("nga_tu_"):
        return (len(PRIORITY), name)
    if group == "camera_ngay":
        return (len(PRIORITY) + 1, name)
    return (len(PRIORITY) + 2, name)


def source_rows(csv_path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    needed = {"thu_muc", "file", "nhom", "nguon", "giay_phep_tac_gia"}
    if not rows or not needed.issubset(rows[0]):
        raise ValueError("danh_sach.csv is missing required provenance columns")
    keyed = {(row["thu_muc"], row["file"]): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("danh_sach.csv has duplicate folder/filename rows")
    return keyed


def run(source: Path, out: Path) -> dict:
    provenance = source_rows(source / "danh_sach.csv")
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    folder_reports: dict[str, dict] = {}
    seen_keys: set[tuple[str, str]] = set()
    for folder in FOLDERS:
        directory = source / folder
        files = sorted((p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS), key=lambda p: group_rank(p.name))
        folder_records = []
        for index, image in enumerate(files, 1):
            key = (folder, image.name)
            seen_keys.add(key)
            metadata = provenance.get(key)
            issues = []
            width = height = None
            digest = None
            try:
                width, height = image_size(image)
                digest = sha256(image)
            except (OSError, ValueError) as exc:
                issues.append(f"image_decode_or_hash_error:{exc}")
            if metadata is None:
                issues.append("provenance_row_missing")
            elif metadata["nhom"] != image.name.split("__", 1)[0]:
                issues.append("filename_group_mismatches_manifest")
            record = {
                "sequence": index, "filename": image.name, "folder": folder,
                "group": image.name.split("__", 1)[0], "source_path": str(image),
                "label_path": None, "width": width, "height": height, "sha256": digest,
                "source": metadata["nguon"] if metadata else None,
                "author_license": metadata["giay_phep_tac_gia"] if metadata else None,
                "programmatic_qc": "PASS" if not issues else "FAIL", "qc_issues": issues,
                "annotation_status": "UNLABELED_SOURCE_NO_SEMANTIC_PRELABEL",
                "prelabel_status": "NOT_RUN_NO_COMPATIBLE_MODEL_AVAILABLE",
                "semantic_vision_review": "NOT_COMPLETED",
                "human_approval": "REQUIRED", "class_distribution": {name: 0 for name in CLASS_NAMES},
            }
            records.append(record); folder_records.append(record)
            if index % 25 == 0:
                (out / f"{folder}_checkpoint_{index:03d}.json").write_text(json.dumps({"folder": folder, "processed": index, "records": folder_records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        groups = Counter(r["group"] for r in folder_records)
        failures = sum(r["programmatic_qc"] == "FAIL" for r in folder_records)
        report = {"folder": folder, "expected_images": 120, "discovered_images": len(folder_records), "programmatic_qc_pass": len(folder_records) - failures, "programmatic_qc_fail": failures, "group_distribution": dict(sorted(groups.items())), "annotation_status_counts": dict(Counter(r["annotation_status"] for r in folder_records)), "packaging_status": "BLOCKED_NO_VALID_SEMANTIC_LABELS", "records": folder_records}
        folder_reports[folder] = report
        (out / f"{folder}_qc.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    orphan_provenance = sorted(set(provenance) - seen_keys)
    csv_fields = ["filename", "folder", "group", "source", "author_license", "annotation_status", "prelabel_status", "semantic_vision_review", "human_approval", "label_path", "programmatic_qc", "qc_issues"]
    with (out / "team45_600_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields); writer.writeheader()
        for record in records:
            writer.writerow({field: "; ".join(record[field]) if field == "qc_issues" else record[field] for field in csv_fields})
    summary = {"generated_at": now(), "source_root": str(source), "expected_images": 600, "discovered_images": len(records), "per_folder": {folder: {key: value for key, value in report.items() if key != "records"} for folder, report in folder_reports.items()}, "programmatic_qc_pass": sum(r["programmatic_qc"] == "PASS" for r in records), "programmatic_qc_fail": sum(r["programmatic_qc"] == "FAIL" for r in records), "prelabel_images": 0, "semantic_vision_reviewed_images": 0, "human_approved_images": 0, "polygons": 0, "class_distribution": {name: 0 for name in CLASS_NAMES}, "missing_license_or_author": sum(not r["author_license"] for r in records), "missing_provenance_rows": len(orphan_provenance), "orphan_provenance_rows": [{"folder": f, "filename": n} for f, n in orphan_provenance], "unresolved_cases": ["No compatible local segmentation model was available for prelabeling.", "No existing source labels were present.", "The requested D guideline for ba gác/xích lô driver treatment was not supplied; labels remain uncreated.", "No semantic visual review or human approval was performed."], "package_status": {folder: "NOT_CREATED: no valid, semantically reviewed labels" for folder in FOLDERS}, "zip_structure_validation": "NOT_APPLICABLE: ZIP files were correctly withheld"}
    payload = {"summary": summary, "records": records}
    (out / "team45_600_review.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# Team 45 600-image annotation gate report", "", "## Outcome", "", "All five folders were inventoried and programmatically QC-checked. No labels or ZIPs were created because the source contains no labels and this environment has no compatible local segmentation model; creating empty or guessed labels would violate the annotation-evidence requirement.", "", "## Counts", "", f"- Images discovered: {summary['discovered_images']} / 600", f"- Programmatic image QC: {summary['programmatic_qc_pass']} pass, {summary['programmatic_qc_fail']} fail", "- Model prelabels: 0", "- Semantic visual reviews: 0", "- Human approvals: 0", "- Polygons: 0", f"- Missing license/author: {summary['missing_license_or_author']}", "", "## Per-folder QC", "", "| Folder | Images | QC pass | QC fail | Packaging |", "|---|---:|---:|---:|---|"]
    for folder, report in folder_reports.items():
        md.append(f"| {folder} | {report['discovered_images']} | {report['programmatic_qc_pass']} | {report['programmatic_qc_fail']} | blocked |")
    md += ["", "## Evidence status", "", "- Programmatic QC completed: image discovery, manifest matching, image header decoding, SHA-256 recording, folder/group accounting.", "- Model prelabel: not run; no compatible installed model/library was found.", "- Semantic visual review: not completed.", "- Human approval: required; none asserted.", "", "## Unresolved / required before packaging", ""] + [f"- {item}" for item in summary["unresolved_cases"]] + ["", "The five required ZIP files were not created. Each package requires one valid semantic YOLO-seg label file per image and a passed geometry/class validation before it may be emitted.", ""]
    report_path = Path("report/individual/thanhquang_team45_600_review.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(md), encoding="utf-8")
    json_report_path = Path("report/individual/thanhquang_team45_600_review.json")
    json_report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/review/team45_600"))
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.out), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
