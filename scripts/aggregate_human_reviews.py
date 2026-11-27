#!/usr/bin/env python3
"""Aggregate Human Review exports, detect conflicts, and assess readiness."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from robotaxi_data.review import safe_gate as instance_safe_gate, apply_operations

TARGET_CLASSES = [
    "Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist",
    "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light",
]
CHECK_FIELDS = (
    "image_completeness_checked", "polygon_quality_checked",
    "class_mapping_checked", "issue_flags_checked",
)
STATUSES = {"SAFE", "MANUAL_REVIEW", "EXCLUDE"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def image_id_of(record: dict[str, Any] | str, key: str | None = None) -> str:
    """Return a complete UI image key; reject incomplete identifiers."""
    if key is not None:
        parts = key.split("|")
        if len(parts) == 3 and all(part.strip() for part in parts):
            return key
        raise ValueError(f"invalid item key: {key!r}")
    if isinstance(record, str):
        parts = record.split("|")
        if len(parts) == 3 and all(part.strip() for part in parts):
            return record
        raise ValueError(f"invalid image identifier: {record!r}")
    values = [record.get(k) for k in ("source_dataset", "source_split", "image_name")]
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("image ID requires non-empty source_dataset, source_split, and image_name")
    if any("|" in v for v in values):
        raise ValueError("image ID fields may not contain '|'")
    return "|".join(values)


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _valid_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)
    except ValueError:
        return False


def _clean_record(raw: dict[str, Any], image_id: str, source_file: str) -> dict[str, Any]:
    mappings = raw.get("instance_mappings", {})
    if mappings is None:
        mappings = {}
    if not isinstance(mappings, dict):
        mappings = {"__invalid__": {"target_class_id": None, "target_class_name": ""}}
    clean_mappings: dict[str, dict[str, Any]] = {}
    for line, mapping in mappings.items():
        if not isinstance(mapping, dict):
            mapping = {}
        raw_id = mapping.get("target_class_id")
        try:
            target_id = int(raw_id) if raw_id is not None and raw_id != "" else None
        except (TypeError, ValueError):
            target_id = None
        clean_mappings[str(line)] = {
            "target_class_id": target_id,
            "target_class_name": str(mapping.get("target_class_name") or ""),
        }
    status = str(raw.get("qc_status") or "MANUAL_REVIEW").strip().upper()
    return {
        "schema_version": raw.get("schema_version", 1),
        "operations": raw.get("operations"),
        "background_confirmed": raw.get("background_confirmed", False),
        "image_id": image_id,
        "image_name": raw.get("image_name", ""),
        "source_dataset": raw.get("source_dataset", ""),
        "source_split": raw.get("source_split", ""),
        "reviewer": str(raw.get("reviewer") or "").strip(),
        "reviewed_at": str(raw.get("reviewed_at") or "").strip(),
        "reviewed_timestamp_valid": _valid_timestamp(raw.get("reviewed_at")),
        **{field: _bool(raw.get(field)) for field in CHECK_FIELDS},
        "qc_status": status if status in STATUSES else f"INVALID:{status}",
        "review_notes": str(raw.get("review_notes") or ""),
        "issue_flags": [str(flag) for flag in raw.get("issue_flags", [])] if isinstance(raw.get("issue_flags", []), list) else [],
        "instance_mappings": clean_mappings,
        "source_file": source_file,
        "_raw": raw,
    }


def load_export(path: Path) -> list[dict[str, Any]]:
    """Load schema-v1 export records, preserving map keys as canonical IDs."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read export {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") not in (1, 2):
        raise ValueError(f"export {path}: expected object with schema_version=1")
    if not isinstance(data.get("items"), dict):
        raise ValueError(f"export {path}: schema-v1 items must be an object")
    result = []
    for key, value in data["items"].items():
        if not isinstance(value, dict):
            raise ValueError(f"export {path}: item {key!r} must be an object")
        image_id = image_id_of(value, key=str(key))
        try:
            field_id = image_id_of(value)
        except ValueError as exc:
            raise ValueError(f"export {path}: item {key!r} has missing image identity fields") from exc
        if field_id != image_id:
            raise ValueError(f"export {path}: key does not match identity fields for {key!r}")
        result.append(_clean_record({**value, "schema_version": data["schema_version"]}, image_id, str(path)))
    return result


def load_queue(queue_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    try:
        data = json.loads(queue_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read queue {queue_path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        raise ValueError(f"queue {queue_path}: expected object with images array")
    index: dict[str, dict[str, Any]] = {}
    for position, image in enumerate(data["images"]):
        if not isinstance(image, dict):
            raise ValueError(f"queue image at index {position} is not an object")
        image_id = image_id_of(image)
        if image_id in index:
            raise ValueError(f"duplicate image ID in queue: {image_id}")
        index[image_id] = image
    return index, data


def is_reviewed(record: dict[str, Any]) -> bool:
    """The UI stamps reviewed_at only when a status button is deliberately chosen."""
    return bool(record["reviewer"] and record["reviewed_timestamp_valid"])


def mapping_issues(record: dict[str, Any], queue_image: dict[str, Any] | None) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    image_id = record["image_id"]
    if queue_image is None:
        return [{"image_id": image_id, "instance_line": "", "source_class": "", "issue": "image_not_in_queue"}]
    if record.get("schema_version") == 2:
        try:
            apply_operations(queue_image, record["_raw"])
            return []
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            return [{"image_id": image_id, "instance_line": "", "source_class": "", "issue": str(exc)}]
    instances = queue_image.get("instances", [])
    if not isinstance(instances, list) or not instances:
        return [{"image_id": image_id, "instance_line": "", "source_class": "", "issue": "no_instances_in_queue"}]
    mappings = record["instance_mappings"]
    expected_lines: set[str] = set()
    for instance in instances:
        line = str(instance.get("line", ""))
        expected_lines.add(line)
        mapping = mappings.get(line)
        source_class = str(instance.get("source_class_name", ""))
        if mapping is None or mapping.get("target_class_id") is None:
            issues.append({"image_id": image_id, "instance_line": line, "source_class": source_class, "issue": "unmapped_instance"})
            continue
        target_id = mapping["target_class_id"]
        if not isinstance(target_id, int) or not 0 <= target_id < len(TARGET_CLASSES):
            issues.append({"image_id": image_id, "instance_line": line, "source_class": source_class, "issue": f"invalid_target_class_id:{target_id}"})
            continue
        expected_name = TARGET_CLASSES[target_id]
        if mapping.get("target_class_name") != expected_name:
            issues.append({"image_id": image_id, "instance_line": line, "source_class": source_class, "issue": f"target_name_id_mismatch:{mapping.get('target_class_name')}!={expected_name}"})
    for extra in sorted(set(mappings) - expected_lines):
        issues.append({"image_id": image_id, "instance_line": extra, "source_class": "", "issue": "mapping_for_unknown_instance"})
    return issues


def safe_gate(record: dict[str, Any], queue_image: dict[str, Any] | None, conflict: bool = False) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if queue_image is not None:
        _, modern_reasons = instance_safe_gate(queue_image, record["_raw"])
        reasons.extend(modern_reasons)
    if not record["reviewer"]:
        reasons.append("missing_reviewer_identity")
    if not record["reviewed_timestamp_valid"]:
        reasons.append("missing_or_invalid_reviewed_at")
    if record["qc_status"] != "SAFE":
        reasons.append(f"qc_status_{record['qc_status']}")
    for field in CHECK_FIELDS:
        if not record[field]:
            reasons.append(f"check_not_confirmed:{field}")
    if not record["review_notes"].strip():
        reasons.append("missing_review_notes")
    if conflict:
        reasons.append("unresolved_review_conflict")
    if queue_image is not None and str(queue_image.get("source_split", "")).casefold() == "test":
        reasons.append("test_split_excluded")
    for issue in mapping_issues(record, queue_image):
        reasons.append(f"mapping:{issue['instance_line']}:{issue['issue']}")
    if queue_image is not None:
        flags = queue_image.get("issue_flags", [])
        if flags and not record["issue_flags_checked"]:
            reasons.append("queue_issue_flags_not_confirmed")
    return not reasons, reasons


def _record_signature(record: dict[str, Any]) -> tuple[Any, ...]:
    return (record["qc_status"], record["reviewer"], record["review_notes"].strip(),
            tuple(sorted((k, v["target_class_id"], v["target_class_name"]) for k, v in record["instance_mappings"].items())),
            tuple(record[f] for f in CHECK_FIELDS), json.dumps(record.get("operations"), sort_keys=True), record.get("background_confirmed"))


def detect_conflicts(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if is_reviewed(record):
            grouped[record["image_id"]].append(record)
    result: dict[str, list[dict[str, Any]]] = {}
    for image_id, reviews in grouped.items():
        if len(reviews) < 2:
            continue
        reasons = set()
        statuses = {r["qc_status"] for r in reviews}
        if len(statuses) > 1:
            reasons.add("reviewers_disagree_on_status")
        by_reviewer: dict[str, set[tuple[Any, ...]]] = defaultdict(set)
        for review in reviews:
            by_reviewer[review["reviewer"]].add(_record_signature(review))
        if any(len(signatures) > 1 for signatures in by_reviewer.values()):
            reasons.add("same_reviewer_multiple_results")
        by_line: dict[str, set[tuple[Any, Any]]] = defaultdict(set)
        for review in reviews:
            for line, mapping in review["instance_mappings"].items():
                by_line[line].add((mapping["target_class_id"], mapping["target_class_name"]))
        if any(len(values) > 1 for values in by_line.values()):
            reasons.add("instance_mapping_disagreement")
        if len({json.dumps(r.get("operations"), sort_keys=True) for r in reviews}) > 1:
            reasons.add("instance_operation_disagreement")
        if reasons:
            result[image_id] = [{"reason": reason, "record": review} for reason in sorted(reasons) for review in reviews]
    return result


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_exports(exports_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    files = sorted(exports_dir.glob("*.json"))
    if not files:
        raise ValueError(f"no JSON export files found in {exports_dir}")
    records: list[dict[str, Any]] = []
    file_summaries: list[dict[str, Any]] = []
    duplicate_file_hashes: dict[str, list[str]] = defaultdict(list)
    errors = []
    for path in files:
        duplicate_file_hashes[_hash(path)].append(str(path))
        loaded = load_export(path)
        records.extend(loaded)
        file_summaries.append({"file": str(path), "records": len(loaded)})
    duplicate_files = [paths for paths in duplicate_file_hashes.values() if len(paths) > 1]
    for paths in duplicate_files:
        errors.append("duplicate_export_file:" + "|".join(paths))
    return records, file_summaries, errors


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(queue_path: Path, exports_dir: Path, out_dir: Path) -> dict[str, Any]:
    queue_index, queue_data = load_queue(queue_path)
    records, export_files, export_warnings = _read_exports(exports_dir)
    conflicts = detect_conflicts(records)
    export_counts = Counter(r["image_id"] for r in records)
    conflicts_rows: list[dict[str, Any]] = []
    for image_id, details in conflicts.items():
        for detail in details:
            rec = detail["record"]
            conflicts_rows.append({"image_id": image_id, "conflict_type": detail["reason"],
                                   "reviewer": rec["reviewer"], "status": rec["qc_status"],
                                   "source_file": rec["source_file"]})
    missing_queue = sorted({r["image_id"] for r in records} - set(queue_index))
    for image_id in missing_queue:
        paths = sorted({r["source_file"] for r in records if r["image_id"] == image_id})
        conflicts_rows.append({"image_id": image_id, "conflict_type": "image_not_in_queue",
                               "reviewer": "", "status": "", "source_file": "|".join(paths)})
    unresolved_rows = []
    per_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        per_image[record["image_id"]].append(record)
        qimg = queue_index.get(record["image_id"])
        for issue in mapping_issues(record, qimg):
            unresolved_rows.append({**issue, "reviewer": record["reviewer"], "source_file": record["source_file"]})
    _write_csv(out_dir / "review_conflicts.csv", conflicts_rows,
               ["image_id", "conflict_type", "reviewer", "status", "source_file"])
    _write_csv(out_dir / "unresolved_instances.csv", unresolved_rows,
               ["image_id", "instance_line", "source_class", "issue", "reviewer", "source_file"])

    aggregated_records = []
    orphan_export_records: list[dict[str, Any]] = []
    status_counts = Counter()
    reviewer_names = {r["reviewer"] for r in records if is_reviewed(r)}
    reviewed_ids: set[str] = set()
    accepted_safe: list[dict[str, Any]] = []
    safe_failures = Counter()
    instance_counts = Counter()
    source_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    source_counts: dict[str, Counter[str]] = defaultdict(Counter)
    test_leakage: list[str] = []
    for image_id, qimg in queue_index.items():
        reviews = per_image.get(image_id, [])
        human_reviews = [r for r in reviews if is_reviewed(r)]
        if human_reviews:
            reviewed_ids.add(image_id)
        conflict = image_id in conflicts
        is_test_split = str(qimg.get("source_split", "")).casefold() == "test"
        if is_test_split:
            status = "EXCLUDE"
        elif conflict:
            status = "MANUAL_REVIEW"
        elif not human_reviews:
            status = "MANUAL_REVIEW"
        else:
            review_statuses = {r["qc_status"] for r in human_reviews}
            selected_status = next(iter(review_statuses)) if len(review_statuses) == 1 else "MANUAL_REVIEW"
            status = selected_status if selected_status in STATUSES else "MANUAL_REVIEW"
        selected_status = status
        valid_safe = False
        chosen_mapping: dict[str, dict[str, Any]] = {}
        if status == "SAFE" and human_reviews and not conflict and not is_test_split:
            gates = [safe_gate(r, qimg, False) for r in human_reviews]
            valid_safe = all(ok for ok, _ in gates)
            for _, reasons in gates:
                safe_failures.update(reasons)
            mappings = [r["instance_mappings"] for r in human_reviews]
            if mappings and all(item == mappings[0] for item in mappings):
                chosen_mapping = mappings[0]
            else:
                valid_safe = False
                safe_failures["review_mappings_not_identical"] += 1
        elif status == "SAFE":
            valid_safe = False
            safe_failures["conflict_or_no_review"] += 1
        if status == "SAFE" and not valid_safe:
            status = "MANUAL_REVIEW"
        status_counts[status] += 1
        if valid_safe:
            if human_reviews[0].get("schema_version") == 2:
                _, edits = apply_operations(qimg, human_reviews[0]["_raw"])
                chosen_mapping = {op["target_instance_id"]: {"target_class_id": op["target_class_id"], "target_class_name": TARGET_CLASSES[op["target_class_id"]]} for op in edits if op["action"] != "DELETE"}
            accepted_safe.append({"image_id": image_id, "source_dataset": qimg["source_dataset"],
                                  "source_split": qimg["source_split"], "image_name": qimg["image_name"],
                                  "target_mappings": chosen_mapping, "reviewers": sorted({r["reviewer"] for r in human_reviews}),
                                  "review_record": human_reviews[0]["_raw"]})
            for mapping in chosen_mapping.values():
                if mapping["target_class_id"] is not None:
                    instance_counts[TARGET_CLASSES[mapping["target_class_id"]]] += 1
        split = str(qimg.get("source_split", ""))
        source = str(qimg.get("source_dataset", ""))
        source_split_counts[f"{source}|{split}"][status] += 1
        source_counts[source][status] += 1
        if split.casefold() == "test":
            test_leakage.append(image_id)
        aggregated_records.append({
            "image_id": image_id, "source_dataset": source, "source_split": split,
            "image_name": qimg.get("image_name", ""), "status": status,
            "reviewer_selected_status": selected_status,
            "reviewed": bool(human_reviews), "review_count": len(human_reviews),
            "reviewers": sorted({r["reviewer"] for r in human_reviews}),
            "export_records": [{
                "reviewer": r["reviewer"], "reviewed_at": r["reviewed_at"],
                "reviewed_timestamp_valid": r["reviewed_timestamp_valid"],
                "qc_status": r["qc_status"], "review_notes": r["review_notes"],
                "issue_flags": r["issue_flags"],
                **{field: r[field] for field in CHECK_FIELDS},
                "instance_mappings": r["instance_mappings"], "operations": r.get("operations"), "review_record": r["_raw"], "source_file": r["source_file"],
            } for r in reviews],
            "conflict": conflict, "safe_gate_passed": valid_safe,
            "safe_gate_reasons": [reason for r in human_reviews for ok, rs in [safe_gate(r, qimg, conflict)] if not ok for reason in rs],
            "instance_mappings": chosen_mapping if valid_safe else {},
        })
    for image_id in missing_queue:
        status_counts["ORPHAN_EXPORT_RECORD"] += export_counts[image_id]
        orphan_export_records.extend({
            "image_id": image_id, "status": record["qc_status"], "reviewer": record["reviewer"],
            "reviewed_at": record["reviewed_at"], "source_file": record["source_file"],
            "issue": "image_not_in_queue",
        } for record in per_image[image_id])

    near_warnings = []
    exact_groups: dict[str, list[str]] = defaultdict(list)
    for image_id, qimg in queue_index.items():
        group = str(qimg.get("exact_duplicate_group") or qimg.get("precomputed_exact_group") or "").strip()
        if group:
            exact_groups[group].append(image_id)
        for warning in qimg.get("near_duplicate_warnings", []) or []:
            near_warnings.append({"image_id": image_id, "other_image": warning.get("image_name", ""),
                                  "other_split": warning.get("source_split", ""),
                                  "hamming_distance": warning.get("hamming_distance", ""),
                                  "in_review_queue": bool(warning.get("in_review_queue"))})
    represented_exact_groups = dict(exact_groups)
    exact_duplicate_queue_groups = {k: v for k, v in exact_groups.items() if len(v) > 1}
    image_export_sources: dict[str, set[str]] = defaultdict(set)
    for record in records:
        image_export_sources[record["image_id"]].add(record["source_file"])
    duplicate_export_record_ids = sorted(k for k, sources in image_export_sources.items() if len(sources) > 1)
    dataset_ready = (bool(accepted_safe) and not conflicts and not missing_queue and not test_leakage
                     and all(instance_counts[name] > 0 for name in TARGET_CLASSES)
                     and any(x["source_split"] == "train" for x in accepted_safe)
                     and any(x["source_split"] == "valid" for x in accepted_safe))
    not_ready_reasons = []
    if not accepted_safe:
        not_ready_reasons.append("No image passed the signed human SAFE gate.")
    missing_classes = [name for name in TARGET_CLASSES if instance_counts[name] == 0]
    if missing_classes:
        not_ready_reasons.append("Missing SAFE target classes: " + ", ".join(missing_classes))
    if not any(x["source_split"] == "train" for x in accepted_safe):
        not_ready_reasons.append("No SAFE train images.")
    if not any(x["source_split"] == "valid" for x in accepted_safe):
        not_ready_reasons.append("No SAFE valid images.")
    if conflicts:
        not_ready_reasons.append(f"{len(conflicts)} image(s) have unresolved review conflicts.")
    if missing_queue:
        not_ready_reasons.append(f"{len(missing_queue)} export image(s) are absent from the queue.")
    if test_leakage:
        not_ready_reasons.append(f"Queue contains {len(test_leakage)} test-split image(s); they are excluded from candidates.")
    if export_warnings:
        not_ready_reasons.append("Duplicate export file(s) detected.")
    not_ready_reasons.append("Review aggregation alone does not verify source licenses, final snapshot, fixed validation or training checks.")
    readiness = {
        "schema_version": 1, "generated_at": now_iso(),
        "training_status": "NOT_READY_FOR_TRAINING",
        "ready_for_training": False,
        "review_coverage_gate_passed": dataset_ready,
        "queue_images": len(queue_index), "export_files": export_files,
        "export_records": len(records), "export_unique_image_ids": len(export_counts),
        "reviewed_images": len(reviewed_ids), "unreviewed_images": len(queue_index) - len(reviewed_ids),
        "status_counts": {s: status_counts[s] for s in ("SAFE", "MANUAL_REVIEW", "EXCLUDE")},
        "reviewers": sorted(reviewer_names), "reviewer_count": len(reviewer_names),
        "conflict_image_count": len(conflicts) + len(missing_queue),
        "review_conflict_image_count": len(conflicts), "orphan_export_image_count": len(missing_queue),
        "conflict_rows": len(conflicts_rows),
        "unresolved_mapping_rows": len(unresolved_rows), "missing_queue_image_ids": missing_queue,
        "target_class_instances_safe": {name: instance_counts[name] for name in TARGET_CLASSES},
        "source_status_counts": {source: dict(counts) for source, counts in source_counts.items()},
        "source_split_status_counts": {key: dict(counts) for key, counts in source_split_counts.items()},
        "duplicate_export_warnings": export_warnings,
        "exact_duplicate_groups_represented_in_queue": len(represented_exact_groups),
        "exact_duplicate_queue_images": sum(len(v) for v in represented_exact_groups.values()),
        "exact_duplicate_groups_repeated_in_queue": len(exact_duplicate_queue_groups),
        "duplicate_export_record_image_ids": duplicate_export_record_ids,
        "duplicate_export_record_image_count": len(duplicate_export_record_ids),
        "near_duplicate_warning_rows": len(near_warnings),
        "test_split_images_in_queue": len(test_leakage),
        "test_split_image_ids": test_leakage,
        "safe_images": len(accepted_safe), "safe_gate_failure_reasons": dict(safe_failures),
        "not_ready_reasons": not_ready_reasons,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aggregated_reviews.json").write_text(json.dumps({
        "schema_version": 1, "generated_at": readiness["generated_at"],
        "records": aggregated_records, "orphan_export_records": orphan_export_records,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "accepted_reviews.json").write_text(json.dumps({"schema_version": 2, "records": accepted_safe}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "dataset_readiness.json").write_text(json.dumps(readiness, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    repo_root = out_dir.resolve().parents[1]
    report_dir = repo_root / "report" / "individual"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "thanhquang_phase4_aggregation.json").write_text(json.dumps(readiness, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_reports(report_dir, readiness, near_warnings, accepted_safe)
    return readiness


def _write_reports(report_dir: Path, readiness: dict[str, Any], near_warnings: list[dict[str, Any]], safe: list[dict[str, Any]]) -> None:
    lines = [
        "# Phase 4 – Human Review aggregation", "",
        f"Generated: {readiness['generated_at']}", "",
        "## Summary", "",
        f"- Queue images: **{readiness['queue_images']}**",
        f"- Export records: **{readiness['export_records']}** across {len(readiness['export_files'])} JSON file(s).",
        f"- Actually reviewed images (reviewer identity and UI review timestamp): **{readiness['reviewed_images']}**; unreviewed: **{readiness['unreviewed_images']}**.",
        f"- SAFE / MANUAL_REVIEW / EXCLUDE: **{readiness['status_counts']['SAFE']} / {readiness['status_counts']['MANUAL_REVIEW']} / {readiness['status_counts']['EXCLUDE']}**.",
        f"- Reviewers: **{readiness['reviewer_count']}**.",
        f"- Conflict images: **{readiness['conflict_image_count']}**; unresolved instance mappings: **{readiness['unresolved_mapping_rows']}**.",
        f"- Duplicate export files: **{len(readiness['duplicate_export_warnings'])}**; image IDs repeated across export files: **{readiness['duplicate_export_record_image_count']}**.",
        f"- Queue images associated with exact-duplicate groups: **{readiness['exact_duplicate_queue_images']}** across {readiness['exact_duplicate_groups_represented_in_queue']} group(s); near-duplicate warning rows: **{readiness['near_duplicate_warning_rows']}**.",
        f"- Test-split images in queue: **{readiness['test_split_images_in_queue']}**.",
        f"- Readiness: **{readiness['training_status']}**.", "", "## SAFE target instances", "",
        "| Target class | SAFE instances |", "|---|---:|",
    ]
    lines.extend(f"| {name} | {count} |" for name, count in readiness["target_class_instances_safe"].items())
    lines += ["", "## By source and split", "", "| Source / split | Status counts |", "|---|---|"]
    lines.extend(f"| {key} | {', '.join(f'{k}: {v}' for k, v in counts.items())} |" for key, counts in readiness["source_split_status_counts"].items())
    lines += ["", "## Readiness blockers", ""]
    lines.extend(f"- {reason}" for reason in readiness["not_ready_reasons"])
    if readiness["duplicate_export_warnings"]:
        lines += ["", "## Duplicate export warnings", ""]
        lines.extend(f"- {warning}" for warning in readiness["duplicate_export_warnings"])
    lines += ["", "The export records are treated as reviewed only when a non-empty reviewer identity and a valid `reviewed_at` timestamp are both present, matching the browser UI's explicit status action. SAFE additionally passes all checkboxes, notes, instance-level target ID/name validation, and conflict checks. No candidate dataset is emitted unless all readiness gates pass.", ""]
    (report_dir / "thanhquang_phase4_aggregation.md").write_text("\n".join(lines), encoding="utf-8")
    readiness_md = ["# Dataset readiness", "", f"Status: **{readiness['training_status']}**", ""]
    readiness_md.extend(f"- {reason}" for reason in readiness["not_ready_reasons"])
    readiness_md += ["", f"SAFE reviewed images: {readiness['safe_images']}", f"Test leakage in queue: {readiness['test_split_images_in_queue']}", ""]
    (report_dir / "thanhquang_dataset_readiness.md").write_text("\n".join(readiness_md), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True, help="review_queue.json generated by Phase 3")
    parser.add_argument("--exports-dir", type=Path, required=True, help="directory containing schema-v1 JSON exports")
    parser.add_argument("--out-dir", type=Path, required=True, help="data/review output directory")
    args = parser.parse_args(argv)
    for label, path in (("queue", args.queue), ("exports directory", args.exports_dir)):
        if not path.exists():
            parser.error(f"{label} does not exist: {path}")
    try:
        readiness = aggregate(args.queue, args.exports_dir, args.out_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Aggregation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "training_status": readiness["training_status"],
        "queue_images": readiness["queue_images"],
        "export_records": readiness["export_records"],
        "reviewed_images": readiness["reviewed_images"],
        "status_counts": readiness["status_counts"],
        "reviewer_count": readiness["reviewer_count"],
        "conflict_image_count": readiness["conflict_image_count"],
        "unresolved_mapping_rows": readiness["unresolved_mapping_rows"],
        "not_ready_reasons": readiness["not_ready_reasons"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
