#!/usr/bin/env python3
"""Build an offline, human-only review queue from the Phase 1/2 datasets.

Only train/valid images are considered. Exact SHA-256 duplicates are collapsed
before sampling; near-duplicates remain visible as warnings. The script copies
selected images into data/review/assets and never writes to either raw dataset.
All review decisions start MANUAL_REVIEW.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import audit_vietnamtraffic as vt
import prepare_vietnam_seg_review_100 as v100

TARGET_CLASSES = [
    "Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist",
    "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light",
]
VT_CLASSES = ["Bicycle", "Bus", "Car", "Motorbike", "Person"]
V100_CLASSES = ["car", "truck", "bus", "motorcycle"]
IMAGE_EXTS = vt.EXTS
MAX_IMAGES = 500
BATCH_SIZE = 50


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_path(value: str | Path) -> str:
    # Avoid filesystem stat calls: duplicate audit contains ~50k rows and this
    # function is called for both ends of every near-duplicate pair.
    return os.path.normcase(os.path.abspath(os.fspath(value))).replace("/", "\\").casefold()


def _new_candidate(source: str, split: str, image: Path, label: Path,
                   source_names: list[str]) -> dict:
    return {
        "image_name": image.name,
        "source_dataset": source,
        "source_split": split,
        "source_image_path": str(image.resolve()),
        "source_label_path": str(label.resolve()),
        "source_class_names": source_names,
        "instances": [],
        "issue_flags": set(),
        "issue_details": [],
        "source_qc_status": "",
        "source_qc_reason": "",
        "difficulty": "",
        "sha256": "",
        "width": 0,
        "height": 0,
        "exact_duplicate_group": "",
        "near_duplicate_warnings": [],
        "selected_reasons": [],
    }


def _parse_instances(candidate: dict, parser, source_names: list[str]) -> None:
    label = Path(candidate["source_label_path"])
    if not label.is_file():
        candidate["issue_flags"].add("missing_annotation_file")
        return
    lines = label.read_text(encoding="utf-8-sig").splitlines()
    if not any(line.strip() for line in lines):
        candidate["issue_flags"].add("empty_annotation_file_check_completeness")
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        class_id, points, issue = parser(line)
        if class_id is None or not 0 <= class_id < len(source_names):
            candidate["issue_flags"].add("invalid_class_or_annotation_geometry")
            continue
        if issue:
            candidate["issue_flags"].update(x for x in issue.split(";") if x)
        candidate["instances"].append({
            "line": line_number,
            "source_instance_id": str(line_number),
            "source_class_id": class_id,
            "source_class_name": source_names[class_id],
            "points": [[float(x), float(y)] for x, y in points],
            "target_class_id": None,
            "target_class_name": "",
            "issue_flags": [x for x in issue.split(";") if x] if issue else [],
        })


def _quick_class_parser(line: str, class_count: int):
    """Read only class IDs during sampling; polygon geometry is parsed for chosen images only."""
    fields = line.split()
    if not fields:
        return None, [], "empty"
    try:
        class_id = int(fields[0])
    except ValueError:
        return None, [], "non_numeric_label"
    if not 0 <= class_id < class_count:
        return class_id, [], "invalid_class_id"
    return class_id, [], ""


def collect_vietnamtraffic(root: Path, report_dir: Path) -> list[dict]:
    qc_rows = read_csv(report_dir / "vietnamtraffic_image_qc.csv")
    qc = {(row.get("source_split", ""), row.get("image_name", "")): row for row in qc_rows}
    issue_by_image: dict[tuple[str, str], set[str]] = defaultdict(set)
    issue_details: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in read_csv(report_dir / "vietnamtraffic_polygon_issues.csv"):
        split, name, issue = row.get("split", ""), row.get("image_name", ""), row.get("issue", "")
        if issue:
            issue_by_image[(split, name)].add(issue)
            issue_details[(split, name)].append({"line": row.get("line", ""), "issue": issue,
                                                  "source_class_id": "", "source_class_name": "",
                                                  "source_label_path": str(root / split / "labels" / row.get("label_name", ""))})
    for row in read_csv(report_dir / "vietnamtraffic_small_masks.csv"):
        key = (row.get("source_split", ""), row.get("image_name", ""))
        issue_by_image[key].add("small_mask_below_64px_at_640")
        issue_details[key].append({"line": row.get("line", ""), "issue": "small_mask_below_64px_at_640",
                                   "source_class_id": row.get("source_id", ""),
                                   "source_class_name": row.get("source_class", ""),
                                   "source_label_path": str(root / key[0] / "labels" / row.get("label_name", ""))})
    dhash_by_path = {}
    dimensions_by_path = {}
    for row in read_csv(report_dir / "vietnamtraffic_image_decode_hashes.csv"):
        if row.get("dhash") and not row.get("decode_error"):
            key = normalized_path(row.get("path", ""))
            dhash_by_path[key] = row["dhash"]
            try:
                dimensions_by_path[key] = (int(row.get("width", 0)), int(row.get("height", 0)))
            except ValueError:
                pass
    exact_group_by_path = {}
    for row in read_csv(report_dir / "vietnamtraffic_duplicate_images.csv"):
        if row.get("duplicate_type") == "sha256_exact":
            exact_group_by_path[normalized_path(row.get("path", ""))] = row.get("duplicate_group_id", "")

    candidates = []
    for split in ("train", "valid"):
        for image in sorted((root / split / "images").glob("*")):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTS:
                continue
            candidate = _new_candidate("Vietnam Traffic 5Classes v1", split, image,
                                       root / split / "labels" / f"{image.stem}.txt", VT_CLASSES)
            candidate["dhash"] = dhash_by_path.get(normalized_path(image))
            candidate["precomputed_exact_group"] = exact_group_by_path.get(normalized_path(image), "")
            row = qc.get((split, image.name), {})
            candidate["source_qc_status"] = row.get("qc_status", "")
            candidate["source_qc_reason"] = row.get("reason", "")
            candidate["issue_flags"].update(issue_by_image[(split, image.name)])
            candidate["issue_details"].extend(issue_details[(split, image.name)])
            candidate["issue_flags"].add("human_check_missing_or_incomplete_masks")
            candidate["issue_flags"].add("human_check_class_mapping")
            _parse_instances(candidate, lambda line: _quick_class_parser(line, len(VT_CLASSES)), VT_CLASSES)
            if any(x["source_class_name"] in {"Bicycle", "Motorbike", "Person"} for x in candidate["instances"]):
                candidate["issue_flags"].add("unresolved_instance_class_mapping")
            for instance in candidate["instances"]:
                instance["issue_flags"].extend(
                    detail["issue"] for detail in candidate["issue_details"]
                    if str(detail.get("line", "")) == str(instance["line"])
                )
            if len(candidate["instances"]) >= 20:
                candidate["issue_flags"].add("crowded_20_or_more_instances")
            if not candidate["instances"]:
                candidate["issue_flags"].add("human_check_missing_annotations")
            dimensions = dimensions_by_path.get(normalized_path(image))
            if dimensions:
                candidate["width"], candidate["height"] = dimensions
            else:
                candidate["issue_flags"].add("image_dimensions_unreadable")
            candidates.append(candidate)
    return candidates


def collect_vietnam100(root: Path) -> list[dict]:
    manifest = read_csv(root / "manifest.csv")
    candidates = []
    for row in manifest:
        split = row.get("source_split", "")
        if split not in {"train", "valid"}:
            continue
        image = root / row.get("image_path", "")
        label = root / row.get("label_path", "")
        if not image.is_file():
            continue
        candidate = _new_candidate("Vietnam Seg Review 100", split, image, label, V100_CLASSES)
        candidate["precomputed_exact_group"] = ""
        if row.get("sha256"):
            candidate["sha256"] = row["sha256"].strip()
        candidate["difficulty"] = row.get("difficulty", "")
        candidate["issue_flags"].add("human_check_missing_or_incomplete_masks")
        candidate["issue_flags"].add("human_check_class_mapping")
        _parse_instances(candidate, lambda line: _quick_class_parser(line, len(V100_CLASSES)), V100_CLASSES)
        # Phase 1's original geometry issue report used an older checker with
        # known false positives. Re-evaluate this small source with the corrected
        # polygon parser instead of inheriting stale self-intersection flags.
        try:
            parsed_by_line = {}
            for line_no, text in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not text.strip():
                    continue
                class_id, points, _ = v100.parse_label_line(text)
                parsed_by_line[line_no] = (class_id, points)
            for instance in candidate["instances"]:
                class_id, points = parsed_by_line.get(instance["line"], (None, []))
                issue = ""
                if class_id != instance["source_class_id"]:
                    issue = "class_id_mismatch_during_geometry_parse"
                instance["points"] = [[float(x), float(y)] for x, y in points]
                if issue:
                    instance["issue_flags"].append(issue)
                    candidate["issue_flags"].add(issue)
                    candidate["issue_details"].append({
                        "line": instance["line"], "issue": issue,
                        "source_class_id": instance["source_class_id"],
                        "source_class_name": instance["source_class_name"],
                        "source_label_path": str(label.resolve()),
                    })
            # Reuse the Phase 1 report's issue rows for exact affected lines;
            # their stale self-intersection flags are deliberately not reused.
            for issue_row in read_csv(REPO_ROOT / "report" / "individual" / "vietnam100_polygon_issues.csv"):
                if issue_row.get("file") != image.name:
                    continue
                issue = issue_row.get("issue", "")
                line_no = issue_row.get("line", "")
                if not line_no or issue == "self_intersection" or issue not in {
                    "coordinate_out_of_range", "zero_area", "invalid_polygon_length",
                    "fewer_than_3_points", "fewer_than_3_unique_points",
                }:
                    continue
                candidate["issue_flags"].add(issue)
                candidate["issue_details"].append({
                    "line": line_no, "issue": issue, "source_class_id": "",
                    "source_class_name": "", "source_label_path": str(label.resolve()),
                })
        except OSError:
            candidate["issue_flags"].add("label_unreadable_during_geometry_parse")
        if any(x["source_class_name"] == "motorcycle" for x in candidate["instances"]):
            candidate["issue_flags"].add("unresolved_motorcycle_vs_motorcyclist")
        if len(candidate["instances"]) >= 20:
            candidate["issue_flags"].add("crowded_20_or_more_instances")
        if not candidate["instances"]:
            candidate["issue_flags"].add("human_check_missing_annotations")
        try:
            candidate["width"], candidate["height"] = v100.image_size(image)
        except (OSError, ValueError):
            candidate["issue_flags"].add("image_dimensions_unreadable")
        candidates.append(candidate)
    return candidates


def attach_exact_duplicates(candidates: list[dict], precomputed_group_by_path: dict[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    by_hash: dict[str, list[dict]] = defaultdict(list)
    errors = []
    for candidate in candidates:
        precomputed_group = candidate.get("precomputed_exact_group", "")
        if precomputed_group_by_path:
            precomputed_group = precomputed_group_by_path.get(normalized_path(candidate["source_image_path"]), precomputed_group)
        if precomputed_group:
            candidate["exact_duplicate_group"] = precomputed_group
            by_hash["group:" + precomputed_group].append(candidate)
            continue
        if candidate.get("sha256"):
            by_hash["sha256:" + candidate["sha256"]].append(candidate)
            continue
        if precomputed_group_by_path is None:
            # No duplicate audit available; hash every candidate to detect exact
            # duplicates across sources/splits.
            image = Path(candidate["source_image_path"])
            try:
                candidate["sha256"] = sha256_file(image)
                by_hash["sha256:" + candidate["sha256"]].append(candidate)
            except OSError as exc:
                candidate["issue_flags"].add("image_unreadable_sha256_failed")
                errors.append({"image_path": str(image), "error": str(exc)})
            continue
        # The audit did not place this image in an exact-duplicate group.
        # Its full image bytes were already SHA-256 audited in Phase 2.
        continue
    duplicate_rows, duplicate_candidates = [], set()
    for digest, group in sorted(by_hash.items()):
        if len(group) < 2:
            continue
        group_id = digest.split(":", 1)[-1][:16]
        # Keep the most informative/repairable representative, then a stable path order.
        ranked = sorted(group, key=lambda item: (
            -len({instance["source_class_id"] for instance in item["instances"]}),
            len(item["issue_flags"] & {"detection_box_not_polygon", "self_intersection", "coordinate_out_of_range"}),
            item["source_dataset"], item["source_split"], item["image_name"].casefold(),
        ))
        kept = ranked[0]
        label_bytes = set()
        for member in group:
            label = Path(member["source_label_path"])
            if label.is_file():
                label_bytes.add(label.read_bytes())
        if len(label_bytes) > 1:
            kept["issue_flags"].add("exact_duplicate_label_disagreement_check")
            kept["issue_details"].append({
                "line": "", "issue": "exact_duplicate_label_disagreement_check",
                "source_class_id": "", "source_class_name": "",
                "source_label_path": kept["source_label_path"],
            })
        merged_warnings = []
        merged_warning_count = 0
        for member in group:
            kept["issue_flags"].update(member["issue_flags"])
            kept["issue_details"].extend(member.get("issue_details", []))
            merged_warning_count += member.get("near_duplicate_warning_count", 0)
            merged_warnings.extend(member.get("near_duplicate_warnings", []))
        deduped_warnings = {}
        for warning in merged_warnings:
            key = (warning.get("image_name"), warning.get("source_split"), warning.get("hamming_distance"))
            deduped_warnings[key] = warning
        kept["near_duplicate_warnings"] = list(deduped_warnings.values())[:12]
        kept["near_duplicate_warning_count"] = merged_warning_count
        for item in group:
            item["exact_duplicate_group"] = group_id
            if item is not kept:
                duplicate_candidates.add(id(item))
                duplicate_rows.append({
                    "duplicate_group": group_id,
                    "sha256": digest,
                    "kept_image": kept["image_name"],
                    "kept_source": kept["source_dataset"],
                    "kept_split": kept["source_split"],
                    "excluded_exact_duplicate": item["image_name"],
                    "excluded_source": item["source_dataset"],
                    "excluded_split": item["source_split"],
                    "image_path": item["source_image_path"],
                })
    return [x for x in candidates if id(x) not in duplicate_candidates], duplicate_rows + errors


def attach_near_duplicate_warnings(candidates: list[dict], duplicate_csv: Path) -> int:
    lookup = {normalized_path(x["source_image_path"]): x for x in candidates}
    pair_count = 0
    for row in read_csv(duplicate_csv):
        if row.get("duplicate_type") != "dhash_hamming_le_4":
            continue
        if row.get("split_a") not in {"train", "valid"} or row.get("split_b") not in {"train", "valid"}:
            continue
        a_path, b_path = row.get("image_a", ""), row.get("image_b", "")
        a, b = lookup.get(normalized_path(a_path)), lookup.get(normalized_path(b_path))
        if not a and not b:
            continue
        pair_count += 1
        for current, other, other_path, other_split in (
            (a, b, b_path, row.get("split_b", "")),
            (b, a, a_path, row.get("split_a", "")),
        ):
            if current is None:
                continue
            current["issue_flags"].add("near_duplicate_visual_check")
            warnings = current["near_duplicate_warnings"]
            if len(warnings) < 12:
                warnings.append({
                    "image_name": Path(other_path).name,
                    "source_split": other_split,
                    "in_review_queue": other is not None,
                    "hamming_distance": row.get("hamming_distance", ""),
                })
            current["near_duplicate_warning_count"] = current.get("near_duplicate_warning_count", 0) + 1
    return pair_count


def class_counts(candidate: dict) -> Counter:
    return Counter(x["source_class_name"] for x in candidate["instances"])


def _scene_flags(candidate: dict) -> set[str]:
    present = {x["source_class_name"] for x in candidate["instances"]}
    flags = set()
    if len(present) > 1:
        flags.add("multiple_classes")
    if "Motorbike" in present and "Person" in present:
        flags.add("motorbike_with_person")
    if "Bicycle" in present and "Person" in present:
        flags.add("bicycle_with_person")
    if any(x in candidate["issue_flags"] for x in {
        "detection_box_not_polygon", "self_intersection", "coordinate_out_of_range",
        "invalid_polygon_length", "zero_area", "small_mask_below_64px_at_640",
    }):
        flags.add("potentially_repairable_annotation_issue")
    if len(candidate["instances"]) >= 20:
        flags.add("crowded_scene")
    if candidate.get("difficulty", ""):
        flags.add("source_difficulty_" + re.sub(r"[^a-zA-Z0-9_-]+", "_", candidate["difficulty"]).lower())
    return flags


def select_representative(candidates: list[dict], limit: int = MAX_IMAGES) -> list[dict]:
    if limit < 0:
        raise ValueError("limit must be zero or greater")
    limit = min(limit, MAX_IMAGES)
    remaining = list(candidates)
    selected: list[dict] = []
    selected_classes: Counter = Counter()
    selected_sources: Counter = Counter()
    selected_splits: Counter = Counter()
    selected_aspects: Counter = Counter()
    selected_hash_buckets: Counter = Counter()

    while remaining and len(selected) < limit:
        def score(item: dict) -> tuple:
            reasons = _scene_flags(item)
            counts = class_counts(item)
            rarity = sum(1.0 / (1 + selected_classes[name]) ** 0.72 for name in counts)
            priority = (
                4.0 * ("motorbike_with_person" in reasons)
                + 4.0 * ("bicycle_with_person" in reasons)
                + 3.0 * ("crowded_scene" in reasons)
                + 2.5 * ("potentially_repairable_annotation_issue" in reasons)
                + 1.5 * ("multiple_classes" in reasons)
                + 0.5 * ("source_difficulty_hard" in reasons)
            )
            aspect = "unknown"
            if item["width"] and item["height"]:
                ratio = item["width"] / item["height"]
                aspect = "portrait" if ratio < 0.85 else "landscape" if ratio > 1.18 else "near_square"
            item_hash = item.get("dhash", "")
            bucket = item_hash[:8] if item_hash else "unknown"
            visual_novelty = 1.0 / (1 + selected_hash_buckets[bucket])
            return (
                priority + 2.0 * rarity
                + 2.0 / (1 + selected_sources[item["source_dataset"]])
                + 1.5 / (1 + selected_splits[item["source_dataset"] + ":" + item["source_split"]])
                + 1.2 / (1 + selected_aspects[aspect]) + 2.0 * visual_novelty
            )

        chosen_index, chosen = max(enumerate(remaining), key=lambda tup: (score(tup[1]), tup[0]))
        remaining.remove(chosen)
        chosen["selected_reasons"] = sorted(_scene_flags(chosen)) or ["representative_class_source_split_sample"]
        selected.append(chosen)
        selected_classes.update(class_counts(chosen).keys())
        selected_sources[chosen["source_dataset"]] += 1
        selected_splits[chosen["source_dataset"] + ":" + chosen["source_split"]] += 1
        if chosen["width"] and chosen["height"]:
            ratio = chosen["width"] / chosen["height"]
            aspect = "portrait" if ratio < 0.85 else "landscape" if ratio > 1.18 else "near_square"
            selected_aspects[aspect] += 1
        chosen_hash = chosen.get("dhash", "")
        selected_hash_buckets[chosen_hash[:8] if chosen_hash else "unknown"] += 1
    return selected


def build_queue(vietnamtraffic: Path, vietnam100: Path, report_dir: Path,
                out_dir: Path, limit: int = MAX_IMAGES, copy_assets: bool = True,
                markdown_report_path: Path | None = None) -> dict:
    if not 0 <= limit <= MAX_IMAGES:
        raise ValueError(f"limit must be between 0 and {MAX_IMAGES}")
    candidates = collect_vietnamtraffic(vietnamtraffic, report_dir)
    candidates.extend(collect_vietnam100(vietnam100))
    candidates = [x for x in candidates if x["source_split"] in {"train", "valid"}]
    exact_group_by_path = {}
    for row in read_csv(report_dir / "vietnamtraffic_duplicate_images.csv"):
        if row.get("duplicate_type") == "sha256_exact" and row.get("duplicate_group_id"):
            exact_group_by_path[normalized_path(row.get("path", ""))] = row["duplicate_group_id"]
    # Cross-check the 100-image manifest SHA-256 values against only the
    # Vietnam Traffic exact-duplicate members; avoid re-hashing all 12k images.
    digest_to_group = {}
    for candidate in candidates:
        group_id = candidate.get("precomputed_exact_group", "")
        if group_id:
            digest = candidate.get("sha256") or sha256_file(Path(candidate["source_image_path"]))
            candidate["sha256"] = digest
            digest_to_group[digest] = group_id
    for candidate in candidates:
        digest = candidate.get("sha256", "")
        if digest and digest in digest_to_group:
            candidate["precomputed_exact_group"] = digest_to_group[digest]
    candidates, exact_duplicate_rows = attach_exact_duplicates(candidates, exact_group_by_path or None)
    # Select first so near-duplicate warnings are attached only to reviewed images.
    selected = select_representative(candidates, limit)
    near_pair_count = attach_near_duplicate_warnings(selected, report_dir / "vietnamtraffic_duplicate_images.csv")

    assets = out_dir / "assets"
    if copy_assets:
        assets.mkdir(parents=True, exist_ok=True)
    source_image_counts = Counter()
    split_counts = Counter()
    source_class_instances = Counter()
    issue_counts = Counter()
    scene_counts = Counter()
    batch_counts = Counter()
    queue_rows = []
    for index, item in enumerate(selected):
        # Polygon parsing includes pairwise edge intersection checks, so defer
        # it until after sampling to avoid spending the majority of runtime on
        # millions of unnecessary geometry comparisons.
        original_label = Path(item["source_label_path"])
        try:
            label_lines = original_label.read_text(encoding="utf-8-sig").splitlines()
            by_line = {}
            for line_number, text in enumerate(label_lines, 1):
                if not text.strip():
                    continue
                fields = text.split()
                try:
                    class_id = int(fields[0])
                    coordinates = [float(value) for value in fields[1:]]
                    points = list(zip(coordinates[::2], coordinates[1::2])) if len(coordinates) >= 6 and len(coordinates) % 2 == 0 else []
                except (ValueError, IndexError):
                    class_id, points = None, []
                issue = ""
                by_line[line_number] = (class_id, points, issue)
            for instance in item["instances"]:
                class_id, points, issue = by_line.get(instance["line"], (None, [], "missing_label_line"))
                if class_id != instance["source_class_id"]:
                    issue = ";".join(filter(None, [issue, "class_id_mismatch_during_geometry_parse"]))
                instance["points"] = [[float(x), float(y)] for x, y in points]
                instance["issue_flags"] = [x for x in issue.split(";") if x] if issue else []
                if issue:
                    item["issue_flags"].update(instance["issue_flags"])
                    item["issue_details"].append({"line": instance["line"], "issue": issue,
                                                   "source_class_id": instance["source_class_id"],
                                                   "source_class_name": instance["source_class_name"],
                                                   "source_label_path": str(original_label)})
        except OSError:
            item["issue_flags"].add("label_unreadable_during_geometry_parse")
        batch_id = f"BATCH-{index // BATCH_SIZE + 1:02d}"
        batch_counts[batch_id] += 1
        source_image_counts[item["source_dataset"]] += 1
        split_counts[item["source_dataset"] + ":" + item["source_split"]] += 1
        source_class_instances.update(x["source_class_name"] for x in item["instances"])
        issue_counts.update(item["issue_flags"])
        scene_counts.update(_scene_flags(item))
        safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(item["source_image_path"]).stem)[:80]
        item["sha256"] = item.get("sha256") or sha256_file(Path(item["source_image_path"]))
        asset_name = f"{item['sha256'][:12]}_{safe_stem}{Path(item['source_image_path']).suffix.lower()}"
        asset_path = assets / asset_name
        if copy_assets:
            shutil.copy2(item["source_image_path"], asset_path)
        item["review_image_path"] = f"../../data/review/assets/{asset_name}"
        item["batch_id"] = batch_id
        item["qc_status"] = "MANUAL_REVIEW"
        item["source_image_sha256"] = sha256_file(Path(item["source_image_path"]))
        label_path = Path(item["source_label_path"])
        item["source_label_sha256"] = sha256_file(label_path) if label_path.is_file() else ""
        item["operations"] = []
        item["reviewer"] = ""
        item["reviewed_at"] = ""
        item["image_completeness_checked"] = False
        item["polygon_quality_checked"] = False
        item["class_mapping_checked"] = False
        item["review_notes"] = ""
        item["source_class_distribution"] = dict(sorted(class_counts(item).items()))
        item["issue_flags"] = sorted(item["issue_flags"])
        queue_rows.append(item)

    out_dir.mkdir(parents=True, exist_ok=True)
    duplicate_fields = ["duplicate_group", "sha256", "kept_image", "kept_source", "kept_split",
                        "excluded_exact_duplicate", "excluded_source", "excluded_split", "image_path"]
    write_csv(out_dir / "exact_duplicates_excluded.csv", exact_duplicate_rows, duplicate_fields)
    csv_fields = ["batch_id", "image_path", "source", "class_distribution", "issue_flags",
                  "duplicate_group", "qc_status", "reviewer", "reviewed_at"]
    csv_rows = [{
        "batch_id": item["batch_id"],
        "image_path": item["source_image_path"],
        "source": item["source_dataset"],
        "class_distribution": json.dumps(item["source_class_distribution"], ensure_ascii=False, sort_keys=True),
        "issue_flags": ";".join(item["issue_flags"]),
        "duplicate_group": item["exact_duplicate_group"],
        "qc_status": item["qc_status"],
        "reviewer": "",
        "reviewed_at": "",
    } for item in queue_rows]
    write_csv(out_dir / "review_queue.csv", csv_rows, csv_fields)
    repair_rows = []
    repair_types = {
        "detection_box_not_polygon": "bbox thay polygon — cần người vẽ lại polygon từ ảnh gốc nếu có công cụ gán nhãn; không sửa raw tại đây",
        "self_intersection": "polygon tự giao nhau — reviewer xác nhận hình học và chuyển cho annotator sửa thủ công",
        "coordinate_out_of_range": "tọa độ ngoài [0,1] — cần đối chiếu ảnh/annotation gốc",
        "invalid_polygon_coordinate_count": "số tọa độ polygon không hợp lệ",
        "invalid_polygon_length": "độ dài polygon không hợp lệ",
        "zero_area": "polygon suy biến/diện tích bằng 0",
        "fewer_than_3_points": "polygon có dưới 3 điểm",
        "fewer_than_3_unique_points": "polygon có dưới 3 điểm duy nhất",
        "small_mask_below_64px_at_640": "mask nhỏ hơn ngưỡng audit 64 px ở scale 640 — kiểm tra khả năng chấm điểm, không tự xóa",
        "missing_annotation_file": "thiếu file nhãn — xác minh thủ công; không tạo nhãn giả",
        "empty_annotation_file_check_completeness": "file nhãn rỗng — kiểm tra ảnh có thật sự không có object mục tiêu",
        "exact_duplicate_label_disagreement_check": "ảnh exact duplicate nhưng nhãn khác nhau giữa nguồn/split — reviewer cần đối chiếu toàn bộ instance trước khi ký SAFE",
    }
    for item in queue_rows:
        # Missing/partial objects cannot be diagnosed from labels alone. Emit an
        # explicit visual-audit task instead of claiming a defect was detected.
        repair_rows.append({
            "image_name": item["image_name"],
            "source_dataset": item["source_dataset"],
            "source_split": item["source_split"],
            "image_path": item["source_image_path"],
            "label_path": item["source_label_path"],
            "issue_type": "missing_or_incomplete_mask_visual_check",
            "label_line": "",
            "source_class_id": "",
            "source_class_name": "",
            "action_note": "cần người so sánh toàn ảnh với mọi mask; đây là yêu cầu kiểm tra, không phải phát hiện thiếu mask",
            "repair_status": "PENDING_HUMAN_REVIEW",
        })
        issue_entries = list(item.get("issue_details", []))
        for instance in item["instances"]:
            issue_entries.extend({"line": instance["line"], "issue": issue,
                                  "source_class_id": instance["source_class_id"],
                                  "source_class_name": instance["source_class_name"]}
                                 for issue in instance.get("issue_flags", []))
        # Deduplicate issue records while retaining exact label line where known.
        seen_issue_entries = set()
        for entry in issue_entries:
            instance_issue = entry.get("issue", "")
            linked_instance = next((ins for ins in item["instances"]
                                    if str(ins["line"]) == str(entry.get("line", ""))), None)
            key = (str(entry.get("line", "")), instance_issue)
            if instance_issue not in repair_types or key in seen_issue_entries:
                continue
            seen_issue_entries.add(key)
            if instance_issue:
                repair_rows.append({
                    "image_name": item["image_name"],
                    "source_dataset": item["source_dataset"],
                    "source_split": item["source_split"],
                    "image_path": item["source_image_path"],
                    "label_path": entry.get("source_label_path") or item["source_label_path"],
                    "issue_type": instance_issue,
                    "label_line": entry.get("line", ""),
                    "source_class_id": entry.get("source_class_id", "") or (linked_instance or {}).get("source_class_id", ""),
                    "source_class_name": entry.get("source_class_name", "") or (linked_instance or {}).get("source_class_name", ""),
                    "action_note": repair_types[instance_issue],
                    "repair_status": "PENDING_HUMAN_REVIEW",
                })
    write_csv(out_dir / "repair_candidates.csv", repair_rows,
              ["image_name", "source_dataset", "source_split", "image_path", "label_path",
               "issue_type", "label_line", "source_class_id", "source_class_name",
               "action_note", "repair_status"])
    (out_dir / "review_queue.json").write_text(
        json.dumps({"schema_version": 2, "target_classes": TARGET_CLASSES,
                    "max_images": MAX_IMAGES, "batch_size": BATCH_SIZE,
                    "images": queue_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    # A classic script tag can load this data under file:// where fetch() is blocked.
    queue_json = json.dumps({"schema_version": 2, "target_classes": TARGET_CLASSES,
                             "max_images": MAX_IMAGES, "batch_size": BATCH_SIZE,
                             "images": queue_rows}, ensure_ascii=False, separators=(",", ":"))
    queue_json = queue_json.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    (out_dir / "review_queue.js").write_text(
        "window.HUMAN_REVIEW_DATA = " + queue_json + ";\n", encoding="utf-8")
    exact_group_count = len({row["duplicate_group"] for row in exact_duplicate_rows if row.get("duplicate_group")})
    summary = {
        "branch_expected": "thanhQuang",
        "sources": {"Vietnam Traffic 5Classes v1": str(vietnamtraffic),
                    "Vietnam Seg Review 100": str(vietnam100)},
        "selected_images": len(selected),
        "selection_limit": limit,
        "batch_size": BATCH_SIZE,
        "batch_count": len(batch_counts),
        "batch_sizes": dict(batch_counts),
        "only_train_valid": True,
        "selected_split_counts": dict(split_counts),
        "selected_source_counts": dict(source_image_counts),
        "selected_source_class_instance_counts": dict(sorted(source_class_instances.items())),
        "selected_annotation_issue_counts": dict(sorted(issue_counts.items())),
        "selected_scene_counts": dict(sorted(scene_counts.items())),
        "exact_duplicate_groups_collapsed": exact_group_count,
        "exact_duplicate_images_excluded_before_selection": len([r for r in exact_duplicate_rows if r.get("duplicate_group")]),
        "near_duplicate_pairs_with_train_valid_endpoint": near_pair_count,
        "near_duplicate_policy": "retain as review warning; do not automatically remove",
        "selection_reasons": [
            "Ưu tiên Bicycle, Bus, Car, Motorbike/Motorcyclist và Person; các lớp nguồn được giữ nguyên, chưa tự map target.",
            "Ưu tiên ảnh nhiều lớp cùng xuất hiện, cảnh đông (>=20 instance), Motorbike+Person, Bicycle+Person.",
            "Đưa vào xem xét các ảnh có cờ polygon/bbox/mask nhỏ hoặc vấn đề hình học có khả năng sửa bằng người.",
            "Cân bằng nguồn dataset, train/valid, tỷ lệ khung hình và đa dạng ảnh theo dHash; near-duplicate chỉ cảnh báo.",
            "Ánh sáng/góc nhìn được reviewer kiểm tra trực quan; không có heuristic giả định nhãn điều kiện ánh sáng.",
        ],
        "reviewer_instructions": [
            "Mở giao diện offline; xem ảnh gốc và polygon overlay, phóng to để rà vật thể nhỏ/che khuất.",
            "Soát độ đầy đủ annotation trên toàn ảnh, chất lượng từng mask và đúng 11 target class ID.",
            "Không tự map Person thành Pedestrian; không tự ghép/tách Bicycle/Cyclist hoặc Motorcycle/Motorcyclist khi thiếu căn cứ.",
            "Ghi lý do và để MANUAL_REVIEW nếu bất kỳ lớp, mask hoặc completeness còn chưa chắc chắn; EXCLUDE khi có lý do loại rõ.",
            "Lưu tiến độ trong localStorage và export JSON làm bản sao lưu để nhập lại sau.",
        ],
        "safe_attestation_requirements": [
            "Reviewer có tên và reviewed_at được ghi tự động khi chủ động chọn trạng thái.",
            "Đã kiểm tra tính đầy đủ ảnh, chất lượng polygon, mapping class và đã rà soát mọi issue flags.",
            "Mọi instance có mapping đích được reviewer xác nhận; không còn cờ annotation chưa xử lý.",
            "Có review_notes nêu lý do/bằng chứng ngắn; nếu chưa chắc thì giữ MANUAL_REVIEW.",
            "SAFE không được áp dụng tự động và không thay cho xác minh/chỉnh sửa nhãn thủ công.",
        ],
        "review_status_counts": dict(Counter(x["qc_status"] for x in selected)),
        "target_classes_in_id_order": [{"id": i, "name": name} for i, name in enumerate(TARGET_CLASSES)],
        "class_mapping_policy": "Source class IDs/names are displayed unchanged. No automatic target mapping; reviewers decide each instance.",
        "assets_copied": copy_assets,
        "asset_count": len(selected) if copy_assets else 0,
        "source_errors": [row for row in exact_duplicate_rows if row.get("error")],
        "selected_images_manifest": [{"image_name": x["image_name"], "source_dataset": x["source_dataset"],
                                      "source_split": x["source_split"], "batch_id": x["batch_id"],
                                      "source_image_path": x["source_image_path"],
                                      "source_class_distribution": x["source_class_distribution"],
                                      "issue_flags": x["issue_flags"],
                                      "duplicate_group": x["exact_duplicate_group"],
                                      "near_duplicate_warning_count": x.get("near_duplicate_warning_count", 0),
                                      "selected_reasons": x["selected_reasons"]} for x in selected],
    }
    (out_dir / "review_plan_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown_report(summary, markdown_report_path or (out_dir / "review_plan.md"))
    return summary


def _write_markdown_report(summary: dict, report_path: Path) -> None:
    lines = [
        "# Phase 3 — Human-in-the-loop review queue",
        "",
        f"- Số ảnh đã chọn: **{summary['selected_images']}** (tối đa {summary['selection_limit']}; không vượt 500).",
        f"- Số batch: **{summary['batch_count']}**, tối đa 50 ảnh/batch.",
        "- Chỉ lấy `train`/`valid`; không có ảnh test trong queue hoặc thư mục assets.",
        "- Trạng thái ban đầu của mọi ảnh: **MANUAL_REVIEW**; không ảnh nào được tự động SAFE.",
        "- Exact SHA-256 duplicates được gộp trước sampling; near-duplicates chỉ gắn cảnh báo.",
        "",
        "## Nguồn và split",
        "",
        "| Nguồn / split | Ảnh trong queue |",
        "|---|---:|",
    ]
    for key, value in sorted(summary["selected_split_counts"].items()):
        source, split = key.rsplit(":", 1)
        lines.append(f"| {html.escape(source)} / {split} | {value} |")
    lines += ["", "## Phân bố lớp nguồn (số instance, chưa phải mapping sang class thi)", "",
              "| Lớp nguồn | Instance |", "|---|---:|"]
    for name, value in sorted(summary["selected_source_class_instance_counts"].items()):
        lines.append(f"| {html.escape(name)} | {value} |")
    lines += ["", "## Cảnh khó và lý do ưu tiên", "",
              "Sampling ưu tiên lớp đa dạng/hiếm, nhiều lớp cùng ảnh, Motorbike+Person, Bicycle+Person, cảnh đông (≥20 instance), annotation có cờ có thể sửa, nguồn và split cân bằng. Khác biệt góc nhìn/ánh sáng phải được người duyệt xác nhận trực tiếp trong giao diện; sampling không tự suy diễn điều kiện ánh sáng.", "",
              "| Cờ cảnh | Số ảnh |", "|---|---:|"]
    for name, value in sorted(summary["selected_scene_counts"].items()):
        lines.append(f"| `{name}` | {value} |")
    lines += ["", "## Vấn đề annotation trong queue", "",
              "| Cờ / vấn đề | Số ảnh hoặc instance được gắn cờ |", "|---|---:|"]
    for name, value in sorted(summary["selected_annotation_issue_counts"].items()):
        lines.append(f"| `{name}` | {value} |")
    lines += ["", "## Duplicate và class mapping", "",
              f"- Exact duplicate groups đã gộp: {summary['exact_duplicate_groups_collapsed']}; ảnh exact trùng bị bỏ trước sampling: {summary['exact_duplicate_images_excluded_before_selection']}.",
              f"- Near-duplicate pair có ít nhất một đầu mút train/valid: {summary['near_duplicate_pairs_with_train_valid_endpoint']}; giữ lại và xem cảnh báo trong UI.",
              "- Giữ nguyên class ID/tên nguồn. Bảng 11 class đích hiển thị đúng ID 0–10; không tự map, ghép polygon, hoặc coi Person mặc định là Pedestrian.",
              "- Motorcycle/Motorcyclist và Bicycle/Cyclist phải được quyết định theo quy tắc mask của cuộc thi; nếu thiếu căn cứ, để trống mapping và giữ MANUAL_REVIEW.",
              "- Cờ `human_check_missing_or_incomplete_masks` là lời nhắc kiểm tra bằng mắt, không phải kết luận máy đã phát hiện thiếu mask. Không thể suy ra đầy đủ nhãn chỉ từ file polygon.",
              "- Polygon lỗi, bbox thay polygon, mask nhỏ và hình học bất thường được liệt kê ở `repair_candidates.csv`. Không sửa raw, không sinh mask giả.",
              "",
              "## Hướng dẫn người kiểm duyệt",
              "",
              "1. Mở `tools/human_review/index.html`, chọn batch; kiểm tra ảnh gốc và overlay. Phóng to để soát vật thể nhỏ/che khuất.",
              "2. Soát toàn ảnh để tìm Car, Bus, Bicycle, Motorbike, Person và các đối tượng chưa được annotate; đây là đánh giá completeness của con người.",
              "3. Đối chiếu từng polygon với vật thể; chú ý bbox, tự giao nhau, mask suy biến/nhỏ/thiếu một phần. Ghi vấn đề và không sửa raw dataset.",
              "4. Xác nhận mapping từng instance vào đúng 11 class ID; người đi xe không tự tách/gộp với xe, Person không tự đổi thành Pedestrian.",
              "5. Chọn MANUAL_REVIEW khi còn bất kỳ điểm chưa chắc chắn; chọn EXCLUDE nếu ảnh/nhãn không thể dùng và ghi lý do cụ thể.",
              "6. Lưu thường xuyên. Trạng thái được lưu trong localStorage của trình duyệt; dùng Export JSON để sao lưu/chuyển máy và Import JSON để tiếp tục.",
              "",
              "### Điều kiện ghi SAFE",
              "",
              "SAFE chỉ do reviewer chủ động chọn sau khi đã kiểm tra tính đầy đủ của ảnh, chất lượng tất cả polygon, và mapping class từng instance; nhập tên reviewer, ghi lý do/bằng chứng ngắn, tick đủ ba xác nhận và chọn mapping cho mọi instance. Cần xác nhận không còn lỗi mask chưa xử lý; nếu thiếu căn cứ hoặc có lỗi chưa giải quyết thì để MANUAL_REVIEW. SAFE trong công cụ này là xác nhận con người, không phải kết quả tự động hay chỉnh sửa nhãn.",
              "",
              "## Danh sách ảnh cần duyệt",
              "",
              "| Batch | Ảnh | Nguồn | Split | Lớp nguồn | Cờ chính | Exact duplicate group |",
              "|---|---|---|---|---|---|---|"]
    for item in summary["selected_images_manifest"]:
        dist = ", ".join(f"{name}:{count}" for name, count in item["source_class_distribution"].items()) or "không có instance đọc được"
        flags = ", ".join(item["issue_flags"][:5]) or "—"
        group = item["duplicate_group"] or "—"
        lines.append("| {batch} | `{image}` | {source} | {split} | {dist} | {flags} | {group} |".format(
            batch=item["batch_id"], image=html.escape(item["image_name"]),
            source=html.escape(item["source_dataset"]), split=item["source_split"],
            dist=html.escape(dist), flags=html.escape(flags), group=group))
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vietnamtraffic", type=Path,
                        default=Path(r"D:\Vietnam-Traffic-5Classes.v1i.yolo26"))
    parser.add_argument("--vietnam100", type=Path,
                        default=Path(r"D:\yolo11-main\yolo11-main\datasets\vietnam-seg-review-100"))
    parser.add_argument("--report-dir", type=Path, default=REPO_ROOT / "report" / "individual")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "review")
    parser.add_argument("--limit", type=int, default=MAX_IMAGES)
    parser.add_argument("--no-copy-assets", action="store_true",
                        help="write queue metadata only (the browser UI then has no local image copies)")
    args = parser.parse_args()
    summary = build_queue(args.vietnamtraffic.resolve(), args.vietnam100.resolve(),
                          args.report_dir.resolve(), args.out_dir.resolve(), args.limit,
                          copy_assets=not args.no_copy_assets,
                          markdown_report_path=REPO_ROOT / "report" / "individual" / "thanhquang_human_review_plan.md")
    summary_path = args.out_dir.resolve() / "review_plan_summary.json"
    report_json = REPO_ROOT / "report" / "individual" / "thanhquang_human_review_plan.json"
    report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected_images": summary["selected_images"],
                      "batches": summary["batch_sizes"],
                      "all_manual_review": summary["review_status_counts"],
                      "summary": str(summary_path), "report": str(report_json)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()