import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "build_human_review_queue.py"
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location("build_human_review_queue", SCRIPT)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)
SAMPLE = ROOT / "data" / "sample" / "images" / "sample_01.jpg"


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_sources(tmp_path):
    vt = tmp_path / "vt"
    for split in ("train", "valid", "test"):
        (vt / split / "images").mkdir(parents=True)
        (vt / split / "labels").mkdir()

    names = ["Bicycle", "Bus", "Car", "Motorbike", "Person"]
    # Keep this separate from valid/same.jpg: each exact-duplicate group should
    # collapse independently, while the near-pair case below remains testable.
    (vt / "train" / "images" / "car.jpg").write_bytes(SAMPLE.read_bytes() + b"car")
    (vt / "train" / "labels" / "car.txt").write_text(
        "2 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n", encoding="utf-8")
    # Byte-identical cross-split duplicate must be collapsed before sampling.
    (vt / "valid" / "images" / "same.jpg").write_bytes(SAMPLE.read_bytes())
    (vt / "valid" / "labels" / "same.txt").write_text(
        "3 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n", encoding="utf-8")
    (vt / "valid" / "images" / "biker.jpg").write_bytes(SAMPLE.read_bytes() + b"different")
    (vt / "valid" / "labels" / "biker.txt").write_text(
        "3 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n"
        "4 0.5 0.1 0.8 0.1 0.8 0.4 0.5 0.4\n", encoding="utf-8")
    (vt / "test" / "images" / "forbidden.jpg").write_bytes(SAMPLE.read_bytes() + b"test")
    (vt / "test" / "labels" / "forbidden.txt").write_text(
        "2 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n", encoding="utf-8")

    v100 = tmp_path / "v100"
    (v100 / "images").mkdir(parents=True)
    (v100 / "labels").mkdir()
    shutil.copyfile(SAMPLE, v100 / "images" / "old.jpg")
    (v100 / "labels" / "old.txt").write_text(
        "0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n", encoding="utf-8")
    write_csv(v100 / "manifest.csv", [
        {"filename": "old.jpg", "difficulty": "hard", "source_split": "train",
         "image_path": "images/old.jpg", "label_path": "labels/old.txt",
         "sha256": hashlib.sha256(SAMPLE.read_bytes()).hexdigest()},
        {"filename": "test.jpg", "difficulty": "easy", "source_split": "test",
         "image_path": "images/old.jpg", "label_path": "labels/old.txt"},
    ], ["filename", "difficulty", "source_split", "image_path", "label_path", "sha256"])

    reports = tmp_path / "reports"
    write_csv(reports / "vietnamtraffic_image_qc.csv", [],
              ["image_name", "source_split", "qc_status", "reason"])
    write_csv(reports / "vietnamtraffic_polygon_issues.csv", [],
              ["split", "image_name", "line", "issue"])
    write_csv(reports / "vietnamtraffic_small_masks.csv", [],
              ["source_split", "image_name", "line", "source_id", "source_class"])
    write_csv(reports / "vietnamtraffic_image_decode_hashes.csv", [], ["path", "dhash", "decode_error"])
    write_csv(reports / "vietnamtraffic_duplicate_images.csv", [],
              ["duplicate_type", "image_a", "image_b", "split_a", "split_b", "hamming_distance"])
    return vt, v100, reports


def test_target_class_contract_and_limit():
    assert queue.TARGET_CLASSES == [
        "Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist",
        "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light",
    ]
    assert queue.select_representative([], limit=queue.MAX_IMAGES + 1) == []


def test_queue_deduplicates_exact_images_and_never_selects_test(tmp_path):
    vt, v100, reports = make_sources(tmp_path)
    out = tmp_path / "data" / "review"
    summary = queue.build_queue(vt, v100, reports, out, limit=50)

    data = json.loads((out / "review_queue.json").read_text(encoding="utf-8"))
    rows = data["images"]
    # same.jpg (vt/valid) is byte-identical to old.jpg (v100/train); only one
    # representative is kept. biker.jpg is different bytes and stays.
    assert len(rows) == 3
    assert not any(row["image_name"] == "same.jpg" for row in rows)
    assert any(row["image_name"] == "old.jpg" for row in rows)
    assert all(row["source_split"] in {"train", "valid"} for row in rows)
    assert all(row["qc_status"] == "MANUAL_REVIEW" for row in rows)
    assert all(row["reviewer"] == "" and row["reviewed_at"] == "" for row in rows)
    assert all(not row["image_name"].startswith("forbidden") for row in rows)
    assert len({row["sha256"] for row in rows}) == len(rows)
    assert summary["exact_duplicate_images_excluded_before_selection"] == 1
    assert summary["review_status_counts"] == {"MANUAL_REVIEW": 3}
    assert summary["batch_count"] == 1
    assert len(list((out / "assets").iterdir())) == 3

    duplicate_rows = list(csv.DictReader((out / "exact_duplicates_excluded.csv").open(encoding="utf-8-sig")))
    assert len(duplicate_rows) == 1
    assert {duplicate_rows[0]["kept_source"], duplicate_rows[0]["excluded_source"]} == {
        "Vietnam Traffic 5Classes v1", "Vietnam Seg Review 100"}


def test_queue_limits_batch_sizes_and_records_review_fields(tmp_path):
    vt, v100, reports = make_sources(tmp_path)
    out = tmp_path / "data" / "review"
    queue.build_queue(vt, v100, reports, out, limit=1)
    with (out / "review_queue.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["batch_id"] == "BATCH-01"
    assert rows[0]["qc_status"] == "MANUAL_REVIEW"
    assert set(rows[0]) >= {"batch_id", "image_path", "source", "class_distribution",
                           "issue_flags", "duplicate_group", "qc_status", "reviewer", "reviewed_at"}


def test_repair_list_does_not_claim_automatic_missing_mask_detection(tmp_path):
    vt, v100, reports = make_sources(tmp_path)
    write_csv(reports / "vietnamtraffic_polygon_issues.csv", [
        {"split": "train", "image_name": "car.jpg", "line": "1", "issue": "detection_box_not_polygon"}
    ], ["split", "image_name", "line", "issue"])
    out = tmp_path / "data" / "review"
    queue.build_queue(vt, v100, reports, out, limit=500)
    with (out / "repair_candidates.csv").open(encoding="utf-8-sig", newline="") as stream:
        repairs = list(csv.DictReader(stream))
    assert all(row["repair_status"] == "PENDING_HUMAN_REVIEW" for row in repairs)
    assert any(row["issue_type"] == "detection_box_not_polygon" for row in repairs)
    missing_checks = [row for row in repairs if row["issue_type"] == "missing_or_incomplete_mask_visual_check"]
    assert missing_checks
    assert all("không phải phát hiện thiếu mask" in row["action_note"] for row in missing_checks)


def test_near_duplicate_is_warning_not_filter(tmp_path):
    vt, v100, reports = make_sources(tmp_path)
    duplicate_file = reports / "vietnamtraffic_duplicate_images.csv"
    write_csv(duplicate_file, [{
        "duplicate_type": "dhash_hamming_le_4", "image_a": str(vt / "valid" / "images" / "biker.jpg"),
        "image_b": str(vt / "train" / "images" / "car.jpg"), "split_a": "valid",
        "split_b": "valid", "hamming_distance": "3",
    }], ["duplicate_type", "image_a", "image_b", "split_a", "split_b", "hamming_distance"])
    out = tmp_path / "data" / "review"
    summary = queue.build_queue(vt, v100, reports, out, limit=500)
    rows = json.loads((out / "review_queue.json").read_text(encoding="utf-8"))["images"]
    names = {row["image_name"] for row in rows}
    assert "biker.jpg" in names
    assert summary["near_duplicate_pairs_with_train_valid_endpoint"] == 1
    retained_exact_representative = next(row for row in rows if row["image_name"] == "car.jpg")
    assert "near_duplicate_visual_check" in retained_exact_representative["issue_flags"]
    assert any(w["image_name"] == "biker.jpg" for w in retained_exact_representative["near_duplicate_warnings"])


def test_exact_duplicate_with_conflicting_labels_is_flagged(tmp_path):
    vt, v100, reports = make_sources(tmp_path)
    out = tmp_path / "data" / "review"
    queue.build_queue(vt, v100, reports, out, limit=20)
    rows = json.loads((out / "review_queue.json").read_text(encoding="utf-8"))["images"]
    kept = next(row for row in rows if row["sha256"] == queue.sha256_file(SAMPLE))
    # The image bytes collide across the Vietnam Traffic duplicate and Phase 1 source,
    # but their label files disagree, so the retained one must be sent to review.
    assert "exact_duplicate_label_disagreement_check" in kept["issue_flags"]


def test_exact_duplicate_selection_prefers_representative_with_more_classes(tmp_path):
    image = SAMPLE
    candidates = []
    for split, names in (("train", ["Car"]), ("valid", ["Car", "Bus", "Person"])):
        candidate = queue._new_candidate("same-source", split, image, image, ["Car", "Bus", "Person"])
        candidate["instances"] = [{"source_class_id": i, "source_class_name": name, "line": i + 1,
                                   "points": [[0, 0], [1, 0], [0, 1]]} for i, name in enumerate(names)]
        candidates.append(candidate)
    retained, duplicates = queue.attach_exact_duplicates(candidates)
    assert len(retained) == 1
    assert retained[0]["source_split"] == "valid"
    assert len(duplicates) == 1