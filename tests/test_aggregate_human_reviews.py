import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "aggregate_human_reviews.py"
spec = importlib.util.spec_from_file_location("aggregate_human_reviews", SCRIPT)
agg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = agg
spec.loader.exec_module(agg)


def queue_record(split="train", name="a.jpg", source="Dataset"):
    return {
        "source_dataset": source, "source_split": split, "image_name": name,
        "batch_id": "BATCH-01", "issue_flags": [],
        "instances": [{"line": 1, "source_class_name": "Car", "source_class_id": 0}],
    }


def review_record(q, status="MANUAL_REVIEW", reviewer="", reviewed_at="", mapping=None):
    return {
        "source_dataset": q["source_dataset"], "source_split": q["source_split"],
        "image_name": q["image_name"], "reviewer": reviewer, "reviewed_at": reviewed_at,
        "image_completeness_checked": status == "SAFE",
        "polygon_quality_checked": status == "SAFE", "class_mapping_checked": status == "SAFE",
        "issue_flags_checked": status == "SAFE", "qc_status": status,
        "review_notes": "Checked image and annotation" if status == "SAFE" else "",
        "instance_mappings": mapping or {},
    }


def write_export(path, items, exported_at="2026-01-01T00:00:00Z"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "exported_at": exported_at, "items": items}), encoding="utf-8")


def write_queue(path, images):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "target_classes": agg.TARGET_CLASSES, "images": images}), encoding="utf-8")


def test_schema_v1_dictionary_items_and_key_matching(tmp_path):
    q = queue_record()
    key = agg.image_id_of(q)
    export = tmp_path / "review.json"
    write_export(export, {key: review_record(q)})
    records = agg.load_export(export)
    assert len(records) == 1
    assert records[0]["image_id"] == key
    assert agg.image_id_of(key) == key
    assert agg.image_id_of(q) == key


def test_image_id_rejects_missing_identity_fields():
    with pytest.raises(ValueError):
        agg.image_id_of({"source_dataset": "Dataset", "image_name": "a.jpg"})
    with pytest.raises(ValueError):
        agg.image_id_of("Dataset||a.jpg")


def test_key_must_match_record_identity(tmp_path):
    q = queue_record()
    export = tmp_path / "bad.json"
    write_export(export, {"Dataset|valid|a.jpg": review_record(q)})
    with pytest.raises(ValueError, match="key does not match"):
        agg.load_export(export)


def test_unreviewed_export_record_is_not_counted_as_reviewed(tmp_path):
    q = queue_record()
    write_queue(tmp_path / "queue.json", [q])
    write_export(tmp_path / "exports" / "a.json", {agg.image_id_of(q): review_record(q)})
    result = agg.aggregate(tmp_path / "queue.json", tmp_path / "exports", tmp_path / "data" / "review")
    assert result["export_records"] == 1
    assert result["reviewed_images"] == 0
    assert result["unreviewed_images"] == 1
    assert result["status_counts"] == {"SAFE": 0, "MANUAL_REVIEW": 1, "EXCLUDE": 0}


def test_reviewed_at_requires_an_explicit_utc_offset():
    q = queue_record()
    local_naive = agg._clean_record(review_record(q, "EXCLUDE", "R", "2026-01-01T12:00:00"), agg.image_id_of(q), "fixture")
    utc = agg._clean_record(review_record(q, "EXCLUDE", "R", "2026-01-01T12:00:00Z"), agg.image_id_of(q), "fixture")
    assert not agg.is_reviewed(local_naive)
    assert agg.is_reviewed(utc)


def test_safe_gate_requires_every_confirmation_and_valid_mapping():
    q = queue_record()
    safe = review_record(q, "SAFE", "Reviewer", "2026-01-01T00:00:00Z", {"1": {"target_class_id": 0, "target_class_name": "Car"}})
    record = agg._clean_record(safe, agg.image_id_of(q), "fixture")
    assert not agg.safe_gate(record, q)[0]  # Legacy class-only approval requires reapproval.
    q.update(width=100, height=100, source_image_sha256='a'*64, source_label_sha256='b'*64)
    q['instances'][0]['points'] = [[.1,.1],[.4,.1],[.4,.4]]
    safe.update(schema_version=2, reviewed_image_sha256='a'*64, reviewed_label_sha256='b'*64,
                operations=[{'action':'KEEP','source_instance_ids':['1'],'target_instance_id':'t1','target_class_id':0,'reason':'Synthetic fixture'}],
                approval={'decision':'HUMAN_APPROVED','reviewer':safe['reviewer'],'reviewed_at':safe['reviewed_at']})
    record = agg._clean_record(safe, agg.image_id_of(q), "fixture")
    assert agg.safe_gate(record, q)[0]
    safe["polygon_quality_checked"] = False
    record = agg._clean_record(safe, agg.image_id_of(q), "fixture")
    assert not agg.safe_gate(record, q)[0]


def test_selected_safe_that_fails_gate_aggregates_as_manual_review(tmp_path):
    q = queue_record()
    write_queue(tmp_path / "queue.json", [q])
    unsafe_safe = review_record(q, "SAFE", "Reviewer", "2026-01-01T00:00:00Z", {})
    write_export(tmp_path / "exports" / "a.json", {agg.image_id_of(q): unsafe_safe})
    result = agg.aggregate(tmp_path / "queue.json", tmp_path / "exports", tmp_path / "review")
    assert result["status_counts"] == {"SAFE": 0, "MANUAL_REVIEW": 1, "EXCLUDE": 0}
    aggregated = json.loads((tmp_path / "review" / "aggregated_reviews.json").read_text(encoding="utf-8"))
    assert aggregated["records"][0]["reviewer_selected_status"] == "SAFE"
    assert aggregated["records"][0]["safe_gate_passed"] is False


def test_manual_and_exclude_statuses_are_preserved(tmp_path):
    q1, q2 = queue_record(name="m.jpg"), queue_record(name="x.jpg")
    write_queue(tmp_path / "queue.json", [q1, q2])
    items = {
        agg.image_id_of(q1): review_record(q1, "MANUAL_REVIEW", "R", "2026-01-01T00:00:00Z"),
        agg.image_id_of(q2): review_record(q2, "EXCLUDE", "R", "2026-01-01T00:00:00Z"),
    }
    write_export(tmp_path / "exports" / "a.json", items)
    result = agg.aggregate(tmp_path / "queue.json", tmp_path / "exports", tmp_path / "review")
    assert result["reviewed_images"] == 2
    assert result["status_counts"]["MANUAL_REVIEW"] == 1
    assert result["status_counts"]["EXCLUDE"] == 1


def test_conflict_when_reviewers_disagree_on_status():
    q = queue_record()
    a = agg._clean_record(review_record(q, "SAFE", "A", "2026-01-01T00:00:00Z"), agg.image_id_of(q), "a")
    b = agg._clean_record(review_record(q, "EXCLUDE", "B", "2026-01-02T00:00:00Z"), agg.image_id_of(q), "b")
    assert agg.detect_conflicts([a, b])[agg.image_id_of(q)]


def test_same_reviewer_multiple_results_conflict():
    q = queue_record()
    a = agg._clean_record(review_record(q, "MANUAL_REVIEW", "A", "2026-01-01T00:00:00Z"), agg.image_id_of(q), "a")
    b = agg._clean_record(review_record(q, "EXCLUDE", "A", "2026-01-02T00:00:00Z"), agg.image_id_of(q), "b")
    assert any(x["reason"] == "same_reviewer_multiple_results" for x in agg.detect_conflicts([a, b])[agg.image_id_of(q)])


def test_mapping_disagreement_conflict():
    q = queue_record()
    a = agg._clean_record(review_record(q, "SAFE", "A", "2026-01-01T00:00:00Z", {"1": {"target_class_id": 0, "target_class_name": "Car"}}), agg.image_id_of(q), "a")
    b = agg._clean_record(review_record(q, "SAFE", "B", "2026-01-02T00:00:00Z", {"1": {"target_class_id": 1, "target_class_name": "Bus"}}), agg.image_id_of(q), "b")
    assert any(x["reason"] == "instance_mapping_disagreement" for x in agg.detect_conflicts([a, b])[agg.image_id_of(q)])


def test_exact_duplicate_export_files_are_reported(tmp_path):
    q = queue_record()
    exports = tmp_path / "exports"
    write_export(exports / "one.json", {agg.image_id_of(q): review_record(q)})
    (exports / "copy.json").write_bytes((exports / "one.json").read_bytes())
    records, _, warnings = agg._read_exports(exports)
    assert len(records) == 2
    assert warnings and warnings[0].startswith("duplicate_export_file:")


def test_invalid_target_class_id_and_name_detected():
    q = queue_record()
    bad = review_record(q, "SAFE", "A", "2026-01-01T00:00:00Z", {"1": {"target_class_id": 99, "target_class_name": "Car"}})
    record = agg._clean_record(bad, agg.image_id_of(q), "fixture")
    assert any("invalid_target_class_id" in x["issue"] for x in agg.mapping_issues(record, q))
    bad["instance_mappings"]["1"] = {"target_class_id": 1, "target_class_name": "Car"}
    record = agg._clean_record(bad, agg.image_id_of(q), "fixture")
    assert any("target_name_id_mismatch" in x["issue"] for x in agg.mapping_issues(record, q))


def test_missing_image_id_record_rejected(tmp_path):
    export = tmp_path / "missing.json"
    write_export(export, {"Dataset|train|a.jpg": {"image_name": "a.jpg", "source_dataset": "Dataset", "source_split": ""}})
    with pytest.raises(ValueError, match="missing image identity"):
        agg.load_export(export)


def test_test_split_is_never_admitted_as_safe(tmp_path):
    q = queue_record(split="test")
    record = agg._clean_record(review_record(q, "SAFE", "R", "2026-01-01T00:00:00Z", {"1": {"target_class_id": 0, "target_class_name": "Car"}}), agg.image_id_of(q), "fixture")
    assert not agg.safe_gate(record, q)[0]
    write_queue(tmp_path / "queue.json", [q])
    write_export(tmp_path / "exports" / "test.json", {agg.image_id_of(q): review_record(q, "SAFE", "R", "2026-01-01T00:00:00Z", {"1": {"target_class_id": 0, "target_class_name": "Car"}})})
    result = agg.aggregate(tmp_path / "queue.json", tmp_path / "exports", tmp_path / "review")
    assert result["test_split_images_in_queue"] == 1
    assert result["safe_images"] == 0
    assert result["status_counts"]["EXCLUDE"] == 1


def test_cli_help_and_missing_file_error(tmp_path):
    help_result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0
    assert "--queue" in help_result.stdout and "--exports-dir" in help_result.stdout and "--out-dir" in help_result.stdout
    missing = subprocess.run([sys.executable, str(SCRIPT), "--queue", str(tmp_path / "missing.json"),
                              "--exports-dir", str(tmp_path / "exports"), "--out-dir", str(tmp_path / "out")],
                             capture_output=True, text=True)
    assert missing.returncode != 0
    assert "does not exist" in missing.stderr


def test_real_export_schema_and_review_state():
    export = ROOT / "data" / "review" / "archive" / "pre_phase4_1" / "review_thanhquang_batch01.json"
    if not export.is_file():
        import pytest
        pytest.skip("Optional real local export is not committed; synthetic tests cover the same contract")
    data = json.loads(export.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert isinstance(data["items"], dict)
    records = agg.load_export(export)
    assert len(records) == 500
    assert sum(agg.is_reviewed(record) for record in records) == 0

