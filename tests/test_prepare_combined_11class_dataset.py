import csv
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_combined_11class_dataset.py"
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location("prepare_combined", SCRIPT)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)

SAMPLE_IMAGE = Path(__file__).parents[1] / "data" / "sample" / "images" / "sample_01.jpg"


def write_qc(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "source_split", "qc_status", "reason", "reviewer", "reviewed_at", "reviewed_instance_mappings"])
        writer.writeheader()
        writer.writerows(rows)


def make_sources(tmp_path):
    vt = tmp_path / "vt"
    (vt / "train" / "images").mkdir(parents=True)
    (vt / "train" / "labels").mkdir()
    (vt / "valid" / "images").mkdir(parents=True)
    (vt / "valid" / "labels").mkdir()
    (vt / "test" / "images").mkdir(parents=True)
    (vt / "test" / "labels").mkdir()
    (vt / "data.yaml").write_text("names: ['Bicycle', 'Bus', 'Car', 'Motorbike', 'Person']\nnc: 5\n")
    for split,name in [("train","car.jpg"),("train","unreviewed.jpg"),("valid","biker.jpg"),("test","holdout.jpg")]:
        shutil.copyfile(SAMPLE_IMAGE, vt / split / "images" / name)
    (vt / "train" / "labels" / "car.txt").write_text("2 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")
    (vt / "train" / "labels" / "unreviewed.txt").write_text("2 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")
    (vt / "valid" / "labels" / "biker.txt").write_text("0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n4 0.5 0.1 0.8 0.1 0.8 0.4 0.5 0.4\n")
    (vt / "test" / "labels" / "holdout.txt").write_text("2 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")

    old_raw=tmp_path/"old_raw";old_raw.mkdir()
    (old_raw/"manifest.csv").write_text("image_path,source_split\nimages/old.jpg,train\n")
    old_processed=tmp_path/"old_processed"
    (old_processed/"images").mkdir(parents=True);(old_processed/"labels").mkdir()
    shutil.copyfile(SAMPLE_IMAGE,old_processed/"images"/"old.jpg")
    (old_processed/"labels"/"old.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")

    reports=tmp_path/"reports";reports.mkdir()
    write_qc(reports/"vietnamtraffic_image_qc.csv",[
        {"image_name":"car.jpg","source_split":"train","qc_status":"SAFE","reason":"reviewed complete","reviewer":"human","reviewed_at":"2026-11-27","reviewed_instance_mappings":"{}"},
        {"image_name":"unreviewed.jpg","source_split":"train","qc_status":"SAFE","reason":"not actually signed","reviewer":"","reviewed_at":"","reviewed_instance_mappings":"{}"},
        {"image_name":"biker.jpg","source_split":"valid","qc_status":"SAFE","reason":"reviewed complete","reviewer":"human","reviewed_at":"2026-11-27","reviewed_instance_mappings":"{\"1\": 6, \"2\": 8}"},
        {"image_name":"holdout.jpg","source_split":"test","qc_status":"SAFE","reason":"test must never be used","reviewer":"human","reviewed_at":"2026-11-27","reviewed_instance_mappings":"{}"},
    ])
    write_qc(reports/"vietnam100_image_qc.csv",[
        {"image_name":"old.jpg","source_split":"train","qc_status":"SAFE","reason":"reviewed complete","reviewer":"human","reviewed_at":"2026-11-27","reviewed_instance_mappings":"{}"},
    ])
    return vt,old_raw,old_processed,reports


def test_target_mapping_and_polygon_preservation(tmp_path):
    label=tmp_path/"x.txt"
    label.write_text("0 0.123456789 0.1 0.4 0.1 0.4 0.4\n4 0.5 0.1 0.8 0.1 0.8 0.4\n")
    qc={"reviewed_instance_mappings":"{\"1\": 6, \"2\": 8}"}
    rows=prepare._convert_vt_label(label,qc)
    assert rows==["6 0.123456789 0.1 0.4 0.1 0.4 0.4","8 0.5 0.1 0.8 0.1 0.8 0.4"]
    with pytest.raises(ValueError,match="cannot safely map"):
        prepare._convert_vt_label(label,{"reviewed_instance_mappings":"{\"1\": 5, \"2\": 8}"})


def test_invalid_polygon_and_target_ids_rejected(tmp_path):
    label=tmp_path/"bad.txt"
    label.write_text("0 0.1 0.1 0.4 0.1 0.4 0.4\n")
    with pytest.raises(ValueError,match="needs an instance review mapping"):
        prepare._convert_vt_label(label,{"reviewed_instance_mappings":"{}"})
    label.write_text("0 1.2 0.1 0.4 0.1 0.4 0.4\n")
    with pytest.raises(ValueError,match="coordinate_out_of_range"):
        prepare._convert_vt_label(label,{"reviewed_instance_mappings":"{}"})
    label.write_text("11 0.1 0.1 0.4 0.1 0.4 0.4\n")
    with pytest.raises(ValueError,match="class_id_out_of_range"):
        prepare._convert_vt_label(label,{"reviewed_instance_mappings":"{}"})


def test_signed_safe_only_and_test_split_excluded(tmp_path):
    vt,old_raw,old_processed,reports=make_sources(tmp_path)
    out=tmp_path/"combined"
    result,rows,decisions=prepare.prepare_combined(vt,old_raw,old_processed,reports,out,make_zip=True)
    names={r["image_name"] for r in rows}
    assert names=={"vt5__car.jpg","vt5__biker.jpg","v100__old.jpg"}
    assert not any("holdout" in r["image_name"] for r in rows)
    assert (out/"images"/"vt5__car.jpg").exists()
    assert (out/"labels"/"vt5__biker.txt").read_text().splitlines()[0].startswith("6 ")
    assert (out/"labels"/"vt5__biker.txt").read_text().splitlines()[1].startswith("8 ")
    assert (out/"labels"/"v100__old.txt").read_text().startswith("0 ")
    assert result["source_test_images_excluded"]==1
    assert result["safe_images"]==3
    assert result["training_status"]=="NOT_READY_FOR_TRAINING"
    assert "10: Traffic light" in (out/"data.yaml").read_text()
    assert result["zip_path"] is None
    assert any(r["decision"]=="MANUAL_REVIEW" and r["image_name"]=="unreviewed.jpg" for r in decisions)


def test_generated_legacy_qc_is_not_safe_by_default(tmp_path):
    old_raw=tmp_path/"old";old_raw.mkdir()
    (old_raw/"manifest.csv").write_text("image_path,source_split\nimages/a.jpg,train\nimages/b.jpg,test\n")
    processed=tmp_path/"processed";(processed/"images").mkdir(parents=True)
    (processed/"images"/"a.jpg").touch()
    reports=tmp_path/"reports";reports.mkdir()
    qc=prepare.build_vietnam100_qc(old_raw,processed,reports)
    rows={r["image_name"]:r for r in prepare._read_csv(qc)}
    assert rows["a.jpg"]["qc_status"]=="MANUAL_REVIEW"
    assert rows["a.jpg"]["candidate_in_phase1_processed"]=="yes"
    assert rows["b.jpg"]["qc_status"]=="EXCLUDE"
    assert not rows["a.jpg"]["reviewer"]
