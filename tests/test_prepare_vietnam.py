import importlib.util
import json
import shutil
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_vietnam_seg_review_100.py"
spec = importlib.util.spec_from_file_location("prepare_vietnam", SCRIPT)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_mapping_order():
    assert prepare.MAPPING == {0: 0, 1: 2, 2: 1}
    assert prepare.TARGET_CLASSES[prepare.MAPPING[1]] == "Truck"


def test_polygon_checks():
    assert not prepare.polygon_issues([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert not prepare.polygon_issues([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    assert "zero_area" in prepare.polygon_issues([(0, 0), (0.5, 0), (1, 0)])
    assert "self_intersection" in prepare.polygon_issues([(0, 0), (1, 1), (0, 1), (1, 0)])
    assert "coordinate_out_of_range" in prepare.polygon_issues([(-0.1, 0), (1, 0), (1, 1)])
    assert not prepare.segments_intersect((0, 0), (1, 0), (2, 0), (3, 0))
    assert not prepare.segments_intersect((0, 0), (1, 0), (0.25, 1), (0.75, 1))


def test_label_parser_rejects_box_and_invalid_class():
    assert prepare.parse_label_line("3 0.1 0.2 0.3 0.4")[2] == "invalid_polygon_length"
    assert prepare.parse_label_line("4 0 0 1 0 1 1")[2] == "invalid_class_id"
    assert prepare.parse_label_line("0 -0.1 0.2 0.3 0.4 0.5 0.6")[2] == "coordinate_out_of_range"


def test_conversion_preserves_coordinate_tokens():
    line = "1 0.123456789 0.2 0.3 0.4 0.5 0.6"
    cls, _, issue = prepare.parse_label_line(line)
    assert issue == ""
    result = f"{prepare.MAPPING[cls]} " + " ".join(line.split()[1:])
    assert result == "2 0.123456789 0.2 0.3 0.4 0.5 0.6"


def test_jpeg_dimensions_from_sample():
    img = Path(__file__).parents[1] / "data" / "sample" / "images" / "sample_01.jpg"
    width, height = prepare.image_size(img)
    assert width > 0 and height > 0


def test_audit_missing_label_duplicate_and_output_structure(tmp_path):
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    sample = Path(__file__).parents[1] / "data" / "sample" / "images" / "sample_01.jpg"
    shutil.copyfile(sample, source / "images" / "a.jpg")
    shutil.copyfile(sample, source / "images" / "b.jpg")  # exact duplicate bytes
    shutil.copyfile(sample, source / "images" / "missing.jpg")
    (source / "labels" / "a.txt").write_text("0 0.123456789 0.2 0.3 0.4 0.5 0.6\n3 0.1 0.1 0.2 0.1 0.2 0.2\n")
    (source / "labels" / "b.txt").write_text("2 0.1 0.1 0.2 0.1 0.2 0.2\n")
    out, report = tmp_path / "processed", tmp_path / "report"
    stats = prepare.audit_and_prepare(source, out, report)
    assert stats["images"] == 3
    assert stats["manual_review_instances"] == 1
    assert stats["candidate_images"] == 1  # a.jpg is held out due to unresolved motorcycle
    assert stats["training_images_used"] == 0  # No human approval has been supplied.
    assert stats["exact_duplicate_groups"] == [["a.jpg", "b.jpg", "missing.jpg"]]
    assert (report / "vietnam100_manual_review.csv").exists()
    assert (out / "images" / "b.jpg").exists()
    assert not (out / "images" / "a.jpg").exists()
    assert not (out / "images" / "missing.jpg").exists()
    row = (out / "labels" / "b.txt").read_text().strip()
    assert row == "1 0.1 0.1 0.2 0.1 0.2 0.2"
    manifest = json.loads((out / "manifest.json").read_text())
    assert list(manifest["mapping"].values())[1]["target_id"] == 2
    assert "10: Traffic light" in (out / "data.yaml").read_text()
    assert "missing_label" in (report / "vietnam100_polygon_issues.csv").read_text()
