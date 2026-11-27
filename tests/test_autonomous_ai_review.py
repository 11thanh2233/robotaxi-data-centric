import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("autonomous_ai_review", ROOT / "scripts" / "autonomous_ai_review.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_polygon_validation_detects_basic_failures():
    assert review.polygon_issues([[0, 0], [1, 0], [0, 1]]) == ([], 0.5)
    assert "self_intersection" in review.polygon_issues([[0, 0], [1, 1], [0, 1], [1, 0]])[0]
    assert "coordinate_out_of_range" in review.polygon_issues([[0, 0], [2, 0], [0, 1]])[0]


def test_ai_review_never_maps_from_source_name_alone(tmp_path):
    item = {"image_id": "x", "image_name": "x.jpg", "source_dataset": "named Vietnam", "source_split": "train",
            "review_image_path": "missing.jpg", "source_image_path": "raw.jpg", "source_label_path": "raw.txt",
            "sha256": "", "instances": [{"line": 1, "source_class_id": 2, "source_class_name": "Car", "points": [[0, 0], [1, 0], [0, 1]]}]}
    result = review.audit_image(item, tmp_path)
    assert result["ai_review"]["ai_status"] == "AI_EXCLUDE"
    assert result["instances"][0]["mapping"]["status"] == "UNRESOLVED"
