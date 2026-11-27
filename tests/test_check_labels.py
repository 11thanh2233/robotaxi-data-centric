from pathlib import Path

from robotaxi_data.check_labels import check_dir

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_sample_data_is_valid():
    errors, counts, _ = check_dir(SAMPLE)
    assert errors == []
    assert sum(counts.values()) == 105
    assert set(counts) == set(range(11))


def test_box_label_is_rejected(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes((SAMPLE / "images" / "sample_01.jpg").read_bytes())
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    errors, _, _ = check_dir(tmp_path)
    assert len(errors) == 1 and "box labels" in errors[0]
