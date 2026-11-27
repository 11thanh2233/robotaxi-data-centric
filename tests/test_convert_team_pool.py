import csv
import json

import pytest
from PIL import Image

from robotaxi_data.convert_team_pool import PoolImportError, import_pool, main, scan_pool


def _make_source(tmp_path, with_second_label=True):
    source = tmp_path / "pool"
    worker = source / "nguoi_1"
    (worker / "labels").mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(worker / "a.jpg")
    (worker / "labels" / "a.txt").write_text("3 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n")
    Image.new("RGB", (100, 80)).save(worker / "b.jpg")
    if with_second_label:
        (worker / "b.txt").write_text("8 0.2 0.2 0.4 0.2 0.4 0.6 0.2 0.6\n")
    (source / "danh_sach.csv").write_text(
        "thu_muc,file,nhom,nguon,giay_phep_tac_gia\n"
        "nguoi_1,a.jpg,bagac,test-source,CC BY 4.0\n"
        "nguoi_1,b.jpg,dem,test-source,CC BY 4.0\n",
        encoding="utf-8",
    )
    return source


def test_import_pool_keeps_traceability_and_metadata(tmp_path):
    source = _make_source(tmp_path)
    out = tmp_path / "out"

    result = import_pool(source, out)

    assert result["images"] == 2
    assert sorted(p.name for p in (out / "images").iterdir()) == [
        "team_pool__nguoi_1__a.jpg",
        "team_pool__nguoi_1__b.jpg",
    ]
    rows = list(csv.DictReader((out / "manifest.csv").open(encoding="utf-8")))
    assert rows[0]["source_file"] == "a.jpg"
    assert rows[0]["license_author"] == "CC BY 4.0"
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["instances"]["Other vehicle"] == 1
    assert stats["instances"]["Pedestrian"] == 1


def test_import_pool_rejects_missing_labels_without_writing(tmp_path):
    source = _make_source(tmp_path, with_second_label=False)
    out = tmp_path / "out"

    with pytest.raises(PoolImportError, match="missing label"):
        import_pool(source, out)
    assert not out.exists()


def test_report_only_returns_error_for_unfinished_pool(tmp_path, capsys):
    source = _make_source(tmp_path, with_second_label=False)

    assert main(["--source", str(source), "--report-only"]) == 1
    assert "missing labels: 1" in capsys.readouterr().out


def test_scan_pool_finds_nested_and_adjacent_labels(tmp_path):
    source = _make_source(tmp_path)

    items = scan_pool(source)

    assert [item.label.name for item in items] == ["a.txt", "b.txt"]


def test_report_only_can_select_one_worker(tmp_path, capsys):
    source = _make_source(tmp_path)
    worker_two = source / "nguoi_2"
    (worker_two / "labels").mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(worker_two / "c.jpg")
    (worker_two / "c.txt").write_text("1 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n")

    assert main(["--source", str(source), "--worker", "nguoi_2", "--report-only"]) == 0
    output = capsys.readouterr().out
    assert "images: 1; labeled: 1; missing labels: 0" in output


def test_import_pool_can_select_one_worker(tmp_path):
    source = _make_source(tmp_path)
    worker_two = source / "nguoi_2"
    (worker_two / "labels").mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(worker_two / "c.jpg")
    (worker_two / "c.txt").write_text("1 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n")

    result = import_pool(source, tmp_path / "out", workers=["nguoi_2"])

    assert result["images"] == 1
    assert [p.name for p in (tmp_path / "out" / "images").iterdir()] == [
        "team_pool__nguoi_2__c.jpg"
    ]


def test_import_pool_rejects_invalid_label_encoding(tmp_path):
    source = _make_source(tmp_path)
    (source / "nguoi_1" / "a.txt").write_bytes(b"3 \xff\n")

    with pytest.raises(PoolImportError, match="invalid label encoding"):
        import_pool(source, tmp_path / "out")


def test_import_pool_rejects_non_finite_polygon_coordinates(tmp_path):
    source = _make_source(tmp_path)
    (source / "nguoi_1" / "a.txt").write_text("3 0.1 nan 0.8 0.1 0.8 0.8 0.1 0.8\n")

    with pytest.raises(PoolImportError, match="NaN or Inf"):
        import_pool(source, tmp_path / "out")