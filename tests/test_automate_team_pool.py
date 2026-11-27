"""Local automation regression tests with synthetic data only."""
import json
import sys
from pathlib import Path
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import automate_team_pool as automation


def make_pool(tmp_path):
    source, candidate = tmp_path / "raw", tmp_path / "draft"
    worker = "nguoi_4"
    (source / worker).mkdir(parents=True)
    (candidate / worker / "images").mkdir(parents=True)
    (candidate / worker / "labels").mkdir()
    (source / "danh_sach.csv").write_text("thu_muc,file,nguon,giay_phep_tac_gia\n", encoding="utf-8")
    for i in range(120):
        name = f"test__{i:03d}.png"
        image = source / worker / name
        Image.new("RGB", (32,32), (i,0,0)).save(image)
        (candidate / worker / "images" / name).write_bytes(image.read_bytes())
        (candidate / worker / "labels" / (image.stem + ".txt")).write_text("" if i == 0 else "0 .1 .1 .7 .1 .7 .7 .1 .7\n")
    return source, candidate, worker


def test_prepare_and_finish_without_approval(tmp_path):
    source, candidate, worker = make_pool(tmp_path)
    run = tmp_path / "run"
    before = (candidate / worker / "labels" / "test__001.txt").read_bytes()
    summary = automation.prepare(source, candidate, run, [worker])
    assert summary["images"] == 120
    assert summary["empty_labels"] == 1
    assert summary["human_approved_images"] == 0
    assert summary["class_counts"]["Car"] == 119
    assert (candidate / worker / "labels" / "test__001.txt").read_bytes() == before
    assert (run / "queue" / "index.html").is_file()
    assert automation.status(run)["prepare"]["training_status"] == "NOT_READY_FOR_TRAINING"
    result = automation.finish(run)
    assert result["approved_images"] == 0
    assert not result["all_selected_workers_packaged"]
    assert not list(Path(result["output"]).glob("*.zip"))
    with pytest.raises(ValueError):
        automation.prepare(source, candidate, run, [worker])


def test_mismatched_image_is_blocked_before_output(tmp_path):
    source, candidate, worker = make_pool(tmp_path)
    Image.new("RGB", (32,32), "white").save(candidate / worker / "images" / "test__001.png")
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="hash mismatch"):
        automation.prepare(source, candidate, run, [worker])
    assert not run.exists()


def test_invalid_bbox_not_converted_to_fake_polygon():
    lines, edits, problems = automation.repair_label("3 .5 .5 .2 .2\n", 32,32)
    assert lines == ["3 .5 .5 .2 .2"]
    assert not edits
    assert problems
