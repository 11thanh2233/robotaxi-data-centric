import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("review_team_pool", Path(__file__).resolve().parents[1] / "scripts/review_team_pool.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_output_protects_input(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(ValueError):
        tool.new_output(raw / "nested", raw)
    with pytest.raises(ValueError):
        tool.new_output(raw, raw)
    assert tool.new_output(tmp_path / "new", raw) == tmp_path / "new"


def test_missing_approval_never_packages(tmp_path):
    from PIL import Image
    source = tmp_path / "source"
    source.mkdir()
    image = source / "a.jpg"
    Image.new("RGB", (32, 32)).save(image)
    label = source / "a.txt"
    label.write_text("")
    item = {"source_dataset": "Team pool nguoi_4", "source_split": "pool", "image_name": "a.jpg",
            "worker": "nguoi_4", "source_image_path": str(image), "source_label_path": str(label),
            "source_image_sha256": tool.digest(image), "source_label_sha256": tool.digest(label)}
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "review_queue.json").write_text(json.dumps({"schema_version": 2, "images": [item]}))
    exports = tmp_path / "exports"
    exports.mkdir()
    out = tmp_path / "result"
    result = tool.export_workers(queue / "review_queue.json", exports, out)
    assert result["approved_images"] == 0
    assert result["packages"] == {}
    assert not list(out.glob("*.zip"))
