import json

from PIL import Image

from robotaxi_data.check_labels import check_dir
from robotaxi_data.classes import CLASS_ID
from robotaxi_data.convert_coco import main


def poly(x0, y0, x1, y1):
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


def test_coco_rider_and_crowd(tmp_path):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for name in ("1.jpg", "2.jpg"):
        Image.new("RGB", (200, 200)).save(imgs / name)
    ann = {
        "categories": [{"id": 1, "name": "person"}, {"id": 4, "name": "motorcycle"}, {"id": 3, "name": "car"},
                       {"id": 20, "name": "dog"}],
        "images": [{"id": 1, "file_name": "1.jpg", "width": 200, "height": 200},
                   {"id": 2, "file_name": "2.jpg", "width": 200, "height": 200}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 4, "segmentation": poly(50, 100, 150, 150), "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 1, "segmentation": poly(80, 40, 120, 110), "iscrowd": 0},
            {"id": 3, "image_id": 1, "category_id": 3, "segmentation": poly(0, 0, 40, 30), "iscrowd": 0},
            {"id": 4, "image_id": 1, "category_id": 20, "segmentation": poly(160, 160, 190, 190), "iscrowd": 0},
            {"id": 5, "image_id": 2, "category_id": 1, "segmentation": {"counts": [0, 400], "size": [200, 200]}, "iscrowd": 1},
        ],
    }
    (tmp_path / "ann.json").write_text(json.dumps(ann))
    out = tmp_path / "out"
    assert main(["--ann", str(tmp_path / "ann.json"), "--images", str(imgs), "--out", str(out)]) == 0
    assert sorted(p.name for p in (out / "labels").iterdir()) == ["coco__1.txt"]  # image 2 skipped: crowd
    classes = sorted(int(line.split()[0]) for line in (out / "labels" / "coco__1.txt").read_text().splitlines())
    assert classes == sorted([CLASS_ID["Car"], CLASS_ID["Motorcyclist"]])  # dog dropped, rider merged
    assert check_dir(out)[0] == []
