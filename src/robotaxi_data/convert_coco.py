"""COCO instances JSON -> YOLO-seg, 11 competition classes.

    python -m robotaxi_data.convert_coco --ann instances_train2017.json --images train2017/ \
        --out data/processed/coco --limit 5000

Mapping (COCO category name -> competition class):
    car -> Car, bus -> Bus, truck -> Truck, motorcycle -> Motorcycle/Motorcyclist,
    bicycle -> Bicycle/Cyclist, person -> Pedestrian (or merged into a rider), traffic light -> Traffic light,
    stop sign -> Sign. Everything else is dropped.

Images with an ``iscrowd`` region of a mapped class are skipped by default: the crowd hides unlabeled objects,
which the model would learn as background. Images with no mapped instance are skipped unless --keep-empty.
Output names: ``coco__<image_id>.jpg`` so every image stays traceable to its source.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

from .classes import CLASS_ID, CLASSES
from .merge_riders import merge_riders
from .yolo_seg import Instance, join_polygons, mask_to_polygon, write_labels

COCO_TO_CLASS = {
    "car": "Car",
    "bus": "Bus",
    "truck": "Truck",
    "motorcycle": "Motorcycle",
    "bicycle": "Bicycle",
    "traffic light": "Traffic light",
    "stop sign": "Sign",
    "person": "Pedestrian",
}


def ann_polygon(ann: dict, width: int, height: int) -> np.ndarray:
    seg = ann["segmentation"]
    if isinstance(seg, list):
        parts = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in seg if len(s) >= 6]
        return parts[0] if len(parts) == 1 else join_polygons(parts)
    rle = mask_utils.frPyObjects(seg, height, width) if isinstance(seg.get("counts"), list) else seg
    return mask_to_polygon(mask_utils.decode(rle))


def convert_image(img: dict, anns: list[dict], cat_names: dict[int, str], review_flags=None) -> list[Instance]:
    w, h = img["width"], img["height"]
    persons, two_wheelers, others = [], [], []
    for a in anns:
        target = COCO_TO_CLASS.get(cat_names[a["category_id"]])
        poly = ann_polygon(a, w, h)
        if target is None or len(poly) < 3:
            continue
        cls = CLASS_ID[target]
        if target == "Pedestrian":
            persons.append(poly)
        elif target in ("Motorcycle", "Bicycle"):
            two_wheelers.append(Instance(cls, poly))
        else:
            others.append(Instance(cls, poly))
    return others + merge_riders(persons, two_wheelers, w, h, review_flags=review_flags)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ann", required=True, help="COCO instances_*.json")
    ap.add_argument("--images", required=True, help="folder with the COCO images")
    ap.add_argument("--out", required=True, help="output folder, gets images/ and labels/")
    ap.add_argument("--limit", type=int, default=0, help="max images written (0 = all)")
    ap.add_argument("--keep-crowd", action="store_true", help="do not skip images with iscrowd regions")
    ap.add_argument("--keep-empty", action="store_true", help="also write images with no mapped instance")
    args = ap.parse_args(argv)

    data = json.loads(Path(args.ann).read_text(encoding="utf-8"))
    cat_names = {c["id"]: c["name"] for c in data["categories"]}
    by_image = defaultdict(list)
    for a in data["annotations"]:
        by_image[a["image_id"]].append(a)
    out = Path(args.out)
    counts, written, skipped_crowd = Counter(), 0, 0
    review_records = []
    for img in sorted(data["images"], key=lambda i: i["id"]):
        anns = by_image.get(img["id"], [])
        mapped = [a for a in anns if cat_names[a["category_id"]] in COCO_TO_CLASS]
        if not args.keep_crowd and any(a.get("iscrowd") for a in mapped):
            skipped_crowd += 1
            continue
        flags = []
        instances = convert_image(img, [a for a in mapped if not a.get("iscrowd")], cat_names, flags)
        if not instances and not args.keep_empty:
            continue
        stem = f"coco__{img['id']}"
        src = Path(args.images) / img["file_name"]
        (out / "images").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / "images" / f"{stem}{src.suffix.lower()}")
        write_labels(out / "labels" / f"{stem}.txt", instances, img["width"], img["height"])
        counts.update(i.cls for i in instances)
        review_records.append({'image_id':img['id'],'status':'MANUAL_REVIEW','association_flags':flags,
                               'reason':'COCO taxonomy is incomplete; verify all target objects, riders, cargo and rights'})
        written += 1
        if args.limit and written >= args.limit:
            break
    if written:
        (out/'review_required.json').write_text(json.dumps(review_records,indent=2),encoding='utf-8')
    print(f"written {written} DRAFT images, skipped {skipped_crowd} with crowd regions")
    for i, name in enumerate(CLASSES):
        print(f"  {i:>2} {name:<14} {counts[i]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
