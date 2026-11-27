#!/usr/bin/env python3
"""Create resumable, local YOLO-seg AI prelabels for Team 45.

This program never modifies the source images.  It copies them to a separate
DRAFT export, records every model decision and validates every emitted YOLO
polygon.  COCO classes unsupported by the requested taxonomy are deliberately
not invented: notably, ``Other vehicle`` and non-stop road signs are left for
review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from robotaxi_data.classes import CLASSES, CLASS_ID
from robotaxi_data.yolo_seg import Instance, mask_to_polygon, format_line
from robotaxi_data.merge_riders import associate_riders
from robotaxi_data.geometry import parse_polygon

FOLDERS = tuple(f"nguoi_{number}" for number in range(1, 6))
CLASS_NAMES = CLASSES
COCO_TO_TARGET = {2: 0, 5: 1, 7: 2, 3: 4, 1: 6, 0: 8, 11: 9, 9: 10}
SUPPORTED_COCO = set(COCO_TO_TARGET)


def iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def polygon_area(points: list[float]) -> float:
    xy = list(zip(points[::2], points[1::2]))
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]))) / 2


def valid_line(line):
    _, _, issue = parse_polygon(line)
    return not issue, issue


def contour_to_line(class_id, mask):
    binary = (mask > .5).astype(np.uint8)
    if not binary.any():
        return None
    height, width = binary.shape
    poly = mask_to_polygon(binary)
    line = format_line(class_id, poly, width, height)
    if not valid_line(line)[0]:
        raise ValueError(valid_line(line)[1])
    return line


def convert_candidates(candidates):
    """Create draft instances using exact source indices, multiple riders and mask evidence."""
    if not candidates:
        return [], [], []
    height, width = candidates[0][0].shape
    people = [i for i, c in enumerate(candidates) if c[1] == 0]
    vehicles = [i for i, c in enumerate(candidates) if c[1] in (1, 3)]
    polygons = [mask_to_polygon((c[0] > .5).astype(np.uint8)) for c in candidates]
    assignments, uncertain = associate_riders([polygons[i] for i in people],
        [Instance(COCO_TO_TARGET[candidates[i][1]], polygons[i]) for i in vehicles], width, height)
    used_people, used_vehicles = set(), set()
    lines, detected = [], []
    for vi, rider_ids in assignments.items():
        if not rider_ids:
            continue
        vehicle = vehicles[vi]
        source_ids = [vehicle] + [people[i] for i in rider_ids]
        merged = np.logical_or.reduce([candidates[i][0] > .5 for i in source_ids])
        target = CLASS_ID['Motorcyclist'] if candidates[vehicle][1] == 3 else CLASS_ID['Cyclist']
        lines.append(contour_to_line(target, merged))
        used_vehicles.add(vehicle)
        used_people.update(source_ids[1:])
        detected.append({'lop_dich': target, 'lop_coco': int(candidates[vehicle][1]), 'source_instance_ids': source_ids, 'gop_nguoi_lai': True})
    for i, c in enumerate(candidates):
        if i in used_people or i in used_vehicles:
            continue
        target = COCO_TO_TARGET[c[1]]
        line = contour_to_line(target, c[0])
        if line:
            lines.append(line)
            detected.append({'lop_dich': target, 'lop_coco': int(c[1]), 'source_instance_ids': [i], 'gop_nguoi_lai': False})
    flags = [{'person_index': people[i], 'status': 'MANUAL_REVIEW', 'reason': 'ambiguous_rider_association'} for i in uncertain]
    return lines, detected, flags


def read_provenance(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {(row["thu_muc"], row["file"]): row for row in rows}


def save_checkpoint(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps({"cap_nhat_luc": iso_now(), "so_anh": len(records), "ban_ghi": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/review/team45_600_ai"))
    parser.add_argument("--weights", type=Path, default=Path("yolo11n-seg.pt"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--prelabel-permission-evidence", type=Path, required=True)
    args = parser.parse_args()
    if args.imgsz != 640 or not args.weights.is_file() or not args.prelabel_permission_evidence.is_file():
        parser.error("Requires imgsz=640, existing weights, and organiser prelabel permission evidence")
    from ultralytics import YOLO

    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source in out.parents or out in source.parents:
        parser.error("Output must be separate from the raw source")
    out.mkdir(parents=True, exist_ok=True)
    export = out / "xuat_yolo_seg_nhap"
    checkpoint_path = out / "checkpoint.json"
    prior = {}
    if checkpoint_path.exists():
        prior = {item["khoa"]: item for item in json.loads(checkpoint_path.read_text(encoding="utf-8"))["ban_ghi"]}
    if any(r.get('pipeline_version') != 2 for r in prior.values()):
        parser.error("Legacy DRAFT checkpoint: use a new --out directory")
    if not prior and any(export.glob('*/labels/*.txt')):
        parser.error("Existing labels without a resumable checkpoint: use a new --out directory")
    provenance = read_provenance(source / "danh_sach.csv")
    config_hash = hashlib.sha256(json.dumps({'weights':digest(args.weights),'imgsz':args.imgsz,'conf':args.conf,'pipeline_version':2},sort_keys=True).encode()).hexdigest()
    model = YOLO(str(args.weights))
    records: list[dict] = []
    for folder in FOLDERS:
        images = sorted(path for path in (source / folder).iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        destination = export / folder
        image_out, label_out = destination / "images", destination / "labels"
        image_out.mkdir(parents=True, exist_ok=True); label_out.mkdir(parents=True, exist_ok=True)
        for index, image in enumerate(images, 1):
            key = f"{folder}/{image.name}"
            old = prior.get(key)
            label = label_out / f"{image.stem}.txt"
            copied = image_out / image.name
            if old and old.get("config_hash") == config_hash and old.get("sha256_anh_nguon") == digest(image) and label.exists() and copied.exists() and old.get("label_sha256") == digest(label) and digest(copied) == digest(image):
                records.append(old)
                continue
            result = model.predict(str(image), imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False, retina_masks=True)[0]
            lines, detected, dropped = [], [], []
            if result.masks is not None and result.boxes is not None:
                masks = result.masks.data.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                confidences = result.boxes.conf.cpu().numpy()
                boxes = result.boxes.xyxy.cpu().numpy()
                candidates = []
                for mask, coco_id, confidence, box in zip(masks, class_ids, confidences, boxes):
                    if coco_id not in SUPPORTED_COCO:
                        dropped.append({"lop_coco": int(coco_id), "do_tin_cay": round(float(confidence), 4), "ly_do": "khong_thuoc_11_lop_dich"})
                        continue
                    candidates.append((mask, coco_id, confidence, box))
                lines, detected, association_flags = convert_candidates(candidates)
                dropped.extend(association_flags)
            invalid = [reason for line in lines for ok, reason in [valid_line(line)] if not ok]
            if invalid:
                raise RuntimeError(f"Nhãn lỗi cho {key}: {invalid}")
            label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            if not copied.exists() or digest(copied) != digest(image):
                shutil.copy2(image, copied)
            metadata = provenance.get((folder, image.name), {})
            review_flags = ["CAN_KIEM_TRA_TRUC_QUAN_TAT_CA_ANH", "MODEL_COCO_KHONG_HO_TRO_DAY_DU_11_LOP"]
            if any(item["lop_dich"] in (4, 6) for item in detected):
                review_flags.append("CAN_XAC_NHAN_GOP_NGUOI_LAI_XE_MAY_XE_DAP")
            if image.name.startswith(("bagac__", "xichlo__")):
                review_flags.append("CAN_D_XAC_NHAN_QUY_UOC_NGUOI_LAI_BA_GAC_XICH_LO")
            if not lines:
                review_flags.append("KHONG_CO_INSTANCE_DUOC_MODEL_PHAT_HIEN")
            records.append({"pipeline_version": 2, "config_hash": config_hash, "label_sha256": digest(label), "khoa": key, "filename": image.name, "folder": folder, "group": image.name.split("__", 1)[0],
                            "source": metadata.get("nguon"), "tac_gia_giay_phep": metadata.get("giay_phep_tac_gia"),
                            "sha256_anh_nguon": digest(image), "duong_dan_nhan": str(label.relative_to(out)),
                            "trang_thai_annotation": "DRAFT_AI_PRELABEL_CAN_D_DUYET", "model": "YOLO11n-seg COCO", "phuong_phap": "AI_instance_segmentation_cuc_bo",
                            "instances": detected, "instances_bo": dropped, "so_polygon": len(lines), "co_nhan": bool(lines), "loi_ky_thuat": invalid,
                            "can_review": review_flags})
            if index % args.checkpoint_every == 0:
                save_checkpoint(checkpoint_path, records)
                print(f"{folder}: {index}/{len(images)}")
    save_checkpoint(checkpoint_path, records)
    # Validate all emitted labels once more, then package only as DRAFT.
    errors = []
    distribution = Counter()
    for record in records:
        label_path = out / record["duong_dan_nhan"]
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            ok, reason = valid_line(line)
            if not ok: errors.append({"anh": record["khoa"], "dong": line_number, "loi": reason})
            else: distribution[CLASS_NAMES[int(line.split()[0])]] += 1
    needs = out / "needs_review.csv"
    with needs.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filename", "folder", "group", "ly_do", "so_polygon", "duong_dan_nhan"])
        writer.writeheader()
        for record in records:
            writer.writerow({"filename": record["filename"], "folder": record["folder"], "group": record["group"], "ly_do": "; ".join(record["can_review"]), "so_polygon": record["so_polygon"], "duong_dan_nhan": record["duong_dan_nhan"]})
    zips = {}
    for folder in FOLDERS:
        archive = out / f"{folder}_done_DRAFT.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted((export / folder).rglob("*")):
                if item.is_file(): zf.write(item, item.relative_to(export / folder))
        zips[folder] = {"tep": str(archive), "trang_thai": "DRAFT_CAN_D_DUYET", "anh": sum(r["folder"] == folder for r in records)}
    summary = {"tao_luc": iso_now(), "nguon": str(source), "tong_anh": len(records), "model": {"ten": "YOLO11n-seg COCO", "weights": str(args.weights), "sha256": digest(args.weights), "kich_thuoc_byte": args.weights.stat().st_size, "nguon_tai": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.pt", "giay_phep": "CHUA_XAC_MINH_RIENG_CHO_TRONG_SO; khong tu suy dien giay phep", "imgsz": args.imgsz, "conf": args.conf, "thiet_bi": "CPU (PyTorch CUDA khong kha_dung)"},
               "polygon": sum(distribution.values()), "phan_bo_lop": {name: distribution[name] for name in CLASS_NAMES}, "loi_label": errors,
               "anh_co_polygon": sum(r["co_nhan"] for r in records), "anh_khong_polygon": sum(not r["co_nhan"] for r in records), "anh_can_D_duyet": len(records), "zip": zips,
               "han_che": ["Model COCO khong phu day du taxonomy 11 lop; khong tu suy dien Other vehicle hoac bien bao khac stop sign.", "Chua co visual review/human approval; tat ca nhan la DRAFT.", "Mask and relative geometry provide draft rider associations only; all require human review.", "Quy uoc nguoi lai ba gac/xich lo can D xac nhan."]}
    (out / "tong_ket.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
