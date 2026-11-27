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
from ultralytics import YOLO

FOLDERS = tuple(f"nguoi_{number}" for number in range(1, 6))
CLASS_NAMES = ("Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist",
               "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light")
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


def valid_line(line: str) -> tuple[bool, str]:
    fields = line.split()
    if len(fields) < 7 or (len(fields) - 1) % 2:
        return False, "khong_du_toa_do_polygon"
    try:
        class_id = int(fields[0]); values = [float(item) for item in fields[1:]]
    except ValueError:
        return False, "khong_doc_duoc_so"
    if class_id not in range(11) or not all(math.isfinite(item) and 0 <= item <= 1 for item in values):
        return False, "class_hoac_toa_do_khong_hop_le"
    if polygon_area(values) <= 1e-8:
        return False, "polygon_suy_bien"
    return True, ""


def contour_to_line(class_id: int, mask: np.ndarray) -> str | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    contour = cv2.approxPolyDP(contour, max(1.0, 0.002 * perimeter), True).reshape(-1, 2)
    if len(contour) < 3:
        return None
    height, width = mask.shape
    values = []
    for x, y in contour:
        values.extend((min(1.0, max(0.0, float(x) / width)), min(1.0, max(0.0, float(y) / height))))
    line = f"{class_id} " + " ".join(f"{value:.6f}" for value in values)
    return line if valid_line(line)[0] else None


def rider_pair(person_box: np.ndarray, vehicle_box: np.ndarray) -> bool:
    """Conservative visible evidence that a detected person is riding a cycle."""
    px1, py1, px2, py2 = person_box; vx1, vy1, vx2, vy2 = vehicle_box
    ix1, iy1, ix2, iy2 = max(px1, vx1), max(py1, vy1), min(px2, vx2), min(py2, vy2)
    overlap = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    person_area = max(1.0, (px2 - px1) * (py2 - py1))
    # A rider normally overlaps the bike/motorcycle box; a merely nearby
    # pedestrian does not.  This is intentionally stricter than proximity.
    return overlap / person_area >= 0.12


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
    parser.add_argument("--imgsz", type=int, default=480)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    args = parser.parse_args()

    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    export = out / "xuat_yolo_seg_nhap"
    checkpoint_path = out / "checkpoint.json"
    prior = {}
    if checkpoint_path.exists():
        prior = {item["khoa"]: item for item in json.loads(checkpoint_path.read_text(encoding="utf-8"))["ban_ghi"]}
    provenance = read_provenance(source / "danh_sach.csv")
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
            if old and label.exists() and copied.exists():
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
                used_people: set[int] = set()
                for candidate_index, (mask, coco_id, confidence, box) in enumerate(candidates):
                    if coco_id not in (1, 3):
                        continue
                    paired = next((person_index for person_index, (_, person_coco, _, person_box) in enumerate(candidates)
                                   if person_coco == 0 and person_index not in used_people and rider_pair(person_box, box)), None)
                    if paired is None:
                        continue
                    merged = np.logical_or(mask > 0.5, candidates[paired][0] > 0.5)
                    target = 5 if coco_id == 3 else 7
                    line = contour_to_line(target, merged)
                    if line:
                        lines.append(line); used_people.add(paired)
                        detected.append({"lop_coco": int(coco_id), "lop_dich": target, "do_tin_cay": round(float(confidence), 4), "gop_nguoi_lai": True})
                    else:
                        dropped.append({"lop_coco": int(coco_id), "do_tin_cay": round(float(confidence), 4), "ly_do": "mask_khong_tao_duoc_polygon_hop_le"})
                for candidate_index, (mask, coco_id, confidence, _) in enumerate(candidates):
                    if coco_id == 0 and candidate_index in used_people:
                        continue
                    if coco_id in (1, 3) and any(item.get("gop_nguoi_lai") and item["lop_coco"] == int(coco_id) for item in detected):
                        # Vehicles are typically one instance each.  If several of
                        # them appear, only suppress one that has matching evidence.
                        already = sum(item.get("gop_nguoi_lai") and item["lop_coco"] == int(coco_id) for item in detected)
                        same_before = sum(c[1] == coco_id for c in candidates[:candidate_index])
                        if same_before < already:
                            continue
                    target = COCO_TO_TARGET[coco_id]
                    line = contour_to_line(target, mask)
                    if line:
                        lines.append(line); detected.append({"lop_coco": int(coco_id), "lop_dich": target, "do_tin_cay": round(float(confidence), 4), "gop_nguoi_lai": False})
                    else:
                        dropped.append({"lop_coco": int(coco_id), "do_tin_cay": round(float(confidence), 4), "ly_do": "mask_khong_tao_duoc_polygon_hop_le"})
            invalid = [reason for line in lines for ok, reason in [valid_line(line)] if not ok]
            if invalid:
                raise RuntimeError(f"Nhãn lỗi cho {key}: {invalid}")
            label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            if not copied.exists():
                shutil.copy2(image, copied)
            metadata = provenance.get((folder, image.name), {})
            review_flags = ["CAN_KIEM_TRA_TRUC_QUAN_TAT_CA_ANH", "MODEL_COCO_KHONG_HO_TRO_DAY_DU_11_LOP"]
            if any(item["lop_dich"] in (4, 6) for item in detected):
                review_flags.append("CAN_XAC_NHAN_GOP_NGUOI_LAI_XE_MAY_XE_DAP")
            if image.name.startswith(("bagac__", "xichlo__")):
                review_flags.append("CAN_D_XAC_NHAN_QUY_UOC_NGUOI_LAI_BA_GAC_XICH_LO")
            if not lines:
                review_flags.append("KHONG_CO_INSTANCE_DUOC_MODEL_PHAT_HIEN")
            records.append({"khoa": key, "filename": image.name, "folder": folder, "group": image.name.split("__", 1)[0],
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
               "han_che": ["Model COCO khong phu day du taxonomy 11 lop; khong tu suy dien Other vehicle hoac bien bao khac stop sign.", "Chua co visual review/human approval; tat ca nhan la DRAFT.", "Chi gop nguoi-lai voi xe may/xe dap khi bounding box chong lap toi thieu 12% dien tich nguoi; cac truong hop khac can D kiem tra.", "Quy uoc nguoi lai ba gac/xich lo can D xac nhan."]}
    (out / "tong_ket.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
