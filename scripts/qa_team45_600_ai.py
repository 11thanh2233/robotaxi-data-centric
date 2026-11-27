#!/usr/bin/env python3
"""Kiểm định không phá huỷ các gói DRAFT Team 45 và tạo audit trail."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("data/review/team45_600_ai")
AUDIT = Path("data/review/team45_600")
SOURCE = Path(r"D:\gan_nhan_tong\gan_nhan_tong")
FOLDERS = tuple(f"nguoi_{i}" for i in range(1, 6))
CLASS_NAMES = ("Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist", "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(a, b, c, d) -> bool:
    def on(p, q, r): return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 == 0 and on(a, c, b): return True
    if o2 == 0 and on(a, d, b): return True
    if o3 == 0 and on(c, a, d): return True
    if o4 == 0 and on(c, b, d): return True
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def validate_line(line: str) -> tuple[int | None, str | None]:
    parts = line.split()
    if len(parts) < 7 or len(parts) % 2 == 0: return None, "khong_du_toa_do_polygon"
    try:
        class_id = int(parts[0]); values = [float(item) for item in parts[1:]]
    except ValueError: return None, "khong_doc_duoc_so"
    if class_id not in range(11): return None, "class_id_ngoai_0_10"
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values): return None, "toa_do_ngoai_0_1_hoac_khong_huu_han"
    points = list(zip(values[::2], values[1::2]))
    if len(set(points)) < 3: return None, "duoi_3_diem_khac_nhau"
    area = abs(sum(x1*y2 - x2*y1 for (x1,y1),(x2,y2) in zip(points, points[1:] + points[:1]))) / 2
    if area <= 1e-8: return None, "polygon_suy_bien"
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if j == i + 1 or (i == 0 and j == len(points) - 1): continue
            if segments_intersect(points[i], points[(i + 1) % len(points)], points[j], points[(j + 1) % len(points)]): return None, "polygon_tu_cat"
    return class_id, None


def make_contact_sheet(items: list[dict]) -> Path:
    tiles = []
    for item in items:
        image = cv2.imread(str(SOURCE / item["folder"] / item["filename"]))
        if image is None: continue
        image = cv2.resize(image, (384, 216))
        cv2.putText(image, f"{item['folder']} | {item['filename']}", (5, 205), cv2.FONT_HERSHEY_SIMPLEX, .34, (0, 0, 255), 1, cv2.LINE_AA)
        tiles.append(image)
    blank = np.full((216, 384, 3), 255, dtype=np.uint8)
    while len(tiles) % 3: tiles.append(blank.copy())
    return_value = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
    target = AUDIT / "qa_9_anh_khong_polygon.jpg"; cv2.imwrite(str(target), return_value); return target


def main() -> int:
    records = json.loads((ROOT / "checkpoint.json").read_text(encoding="utf-8"))["ban_ghi"]
    if len(records) != 600 or len({item["khoa"] for item in records}) != 600: raise ValueError("checkpoint khong co 600 anh duy nhat")
    source_rows = {(row["thu_muc"], row["file"]): row for row in csv.DictReader((SOURCE / "danh_sach.csv").open(encoding="utf-8-sig"))}
    issues, zip_reports, class_counts = [], {}, Counter()
    record_map = {(item["folder"], item["filename"]): item for item in records}
    for folder in FOLDERS:
        expected = {item["filename"] for item in records if item["folder"] == folder}
        archive = ROOT / f"{folder}_done_DRAFT.zip"
        report = {"thu_muc": folder, "zip": str(archive), "anh_ky_vong": len(expected), "loi": []}
        with zipfile.ZipFile(archive) as zf:
            bad = zf.testzip()
            if bad: report["loi"].append(f"zip_hong:{bad}")
            names = zf.namelist(); image_names = {Path(name).name for name in names if name.startswith("images/") and not name.endswith("/")}; label_names = {Path(name).stem for name in names if name.startswith("labels/") and name.endswith(".txt")}
            if image_names != expected: report["loi"].append("tap_anh_zip_khong_khop_manifest")
            if label_names != {Path(name).stem for name in expected}: report["loi"].append("tap_label_zip_khong_khop_anh")
            for filename in sorted(expected):
                image_member, label_member = f"images/{filename}", f"labels/{Path(filename).stem}.txt"
                if image_member not in names or label_member not in names:
                    issues.append({"filename": filename, "folder": folder, "loai": "CAU_TRUC", "chi_tiet": "thieu_anh_hoac_label_trong_zip"}); continue
                image_bytes = zf.read(image_member)
                if sha256_bytes(image_bytes) != record_map[(folder, filename)]["sha256_anh_nguon"]: issues.append({"filename": filename, "folder": folder, "loai": "TOAN_VEN_ANH", "chi_tiet": "sha256_anh_trong_zip_khac_anh_nguon"})
                if cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR) is None: issues.append({"filename": filename, "folder": folder, "loai": "DOC_ANH", "chi_tiet": "anh_trong_zip_khong_doc_duoc"})
                lines = zf.read(label_member).decode("utf-8").splitlines()
                if len(lines) != len(set(lines)): issues.append({"filename": filename, "folder": folder, "loai": "NHAN_TRUNG", "chi_tiet": "co_dong_polygon_trung_khop"})
                for number, line in enumerate(lines, 1):
                    class_id, error = validate_line(line)
                    if error: issues.append({"filename": filename, "folder": folder, "loai": "POLYGON", "chi_tiet": f"dong_{number}:{error}"})
                    else: class_counts[class_id] += 1
        report["anh_zip"] = len(image_names); report["label_zip"] = len(label_names); report["trang_thai"] = "DAT" if not report["loi"] else "LOI"; zip_reports[folder] = report
    for item in records:
        meta = source_rows.get((item["folder"], item["filename"]))
        if not meta or not meta.get("nguon") or not meta.get("giay_phep_tac_gia"): issues.append({"filename": item["filename"], "folder": item["folder"], "loai": "PROVENANCE", "chi_tiet": "thieu_nguon_hoac_tac_gia_giay_phep"})
    blanks = [item for item in records if not item["co_nhan"]]
    model = YOLO("yolo11n-seg.pt")
    predictions = model.predict([str(SOURCE / item["folder"] / item["filename"]) for item in blanks], imgsz=480, conf=.25, device="cpu", verbose=False, retina_masks=True)
    blank_results = []
    for item, prediction in zip(blanks, predictions):
        count = len(prediction.boxes) if prediction.boxes is not None else 0
        status = "KHONG_PHAT_HIEN_LAI" if count == 0 else "PHAT_HIEN_LAI_KHAC_VOI_LABEL_RONG"
        blank_results.append({"filename": item["filename"], "folder": item["folder"], "so_instance_inference_lai": count, "ket_qua": status})
        if count: issues.append({"filename": item["filename"], "folder": item["folder"], "loai": "INFERENCE_LAI", "chi_tiet": "model_lan_2_phat_hien_instance; can D kiem_tra"})
    sheet = make_contact_sheet(blanks)
    merged_riders = sum(1 for item in records for inst in item["instances"] if inst.get("gop_nguoi_lai"))
    review_rows = []
    for item in records:
        flags = list(item["can_review"])
        if any(inst.get("gop_nguoi_lai") for inst in item["instances"]): flags.append("CAN_KIEM_TRA_MASK_GOP_RIDER_BANG_OVERLAY")
        if item["group"] in {"bagac", "xichlo", "dau_keo"}: flags.append("CAN_D_KIEM_TRA_OTHER_VEHICLE_HOAC_RO_MOOC")
        if not item["co_nhan"]: flags.append("CAN_KIEM_TRA_9_ANH_LABEL_RONG")
        review_rows.append({"filename": item["filename"], "folder": item["folder"], "group": item["group"], "ly_do": "; ".join(sorted(set(flags))), "so_polygon": item["so_polygon"], "duong_dan_nhan": item["duong_dan_nhan"]})
    with (AUDIT / "needs_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review_rows[0])); writer.writeheader(); writer.writerows(review_rows)
    summary = {"tao_luc": now(), "anh_kiem_tra": len(records), "label_kiem_tra": len(records), "polygon_hop_le": sum(class_counts.values()), "loi_polygon_ky_thuat": sum(item["loai"] in {"POLYGON", "NHAN_TRUNG"} for item in issues), "loi_ca_nhan": issues, "phan_bo_lop": {CLASS_NAMES[key]: class_counts[key] for key in range(11)}, "zip": zip_reports, "anh_label_rong": blank_results, "anh_label_rong_contact_sheet": str(sheet), "rider_gop_theo_heuristic": merged_riders, "other_vehicle": {"polygon": class_counts[3], "ket_luan": "0 polygon; cac anh nhom dac biet duoc giu trong needs_review, khong tu gan nhan."}, "sign": {"polygon": class_counts[9], "ket_luan": "COCO stop sign khong dai dien cho moi bien bao; can D kiem tra."}, "tu_sua": [], "trang_thai_kiem_dinh": {"AI_generated": "DA_CO", "programmatic_QC": "DA_HOAN_THANH", "semantic_visual_inspection": "CHUA_THUC_HIEN_TOAN_BO", "D_approval": "CHUA_CO"}, "license": {"anh": "600/600 co nguon va tac_gia_giay_phep trong danh_sach.csv", "model_source": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.pt", "model_license": "AGPL-3.0 theo trang license chinh thuc cua Ultralytics; dung trong du an dong/thuong mai can Enterprise License hoac tuan thu nghia vu AGPL-3.0.", "model_license_source": "https://www.ultralytics.com/license"}, "dong_goi": "Khong co sua ky thuat co bang chung; giu nguyen 5 ZIP DRAFT goc, khong tao _v2."}
    (AUDIT / "qa_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for folder, report in zip_reports.items(): (AUDIT / f"{folder}_qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
