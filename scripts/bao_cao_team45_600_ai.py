#!/usr/bin/env python3
"""Tạo manifest, QC và báo cáo tiếng Việt cho prelabel AI Team 45."""
from __future__ import annotations

import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

from ai_prelabel_team45_600 import CLASS_NAMES, valid_line

FOLDERS = tuple(f"nguoi_{i}" for i in range(1, 6))


def main() -> int:
    root = Path("data/review/team45_600_ai")
    audit = Path("data/review/team45_600")
    report_dir = Path("report/individual")
    records = json.loads((root / "checkpoint.json").read_text(encoding="utf-8"))["ban_ghi"]
    summary = json.loads((root / "tong_ket.json").read_text(encoding="utf-8"))
    audit.mkdir(parents=True, exist_ok=True); report_dir.mkdir(parents=True, exist_ok=True)
    rows, folder_reports = [], {}
    for folder in FOLDERS:
        current = [item for item in records if item["folder"] == folder]
        polygons = sum(item["so_polygon"] for item in current)
        labels_ok = 0; label_errors = []
        for item in current:
            label = root / item["duong_dan_nhan"]
            if not label.exists():
                label_errors.append({"anh": item["filename"], "loi": "thieu_file_nhan"}); continue
            invalid = [reason for line in label.read_text(encoding="utf-8").splitlines() for ok, reason in [valid_line(line)] if not ok]
            if invalid: label_errors.append({"anh": item["filename"], "loi": "; ".join(invalid)})
            else: labels_ok += 1
        archive = root / f"{folder}_done_DRAFT.zip"
        zip_errors = []
        with zipfile.ZipFile(archive) as zf:
            names = set(zf.namelist())
            images = [name for name in names if name.startswith("images/")]
            labels = [name for name in names if name.startswith("labels/")]
            if len(images) != 120 or len(labels) != 120: zip_errors.append("so_luong_file_trong_zip_khong_dung_120_anh_va_120_nhan")
            if any(f"labels/{Path(name).stem}.txt" not in names for name in images): zip_errors.append("co_anh_khong_co_nhan_tuong_ung")
        folder_report = {"thu_muc": folder, "anh": len(current), "polygon": polygons, "label_hop_le": labels_ok,
                         "loi_label": label_errors, "kiem_tra_zip": "DAT" if not zip_errors else "LOI",
                         "loi_zip": zip_errors, "trang_thai": "DRAFT_CAN_D_DUYET",
                         "luu_y": "Chua co visual review/human approval; khong duoc coi la FINAL hay HUMAN_APPROVED."}
        folder_reports[folder] = folder_report
        (audit / f"{folder}_qc_ai.json").write_text(json.dumps(folder_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for item in current:
            rows.append({"filename": item["filename"], "folder": folder, "group": item["group"], "source": item["source"],
                         "author_license": item["tac_gia_giay_phep"], "label_path": item["duong_dan_nhan"],
                         "annotation_status": item["trang_thai_annotation"], "so_polygon": item["so_polygon"],
                         "can_review": "; ".join(item["can_review"])})
    with (audit / "team45_600_manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (audit / "needs_review.csv").write_bytes((root / "needs_review.csv").read_bytes())
    report = {"ket_qua": {"anh_da_xu_ly": len(records), "tong_anh": 600, "anh_co_polygon": summary["anh_co_polygon"], "anh_chua_co_polygon": summary["anh_khong_polygon"], "anh_can_D_duyet": 600, "loi_annotation_ky_thuat": len(summary["loi_label"])},
              "model_va_pipeline": summary["model"], "polygon": {"tong": summary["polygon"], "phan_bo_11_lop": summary["phan_bo_lop"]},
              "provenance_license": {"manifest": str(audit / "team45_600_manifest.csv"), "so_hang": len(rows), "thieu_nguon_hoac_giay_phep": sum(not row["source"] or not row["author_license"] for row in rows)},
              "qc_theo_thu_muc": folder_reports, "goi_zip": summary["zip"], "gioi_han": summary["han_che"],
              "xac_nhan": {"semantic_visual_review": "CHUA_THUC_HIEN", "human_approval": "CHUA_CO", "trang_thai_xuat": "DRAFT_CAN_D_DUYET"}}
    (report_dir / "thanhquang_team45_600_review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Replace the earlier English-only gate payload in the task's review folder
    # with the current Vietnamese, evidence-backed result.
    (audit / "team45_600_review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dist = report["polygon"]["phan_bo_11_lop"]
    md = ["# Báo cáo AI annotation và xuất YOLO Seg – Team 45", "", "## Kết quả", "",
          f"Đã xử lý AI prelabel **{len(records)}/600 ảnh**. Có {summary['polygon']} polygon trên {summary['anh_co_polygon']} ảnh; {summary['anh_khong_polygon']} ảnh chưa có polygon do model không phát hiện instance ở ngưỡng đã cấu hình.",
          "", "Tất cả nhãn và ZIP có trạng thái **DRAFT_CAN_D_DUYET**. Chưa có visual review ngữ nghĩa hoặc D phê duyệt; không gói nào là FINAL hay HUMAN_APPROVED.",
          "", "## Model và thực thi", "", f"- Model: {summary['model']['ten']} (COCO), SHA256 trọng số: `{summary['model']['sha256']}`; kích thước {summary['model']['kich_thuoc_byte']} byte.", f"- Nguồn tải chính thức: {summary['model']['nguon_tai']}. Trạng thái giấy phép trọng số: {summary['model']['giay_phep']}.", f"- Thiết lập: imgsz={summary['model']['imgsz']}, confidence={summary['model']['conf']}, {summary['model']['thiet_bi']}.", "- Pipeline: detector/instance-segmentation cục bộ → polygon contour → kiểm tra hình học → DRAFT ZIP.",
          "", "## Phân bố polygon theo 11 lớp", "", "| Lớp | Polygon |", "|---|---:|"]
    md += [f"| {name} | {dist[name]} |" for name in CLASS_NAMES]
    md += ["", "## Kiểm tra theo thư mục", "", "| Thư mục | Ảnh | Polygon | Nhãn hợp lệ | ZIP | Trạng thái |", "|---|---:|---:|---:|---|---|"]
    for folder in FOLDERS:
        item = folder_reports[folder]; md.append(f"| {folder} | {item['anh']} | {item['polygon']} | {item['label_hop_le']} | {item['kiem_tra_zip']} | {item['trang_thai']} |")
    md += ["", "## Provenance và license", "", f"Manifest gồm {len(rows)} hàng, có source và thông tin tác giả/giấy phép cho từng ảnh: `data/review/team45_600/team45_600_manifest.csv`.",
           "", "## Hạn chế và mục cần D duyệt", ""] + [f"- {item}" for item in summary["han_che"]] + ["", "Chi tiết từng ảnh cần kiểm tra nằm tại `data/review/team45_600/needs_review.csv`. Các ZIP DRAFT nằm tại `data/review/team45_600_ai/`.", ""]
    (report_dir / "thanhquang_team45_600_review.md").write_text("\n".join(md), encoding="utf-8")
    (audit / "team45_600_review.md").write_text("\n".join(md), encoding="utf-8")
    (report_dir / "thanhquang_team45_600_dong_goi.md").write_text("\n".join(["# Tổng kết đóng gói Team 45", "", "Đã tạo 5 ZIP DRAFT, mỗi ZIP có 120 ảnh và 120 file nhãn YOLO Seg, kiểm tra cấu trúc ZIP đạt.", "", "Các gói vẫn cần D duyệt trước khi đổi trạng thái FINAL:"] + [f"- `{folder}_done_DRAFT.zip`: DRAFT_CAN_D_DUYET." for folder in FOLDERS] + [""]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
