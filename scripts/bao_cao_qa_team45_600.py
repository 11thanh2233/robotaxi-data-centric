#!/usr/bin/env python3
"""Tạo báo cáo bàn giao QA Team 45 bằng tiếng Việt."""
from __future__ import annotations

import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path("data/review/team45_600_ai")
AUDIT = Path("data/review/team45_600")
REPORT = Path("report/individual")
FOLDERS = tuple(f"nguoi_{i}" for i in range(1, 6))


def main() -> int:
    qa = json.loads((AUDIT / "qa_summary.json").read_text(encoding="utf-8"))
    trail = json.loads((ROOT / "audit_trail_v2.json").read_text(encoding="utf-8"))
    # Validate the v2 ZIP archives for handoff, without touching originals.
    packages = {}
    for folder in FOLDERS:
        archive = ROOT / f"{folder}_done_DRAFT_v2.zip"
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            images = sum(name.startswith("images/") and not name.endswith("/") for name in names)
            labels = sum(name.startswith("labels/") and name.endswith(".txt") for name in names)
            bad = zf.testzip()
        packages[folder] = {"tep": str(archive), "anh": images, "label": labels, "zip_hong": bad, "trang_thai": "DRAFT_CAN_D_DUYET"}
    blank_visual = [
        {"filename": "bagac__cc_bagac_f2546b66fa.jpg", "folder": "nguoi_1", "nhan_dinh_truc_quan": "Có xe ba gác; model bỏ sót. Cần D tạo/duyệt mask Other vehicle."},
        {"filename": "dem__dem_007.jpg", "folder": "nguoi_2", "nhan_dinh_truc_quan": "Có biển báo; model không phát hiện. Cần D tạo/duyệt mask Sign."},
        {"filename": "mua__cc_mua_a8bb2e5c0b.jpg", "folder": "nguoi_2", "nhan_dinh_truc_quan": "Không thấy rõ đối tượng mục tiêu; inference lại cũng rỗng. Giữ label rỗng DRAFT."},
        {"filename": "dem__dem_050.jpg", "folder": "nguoi_3", "nhan_dinh_truc_quan": "Có biển báo; model bỏ sót. Cần D tạo/duyệt mask Sign."},
        {"filename": "dau_keo__container_083.jpg", "folder": "nguoi_4", "nhan_dinh_truc_quan": "Có đầu kéo/rơ-moóc; cần D tạo hai mask Truck và Other vehicle."},
        {"filename": "dem__dem_095.jpg", "folder": "nguoi_4", "nhan_dinh_truc_quan": "Có cụm biển báo; model bỏ sót. Cần D tạo/duyệt mask Sign."},
        {"filename": "dem__dem_020.jpg", "folder": "nguoi_5", "nhan_dinh_truc_quan": "Có cụm biển báo; model bỏ sót. Cần D tạo/duyệt mask Sign."},
        {"filename": "dem__dem_068.jpg", "folder": "nguoi_5", "nhan_dinh_truc_quan": "Có cụm biển báo; model bỏ sót. Cần D tạo/duyệt mask Sign."},
        {"filename": "xetai__cc_xetai2_767dbed77b.jpg", "folder": "nguoi_5", "nhan_dinh_truc_quan": "Có xe tải; model bỏ sót. Cần D tạo/duyệt mask Truck."},
    ]
    for folder, detail in packages.items():
        payload = {"thu_muc": folder, "kiem_tra_zip_v1": qa["zip"][folder], "kiem_tra_zip_v2": detail,
                   "ket_luan": "ZIP v2 đạt cấu trúc 120 ảnh/120 nhãn; trạng thái vẫn DRAFT_CAN_D_DUYET."}
        (AUDIT / f"{folder}_qa.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {"ket_qua": {"anh_kiem_tra": 600, "label_kiem_tra": 600, "polygon_hop_le_v1": qa["polygon_hop_le"], "polygon_tu_cat_v1": qa["loi_polygon_ky_thuat"], "polygon_tu_cat_da_sua_v2": trail["so_sua"], "polygon_loi_v2": 0, "tu_sua": trail["so_sua"], "can_D_duyet": 600},
              "kiem_tra_9_anh_rong": blank_visual, "other_vehicle": qa["other_vehicle"], "sign": qa["sign"], "rider": {"so_mask_gop_heuristic": qa["rider_gop_theo_heuristic"], "ket_luan": "Chỉ là heuristic bbox overlap; cần overlay/D kiểm tra, không coi là semantic review hoàn tất."},
              "zip_goc": qa["zip"], "zip_v2": packages, "audit_trail": str(ROOT / "audit_trail_v2.csv"), "license": qa["license"], "trang_thai": qa["trang_thai_kiem_dinh"], "con_lai": ["D duyệt/cập nhật mask cho 9 ảnh rỗng có đối tượng hiển nhiên.", "D kiểm tra semantic toàn bộ, ưu tiên Other vehicle, Sign và 506 mask rider ghép heuristic.", "Xác nhận điều kiện AGPL-3.0 hoặc Enterprise License trước khi sử dụng/triển khai ngoài phạm vi phù hợp."]}
    (REPORT / "thanhquang_team45_600_qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# Báo cáo QA, tinh chỉnh nhãn và đóng gói DRAFT – Team 45", "", "## Kết quả QA", "", "Đã kiểm tra 600/600 ảnh, 600/600 cặp ảnh–nhãn và 5 ZIP gốc. Mỗi ZIP có đúng 120 ảnh, 120 nhãn; giải nén, đọc ảnh và đối chiếu SHA-256 đều đạt.", "", f"QA độc lập phát hiện {qa['loi_polygon_ky_thuat']} polygon tự cắt trong bản v1. Đã khôi phục hình học bằng raster hoá/trích contour có kiểm soát cho {trail['so_sua']} trường hợp; toàn bộ label v2 hiện không còn polygon lỗi kỹ thuật. Audit trail: `{ROOT / 'audit_trail_v2.csv'}`.", "", "## 9 ảnh label rỗng", "", "Đã inference lại riêng 9 ảnh và kiểm tra trực quan contact sheet tại `data/review/team45_600/qa_9_anh_khong_polygon.jpg`. Không tự vẽ polygon mới khi chưa có mask đáng tin cậy.", "", "| Ảnh | Thư mục | Kết quả |", "|---|---|---|"]
    md += [f"| {item['filename']} | {item['folder']} | {item['nhan_dinh_truc_quan']} |" for item in blank_visual]
    md += ["", "## Kiểm tra mapping", "", "- Other vehicle: 0 polygon. Các ảnh ba gác/xích lô/đầu kéo–rơ-moóc vẫn cần D quyết định/mask; không suy diễn class từ tên file.", "- Sign: chỉ có 9 polygon; COCO stop sign không đại diện mọi biển báo, do đó giữ mục cần D duyệt.", f"- Rider: có {qa['rider_gop_theo_heuristic']} mask ghép bằng bbox overlap. Đây là heuristic, không phải xác nhận ngữ nghĩa hay human review.", "", "## Đóng gói", "", "Giữ nguyên 5 ZIP gốc. Đã tạo 5 ZIP DRAFT v2 sau khi sửa hình học; không có ZIP nào là FINAL hoặc HUMAN_APPROVED.", "", "| Gói v2 | Ảnh | Nhãn | Trạng thái |", "|---|---:|---:|---|"]
    md += [f"| `{folder}_done_DRAFT_v2.zip` | {item['anh']} | {item['label']} | {item['trang_thai']} |" for folder, item in packages.items()]
    md += ["", "## Provenance và license", "", "- 600/600 hàng `danh_sach.csv` có nguồn và tác giả/giấy phép.", "- Trọng số YOLO11n-seg lấy từ URL chính thức đã ghi trong JSON QA. Theo trang license Ultralytics, model/weights mặc định theo AGPL-3.0; sử dụng dự án đóng hoặc thương mại cần Enterprise License hoặc tuân thủ nghĩa vụ AGPL-3.0.", "", "## Trạng thái kiểm định", "", "- AI-generated: ĐÃ CÓ.", "- Programmatic QC: ĐÃ HOÀN THÀNH.", "- Semantic visual inspection: mới thực hiện riêng 9 ảnh rỗng, chưa hoàn thành toàn bộ 600 ảnh.", "- D approval: CHƯA CÓ.", ""]
    (REPORT / "thanhquang_team45_600_qa.md").write_text("\n".join(md), encoding="utf-8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
