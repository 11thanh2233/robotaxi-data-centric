# Bàn giao tích hợp Vietnam Traffic – Phase 2

Ngày: 2026-11-27 (Asia/Saigon)  
Repository: `D:\hackathon\robotaxi-data-centric` · branch `thanhQuang`  
Dataset: `D:\Vietnam-Traffic-5Classes.v1i.yolo26` · Roboflow Vietnam Traffic 5Classes v1

## Trạng thái

Đã hoàn tất kiểm kê dữ liệu tải sẵn, audit nhãn và ảnh của toàn bộ 13.792 ảnh, tạo công cụ audit và chuẩn bị dataset kết hợp có thể chạy lại. Chưa có ảnh nào được duyệt SAFE vì chưa xác nhận thủ công độ đầy đủ của nhãn và cách hiểu các lớp người, xe hai bánh. Dataset kết hợp hiện có 0 ảnh và chưa sẵn sàng để training. Notebook cuộc thi vẫn giữ `TEAM_ID = -1` và không bị sửa. Không chạy training, không tạo ZIP hay submission.

## Kiểm kê Vietnam Traffic

| Split | Ảnh/nhãn | Bicycle | Bus | Car | Motorbike | Person | SAFE | MANUAL_REVIEW | EXCLUDE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 10.094 | 5.617 | 1.868 | 52.309 | 15.251 | 47.927 | 0 | 9.112 | 982 |
| valid | 2.565 | 1.740 | 459 | 11.226 | 3.280 | 12.282 | 0 | 2.373 | 192 |
| test | 1.133 | 340 | 248 | 4.652 | 2.573 | 4.993 | 0 | 0 | 1.133 |
| **Tổng instance** | **13.792 ảnh / 13.792 nhãn** | **7.697** | **2.575** | **68.187** | **21.104** | **65.202** | **0** | **11.485** | **2.307** |

Tổng cộng có 164.765 dòng đối tượng. Kiểm tra giải mã đầy đủ bằng System.Drawing: 0 lỗi. Audit định dạng và hình học ghi nhận 2.190 dòng lỗi: 1.207 dòng hộp giới hạn (bbox) thay vì polygon, 971 polygon tự giao nhau và 12 dòng có tọa độ ngoài khoảng chuẩn hóa. Có 18.642 mask hợp lệ nhỏ hơn 64 px ở scale 640. Phát hiện 2.458 nhóm ảnh trùng SHA-256 chính xác (4.916 tệp trong các nhóm), trong đó 1.047 nhóm xuất hiện ở nhiều split. Perceptual dHash với khoảng cách Hamming ≤4 tìm thấy 45.905 cặp gần trùng, gồm 21.066 cặp khác split. Đây là các ứng viên cần rà soát, không tự động loại ảnh.

Chưa có ảnh nào được con người xem xét trực quan. Tất cả ảnh test bị loại khỏi huấn luyện. Ảnh còn lại mặc định MANUAL_REVIEW; ảnh có lỗi hình học hoặc định dạng bị EXCLUDE. Contact sheet là ảnh xem trước được tạo tự động, không được tính là bằng chứng đã duyệt.

## Quy tắc ánh xạ lớp

| Lớp nguồn | ID | Lớp đích trong 11 lớp | Trạng thái |
|---|---:|---|---|
| Car | 2 | Car (0) | Ánh xạ ứng viên; chỉ dùng khi ảnh được ký SAFE |
| Bus | 1 | Bus (1) | Ánh xạ ứng viên; chỉ dùng khi ảnh được ký SAFE |
| Bicycle | 0 | Bicycle (6) hoặc Cyclist (7) | Chưa phân biệt xe đạp riêng với người đi xe đạp |
| Motorbike | 3 | Motorcycle (4) hoặc Motorcyclist (5) | Chưa xác định mask bao gồm xe hay cả người lái |
| Person | 4 | Pedestrian (8) | Không tự ánh xạ người đi xe máy/xe đạp thành người đi bộ; cần duyệt từng đối tượng |
| — | — | Truck (2), Other vehicle (3), Sign (9), Traffic light (10) | Nguồn không có nhãn tương ứng |

Mọi ánh xạ đặc biệt phải được ghi trong `reviewed_instance_mappings`. Chỉ hàng có `qc_status=SAFE`, `reviewer`, `reviewed_at` và ánh xạ từng đối tượng đã duyệt mới được đưa vào bộ kết hợp. Script không đọc hoặc sao chép ảnh từ split test.

## Bộ dữ liệu kết hợp

Đường dẫn: `data/processed/thanhquang_combined_11class/` (được Git ignore). Cấu hình có đủ 11 tên lớp theo thứ tự mục tiêu; manifest, phân phối lớp/nguồn và báo cáo QC đã được tạo.

- Ảnh SAFE: 0; lỗi ánh xạ: 0.
- Cả 11 lớp đều có 0 instance SAFE; trạng thái là `NOT_READY_FOR_TRAINING`.
- Số ảnh Vietnam Traffic test bị loại: 1.133.
- Quyết định QC tổng hợp, gồm cả nguồn Phase 1 gồm 100 ảnh: 11.569 MANUAL_REVIEW, 2.323 EXCLUDE.
- Không có ảnh được sao chép và không có ZIP.

Nguồn Phase 1 được giữ nguyên. Audit lại 100 ảnh cũ bằng checker đã sửa ghi nhận 540 instance; trong 44 ảnh thuộc candidate processed của Phase 1 có 42 MANUAL_REVIEW và 2 ảnh test EXCLUDE. Checker cũ từng báo 28 self-intersection; báo cáo Phase 1 cũ được giữ nguyên, nhưng con số này có false positive do cạnh thẳng hàng và điểm cuối polygon lặp lại. Checker cập nhật loại bỏ hai trường hợp giả này. QC toàn bộ nguồn cũ có 84 MANUAL_REVIEW và 16 EXCLUDE; không hàng nào được ký SAFE.

## Tệp và cách chạy lại

- `scripts/audit_vietnamtraffic.py`: audit toàn bộ nguồn, tạo CSV/JSON/Markdown và contact sheet.
- `scripts/image_decode_hashes.ps1`: giải mã đầy đủ ảnh, lấy kích thước và perceptual hash.
- `scripts/prepare_combined_11class_dataset.py`: QC từng ảnh, kiểm tra ánh xạ và tạo bộ kết hợp; chỉ nhận hàng SAFE đã ký.
- `scripts/prepare_vietnam_seg_review_100.py`: parser hình học Phase 1 đã sửa để không báo nhầm polygon đóng hợp lệ hoặc cạnh thẳng hàng.
- Kiểm thử: `tests/test_prepare_vietnam.py`, `tests/test_prepare_combined_11class_dataset.py`.
- Audit chi tiết: `vietnamtraffic_audit.md/json`; các bảng QC, định dạng, ảnh trùng, mask và thư mục `vietnamtraffic_contact_sheets/` nằm trong `report/individual/`.
- Báo cáo máy đọc: `thanhquang_vietnamtraffic_integration.json`; danh sách nguồn cập nhật: `report/dataset_sources.csv`.

Kiểm thử: lệnh chuẩn `python -m pytest -q tests/test_prepare_vietnam.py tests/test_prepare_combined_11class_dataset.py` gặp lỗi ACL khi pytest tạo thư mục tạm trong Windows user Temp (5 passed, 5 lỗi khởi tạo). Chạy hai module với thư mục tạm trong repo thành công: `python -m pytest -q --basetemp=.pytest-tmp tests/test_prepare_vietnam.py tests/test_prepare_combined_11class_dataset.py` → **10 passed**. Thư mục `.pytest-tmp/` vẫn còn là artifact kiểm thử local và đang hiện untracked trong Git.

## Git và bước tiếp theo

Branch đầu và cuối là `thanhQuang`; không checkout, commit hay push. Dữ liệu nguồn và notebook không bị sửa. Báo cáo Phase 1 được giữ nguyên. Bước tiếp theo là để người rà soát ký SAFE cho từng ảnh train/valid sau khi xác nhận đầy đủ đối tượng thuộc 11 lớp và phân loại đúng người/xe hai bánh; đồng thời cần bổ sung nhãn thật cho 4 lớp không có trong nguồn. Sau đó chạy lại script và chỉ training khi báo cáo xác nhận đủ lớp và split.
