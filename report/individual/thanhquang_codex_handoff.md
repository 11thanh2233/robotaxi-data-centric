# Bàn giao pipeline dữ liệu RoboTaxi

Ngày thực hiện: 2026-11-27 (Asia/Saigon)  
Repository: `D:\hackathon\robotaxi-data-centric` · branch `thanhQuang` · remote `origin`

## 1. Tóm tắt

Đã audit dataset 100 ảnh, tạo script chuyển đổi tái sử dụng, xuất bộ dữ liệu an toàn có điều kiện, contact sheet polygon, báo cáo chất lượng, danh sách manual review, bảng nguồn public và unit tests riêng cho script mới. Raw dataset không bị sửa. Notebook cuộc thi không bị chỉnh.

Trạng thái dự án: **chưa sẵn sàng training/submission**. Notebook đang để `TEAM_ID = -1`, chỉ định chưa có seed đội. Bộ nguồn chỉ có 4/11 class. Motorcycle chưa được duyệt; 28 dòng polygon có self-intersection; bộ dữ liệu an toàn sau khi loại toàn bộ ảnh có đối tượng chưa duyệt/lỗi chỉ còn 44 ảnh và 138 mask (Car 75, Bus 9, Truck 54). Bus không đạt ngưỡng split tối thiểu của notebook. Không tạo ZIP dataset hay submission giả.

## 2. Git repository

- Branch đầu/cuối: `thanhQuang`.
- Remote: `https://github.com/11thanh2233/robotaxi-data-centric.git`.
- Git status ban đầu sạch (`## thanhQuang`); cuối có các file mới dưới `report/`, `scripts/` và `tests/test_prepare_vietnam.py`. Output ở `data/processed/` bị `.gitignore` bỏ qua theo chủ ý.
- Không checkout branch khác, commit hay push.
- `.gitignore` bỏ qua dữ liệu dưới `data/*` (ngoại lệ `data/sample/`), weights, ONNX, submission ZIP và một số training artifacts.

## 3. Audit dataset nguồn

Nguồn: `D:\yolo11-main\yolo11-main\datasets\vietnam-seg-review-100`.

| Hạng mục | Kết quả |
|---|---:|
| Ảnh / nhãn / cặp khớp | 100 / 100 / 100 |
| Polygon | 540 |
| Class nguồn | car 179; truck 110; bus 26; motorcycle 225 |
| Tọa độ ngoài [0,1], mask suy biến hoặc ảnh hỏng | 0 phát hiện |
| Polygon có self-intersection | 28 dòng (xem CSV) |
| Mask <64 px ở scale 640 | 25 |
| Duplicate chính xác theo SHA-256 | 0 nhóm |
| Near-duplicate / leakage | Chưa tính perceptual hash. Chưa tạo train/val split đội vì TEAM_ID chưa có. Manifest nguồn có train 74, valid 20, test 6; đây không phải split của notebook đội. |

`class_images` là ảnh nguồn có từng lớp: car 70, truck 59, bus 19, motorcycle 51. Dataset là bản chọn có chủ đích; README nguồn nói chọn trực quan 70 dễ, 20 vừa, 10 khó và chưa xác minh độc lập với dữ liệu fine-tune.

## 4. Ánh xạ class

| Source ID/class | Target ID/class | Quyết định |
|---|---|---|
| 0 car | 0 Car | Map trực tiếp nếu polygon hợp lệ |
| 1 truck | 2 Truck | Map ID theo bảng thi. README nguồn ghi có 9 pickup đổi từ car sang truck nhưng tệp được dẫn `pickup_relabel.csv` không có trong snapshot; cần rà quy tắc truck/pickup/Other vehicle theo hướng dẫn BTC trước khi chốt |
| 2 bus | 1 Bus | Map trực tiếp nếu polygon hợp lệ |
| 3 motorcycle | Chưa gán | 225 instance vào manual review. Không thể biết chỉ từ nhãn nguồn mask là xe không người (4) hay mask đã gộp người + xe (5) |
| Other vehicle, Bicycle, Cyclist, Pedestrian, Sign, Traffic light | Không có source class | Không sinh nhãn giả |

## 5. Xử lý dữ liệu

- Script: `scripts/prepare_vietnam_seg_review_100.py`.
- Input: dataset nguồn nêu trên; output: `data/processed/thanhquang_vietnam100/` (được Git ignore).
- Script giữ nguyên chuỗi tọa độ gốc, chỉ đổi class ID cho ba lớp có mapping rõ ràng. Không ghi vào raw.
- 225 motorcycle được ghi `PENDING_HUMAN_REVIEW` trong `report/individual/vietnam100_manual_review.csv`.
- Để tránh ảnh chứa object chưa gán nhãn bị coi là background, script loại cả ảnh có motorcycle hoặc polygon lỗi khỏi bộ train. Kết quả: 44 cặp ảnh/label, 138 instance: Car 75, Bus 9, Truck 54. 56 ảnh bị giữ ngoài training để duyệt/sửa.
- Không tạo ZIP dữ liệu: chỉ 3 target class có dữ liệu, Bus có 9 instance và chưa có split theo TEAM_ID.
- `data.yaml` giữ đúng thứ tự 11 class theo notebook; contact sheet có overlay 100 ảnh và SVG phân bố class.

## 6. Nguồn dataset public

`report/dataset_sources.csv` ghi nguồn, license, tổng ảnh, số ảnh dùng (đều 0), annotation, mapping và trạng thái tải. Vietnam Traffic 5Classes v1 được xác nhận trên Roboflow: 13,792 ảnh, task instance segmentation, license CC BY 4.0, split 10,094/2,565/1,133. Chưa tải vì export không được lấy qua endpoint API không xác thực; API key không được yêu cầu hay ghi log. BDD100K instance subset, COCO Instances và Mapillary Vistas được đánh giá sơ bộ; chưa dùng do license/schema/domain hoặc chính sách gộp người đi xe cần kiểm tra trước. Mapillary semantic regions không được biến thành instance.

## 7. Chất lượng dữ liệu

- Thiếu class: 8/11 lớp thi không hiện diện; Motorcycle đang chờ duyệt.
- Mất cân bằng trên dữ liệu sạch: Truck 54, Car 75, Bus 9; các lớp còn lại 0. Chưa nên train.
- Duplicate chính xác: không tìm thấy. Near-duplicate chưa kiểm tra; notebook sẽ kiểm tra duplicate/leakage sau khi có split hợp lệ.
- Mask nhỏ hơn ngưỡng scorer 64 px: 25 source instances. Vẫn lưu trong báo cáo; chưa tự xóa hay sửa raw.
- Polygon: 28 self-intersection; danh sách và image/line ở `vietnam100_polygon_issues.csv`. Ảnh có lỗi bị loại toàn bộ khỏi training chờ sửa.
- Truck vs Other vehicle và motorcycle vs motorcyclist cần người rà soát. Không có căn cứ để tự sửa class hay ghép mask.
- Contact sheet: `data/processed/thanhquang_vietnam100/polygon_contact_sheet.html`; SVG phân bố nguồn: `report/individual/vietnam100_source_distribution.svg`. Không mở được contact sheet trong trình duyệt tự động (`iab` không khả dụng), nên chưa xác nhận trực quan các đường polygon từng ảnh.

## 8. Training

- Notebook chuẩn đã audit: 22 cells, các bước TEAM_ID, cài môi trường, nạp/kiểm tra dữ liệu, split theo seed, quality report, training, export, self-check, validation và `run_report.json` đều hiện diện. Không thay đổi notebook.
- TEAM_ID: chưa điền (`-1`); dataset path chuẩn chưa đặt trong notebook.
- Máy có NVIDIA GeForce RTX 3050 4 GB; môi trường hiện Python 3.11.9, trong khi notebook yêu cầu Python 3.12.16. Ultralytics chưa cài. Việc cài dependencies bị chặn bởi network sandbox (`WinError 10013`).
- Không training, không có checkpoint, thời lượng hay mAP để báo cáo.

## 9. ONNX và submission

Chưa có checkpoint, ONNX, self-check, validation score hoặc `submission.zip`. Không có submission nào được gửi. Cấu hình export được notebook giữ nguyên: FP32, 640, opset 17, batch 1, dynamic false, simplify true, không NMS.

## 10. Tests

- `python -m pytest -q tests/test_prepare_vietnam.py` → **6 passed**.
- `python -m pytest -q` → không collect được ba test suite cũ vì thiếu NumPy/Pillow (`ModuleNotFoundError`); package install không được phép truy cập mạng từ môi trường hiện tại.
- Không sửa test hiện có để che lỗi môi trường.

## 11. Việc tiếp theo

1. Người dùng xác nhận TEAM_ID từ ban tổ chức và cung cấp đường dẫn dataset đã duyệt.
2. Người gán nhãn duyệt 225 motorcycle trong `vietnam100_manual_review.csv`; kiểm tra/sửa 28 dòng self-intersection và rà Truck/pickup/Other vehicle dựa trên hướng dẫn chính thức.
3. Bổ sung 8 class thiếu bằng instance segmentation được cấp phép; ưu tiên Vietnam Traffic 13,792. Vào trang dataset Roboflow, đăng nhập, mở version v1 (13,792 images), chọn Download Dataset → YOLO segmentation, rồi giải nén vào `data/raw/` (không commit). Trước khi dùng, lưu license/attribution và kiểm tra polygon/ID/class map; không chia sẻ API key trong chat hay log. Chỉ map các mask đã xác minh.
4. Dùng Python/Ultralytics đúng phiên bản notebook trên môi trường GPU được hỗ trợ. Giữ nguyên split seed TEAM_ID.
5. Sau khi data quality qua kiểm tra và đủ class/instance mỗi split, chạy notebook từ đầu; lưu `run_report.json`, xem validation và export/self-check trước khi tự nộp.

Lệnh tái tạo audit và bộ an toàn (PowerShell, từ repo):

```powershell
python scripts/prepare_vietnam_seg_review_100.py `
  --source 'D:\yolo11-main\yolo11-main\datasets\vietnam-seg-review-100' `
  --out data/processed/thanhquang_vietnam100 `
  --report-dir report/individual
```

Lệnh tiếp tục sau khi environment và dataset được chuẩn bị: mở `notebooks/train_and_export.ipynb`, điền `TEAM_ID` và `DATASET_PATH` theo ban tổ chức, rồi chạy lần lượt các cell. Không dùng giá trị giả để vượt qua cell kiểm tra.

## 12. File inventory

- `scripts/prepare_vietnam_seg_review_100.py`
- `tests/test_prepare_vietnam.py`
- `report/dataset_sources.csv`
- `report/individual/thanhquang_codex_handoff.md`
- `report/individual/thanhquang_codex_handoff.json`
- `report/individual/vietnam100_audit.json`
- `report/individual/vietnam100_manual_review.csv`
- `report/individual/vietnam100_polygon_issues.csv`
- `report/individual/vietnam100_small_masks.csv`
- `report/individual/vietnam100_source_distribution.svg`
- `data/processed/thanhquang_vietnam100/data.yaml`, `manifest.json`, `class_distribution.svg`, `polygon_contact_sheet.html`, 44 ảnh và 44 label (Git ignored).
- Không tạo `submission.zip` hay dataset ZIP.
