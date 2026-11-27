# Báo cáo AI annotation và xuất YOLO Seg – Team 45

## Kết quả

Đã xử lý AI prelabel **600/600 ảnh**. Có 3234 polygon trên 591 ảnh; 9 ảnh chưa có polygon do model không phát hiện instance ở ngưỡng đã cấu hình.

Tất cả nhãn và ZIP có trạng thái **DRAFT_CAN_D_DUYET**. Chưa có visual review ngữ nghĩa hoặc D phê duyệt; không gói nào là FINAL hay HUMAN_APPROVED.

## Model và thực thi

- Model: YOLO11n-seg COCO (COCO), SHA256 trọng số: `55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152`; kích thước 6182636 byte.
- Nguồn tải chính thức: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.pt. Trạng thái giấy phép trọng số: CHUA_XAC_MINH_RIENG_CHO_TRONG_SO; khong tu suy dien giay phep.
- Thiết lập: imgsz=480, confidence=0.25, CPU (PyTorch CUDA khong kha_dung).
- Pipeline: detector/instance-segmentation cục bộ → polygon contour → kiểm tra hình học → DRAFT ZIP.

## Phân bố polygon theo 11 lớp

| Lớp | Polygon |
|---|---:|
| Car | 813 |
| Bus | 43 |
| Truck | 171 |
| Other vehicle | 0 |
| Motorcycle | 490 |
| Motorcyclist | 408 |
| Bicycle | 48 |
| Cyclist | 98 |
| Pedestrian | 1042 |
| Sign | 9 |
| Traffic light | 112 |

## Kiểm tra theo thư mục

| Thư mục | Ảnh | Polygon | Nhãn hợp lệ | ZIP | Trạng thái |
|---|---:|---:|---:|---|---|
| nguoi_1 | 120 | 653 | 120 | DAT | DRAFT_CAN_D_DUYET |
| nguoi_2 | 120 | 617 | 120 | DAT | DRAFT_CAN_D_DUYET |
| nguoi_3 | 120 | 658 | 120 | DAT | DRAFT_CAN_D_DUYET |
| nguoi_4 | 120 | 670 | 120 | DAT | DRAFT_CAN_D_DUYET |
| nguoi_5 | 120 | 636 | 120 | DAT | DRAFT_CAN_D_DUYET |

## Provenance và license

Manifest gồm 600 hàng, có source và thông tin tác giả/giấy phép cho từng ảnh: `data/review/team45_600/team45_600_manifest.csv`.

## Hạn chế và mục cần D duyệt

- Model COCO khong phu day du taxonomy 11 lop; khong tu suy dien Other vehicle hoac bien bao khac stop sign.
- Chua co visual review/human approval; tat ca nhan la DRAFT.
- Chi gop nguoi-lai voi xe may/xe dap khi bounding box chong lap toi thieu 12% dien tich nguoi; cac truong hop khac can D kiem tra.
- Quy uoc nguoi lai ba gac/xich lo can D xac nhan.

Chi tiết từng ảnh cần kiểm tra nằm tại `data/review/team45_600/needs_review.csv`. Các ZIP DRAFT nằm tại `data/review/team45_600_ai/`.
