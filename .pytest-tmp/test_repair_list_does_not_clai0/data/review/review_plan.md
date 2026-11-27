# Phase 3 — Human-in-the-loop review queue

- Số ảnh đã chọn: **3** (tối đa 500; không vượt 500).
- Số batch: **1**, tối đa 50 ảnh/batch.
- Chỉ lấy `train`/`valid`; không có ảnh test trong queue hoặc thư mục assets.
- Trạng thái ban đầu của mọi ảnh: **MANUAL_REVIEW**; không ảnh nào được tự động SAFE.
- Exact SHA-256 duplicates được gộp trước sampling; near-duplicates chỉ gắn cảnh báo.

## Nguồn và split

| Nguồn / split | Ảnh trong queue |
|---|---:|
| Vietnam Seg Review 100 / train | 1 |
| Vietnam Traffic 5Classes v1 / train | 1 |
| Vietnam Traffic 5Classes v1 / valid | 1 |

## Phân bố lớp nguồn (số instance, chưa phải mapping sang class thi)

| Lớp nguồn | Instance |
|---|---:|
| Car | 1 |
| Motorbike | 1 |
| Person | 1 |
| car | 1 |

## Cảnh khó và lý do ưu tiên

Sampling ưu tiên lớp đa dạng/hiếm, nhiều lớp cùng ảnh, Motorbike+Person, Bicycle+Person, cảnh đông (≥20 instance), annotation có cờ có thể sửa, nguồn và split cân bằng. Khác biệt góc nhìn/ánh sáng phải được người duyệt xác nhận trực tiếp trong giao diện; sampling không tự suy diễn điều kiện ánh sáng.

| Cờ cảnh | Số ảnh |
|---|---:|
| `motorbike_with_person` | 1 |
| `multiple_classes` | 1 |
| `potentially_repairable_annotation_issue` | 1 |
| `source_difficulty_hard` | 1 |

## Vấn đề annotation trong queue

| Cờ / vấn đề | Số ảnh hoặc instance được gắn cờ |
|---|---:|
| `detection_box_not_polygon` | 1 |
| `exact_duplicate_label_disagreement_check` | 1 |
| `human_check_class_mapping` | 3 |
| `human_check_missing_or_incomplete_masks` | 3 |
| `image_dimensions_unreadable` | 3 |
| `unresolved_instance_class_mapping` | 2 |

## Duplicate và class mapping

- Exact duplicate groups đã gộp: 1; ảnh exact trùng bị bỏ trước sampling: 1.
- Near-duplicate pair có ít nhất một đầu mút train/valid: 0; giữ lại và xem cảnh báo trong UI.
- Giữ nguyên class ID/tên nguồn. Bảng 11 class đích hiển thị đúng ID 0–10; không tự map, ghép polygon, hoặc coi Person mặc định là Pedestrian.
- Motorcycle/Motorcyclist và Bicycle/Cyclist phải được quyết định theo quy tắc mask của cuộc thi; nếu thiếu căn cứ, để trống mapping và giữ MANUAL_REVIEW.
- Cờ `human_check_missing_or_incomplete_masks` là lời nhắc kiểm tra bằng mắt, không phải kết luận máy đã phát hiện thiếu mask. Không thể suy ra đầy đủ nhãn chỉ từ file polygon.
- Polygon lỗi, bbox thay polygon, mask nhỏ và hình học bất thường được liệt kê ở `repair_candidates.csv`. Không sửa raw, không sinh mask giả.

## Hướng dẫn người kiểm duyệt

1. Mở `tools/human_review/index.html`, chọn batch; kiểm tra ảnh gốc và overlay. Phóng to để soát vật thể nhỏ/che khuất.
2. Soát toàn ảnh để tìm Car, Bus, Bicycle, Motorbike, Person và các đối tượng chưa được annotate; đây là đánh giá completeness của con người.
3. Đối chiếu từng polygon với vật thể; chú ý bbox, tự giao nhau, mask suy biến/nhỏ/thiếu một phần. Ghi vấn đề và không sửa raw dataset.
4. Xác nhận mapping từng instance vào đúng 11 class ID; người đi xe không tự tách/gộp với xe, Person không tự đổi thành Pedestrian.
5. Chọn MANUAL_REVIEW khi còn bất kỳ điểm chưa chắc chắn; chọn EXCLUDE nếu ảnh/nhãn không thể dùng và ghi lý do cụ thể.
6. Lưu thường xuyên. Trạng thái được lưu trong localStorage của trình duyệt; dùng Export JSON để sao lưu/chuyển máy và Import JSON để tiếp tục.

### Điều kiện ghi SAFE

SAFE chỉ do reviewer chủ động chọn sau khi đã kiểm tra tính đầy đủ của ảnh, chất lượng tất cả polygon, và mapping class từng instance; nhập tên reviewer, ghi lý do/bằng chứng ngắn, tick đủ ba xác nhận và chọn mapping cho mọi instance. Cần xác nhận không còn lỗi mask chưa xử lý; nếu thiếu căn cứ hoặc có lỗi chưa giải quyết thì để MANUAL_REVIEW. SAFE trong công cụ này là xác nhận con người, không phải kết quả tự động hay chỉnh sửa nhãn.

## Danh sách ảnh cần duyệt

| Batch | Ảnh | Nguồn | Split | Lớp nguồn | Cờ chính | Exact duplicate group |
|---|---|---|---|---|---|---|
| BATCH-01 | `biker.jpg` | Vietnam Traffic 5Classes v1 | valid | Motorbike:1, Person:1 | human_check_class_mapping, human_check_missing_or_incomplete_masks, image_dimensions_unreadable, unresolved_instance_class_mapping | — |
| BATCH-01 | `car.jpg` | Vietnam Traffic 5Classes v1 | train | Car:1 | detection_box_not_polygon, human_check_class_mapping, human_check_missing_or_incomplete_masks, image_dimensions_unreadable | — |
| BATCH-01 | `old.jpg` | Vietnam Seg Review 100 | train | car:1 | exact_duplicate_label_disagreement_check, human_check_class_mapping, human_check_missing_or_incomplete_masks, image_dimensions_unreadable, unresolved_instance_class_mapping | d0afe3b2dcd54ebe |
