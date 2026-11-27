# Hồ sơ bàn giao D duyệt – Team 45

## Kết luận

Trạng thái bàn giao là **DRAFT_CAN_D_DUYET**. Không có hạng mục nào được gắn `FINAL` hoặc `HUMAN_APPROVED`.

Đã kiểm tra 600/600 ảnh, 600 cặp ảnh–nhãn và 5 ZIP DRAFT v2. Các ZIP v2 có đúng 120 ảnh và 120 nhãn mỗi gói; kiểm tra giải nén, đối chiếu tên ảnh–nhãn, class ID, toạ độ và hình học polygon đều đạt.

## ZIP cần D duyệt

| Thư mục | ZIP v2 | Ảnh | Polygon |
|---|---|---:|---:|
| nguoi_1 | `data/review/team45_600_ai/nguoi_1_done_DRAFT_v2.zip` | 120 | 653 |
| nguoi_2 | `data/review/team45_600_ai/nguoi_2_done_DRAFT_v2.zip` | 120 | 617 |
| nguoi_3 | `data/review/team45_600_ai/nguoi_3_done_DRAFT_v2.zip` | 120 | 658 |
| nguoi_4 | `data/review/team45_600_ai/nguoi_4_done_DRAFT_v2.zip` | 120 | 670 |
| nguoi_5 | `data/review/team45_600_ai/nguoi_5_done_DRAFT_v2.zip` | 120 | 636 |

Giữ nguyên năm ZIP gốc `*_done_DRAFT.zip`; ZIP v2 là bản DRAFT sau khi phục hồi hình học.

## QA và sửa lỗi có bằng chứng

- QA v1 phát hiện 27 polygon tự cắt.
- Đã phục hồi 27 polygon bằng raster hoá/trích contour; v2 không còn polygon lỗi kỹ thuật.
- Audit trail: `data/review/team45_600_ai/audit_trail_v2.csv`.
- Manifest/provenance: `data/review/team45_600/team45_600_manifest.csv`; 600/600 hàng có source và tác giả/giấy phép.
- Danh sách cần xử lý: `data/review/team45_600/needs_review.csv`.

## Các điểm D cần quyết định

1. Chín ảnh label rỗng, trong đó tám ảnh có đối tượng hiển nhiên bị model bỏ sót.
2. Ba gác, xích lô, đầu kéo/rơ-moóc: không tự suy diễn `Other vehicle`.
3. Biển báo và đèn giao thông: COCO stop sign không đại diện mọi `Sign`.
4. 506 mask rider ghép bằng heuristic bbox overlap cần kiểm tra overlay/ngữ nghĩa.
5. Kiểm tra semantic còn lại của toàn bộ 600 ảnh.
6. Xác nhận 27 polygon đã phục hồi hình học.

## Phân biệt trạng thái

- AI prelabel: ĐÃ CÓ.
- Programmatic QC: ĐÃ HOÀN THÀNH.
- Semantic visual inspection: chỉ thực hiện riêng 9 ảnh label rỗng; chưa hoàn thành 600 ảnh.
- D approval: CHƯA CÓ.

## Model và license

Pipeline dùng `YOLO11n-seg COCO`; source trọng số và SHA-256 được ghi trong báo cáo QA. Theo thông tin license chính thức của Ultralytics, weights/model mặc định thuộc AGPL-3.0; cần xác nhận nghĩa vụ AGPL-3.0 hoặc Enterprise License trước khi dùng trong ngữ cảnh đóng/thương mại.
