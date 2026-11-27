# Báo cáo QA, tinh chỉnh nhãn và đóng gói DRAFT – Team 45

## Kết quả QA

Đã kiểm tra 600/600 ảnh, 600/600 cặp ảnh–nhãn và 5 ZIP gốc. Mỗi ZIP có đúng 120 ảnh, 120 nhãn; giải nén, đọc ảnh và đối chiếu SHA-256 đều đạt.

QA độc lập phát hiện 27 polygon tự cắt trong bản v1. Đã khôi phục hình học bằng raster hoá/trích contour có kiểm soát cho 27 trường hợp; toàn bộ label v2 hiện không còn polygon lỗi kỹ thuật. Audit trail: `data\review\team45_600_ai\audit_trail_v2.csv`.

## 9 ảnh label rỗng

Đã inference lại riêng 9 ảnh và kiểm tra trực quan contact sheet tại `data/review/team45_600/qa_9_anh_khong_polygon.jpg`. Không tự vẽ polygon mới khi chưa có mask đáng tin cậy.

| Ảnh | Thư mục | Kết quả |
|---|---|---|
| bagac__cc_bagac_f2546b66fa.jpg | nguoi_1 | Có xe ba gác; model bỏ sót. Cần D tạo/duyệt mask Other vehicle. |
| dem__dem_007.jpg | nguoi_2 | Có biển báo; model không phát hiện. Cần D tạo/duyệt mask Sign. |
| mua__cc_mua_a8bb2e5c0b.jpg | nguoi_2 | Không thấy rõ đối tượng mục tiêu; inference lại cũng rỗng. Giữ label rỗng DRAFT. |
| dem__dem_050.jpg | nguoi_3 | Có biển báo; model bỏ sót. Cần D tạo/duyệt mask Sign. |
| dau_keo__container_083.jpg | nguoi_4 | Có đầu kéo/rơ-moóc; cần D tạo hai mask Truck và Other vehicle. |
| dem__dem_095.jpg | nguoi_4 | Có cụm biển báo; model bỏ sót. Cần D tạo/duyệt mask Sign. |
| dem__dem_020.jpg | nguoi_5 | Có cụm biển báo; model bỏ sót. Cần D tạo/duyệt mask Sign. |
| dem__dem_068.jpg | nguoi_5 | Có cụm biển báo; model bỏ sót. Cần D tạo/duyệt mask Sign. |
| xetai__cc_xetai2_767dbed77b.jpg | nguoi_5 | Có xe tải; model bỏ sót. Cần D tạo/duyệt mask Truck. |

## Kiểm tra mapping

- Other vehicle: 0 polygon. Các ảnh ba gác/xích lô/đầu kéo–rơ-moóc vẫn cần D quyết định/mask; không suy diễn class từ tên file.
- Sign: chỉ có 9 polygon; COCO stop sign không đại diện mọi biển báo, do đó giữ mục cần D duyệt.
- Rider: có 506 mask ghép bằng bbox overlap. Đây là heuristic, không phải xác nhận ngữ nghĩa hay human review.

## Đóng gói

Giữ nguyên 5 ZIP gốc. Đã tạo 5 ZIP DRAFT v2 sau khi sửa hình học; không có ZIP nào là FINAL hoặc HUMAN_APPROVED.

| Gói v2 | Ảnh | Nhãn | Trạng thái |
|---|---:|---:|---|
| `nguoi_1_done_DRAFT_v2.zip` | 120 | 120 | DRAFT_CAN_D_DUYET |
| `nguoi_2_done_DRAFT_v2.zip` | 120 | 120 | DRAFT_CAN_D_DUYET |
| `nguoi_3_done_DRAFT_v2.zip` | 120 | 120 | DRAFT_CAN_D_DUYET |
| `nguoi_4_done_DRAFT_v2.zip` | 120 | 120 | DRAFT_CAN_D_DUYET |
| `nguoi_5_done_DRAFT_v2.zip` | 120 | 120 | DRAFT_CAN_D_DUYET |

## Provenance và license

- 600/600 hàng `danh_sach.csv` có nguồn và tác giả/giấy phép.
- Trọng số YOLO11n-seg lấy từ URL chính thức đã ghi trong JSON QA. Theo trang license Ultralytics, model/weights mặc định theo AGPL-3.0; sử dụng dự án đóng hoặc thương mại cần Enterprise License hoặc tuân thủ nghĩa vụ AGPL-3.0.

## Trạng thái kiểm định

- AI-generated: ĐÃ CÓ.
- Programmatic QC: ĐÃ HOÀN THÀNH.
- Semantic visual inspection: mới thực hiện riêng 9 ảnh rỗng, chưa hoàn thành toàn bộ 600 ảnh.
- D approval: CHƯA CÓ.
