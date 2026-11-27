# Hướng dẫn D duyệt Team 45

Mở từng ZIP `*_done_DRAFT_v2.zip` tại `data/review/team45_600_ai/`. Mỗi ZIP có cấu trúc `images/` và `labels/`; không thay đổi raw images.

## Thứ tự ưu tiên

1. Chín ảnh label rỗng được ghi đầu tiên trong `data/review/team45_600/needs_review.csv`.
2. `bagac`, `xichlo`, `dau_keo`: duyệt `Other vehicle`, quy tắc người lái và tách cabin/rơ-moóc.
3. Duyệt `Sign` và `Traffic light`; biển chỉ bao mặt biển, đèn bao hộp đèn.
4. Duyệt 506 mask `Motorcyclist`/`Cyclist` đã ghép theo heuristic bbox overlap.
5. Duyệt semantic các mask/class còn lại.
6. Đối chiếu 27 bản sửa hình học tại `data/review/team45_600_ai/audit_trail_v2.csv`.

## Quy tắc class

- Xe máy/xe đạp có người lái: một mask gộp `Motorcyclist`/`Cyclist` khi bằng chứng hình ảnh rõ.
- Xe không người: `Motorcycle`/`Bicycle`; người đứng cạnh là `Pedestrian`.
- Cabin đầu kéo là `Truck`; rơ-moóc/container là `Other vehicle`, hai mask riêng.
- Ba gác/xích lô là `Other vehicle`; cách xử lý người lái cần quyết định D nhất quán.
- Xe 9–15 chỗ là `Car`; từ 16 chỗ là `Bus`.

Không đổi trạng thái thành `FINAL` hoặc `HUMAN_APPROVED` cho đến khi D phê duyệt.
