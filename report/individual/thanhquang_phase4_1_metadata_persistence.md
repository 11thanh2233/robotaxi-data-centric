# Phase 4.1 – Human Review metadata persistence

Ngày: 2026-11-27 (Asia/Saigon)  
Branch: `thanhQuang`

## Audit và nguyên nhân

Giao diện Phase 3 giữ trạng thái trong localStorage schema version 1 và chỉ đặt `reviewed_at` khi bấm nút trạng thái. Export chỉ serialize trạng thái hiện tại; export không tự tạo dấu thời gian. Export cũ có 500 item, nhưng cả 500 vẫn là `MANUAL_REVIEW`, không có reviewer hoặc `reviewed_at`, phù hợp với việc chưa có thao tác xác nhận trạng thái.

Các điểm còn thiếu trong luồng cũ: reviewer không bắt buộc với MANUAL_REVIEW/EXCLUDE; reviewer không được mang sang ảnh kế tiếp; thao tác import gọi lại hàm chuyển ảnh có thể ghi đè record vừa import bằng form cũ; SAFE chỉ kiểm tra mapping có ID khác null mà chưa kiểm tra ID/name khớp và ID nằm trong 11 lớp.

## Thay đổi

- `tools/human_review/review_state.js`: helper dùng chung cho localStorage, import/export schema v1, trạng thái, timestamp UTC, mapping và SAFE gate.
- `tools/human_review/index.html`: reviewer bắt buộc trước mọi status action; reviewer identity được giữ khi chuyển ảnh và reload; thêm lưu nháp không timestamp; import không ghi đè dữ liệu vừa nhập; export tên duy nhất và giữ status, reviewer, timestamp, notes, checks, issue flags, mappings.
- `data/review/README.md`: hướng dẫn mở offline và pilot 5 ảnh.
- `tests/test_human_review_state.cjs`, `tests/test_aggregate_human_reviews.py`: kiểm tra persistence, import/export, reviewer và UTC timestamp.
- `scripts/aggregate_human_reviews.py`: chỉ tính đã review khi có reviewer và timestamp ISO 8601 UTC; nhận thêm metadata issue flags.

> Chuyển các trạng thái chỉ được ghi `reviewed_at` sau khi reviewer bấm một trong ba nút trạng thái. Mở ảnh, đổi ảnh/batch, reload, lưu nháp và export không tạo timestamp. Schema export vẫn là version 1.

## Export cũ và trạng thái pilot

Export cũ được giữ nguyên tại `data/review/archive/pre_phase4_1/review_thanhquang_batch01.json`. Thư mục `data/review/exports/` hiện không chứa export JSON, vì vậy aggregator chờ export pilot mới và báo lỗi rõ ràng nếu chạy trước khi có file.

Chưa có người dùng thao tác review trong giao diện sau khi sửa. Vì vậy chưa thể xác nhận hoàn tất persistence end-to-end hoặc kết quả pilot; không có review/metadata nào được tạo giả. Các báo cáo aggregation hiện có là snapshot trước khi archive export cũ.

## Kiểm tra đã chạy

- `python -m py_compile scripts/aggregate_human_reviews.py`: đạt.
- `python scripts/aggregate_human_reviews.py --help`: đạt.
- `python -m pytest tests/test_aggregate_human_reviews.py -q --basetemp=.pytest-tmp`: 17 passed.
- `python -m pytest tests/test_build_human_review_queue.py tests/test_aggregate_human_reviews.py -q --basetemp=.pytest-tmp`: 24 passed.
- `node --check tools/human_review/review_state.js` và `node --test tests/test_human_review_state.cjs`: 6 passed.
- JavaScript inline trong trang qua `node --check`: đạt.
- Static server localhost trả HTTP 200 cho `index.html`, `review_state.js` và `review_queue.js`. Môi trường CUA không có browser tab khả dụng để kiểm tra thao tác trực quan; cần người dùng mở và làm pilot.

## Pilot 5 ảnh

1. Chạy server offline từ repo: `python -m http.server 8765 --directory 'D:\hackathon\robotaxi-data-centric'`.
2. Mở `http://127.0.0.1:8765/tools/human_review/index.html`.
3. Nhập tên reviewer thật. Chọn đúng 5 ảnh để review; ảnh chỉ mở hoặc chuyển qua vẫn chưa được tính reviewed.
4. Với từng ảnh, kiểm tra ảnh/mask, cờ lỗi và mọi instance; ghi notes, tick các kiểm tra đã làm, rồi chọn MANUAL_REVIEW, SAFE hoặc EXCLUDE. Chọn status sẽ lưu timestamp UTC. SAFE chỉ được phép nếu mọi check và mapping hợp lệ.
5. Export JSON. Tên file có timestamp để tránh ghi đè. Đặt file mới vào `data/review/exports/`.
6. Xác nhận 5 record đã thao tác có reviewer, `reviewed_at` UTC, status và mapping; record còn lại giữ `reviewed_at` rỗng. Chạy aggregator theo README để xác nhận nó nhận export mới.

Chỉ sau pilot do người dùng thực hiện mới có thể xác nhận chính thức metadata persistence end-to-end.
