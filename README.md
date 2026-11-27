# RoboTaxi Data Centric: dữ liệu của đội

Repo chung của đội cho **AIInAction RoboTaxi Data Centric Competition**: instance segmentation 11 lớp giao thông Việt Nam,
điểm = 100 × mask mAP@[.5:.95]. Mô hình cố định `yolo26n-seg`, `imgsz=640`: đội chỉ cải thiện **dữ liệu**.

## Luồng làm việc

```
data/raw/<nguồn>         (tải về, chỉ đọc)
   │  python -m robotaxi_data.convert_<nguồn>
   ▼
data/processed/<nguồn>   (YOLO-seg, 11 lớp, đã gộp người + xe)
   │  python -m robotaxi_data.check_labels
   ▼
zip images/ + labels/  ──► notebooks/train_and_export.ipynb (Colab/Kaggle/GPU)
                               ├─ best.pt
                               ├─ submission.zip (best.onnx)  ──► nộp website (20 lượt)
                               └─ run_report.json             ──► commit vào runs/
```

## Cài đặt

```bash
git clone https://github.com/11thanh2233/robotaxi-data-centric.git
cd robotaxi-data-centric
pip install -e ".[dev]"
python -m pytest -q
```

## Công cụ có sẵn

| Lệnh | Việc làm |
|---|---|
| `python -m robotaxi_data.convert_coco --ann ... --images ... --out data/processed/coco` | COCO sang 11 lớp, gộp người lái + xe thành `Motorcyclist`/`Cyclist`, bỏ ảnh có vùng `iscrowd` |
| `python -m robotaxi_data.check_labels <thư mục>` | kiểm tra nhãn, đếm theo lớp, đếm mask < 64 px |
| `python -m robotaxi_data.convert_team_pool --source gan_nhan_tong --report-only` | audit pool 600 ảnh, không ghi dữ liệu |
| `python -m robotaxi_data.convert_team_pool --source gan_nhan_tong --worker nguoi_1 --report-only` | audit riêng một batch 120 ảnh |
| `python -m robotaxi_data.convert_team_pool --source gan_nhan_tong --out data/processed/team_pool` | nhập pool đã gán nhãn, giữ provenance trong `manifest.csv` |

## Local review automation

Run `python scripts/automate_team_pool.py prepare` on the machine containing the existing DRAFT data. See [automation workflow](docs/team_pool_automation.md) for worker selection, review, packaging and status. No images or unapproved labels are committed.

## Thư mục

| Đường dẫn | Nội dung | Commit? |
|---|---|---|
| `src/robotaxi_data/` | mã chuyển đổi, kiểm tra nhãn | có |
| `tests/` | pytest | có |
| `notebooks/train_and_export.ipynb` | notebook của BTC, **chỉ sửa ô tham số và Bước 3** | có |
| `docs/datasets.md` | bảng mọi public dataset đã dùng (bắt buộc cho báo cáo) | có |
| `docs/labeling.md` | quy ước gán nhãn của đội | có |
| `data/sample/` | 10 ảnh mẫu của BTC (ảnh vẽ, chỉ minh họa định dạng) | có |
| `data/raw/`, `data/processed/`, `data/val_golden/` | dữ liệu thật | **không**: lưu trên Drive chung |
| `runs/` | `run_report.json` từng lần chạy + ghi chú điểm | có (chỉ json/md) |

## Quy tắc nhóm

- Mọi thay đổi qua PR vào `main`. CI chạy `pytest`.
- Cả đội dùng **cùng `TEAM_ID`** trong notebook để chia train/val giống nhau.
- Mỗi lần nộp: ghi `runs/<ngày>_<tên>.md` gồm dữ liệu đã dùng, điểm val, điểm leaderboard.
- Dùng Claude Code trong repo này: `CLAUDE.md` nêu stack, quy ước và các file không được sửa.
