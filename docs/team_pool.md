# Team annotation pool

`gan_nhan_tong/` is a local, untracked pool of 600 public-source images. It
contains five worker folders (`nguoi_1` ... `nguoi_5`) with 120 images each.
`danh_sach.csv` records the source, license and author information for every
image. `HUONG_DAN.txt` records the annotation priority and the 11-class
conventions.

Use competition seed `50` for every training/validation split. Keep
`yolo26n-seg` and `imgsz=640` fixed. The notebook is organiser-owned; set its
`TEAM_ID` parameter to `50` in Jupyter rather than editing the notebook JSON.

## Current status

- Images: 600.
- YOLO-seg labels: 0.
- Training-ready images: 0.
- Do not add this pool to a training dataset until every image has a reviewed
  label and the metadata has been added to `docs/datasets.md`.

## Annotation order

1. `dem` — night traffic, signs and traffic lights.
2. `mua` — rain and flooding.
3. `bagac` and `xichlo` — `Other vehicle`.
4. `dau_keo` and `xetai` — `Truck` and trailer/container separation.
5. `xedap` — `Bicycle` versus `Cyclist`.
6. `xebuyt` — `Bus`.
7. `nga_tu_*` and `camera_ngay` — dense intersection scenes.

Assign one polygon per instance in YOLO Segmentation 1.0. A ridden
motorcycle or bicycle is one mask containing the rider and vehicle. A sign
mask contains only the sign face. A traffic-light mask contains only the
housing. Review every `Other vehicle`, `Sign`, `Traffic light` and
`dau_keo` image twice.

## Audit and import

The importer accepts labels beside images, under each worker's `labels/`
folder, or under `labels/<worker>/`. It audits and imports all five workers
by default, or only the selected worker when `--worker` is supplied:

```bash
python -m robotaxi_data.convert_team_pool \
    --source gan_nhan_tong \
    --report-only
```

Each worker can audit only their own batch:

```bash
python -m robotaxi_data.convert_team_pool \
    --source gan_nhan_tong \
    --worker nguoi_1 \
    --report-only
```

When the pool is complete and reviewed:

```bash
python -m robotaxi_data.convert_team_pool \
    --source gan_nhan_tong \
    --worker nguoi_1 \
    --out data/processed/team_pool
python -m robotaxi_data.check_labels data/processed/team_pool
```

The importer refuses missing labels, invalid polygons, invalid class ids,
non-finite coordinates and corrupt images. It writes traceable filenames,
`manifest.csv`, and `stats.json`; it never modifies the source pool.