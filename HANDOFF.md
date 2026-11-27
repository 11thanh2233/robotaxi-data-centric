# RoboTaxi session handoff

## Start here

Repo: `11thanh2233/robotaxi-data-centric`

Competition constraints:

- Fixed model `yolo26n-seg`.
- Fixed inference/training image size `640`.
- Data improvement only.
- Use `TEAM_ID = 50` for every split and run.
- Reply to team in Vietnamese. Code/docs/commits in English.
- Never edit organiser notebook internals. Only its parameter cell and Step 3
  are allowed, and notebook JSON must not be rewritten.

Read `CLAUDE.md` first. Then run:

```powershell
cd "Your Repo directory"
python -m pytest -q
python -m robotaxi_data.convert_team_pool --source gan_nhan_tong --worker nguoi_1 --report-only
```

## Current state

- Latest pushed work adds a strict team-pool importer, tests, docs and audit.
- Local test result before handoff: `16 passed, 16 warnings`.
- `data/` has 25,394 prepared images and 25,394 labels.
- Existing split: 25,045 train, 349 val.
- Existing val has no instances of classes 2, 3, 6, 7 or 9.
- Local machine has Intel HD Graphics 520, no NVIDIA GPU, PyTorch,
  Ultralytics or ONNX Runtime. Do training/export on Colab, Kaggle or a GPU.
- `gan_nhan_tong/` has 600 images in `nguoi_1` ... `nguoi_5`, 120 each,
  currently with zero YOLO labels.
- Do not add `gan_nhan_tong/` or `111.PNG` to Git.

## Files added or changed

- `src/robotaxi_data/convert_team_pool.py`
  - Audits/imports reviewed pool labels.
  - Accepts adjacent labels, worker `labels/`, or shared `labels/worker/`.
  - Validates labels, finite coordinates, class IDs, images and output names.
  - Writes traceable images/labels, `manifest.csv`, `stats.json`.
  - Supports `--worker nguoi_X`.
- `tests/test_convert_team_pool.py`
  - Synthetic tests for import, metadata, missing labels, worker selection,
    invalid encoding and non-finite coordinates.
- `docs/team_pool.md`
  - Annotation order and importer commands.
- `docs/datasets.md`
  - Dataset mapping and license blockers.
- `runs/2026-11-27_seed50-audit.md`
  - Inventory, class counts, missing validation classes and next steps.
- `README.md`
  - Lists new importer commands.

## Annotation workflow

1. Label one worker folder with CVAT or Label Studio, YOLO Segmentation 1.0.
2. Follow `docs/labeling.md` and `gan_nhan_tong/HUONG_DAN.txt`.
3. Review every `Other vehicle`, `Sign`, `Traffic light` and `dau_keo` image.
4. Audit the worker:

```powershell
python -m robotaxi_data.convert_team_pool `
  --source gan_nhan_tong `
  --worker nguoi_1 `
  --report-only
```

5. Import only after the worker has complete reviewed labels:

```powershell
python -m robotaxi_data.convert_team_pool `
  --source gan_nhan_tong `
  --worker nguoi_1 `
  --out data/processed/team_pool_nguoi_1
python -m robotaxi_data.check_labels data/processed/team_pool_nguoi_1
```

6. Add the imported data to the shared training snapshot only after license
   and label review. Keep source provenance in the generated manifest.

## Label rules

- IDs come only from `src/robotaxi_data/classes.py`.
- One polygon per instance, normalized to `[0, 1]`.
- `Motorcyclist` and `Cyclist` each use one mask covering rider(s) and vehicle.
- `Motorcycle` and `Bicycle` mean no rider.
- `Sign` covers sign face only.
- `Traffic light` covers housing only.
- `dau_keo` instructions say cabin `Truck`, container/trailer `Other vehicle`.
- Confirm official competition guidance for rider handling on ba gác/xích lô.

## License blockers

- `docs/datasets.md` records unresolved terms.
- SafeWalk source URL/license is missing from the prepared manifest.
- COCO image rights are per-image. Do not claim one blanket license.
- Cityscapes terms allow non-commercial use and prohibit redistribution. Resolve
  permission before using it for this competition, or exclude it.
- `gan_nhan_v1`, `gan_nhan_v1b` and `gan_nhan_v1c` rows lack Roboflow project
  URLs. Recover them before final report/submission.

## Training handoff

Use `notebooks/train_and_export.ipynb` only on GPU. Set:

```python
TEAM_ID = 50
DATASET_PATH = "<fixed dataset zip or folder>"
MODEL_SIZE = "n"
EPOCHS = 60
BATCH = 16
TRAIN_IMGSZ = 640
```

Record every run in `runs/` with dataset hash, per-class AP, val mAP and
leaderboard score. Export only through the notebook's fixed ONNX/self-check
path. Never commit weights, ONNX, submission zip, images or raw data.

## Git state and command

Remote is `https://github.com/11thanh2233/robotaxi-data-centric.git`.
Author must be `11thanh2233 <11thanh2233@gmail.com>`.

Before new work:

```powershell
git status --short
git log -3 --oneline --decorate
```