# CLAUDE.md

Team repo for the **AIInAction RoboTaxi Data Centric Competition**: instance segmentation of Vietnamese traffic,
11 classes, score = 100 × mask mAP@[.5:.95] on a hidden test set. The model is FIXED (`yolo26n-seg`, `imgsz=640`).
We compete on **data only**: collecting, converting, labeling and cleaning. Do not propose model or architecture changes.

Reply to the team in Vietnamese. Code, comments, docstrings and commit messages are in English.

## Stack (do not substitute)

| Layer | What we use | Not this |
|---|---|---|
| Language | Python 3.12 (notebook expects 3.12.16; local tools work on 3.10+) | — |
| Training + export | Ultralytics `8.4.214`, run ONLY inside `notebooks/train_and_export.ipynb` (Colab / Kaggle / GPU box) | mmdet, detectron2, torchvision models, other YOLO versions |
| Export pins | `onnx==1.23.2`, `onnxslim==0.1.99`, `onnxruntime==1.32.0`, opset 17 (installed by the notebook) | other versions: they change the ONNX graph and the grader rejects it |
| Data tools | `src/robotaxi_data/`: numpy, opencv-python-headless, pillow, pycocotools, pyyaml | shapely, scikit-image, supervision, fiftyone (not installed; ask first) |
| Tests | pytest (`python -m pytest -q`) | unittest-style classes |
| Labeling | CVAT or Label Studio + SAM, export "YOLO Segmentation 1.0" | box-only formats |

Imports that exist in this repo: `robotaxi_data.classes`, `robotaxi_data.yolo_seg`, `robotaxi_data.merge_riders`,
`robotaxi_data.convert_coco`, `robotaxi_data.check_labels`. Nothing else. Check `src/` before importing a helper.
`ultralytics` is NOT a dependency of `src/`: never import it there.

## Setup and commands

```bash
pip install -e ".[dev]"
python -m pytest -q                                   # must pass before every push
python -m robotaxi_data.check_labels data/sample      # validate any images/ + labels/ folder
python -m robotaxi_data.convert_coco --ann instances_train2017.json --images train2017/ --out data/processed/coco --limit 5000
```

## Competition rules that shape the code

- Class ids come ONLY from `src/robotaxi_data/classes.py` (`CLASSES`, `CLASS_ID`). Never hard-code an id, never renumber.
- Label format: `<class_id> x1 y1 x2 y2 ...`, normalised to [0, 1], **one instance per line, one polygon per instance**
  (no holes, no multi-part; join parts with `yolo_seg.join_polygons`). Box labels (5 columns) are invalid.
- **Motorcyclist (5) / Cyclist (7) = ONE mask covering the rider(s) + the vehicle.** Motorcycle (4) / Bicycle (6) =
  no rider. Public datasets label person and vehicle separately: always pass them through `merge_riders.merge_riders`.
- Sign (9) = sign face only, no pole. Traffic light (10) = housing only. Full guide: `docs/labeling.md`.
- The scorer ignores GT masks < 64 px area at 640 scale (`MIN_GT_AREA_PX`). Do not spend effort on tiny objects, but
  never leave a medium/large object unlabeled: the model's correct prediction then counts as a false positive.
- mAP is averaged equally over classes: rare classes (Bicycle, Other vehicle, Bus, Traffic light) matter as much as Motorcyclist.
- IoU thresholds go to 0.95, so mask edges matter. Rasterize with pycocotools (`yolo_seg.rasterize`), never
  `cv2.fillPoly`. Mask to polygon only via `yolo_seg.mask_to_polygon` (pixel-edge exact). Keep `epsilon_px` ≤ 0.5.
- Every public dataset used MUST get a row in `docs/datasets.md` (name, URL, license, images used, class mapping).
  The report requires it. A converter without its row is not done.

## Conventions

- New source = new module `src/robotaxi_data/convert_<source>.py` with a `main(argv)` CLI, plus a test in `tests/`
  that uses a tiny synthetic fixture (no downloads in tests).
- Converted output goes to `data/processed/<source>/{images,labels}/`. File names: `<source>__<original_id>.<ext>`
  so every image stays traceable.
- Our own validation set lives in `data/val_golden/` (real Vietnamese street images only, never public data).
- Scripts are deterministic: sort inputs, seed any sampling with the team `TEAM_ID`.
- Small focused functions, type hints, docstrings that state the convention they enforce. No notebooks in `src/`.
- Branches: `data/<topic>`, `tool/<topic>`, `fix/<topic>`. PR into `main`; CI runs pytest.
- Commits: Conventional Commits (`feat: add IDD converter`, `fix: rider merge for side-saddle passengers`).

## Off-limits files and folders

Do not edit, regenerate, reformat or "clean up" these. If a change seems needed, stop and ask.

- `notebooks/train_and_export.ipynb`: organisers' notebook (generated, version `3.0.0+7880385f`). Its constants cell,
  library cells 1/4 to 4/4, the embedded `SELFCHECK_BUNDLE`, and Step 4 (export + `submission.zip`) must stay byte-identical.
  The ONLY cells the team may change: the parameters cell (`TEAM_ID`, `DATASET_PATH`, `EPOCHS`, ...) and Step 3 (`TRAIN_ARGS`).
  Never edit it via JSON rewriting tools; a teammate does it in Jupyter/Colab.
- `data/sample/`: organisers' synthetic example (format reference, not training data). Tests depend on it.
- `data/val_golden/labels/`: human-reviewed validation labels. Only change them through a reviewed PR.
- `data/raw/`: downloaded datasets, read-only. Never write into it.
- Export settings: never pass `nms=`, `half=`, `dynamic=True`, or a different `imgsz`/`opset` to `YOLO.export`.
- `.env`, any token or credential file: never read, print or commit.
- Large binaries (`*.pt`, `*.onnx`, `submission.zip`, image folders other than `data/sample/`): never commit; see `.gitignore`.
