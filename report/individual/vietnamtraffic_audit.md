# Vietnam Traffic 5Classes v1 audit

Source: `D:\Vietnam-Traffic-5Classes.v1i.yolo26` · license declared in local data.yaml/README: CC BY 4.0.

## Files and format

Actual image/label files: 13792 / 13792 (Roboflow declares 13792).
Labels are YOLO-seg polygons: IDs 0–4; remaining fields are x/y coordinate pairs. A full-file validation summary appears below. PNG/JPEG image decode checks are reported separately; header parse alone is not a full decode.

| Split | Images | Label files | QC SAFE | MANUAL_REVIEW | EXCLUDE | Instances by source class |
|---|---:|---:|---:|---:|---:|---|
| train | 10094 | 10094 | 0 | 9112 | 982 | Bicycle 5617, Bus 1868, Car 52309, Motorbike 15251, Person 47927 |
| valid | 2565 | 2565 | 0 | 2373 | 192 | Bicycle 1740, Bus 459, Car 11226, Motorbike 3280, Person 12282 |
| test | 1133 | 1133 | 0 | 0 | 1133 | Bicycle 340, Bus 248, Car 4652, Motorbike 2573, Person 4993 |

## Quality findings

- Polygon/parser issue rows: 2190
- Masks below 64 px at 640 scale: 18642
- Exact SHA-256 duplicate groups: 2458
- Near-duplicate dHash pairs (Hamming ≤ 4): 45905
- Image decode failures: 0
- No human has visually reviewed these images. Non-test images remain MANUAL_REVIEW by default because class-name/polygon checks cannot prove full target-object annotation completeness. Test-split images are EXCLUDE from training.

## Source-to-target policy

- Bicycle (0), Motorbike (3) and Person (4) remain unresolved pending instance-level visual review; never infer occupancy or merge masks automatically.
- Car (2) → target Car (0), Bus (1) → target Bus (1) are candidate mappings only and do not establish image-level SAFE status.
- Truck, Other vehicle, Sign and Traffic light are absent as source labels. They must remain unannotated/absent until real labels are added.

## Contact sheets

Automated HTML contact sheets are under `vietnamtraffic_contact_sheets/`. Groups include Motorbike + Person, Bicycle + Person, Person-only annotations, crowded annotations (heuristic: at least 20 instances), and polygon errors/small masks. The sheets are previews, not human review evidence.

## Files

- `vietnamtraffic_audit.json` — machine-readable totals and mappings.
- `vietnamtraffic_class_distribution.csv` — counts by split/class.
- `vietnamtraffic_polygon_issues.csv` — validation issues.
- `vietnamtraffic_small_masks.csv` — masks below scorer threshold.
- `vietnamtraffic_duplicate_images.csv` — exact and perceptual near-duplicates.
- `vietnamtraffic_manual_review.csv` — ambiguous instances.
- `vietnamtraffic_image_qc.csv` — image-level status; edit to SAFE only after a documented human review.

The raw downloaded dataset was read only. No training images have been approved or copied by this audit.
