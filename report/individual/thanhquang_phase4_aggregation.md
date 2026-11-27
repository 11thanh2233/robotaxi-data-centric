# Phase 4 – Human Review aggregation

Generated: 2026-11-27T10:02:20.845454+00:00

## Summary

- Queue images: **500**
- Export records: **500** across 1 JSON file(s).
- Actually reviewed images (reviewer identity and UI review timestamp): **0**; unreviewed: **500**.
- SAFE / MANUAL_REVIEW / EXCLUDE: **0 / 500 / 0**.
- Reviewers: **0**.
- Conflict images: **0**; unresolved instance mappings: **13703**.
- Duplicate export files: **0**; image IDs repeated across export files: **0**.
- Queue images associated with exact-duplicate groups: **49** across 49 group(s); near-duplicate warning rows: **267**.
- Test-split images in queue: **0**.
- Readiness: **NOT_READY_FOR_TRAINING**.

## SAFE target instances

| Target class | SAFE instances |
|---|---:|
| Car | 0 |
| Bus | 0 |
| Truck | 0 |
| Other vehicle | 0 |
| Motorcycle | 0 |
| Motorcyclist | 0 |
| Bicycle | 0 |
| Cyclist | 0 |
| Pedestrian | 0 |
| Sign | 0 |
| Traffic light | 0 |

## By source and split

| Source / split | Status counts |
|---|---|
| Vietnam Traffic 5Classes v1|valid | MANUAL_REVIEW: 124 |
| Vietnam Traffic 5Classes v1|train | MANUAL_REVIEW: 375 |
| Vietnam Seg Review 100|train | MANUAL_REVIEW: 1 |

## Readiness blockers

- No image passed the signed human SAFE gate.
- Missing SAFE target classes: Car, Bus, Truck, Other vehicle, Motorcycle, Motorcyclist, Bicycle, Cyclist, Pedestrian, Sign, Traffic light
- No SAFE train images.
- No SAFE valid images.

The export records are treated as reviewed only when a non-empty reviewer identity and a valid `reviewed_at` timestamp are both present, matching the browser UI's explicit status action. SAFE additionally passes all checkboxes, notes, instance-level target ID/name validation, and conflict checks. No candidate dataset is emitted unless all readiness gates pass.
