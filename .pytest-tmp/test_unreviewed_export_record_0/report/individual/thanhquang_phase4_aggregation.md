# Phase 4 – Human Review aggregation

Generated: 2026-11-27T14:36:37.284066+00:00

## Summary

- Queue images: **1**
- Export records: **1** across 1 JSON file(s).
- Actually reviewed images (reviewer identity and UI review timestamp): **0**; unreviewed: **1**.
- SAFE / MANUAL_REVIEW / EXCLUDE: **0 / 1 / 0**.
- Reviewers: **0**.
- Conflict images: **0**; unresolved instance mappings: **1**.
- Duplicate export files: **0**; image IDs repeated across export files: **0**.
- Queue images associated with exact-duplicate groups: **0** across 0 group(s); near-duplicate warning rows: **0**.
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
| Dataset|train | MANUAL_REVIEW: 1 |

## Readiness blockers

- No image passed the signed human SAFE gate.
- Missing SAFE target classes: Car, Bus, Truck, Other vehicle, Motorcycle, Motorcyclist, Bicycle, Cyclist, Pedestrian, Sign, Traffic light
- No SAFE train images.
- No SAFE valid images.

The export records are treated as reviewed only when a non-empty reviewer identity and a valid `reviewed_at` timestamp are both present, matching the browser UI's explicit status action. SAFE additionally passes all checkboxes, notes, instance-level target ID/name validation, and conflict checks. No candidate dataset is emitted unless all readiness gates pass.
