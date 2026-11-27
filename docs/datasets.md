# Public datasets used

Required by the competition report: every dataset used, with name, link, license, number of images used and the
mapping to the 11 classes. Add a row in the same PR as the converter. Check each license on the official page
before using the data; the "License" column below must be copied from that page, not from memory.

| Dataset | URL | License (verified on) | Images used | Converter | Notes |
|---|---|---|---|---|---|
| COCO 2017 (instances) | https://cocodataset.org | _verify_ | _0_ | `convert_coco.py` | crowd images skipped |

## Class mapping

### COCO 2017

| COCO category | Competition class |
|---|---|
| car | 0 Car |
| bus | 1 Bus |
| truck | 2 Truck |
| motorcycle (no rider) | 4 Motorcycle |
| motorcycle + person(s) on it | 5 Motorcyclist (one merged mask) |
| bicycle (no rider) | 6 Bicycle |
| bicycle + person(s) on it | 7 Cyclist (one merged mask) |
| person (not on a two-wheeler) | 8 Pedestrian |
| stop sign | 9 Sign |
| traffic light | 10 Traffic light |
| everything else (train, boat, ...) | dropped |

Not covered by COCO: 3 Other vehicle (cyclo, ba gác, xe lôi, tuk-tuk) and most Vietnamese signs. Candidate
sources to evaluate: IDD (autorickshaw), Mapillary Vistas (traffic-sign-front), BDD100K ins-seg (night, rain),
own photos labeled with SAM.
