# Public datasets used

Required by the competition report: every dataset used, with name, link, license, number of images used and the
mapping to the 11 classes. Add a row in the same PR as the converter. Check each license on the official page
before using the data; the "License" column below must be copied from that page, not from memory.

| Dataset | URL | License (verified on) | Images used | Converter | Notes |
|---|---|---|---|---|---|
| SafeWalk Hanoi Street | _source project URL missing from repo_ | _verify original project terms_ | 3,287 | external/prepared data | Source and redistribution terms are not recorded in `data/manifest.csv`; resolve before reporting use |
| COCO 2017 (instances) | https://cocodataset.org | Per-image terms; verify each source image's Flickr license and dataset terms before reporting use | 18,633 | `convert_coco.py` | COCO does not establish one blanket image license; crowd images skipped |
| Cityscapes | https://www.cityscapes-dataset.com/license/ | Cityscapes Terms of Use and License Agreement, verified 2026-11-27 | 3,474 | external/prepared data | Non-commercial purposes only; do not redistribute the dataset or modified versions. Exclude from competition training unless intended use is confirmed permitted by the provider |
| Team pool (`gan_nhan_tong`) | Per-image Wikimedia URLs in `gan_nhan_tong/danh_sach.csv`; Roboflow project URLs still missing | Mixed per-image licenses; retain attribution and satisfy each license | 0 | `convert_team_pool.py` | 600 images present, but currently no labels; not training data until reviewed and imported |
| Vietnam Traffic 5Classes v1 | https://universe.roboflow.com/jose-89vn1/vietnam-traffic-5classes-xthnt/dataset/1 | Publisher declares CC BY 4.0, checked 2026-11-27; upstream image rights unresolved | 0 approved | `prepare_combined_11class_dataset.py` | 13,792 local images; possible Cityscapes content remains quarantined. Publisher declaration does not resolve upstream restrictions |
| Vietnam Seg Review 100 | Original project URL missing; local manifest references Vietnam Traffic Vehicle Detection | Unverified upstream terms | 0 approved | `prepare_vietnam_seg_review_100.py` | 100 local images; outputs are candidates only, never automatic training approval |

The team-pool row above describes the main-branch handoff inventory. The current
local audit finds 600 DRAFT label files; none has final human approval. Detailed
current counts and candidate hashes are in `data/review/final_audit/` and the
single consolidated `report/individual/thanhquang_final_audit.md`.

## Class mapping

### COCO 2017

COCO images retain their original Flickr rights and individual licenses; the
dataset is not a blanket relicensing of the images. The competition report must
not state a single COCO image license without checking the included image
records. The COCO annotations and website terms also apply. Verify that
competition use, model distribution and any downstream use satisfy those
terms.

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

### Team pool (`gan_nhan_tong`)

All objects will use the competition's 11 classes and team labeling rules. The
group names identify targeted coverage, not exclusive labels:

| Image group | Targeted competition classes / conditions |
|---|---|
| `bagac`, `xichlo` | 3 Other vehicle; rider handling must follow the official guideline |
| `dau_keo` | 2 Truck for cabin, 3 Other vehicle for trailer/container per pool instructions |
| `xetai` | 2 Truck |
| `xebuyt` | 1 Bus |
| `xedap` | 6 Bicycle, 7 Cyclist |
| `dem`, `nga_tu_toi` | Night conditions; 5 Motorcyclist, 9 Sign, 10 Traffic light are emphasized |
| `mua` | Rain/flooding conditions |
| `nga_tu_ngay`, `camera_ngay` | Dense daytime intersection and traffic-camera scenes |

The source CSV lists a Wikimedia file URL for Wikimedia images. Rows attributed
to `gan_nhan_v1`, `gan_nhan_v1b` and `gan_nhan_v1c` currently lack their
Roboflow project URLs, so their source/license records are incomplete until
those URLs are recovered.

## License audit blocker

The local manifest records source and image counts, not license evidence. The
3,287 SafeWalk and 18,633 COCO counts are in the prepared dataset; confirm the
original SafeWalk project URL/terms and COCO image-level terms before claiming
they are cleared for use. Cityscapes allows non-commercial purposes and forbids
commercial use and redistribution of the dataset or modified versions. Because
this competition is for a robotaxi application, obtain written confirmation
from the provider or exclude Cityscapes from future training and submissions.
These rows document current data provenance, not a legal determination that
every image is cleared.
