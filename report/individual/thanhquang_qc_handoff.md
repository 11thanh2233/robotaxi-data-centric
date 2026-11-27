# Thanh Quang — QC handoff (28 November 2026)

Responsible contributor: Nguyễn Thanh Quang (2A202603083).
Implementation and computational checks assisted by AI.

## Local terminal evidence supplied by the contributor

Successful preparation from team45_600_candidate_v4:
- 600/600 images, five workers of 120; 3,246 polygons.
- 0 invalid polygons, 0 exact duplicate groups (within this pool), 7 empty labels.
- Class counts in competition order: 813, 43, 170, 2, 490, 408, 48, 98, 1042, 20, 112.
- Worker polygon counts: 653, 617, 658, 682, 636. Worker 4 has no empty label.
- Human-approved images: 0. Geometry validity is not semantic correctness.

The comparison of candidate v4 with the original AI draft completed for 600
images: 2,727 agreement events, 474 possible split/merge events, 32 unmatched
or ambiguous current instances, 18 invalid old polygons, 14 ambiguous old
instances, 12 unmatched current instances, 7 empty-label flags, 1 class
disagreement and 1 alternative edit proposal. These are events, not counts of
unique images or confirmed defects. The old predictions are not independent
ground truth. Do not revert the candidate based solely on that comparison.

## Code handoff

Previous CI at e6adba3 succeeded (run 46039453721). This update reserves
dominant reciprocal mask matches before evaluating overlap ambiguity and adds
a local priority QC dashboard. Updated warning counts must be measured on the
data host; no new image-level results are claimed here.

Run from the local repository after installing the editable package:

    git pull --ff-only origin thanhQuang
    python scripts/prepare_qc_handoff.py

Open data/review/automation/qc_handoff/index.html, share the priority CSV and
overlays with the assigned reviewers using the team Drive. Review all images,
prioritize P0 and P1, correct annotations using CVAT or the review UI. The
actual reviewer exports go to data/review/automation/exports; run
automate_team_pool.py finish afterwards. Keep raw data and local outputs out
of Git.

## Remaining QC gates

- Verify seven empty labels, rare Other vehicle (only two instances in the
  current draft), signs and lights, rider/vehicle associations and all other
  visible instances. Special cases need two independent reviews.
- Verify source license and provenance and resolve near-duplicate leakage
  across the shared data. Obtain official guideline/prelabel permission
  evidence where needed.
- No reviewer approvals, final training ZIP, training scores or submission
  are claimed. Data is ready to be handed over for QC, NOT_READY_FOR_TRAINING.
