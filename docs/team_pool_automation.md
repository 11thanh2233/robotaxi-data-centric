# Automated local review workflow

The GitHub branch contains code, not the 600 source images. Run the following in
the local repository with the existing Python environment. No inference is
repeated by default. The tool detects a complete existing DRAFT candidate,
copies it to a new run, repairs only raster-equivalent self-intersections,
reports unresolved geometry and exact duplicates, then prepares a portable
review UI. The source and earlier drafts are never overwritten.

```powershell
python scripts/automate_team_pool.py prepare
```

For a single worker (example: nguoi_4):

```powershell
python scripts/automate_team_pool.py prepare --worker nguoi_4 --run-dir data/review/automation_nguoi_4
```

If discovery fails, pass explicit --source and --candidate. The candidate must
contain worker/images and worker/labels, with 120 matching pairs per selected
worker. The default searches existing candidate versions (v4, v3, v2, base),
then the original and repaired legacy DRAFT directories. Check input_candidate
in prepare_summary.json; pass --candidate to choose another version. If a run
already exists, choose a new --run-dir rather than deleting or overwriting it.

Open data/review/automation/queue/index.html (or the selected run directory).
Use the per-image draft KEEP suggestions only as a starting point, inspect
all visible objects, correct missing/extra/wrong-class masks and occlusion in
CVAT or with reviewed normalized polygon coordinates. Do not infer labels from
filenames. Verify source/license/attribution and scene/duplicate relationships.
Record actual approval; the special classes and trailer images require a
second independent reviewer. Export each reviewer's JSON into the run's
exports/ folder. Do not put unrelated exports there.

```powershell
python scripts/automate_team_pool.py finish
python scripts/automate_team_pool.py status
```

For a single-worker run, pass the same --run-dir to finish and status. Finish
revalidates hashes, operations, geometry, review agreement and provenance; it
creates a new reviewed_NNN output, with worker ZIPs only for complete 120-image
approved batches. Missing approvals result in a local audit, not a fabricated
ZIP. Review tasks, candidate data, images, exports and ZIPs remain under ignored
data/review. Share these through the team Drive, not Git.

A reviewed worker package is not a final training snapshot. After all workers
are reviewed, integrate the licensed pool with the shared dataset, resolve
exact/near-duplicate leakage across sources and held-out sets, approve a fixed
Vietnam validation set covering all 11 classes, and use the organiser notebook
with TEAM_ID=50, yolo26n-seg and imgsz=640. Do not train or submit until the
team's readiness checks pass. The automation does not perform semantic review,
grant license permission or claim human approval.

## AI-assisted draft review

Responsible contributor: Nguyễn Thanh Quang (2A202603083). Preparation is
AI-assisted; this is not a statement of completed human review.

After prepare, run:

```powershell
python scripts/ai_assist_review.py
```

For a second existing target-taxonomy prediction pass, use --comparison with
its worker/images and worker/labels directory. Alternatively provide local
--weights and actual --prelabel-permission-evidence to run a new full-pool
inference pass. This may be expensive; reuse existing predictions where
possible. For a single-worker run supply the matching --run-dir.

The tool verifies source hashes, compares masks by raster IoU, proposes
RELABEL/REPAIR/ADD alternatives and flags ambiguous associations. It never
applies alternative edits automatically, deletes objects solely on detector
absence, or sets SAFE. Agreement between two models is not proof of label
completeness; unsupported Other vehicle and sign types still need inspection.
The report and draft suggestions are stored under ai_assist/ within the run.
Import ai_draft_suggestions.json only into a fresh review session before
starting human review (not over existing reviewer decisions). Review the
alternative operations in the report and apply only visually confirmed edits.
Do not put draft suggestions into the human approval exports directory.

## Freeze a reviewed team-pool candidate

After all five workers have actual approvals, run the final builder with the
existing full-pool run directory and **all relevant held-out image folders**:

```powershell
python scripts/finalize_team_pool.py build --run-dir data/review/automation --out data/review/final_pool_01 --holdout data/val_golden/images
```

Add another --holdout for each real source test/held-out directory. The example
path must exist and contain images; do not create a fake holdout to bypass it.
The tool replays worker approvals, keeps source data unchanged, excludes exact
or dHash-distance <=2 overlaps with holdouts (including connected scenes),
keeps related/near-duplicate images in one split and uses seed 50. It checks
at least 10 eligible masks per class in each split, the notebook minimum.
Output is a pool-only candidate, not the external combined dataset. It does
not change an existing fixed validation set. If a team already has a fixed
validation split, obtain its agreement before adopting this new candidate.

Inspect snapshot_summary.json and snapshot_manifest.json. If there are no
blockers, the actual team reviewer must supply an approval JSON (outside Git)
with manifest_sha256 equal to the summary hash, reviewer, reviewed_at (UTC),
notes describing evidence, and true values for fixed_validation_approved,
vietnam_validation_confirmed, all_relevant_holdouts_checked, and
license_and_provenance_confirmed. Do not create approvals programmatically.

```powershell
python scripts/finalize_team_pool.py package --out data/review/final_pool_01 --approval data/review/actual_team_approval.json
````

The ZIP is notebook input, not submission.zip. The final status is
READY_FOR_NOTEBOOK_DATA_CHECK; run organiser Steps 1 and 2 on the frozen ZIP
before training. Use TEAM_ID=50, yolo26n-seg and imgsz=640. The notebook checks
and the eventual model export/self-check remain mandatory. Keep all images,
ZIPs, review exports and approval files outside Git.

## QC handoff after the comparison

On the data host, run `python scripts/prepare_qc_handoff.py` after prepare.
This uses the original AI draft by default, recomputes comparison flags with
reciprocal matching, and creates a local priority CSV plus side-by-side
original/candidate overlays for all images. Open
`data/review/automation/qc_handoff/index.html`. P0 and P1 first; P2 and P3
still need review. Existing reviews and labels are untouched. Choose a fresh
--out directory if rerunning. Share the output via the team Drive, not Git.

### Recovering after an interrupted QC handoff

If a completed comparison report already exists, reuse it without rerunning
mask matching (warning counts retain the original comparison version):

```powershell
python scripts/prepare_qc_handoff.py --reuse-report data/review/automation/ai_assist_comparison/ai_review_report.json --out data/review/automation/qc_handoff_v2
```

The report must match the queue identities and candidate hashes. The renderer
uses prevalidated queue polygons after verifying source hashes. Progress is
printed every 25 images. If a requested output exists, the CLI chooses a new
numbered sibling and prints its path, preserving incomplete and complete
outputs. This restarts only the handoff stage, not the original preparation.
For fresh revised comparison counts, omit --reuse-report.
