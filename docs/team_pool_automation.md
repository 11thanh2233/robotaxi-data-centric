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
