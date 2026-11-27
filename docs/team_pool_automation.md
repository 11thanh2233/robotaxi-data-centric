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
