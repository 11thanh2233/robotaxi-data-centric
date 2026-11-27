"""Build and freeze a reviewed team-pool training candidate; no training or submission."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from robotaxi_data.classes import CLASSES, IMGSZ, MIN_GT_AREA_PX
from robotaxi_data.geometry import parse_polygon
from robotaxi_data.yolo_seg import rasterize, area_at_640
from robotaxi_data.snapshot import decoded_hash, group_split
from robotaxi_data.review import valid_timestamp
from robotaxi_data.check_labels import check_dir
from review_team_pool import WORKERS, EXTS, digest, new_output, export_workers

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "data/review/automation"
OWNER = {"name": "Nguyễn Thanh Quang", "student_id": "2A202603083", "role": "responsible_contributor"}
MIN_PER_CLASS = 10
SEED = 50


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def dhash(path):
    # Match the organiser notebook's 64-bit difference hash convention.
    with Image.open(path) as im:
        try:
            im.draft("L", (96, 96))
        except Exception:
            pass
        a = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    return int("".join("1" if b else "0" for b in (a[:,1:] > a[:,:-1]).ravel()), 2)


def image_files(root):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in EXTS)


def inventory_holdouts(roots):
    records = []
    for root in roots:
        root = Path(root).resolve()
        paths = image_files(root)
        if not paths:
            raise ValueError(f"Holdout folder is missing or empty: {root}")
        for path in paths:
            records.append({"path":str(path), "sha256":digest(path), "decoded_sha256":decoded_hash(path), "dhash":dhash(path)})
    if not records:
        raise ValueError("Explicit nonempty held-out image folders required")
    return records


def plan(records, holdouts):
    """Deduplicate exact copies, cluster scenes/near copies, exclude holdout overlaps."""
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate record identity")
    parent = list(range(len(records)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i,j):
        a,b = find(i),find(j)
        if a != b:
            parent[max(a,b)] = min(a,b)
    scenes, copies = {}, defaultdict(list)
    for i,r in enumerate(records):
        if r["scene_group"] in scenes:
            union(i, scenes[r["scene_group"]])
        else:
            scenes[r["scene_group"]] = i
        copies[r["decoded_sha256"]].append(i)
    near = []
    for i,a in enumerate(records):
        for j in range(i):
            b = records[j]
            if a["decoded_sha256"] == b["decoded_sha256"]:
                union(i,j)
            elif (a["dhash"] ^ b["dhash"]).bit_count() <= 2:
                union(i,j)
                near.append([a["id"],b["id"]])
    excluded, conflicts = {}, []
    for group in copies.values():
        if len(group) <= 1:
            continue
        if len({records[i]["label_sha256"] for i in group}) > 1:
            conflicts.append([records[i]["id"] for i in group])
            for i in group:
                excluded[i] = "conflicting exact-duplicate annotations"
        else:
            for i in group[1:]:
                excluded[i] = "identical exact duplicate"
    held_hashes = {r["decoded_sha256"] for r in holdouts}
    held_dhashes = {r["dhash"] for r in holdouts}
    held_components = set()
    for i,r in enumerate(records):
        if r["decoded_sha256"] in held_hashes or any((r["dhash"] ^ h).bit_count() <= 2 for h in held_dhashes):
            held_components.add(find(i))
    components = defaultdict(list)
    for i,r in enumerate(records):
        components[find(i)].append(r["scene_group"])
    result, decisions = [], []
    for i,r in enumerate(records):
        component = find(i)
        if component in held_components:
            excluded[i] = "held-out exact/near overlap or connected scene"
        if i in excluded:
            decisions.append({"id":r["id"],"reason":excluded[i]})
            continue
        group = min(components[component])
        result.append({**r,"split":group_split(group, SEED),"split_group":group})
    return result, {"excluded":decisions,"duplicate_conflicts":conflicts,"near_duplicate_pairs":near}


def count_eligible(image, label):
    with Image.open(image) as im:
        w,h = im.size
        # Reject ambiguous orientation instead of interpreting coordinates
        # differently from the organiser notebook.
        if im.getexif().get(274,1) not in (1,None):
            raise ValueError("EXIF orientation requires reviewed normalization")
    counts = Counter()
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, pts, issue = parse_polygon(line)
        if issue:
            raise ValueError(issue)
        area = rasterize([np.asarray(pts,dtype=float)*(w,h)],w,h).sum()
        if area_at_640(float(area),w,h) >= MIN_GT_AREA_PX:
            counts[cls] += 1
    return counts


def build(run, out, holdout_roots):
    run = Path(run).resolve()
    out = new_output(out, run/"queue", run/"exports")
    if out == run or out in run.parents:
        raise ValueError("Snapshot output cannot overwrite the run")
    held = inventory_holdouts(holdout_roots)
    out.mkdir(parents=True)
    # Replay approval gates against current raw/candidate bytes, not stale ZIPs.
    result = export_workers(run/"queue/review_queue.json",run/"exports",out/"reviewed")
    complete = {w for w,p in result["packages"].items() if p["status"] == "REVIEWED_WORKER_NOT_TRAINING_READY"}
    if complete != set(WORKERS):
        summary = {"status":"NOT_READY_FOR_TRAINING","approved_images":result["approved_images"],
                   "complete_workers":sorted(complete),"blockers":["All five reviewed 120-image worker batches required"],
                   "responsible_contributor":OWNER}
        write_json(out/"snapshot_summary.json",summary)
        return summary
    records = []
    for worker in WORKERS:
        folder = out/"reviewed"/worker
        entries = json.loads((folder/"review_manifest.json").read_text(encoding="utf-8"))
        if len(entries) != 120:
            raise ValueError("Worker manifest count mismatch")
        for entry in entries:
            name = entry["image_name"]
            if Path(name).name != name:
                raise ValueError("Unsafe image filename")
            image = folder/"images"/name
            label = folder/"labels"/(image.stem+".txt")
            if digest(image) != entry["source_image_sha256"] or digest(label) != entry["output_label_sha256"]:
                raise ValueError("Reviewed worker hash mismatch")
            reviews = entry["review_records"]
            records.append({"id":f"{worker}/{name}","worker":worker,"image":str(image),"label":str(label),
                            "sha256":digest(image),"label_sha256":digest(label),"decoded_sha256":decoded_hash(image),
                            "dhash":dhash(image),"scene_group":reviews[0]["scene_group"],"review_records":reviews,
                            "original_label_sha256":entry["source_label_sha256"]})
    selected, audit = plan(records,held)
    dataset = out/"dataset"
    for split in ("train","val"):
        (dataset/"images"/split).mkdir(parents=True)
        (dataset/"labels"/split).mkdir(parents=True)
    counts = {"train":Counter(),"val":Counter()}
    manifest = []
    blockers = []
    if audit["duplicate_conflicts"]:
        blockers.append("Exact duplicate annotation conflicts require resolution")
    for row in selected:
        image,label = Path(row["image"]),Path(row["label"])
        split = row["split"]
        name = row["worker"]+"__"+image.name
        ip,lp = dataset/"images"/split/name,dataset/"labels"/split/(Path(name).stem+".txt")
        if ip.exists() or lp.exists():
            raise ValueError("Output basename collision")
        shutil.copy2(image,ip)
        shutil.copy2(label,lp)
        try:
            counts[split].update(count_eligible(ip,lp))
        except ValueError as exc:
            blockers.append(f"{name}: {exc}")
        manifest.append({**{k:v for k,v in row.items() if k not in ("image","label")},
                         "image_path":ip.relative_to(dataset).as_posix(),"label_path":lp.relative_to(dataset).as_posix()})
    errors,_,small = check_dir(dataset)
    blockers.extend(errors)
    for split in ("train","val"):
        missing = [f"{name} ({counts[split][i]})" for i,name in enumerate(CLASSES) if counts[split][i]<MIN_PER_CLASS]
        if missing:
            blockers.append(f"{split}: fewer than {MIN_PER_CLASS} eligible masks: "+", ".join(missing))
    (dataset/"data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n"+"".join(f"  {i}: {n}\n" for i,n in enumerate(CLASSES)),encoding="utf-8")
    write_json(out/"snapshot_manifest.json",{"seed":SEED,"model":"yolo26n-seg","imgsz":IMGSZ,"images":manifest,"holdouts":held,"audit":audit})
    summary = {"status":"NOT_READY_FOR_TRAINING" if blockers else "CANDIDATE_AWAITING_FIXED_VALIDATION_APPROVAL",
               "scope":"team pool only; not merged with external datasets","responsible_contributor":OWNER,
               "images":len(manifest),"split_images":dict(Counter(r["split"] for r in manifest)),
               "eligible_instances":{s:{n:counts[s][i] for i,n in enumerate(CLASSES)} for s in counts},
               "small_masks":small,"blockers":blockers,"manifest_sha256":digest(out/"snapshot_manifest.json")}
    write_json(out/"snapshot_summary.json",summary)
    return summary


def package(out, approval_path):
    """Freeze a candidate only after real team approval of this exact manifest."""
    out = Path(out).resolve()
    summary = json.loads((out/"snapshot_summary.json").read_text(encoding="utf-8"))
    manifest_path = out/"snapshot_manifest.json"
    approval = json.loads(Path(approval_path).read_text(encoding="utf-8-sig"))
    if summary.get("status") != "CANDIDATE_AWAITING_FIXED_VALIDATION_APPROVAL" or summary.get("blockers"):
        raise ValueError("Candidate has unresolved blockers")
    manifest_hash = digest(manifest_path)
    if summary.get("manifest_sha256") != manifest_hash or approval.get("manifest_sha256") != manifest_hash:
        raise ValueError("Approval must refer to the exact manifest hash")
    if not isinstance(approval.get("reviewer"),str) or not approval["reviewer"].strip() or not valid_timestamp(approval.get("reviewed_at")):
        raise ValueError("Actual reviewer and UTC timestamp required")
    for field in ("fixed_validation_approved","vietnam_validation_confirmed","all_relevant_holdouts_checked","license_and_provenance_confirmed"):
        if approval.get(field) is not True:
            raise ValueError("Missing team confirmation: "+field)
    if not isinstance(approval.get("notes"),str) or not approval["notes"].strip():
        raise ValueError("Approval evidence notes required")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset = out/"dataset"
    expected = set()
    counts = {"train":Counter(),"val":Counter()}
    for row in data["images"]:
        split = row["split"]
        if split not in counts:
            raise ValueError("Invalid split")
        for k,kind,hash_key in (("image_path","images","sha256"),("label_path","labels","label_sha256")):
            path = dataset/row[k]
            if not path.resolve().is_relative_to(dataset.resolve()) or path.parent != dataset/kind/split or digest(path) != row[hash_key]:
                raise ValueError("Snapshot changed after approval")
            expected.add(path.resolve())
        counts[split].update(count_eligible(dataset/row["image_path"],dataset/row["label_path"]))
    actual = {p.resolve() for kind in ("images","labels") for p in (dataset/kind).rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Snapshot contains missing or unexpected files")
    if any(counts[s][i]<MIN_PER_CLASS for s in counts for i in range(len(CLASSES))):
        raise ValueError("Insufficient eligible masks")
    errors,_,_ = check_dir(dataset)
    if errors:
        raise ValueError("Final label QC failed: "+errors[0])
    for held in data["holdouts"]:
        if digest(Path(held["path"])) != held["sha256"]:
            raise ValueError("Held-out data changed; rebuild candidate")
    archive = out/"team_pool_dataset.zip"
    if archive.exists():
        raise ValueError("Frozen ZIP already exists")
    # Only dataset images, labels and generated class config go in the notebook input.
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(expected):
            z.write(p,p.relative_to(dataset))
        z.writestr("data.yaml","path: .\ntrain: images/train\nval: images/val\nnames:\n"+"".join(f"  {i}: {n}\n" for i,n in enumerate(CLASSES)))
    result = {"status":"READY_FOR_NOTEBOOK_DATA_CHECK","scope":"team pool only",
              "dataset_zip":str(archive),"zip_sha256":digest(archive),"manifest_sha256":manifest_hash,
              "team_id":SEED,"model":"yolo26n-seg","imgsz":IMGSZ,"approval":approval,
              "training_completed":False,"submission_completed":False}
    write_json(out/"package_summary.json",result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    a = sub.add_parser("build")
    a.add_argument("--run-dir",type=Path,default=DEFAULT_RUN)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--holdout",type=Path,action="append",required=True)
    b = sub.add_parser("package")
    b.add_argument("--out",type=Path,required=True)
    b.add_argument("--approval",type=Path,required=True)
    args = p.parse_args(argv)
    try:
        result = build(args.run_dir,args.out,args.holdout) if args.command=="build" else package(args.out,args.approval)
    except (ValueError,OSError,TypeError,KeyError,AttributeError) as exc:
        print(f"BLOCKED: {exc}",file=sys.stderr)
        return 2
    print(json.dumps(result,ensure_ascii=True,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
