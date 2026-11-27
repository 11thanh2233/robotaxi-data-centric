"""AI-assisted draft review: compare candidate masks, propose edits, never approve.

The optional comparison directory contains a second YOLO-seg prediction pass
using the same 11-class taxonomy. Agreement is not ground truth. No source
labels or existing review records are modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from robotaxi_data.classes import CLASSES
from robotaxi_data.geometry import polygon_issues
from robotaxi_data.yolo_seg import rasterize
from review_team_pool import WORKERS, digest, key, new_output, read_instances

OWNER = {"name": "Nguyễn Thanh Quang", "student_id": "2A202603083", "role": "responsible_contributor"}
ROOT = Path(__file__).resolve().parents[1]


def valid(instance):
    cls = instance.get("source_class_id")
    return (type(cls) is int and 0 <= cls < len(CLASSES)
            and not instance.get("issue_flags") and not polygon_issues(instance.get("points", [])))


def mask(instance, width, height):
    return rasterize([np.asarray(instance["points"], dtype=float) * (width, height)], width, height).astype(bool)


def iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def proposal(action, source_ids, target_id, cls, reason, polygon=None):
    result = {"action": action, "source_instance_ids": source_ids, "target_instance_id": target_id,
              "target_class_id": cls, "reason": reason}
    if polygon is not None:
        result["polygon"] = polygon
    return result


def compare_instances(original, comparison, width, height, threshold=.75, *, parsed=False):
    """Conservative one-to-one matching. Ambiguous splits/merges stay unresolved."""
    if width <= 0 or height <= 0 or not .5 <= threshold <= 1:
        raise ValueError("Invalid image dimensions or agreement threshold")
    scale = min(1., 640 / max(width, height))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    # read_instances already performs full polygon validation. Do not repeat
    # the quadratic self-intersection test for each use of an instance.
    def checked(x):
        if parsed:
            cls = x.get("source_class_id")
            return type(cls) is int and 0 <= cls < len(CLASSES) and not x.get("issue_flags") and len(x.get("points", [])) >= 3
        return valid(x)
    base, invalid_base = [], []
    other, invalid_other = [], []
    for x in original:
        (base if checked(x) else invalid_base).append(x)
    for x in comparison or []:
        (other if checked(x) else invalid_other).append(x)
    a = [mask(x, w, h) for x in base]
    b = [mask(x, w, h) for x in other]
    scores = np.array([[iou(x,y) for y in b] for x in a], dtype=float).reshape(len(a),len(b))
    operations, alternatives, flags = [], [], []
    # Reserve clear reciprocal high-IoU matches before evaluating competitors.
    # Nearby, independently matched objects must not create spurious split
    # warnings. Keep close competing matches unresolved.
    settled = {}
    if len(a) and len(b):
        for i in range(len(a)):
            j = int(np.argmax(scores[i]))
            score = float(scores[i,j])
            row_other = max((float(scores[i,k]) for k in range(len(b)) if k != j), default=0.)
            col_other = max((float(scores[k,j]) for k in range(len(a)) if k != i), default=0.)
            if (int(np.argmax(scores[:,j])) == i and score >= max(threshold,.95)
                    and score - max(row_other,col_other) >= .10):
                settled[i] = j
    reserved = set(settled.values())
    matched = set()
    for i, instance in enumerate(base):
        sid = str(instance["source_instance_id"])
        cls = instance["source_class_id"]
        # KEEP is a draft starting point, not a verified decision.
        operations.append(proposal("KEEP", [sid], "src-" + sid, cls, "AI draft only; verify class, visible contour and completeness"))
        if comparison is None:
            continue
        if not len(other):
            flags.append({"issue":"unmatched_original","source_id":sid})
            continue
        available = [k for k in range(len(b)) if k not in reserved]
        if i in settled:
            j = settled[i]
            mutual = True
        elif not available:
            flags.append({"issue":"unmatched_or_ambiguous_original","source_id":sid,"best_iou":round(float(scores[i].max()),4)})
            continue
        else:
            j = max(available,key=lambda k:float(scores[i,k]))
            remaining = [k for k in range(len(a)) if k not in settled]
            mutual = max(remaining,key=lambda k:float(scores[k,j])) == i
        score = float(scores[i,j])
        if score < .15 or not mutual:
            flags.append({"issue":"unmatched_or_ambiguous_original","source_id":sid,"best_iou":round(score,4)})
            continue
        matched.add(j)
        ref = other[j]
        target_cls = ref["source_class_id"]
        # Similar masks with competing matches may represent split/merge errors.
        ambiguous = i not in settled and (
            sum(float(scores[i,k]) >= .15 for k in available) > 1
            or sum(float(scores[k,j]) >= .15 for k in range(len(a)) if k not in settled) > 1)
        if ambiguous:
            flags.append({"issue":"possible_split_or_merge","source_id":sid,"best_iou":round(score,4)})
            continue
        if target_cls != cls:
            flags.append({"issue":"class_disagreement","source_id":sid,"original":cls,"comparison":target_cls,"iou":round(score,4)})
            if score >= threshold:
                alternatives.append(proposal("RELABEL",[sid],"src-"+sid,target_cls,"Second prediction disagrees on class; inspect before applying"))
        if score < threshold:
            flags.append({"issue":"boundary_disagreement","source_id":sid,"iou":round(score,4)})
            alternatives.append(proposal("REPAIR",[sid],"src-"+sid,target_cls,"Second prediction suggests a different visible contour; inspect before applying",ref["points"]))
        elif target_cls == cls:
            flags.append({"issue":"prediction_agreement_not_ground_truth","source_id":sid,"iou":round(score,4)})
    for j, instance in enumerate(other):
        if j in matched:
            continue
        if len(base) and float(scores[:,j].max()) >= .15:
            flags.append({"issue":"ambiguous_comparison_instance","comparison_id":instance["source_instance_id"]})
        else:
            cid = str(instance["source_instance_id"])
            flags.append({"issue":"possible_missing_instance","comparison_id":cid,"class_id":instance["source_class_id"]})
            alternatives.append(proposal("ADD",[],"new-"+cid,instance["source_class_id"],"Second prediction suggests missing object; inspect before applying",instance["points"]))
    for x in invalid_base:
        flags.append({"issue":"invalid_original_geometry","source_id":x.get("source_instance_id")})
    for x in invalid_other:
        flags.append({"issue":"invalid_comparison_geometry","comparison_id":x.get("source_instance_id")})
    if not original:
        flags.append({"issue":"empty_label_requires_visual_confirmation"})
    if comparison is None:
        flags.append({"issue":"no_second_prediction"})
    return operations, alternatives, flags


def run(queue_path, out, comparison=None, threshold=.75):
    queue_path = Path(queue_path).resolve()
    q = json.loads(queue_path.read_text(encoding="utf-8-sig"))
    items = q.get("images")
    if q.get("schema_version") != 2 or not isinstance(items,list) or not items:
        raise ValueError("Expected nonempty schema-v2 review queue")
    comparison = Path(comparison).resolve() if comparison else None
    inputs = [queue_path.parent] + ([comparison] if comparison else [])
    out = new_output(out, *inputs)
    records, drafts, totals = [], {}, Counter()
    for number, item in enumerate(items, 1):
        identity = key(item)
        worker = item["worker"]
        if identity in drafts or worker not in WORKERS or item["source_dataset"] != f"Team pool {worker}":
            raise ValueError("Duplicate or invalid worker identity")
        image, label = Path(item["source_image_path"]), Path(item["source_label_path"])
        if image.name != item["image_name"] or label.stem != image.stem:
            raise ValueError("Source identity mismatch")
        if digest(image) != item["source_image_sha256"] or digest(label) != item["source_label_sha256"]:
            raise ValueError(f"Stale queue: {identity}")
        with Image.open(image) as im:
            w,h = im.size
            im.verify()
        cache = {}  # identical polygons in the two versions need only one parse
        original = read_instances(label, cache)
        second = None
        if comparison:
            other_image = comparison / worker / "images" / image.name
            other_label = comparison / worker / "labels" / label.name
            if not other_label.is_file() or digest(other_image) != item["source_image_sha256"]:
                raise ValueError(f"Comparison image/label mismatch: {identity}")
            second = read_instances(other_label, cache)
        ops, alternatives, flags = compare_instances(original,second,w,h,threshold,parsed=True)
        semantic_flags = [x for x in flags if x["issue"] != "prediction_agreement_not_ground_truth"]
        for f in flags:
            totals[f["issue"]] += 1
        records.append({"image_id":identity,"status":"AI_DRAFT_PENDING_HUMAN_REVIEW",
                        "source_image_sha256":item["source_image_sha256"],"source_label_sha256":item["source_label_sha256"],
                        "priority":0 if not original or alternatives or semantic_flags else 1,
                        "flags":flags,"alternative_operations":alternatives})
        drafts[identity] = {"schema_version":2,"source_dataset":item["source_dataset"],"source_split":item["source_split"],
                            "image_name":item["image_name"],"qc_status":"MANUAL_REVIEW",
                            "reviewer":"","reviewed_at":"","approval":None,"background_confirmed":False,
                            "reviewed_image_sha256":"","reviewed_label_sha256":"",
                            "image_completeness_checked":False,"polygon_quality_checked":False,
                            "class_mapping_checked":False,"issue_flags_checked":False,
                            "review_notes":"","operations":ops,"ai_alternative_operations":alternatives,
                            "issue_flags":sorted(set(item.get("issue_flags",[])+[x["issue"] for x in semantic_flags])),
                            "prepared_by":OWNER,"preparation_method":"AI_ASSISTED_DRAFT"}
        if number % 25 == 0 or number == len(items):
            print(f"Comparison: {number}/{len(items)} images",file=sys.stderr,flush=True)
    records.sort(key=lambda x:(x["priority"],x["image_id"]))
    summary = {"responsible_contributor":OWNER,"method":"AI-assisted computational review",
               "images_checked":len(records),"comparison_images":len(records) if comparison else 0,
               "human_approved_images":0,"semantic_visual_review_completed":False,
               "status":"NOT_READY_FOR_TRAINING","issue_counts":dict(totals),
               "candidate_edit_proposals":sum(len(x["alternative_operations"]) for x in records)}
    out.mkdir(parents=True)
    (out/"ai_review_report.json").write_text(json.dumps({"summary":summary,"records":records},ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (out/"ai_draft_suggestions.json").write_text(json.dumps({"schema_version":2,"items":drafts,"reviewer_identity":""},ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    with (out/"priorities.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["image_id","priority","issues","proposals"])
        writer.writeheader()
        for x in records:
            writer.writerow({"image_id":x["image_id"],"priority":x["priority"],"issues":";".join(sorted({y["issue"] for y in x["flags"]})),"proposals":len(x["alternative_operations"])})
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=ROOT/"data/review/automation")
    p.add_argument("--out",type=Path)
    p.add_argument("--comparison",type=Path,help="Existing independent target-taxonomy prediction directory")
    p.add_argument("--weights",type=Path,help="Optional local weights for a new second inference pass")
    p.add_argument("--prelabel-permission-evidence",type=Path)
    p.add_argument("--threshold",type=float,default=.75)
    args=p.parse_args(argv)
    if args.weights and args.comparison:
        p.error("Choose existing comparison or new inference, not both")
    comparison=args.comparison
    if args.weights:
        if not args.weights.is_file() or not args.prelabel_permission_evidence or not args.prelabel_permission_evidence.is_file():
            p.error("Existing weights and actual organiser permission evidence required")
        summary=json.loads((args.run_dir/"prepare_summary.json").read_text(encoding="utf-8"))
        if set(summary["workers"]) != set(WORKERS):
            p.error("Second inference supports the complete five-worker pool; provide --comparison for a subset")
        inference=args.run_dir/"second_inference"
        if inference.exists():
            p.error("Second inference already exists; use --comparison to reuse it or choose a new run")
        subprocess.run([sys.executable,str(ROOT/"scripts/ai_prelabel_team45_600.py"),"--source",summary["source"],"--out",str(inference),"--weights",str(args.weights),"--prelabel-permission-evidence",str(args.prelabel_permission_evidence)],check=True)
        comparison=inference/"xuat_yolo_seg_nhap"
    out=args.out or args.run_dir/"ai_assist"
    print(json.dumps(run(args.run_dir/"queue/review_queue.json",out,comparison,args.threshold),ensure_ascii=True,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
