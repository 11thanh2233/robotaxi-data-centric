"""Prepare a local priority QC handoff from the existing 600-image run.

No new model inference, no label edits, no fabricated human approvals.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path

from ai_assist_review import run as compare
from review_team_pool import key, digest, new_output
from audit_final_candidates import tile

ROOT = Path(__file__).resolve().parents[1]
AGREEMENT = "prediction_agreement_not_ground_truth"
HIGH = {"empty_label_requires_visual_confirmation","invalid_original_geometry","possible_missing_instance","class_disagreement"}
GROUPS = {"bagac","xichlo","dau_keo"}
RARE = {3,9,10}


def rank(item, record):
    issues = {f["issue"] for f in record["flags"]} - {AGREEMENT}
    group = Path(item["image_name"]).stem.split("__",1)[0]
    classes = {x["source_class_id"] for x in item["instances"]}
    if not item["instances"] or issues & HIGH:
        return 0
    if group in GROUPS or classes & RARE or item.get("requires_two_reviewers"):
        return 1
    if issues:
        return 2
    return 3


def build(run_dir, comparison, out, *, reuse_report=None):
    run_dir, comparison = Path(run_dir).resolve(), Path(comparison).resolve()
    # Preserve interrupted and completed directories. The caller can choose
    # a fresh sibling output; no recursive removal or overwriting.
    protected = [run_dir/"queue",run_dir/"exports",comparison]
    if reuse_report:
        protected.append(Path(reuse_report).resolve())
    out = new_output(out,*protected)
    queue_path = run_dir/"queue/review_queue.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8-sig"))
    items = {key(i):i for i in queue["images"]}
    if len(items)!=len(queue["images"]):
        raise ValueError("Duplicate queue identity")
    if not items:
        raise ValueError("Empty review queue")
    if reuse_report:
        report = json.loads(Path(reuse_report).read_text(encoding="utf-8-sig"))
        mode = "existing_comparison_report"
        print("Reusing completed comparison report (no new comparison).",file=sys.stderr,flush=True)
    else:
        out.mkdir(parents=True)
        compare(queue_path,out/"comparison",comparison)
        report = json.loads((out/"comparison/ai_review_report.json").read_text(encoding="utf-8"))
        mode = "recomputed_comparison"
    records = {r["image_id"]:r for r in report["records"]}
    if len(records)!=len(report["records"]) or set(records)!=set(items) or report["summary"].get("comparison_images")!=len(items):
        raise ValueError("Incomplete comparison or mismatched queue identities")
    for k,item in items.items():
        for field in ("source_image_sha256","source_label_sha256"):
            if records[k].get(field)!=item.get(field):
                raise ValueError("Comparison report is stale: "+k)
    out.mkdir(parents=True,exist_ok=True)
    if reuse_report:
        (out/"reused_comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    order = sorted(items,key=lambda k:(rank(items[k],records[k]),items[k]["worker"],items[k]["image_name"]))
    (out/"overlays").mkdir()
    rows, counts = [], Counter()
    for n,k in enumerate(order,1):
        item,record = items[k],records[k]
        image,label = Path(item["source_image_path"]),Path(item["source_label_path"])
        if digest(image)!=item["source_image_sha256"] or digest(label)!=item["source_label_sha256"]:
            raise ValueError("Queue became stale: "+k)
        priority = rank(item,record)
        counts[priority]+=1
        filename=f"{n:03d}.jpg"
        tile(image,label,f'{item["worker"]}/{item["image_name"]}',size=(1280,440),instances=item["instances"]).save(out/"overlays"/filename,quality=88)
        if n % 25 == 0 or n == len(order):
            print(f"QC overlays: {n}/{len(order)} images",file=sys.stderr,flush=True)
        rows.append({"rank":n,"priority":priority,"worker":item["worker"],"image_name":item["image_name"],
                     "image_id":k,"issues":";".join(sorted({x["issue"] for x in record["flags"]}-{AGREEMENT})),
                     "proposals":len(record["alternative_operations"]),"status":"PENDING_HUMAN_QC","overlay":"overlays/"+filename})
    with (out/"qc_priority.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for start in range(0,len(rows),20):
        page=start//20+1
        cards=[]
        for row in rows[start:start+20]:
            title=html.escape(f'{row["rank"]}. P{row["priority"]} {row["worker"]}/{row["image_name"]}')
            issues=html.escape(row["issues"] or "No comparison warning; still review all visible objects")
            cards.append(f'<article><h3>{title}</h3><p>{issues}</p><a href="{row["overlay"]}"><img loading="lazy" src="{row["overlay"]}" alt="Original and draft polygon overlay"></a></article>')
        (out/f"page_{page:03d}.html").write_text('<!doctype html><meta charset="utf-8"><title>QC draft overlays</title><style>body{font:16px system-ui;max-width:1320px;margin:auto;background:#f5f5f5}article{background:white;padding:12px;margin:16px 0}img{width:100%;height:auto}</style><p><a href="index.html">Index</a> | Left: original; right: current candidate. No human approval.</p>'+"".join(cards),encoding="utf-8")
    pages=(len(rows)+19)//20
    links="".join(f'<li><a href="page_{i:03d}.html">Images {(i-1)*20+1}–{min(i*20,len(rows))}</a></li>' for i in range(1,pages+1))
    (out/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>Team QC handoff</title><h1>Team QC handoff — draft only</h1><p>P0: empty/invalid/class/missing; P1: rare classes and special vehicles; P2: other disagreement; P3: remaining images. Every image still needs review.</p><p><a href="qc_priority.csv">Priority CSV</a></p><ul>'+links+'</ul>',encoding="utf-8")
    summary={"status":"READY_FOR_HUMAN_QC_NOT_TRAINING","images":len(rows),"priority_images":{str(i):counts[i] for i in range(4)},
             "comparison":report["summary"],"comparison_mode":mode,"human_approved_images":0,"labels_modified":False,
             "index":str(out/"index.html"),"priority_csv":str(out/"qc_priority.csv")}
    (out/"qc_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=ROOT/"data/review/automation")
    p.add_argument("--comparison",type=Path,default=ROOT/"data/review/team45_600_ai/xuat_yolo_seg_nhap")
    p.add_argument("--out",type=Path,default=ROOT/"data/review/automation/qc_handoff")
    p.add_argument("--reuse-report",type=Path,help="Reuse a completed comparison report after validating current candidate hashes")
    a=p.parse_args()
    out=a.out
    if out.exists():
        original=out
        n=2
        while out.exists():
            out=original.with_name(f"{original.name}_{n:02d}")
            n+=1
        print(f"Preserving previous output; using {out}",file=sys.stderr,flush=True)
    print(json.dumps(build(a.run_dir,a.comparison,out,reuse_report=a.reuse_report),ensure_ascii=True,indent=2))


if __name__=="__main__":
    main()
