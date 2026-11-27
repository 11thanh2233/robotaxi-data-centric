#!/usr/bin/env python3
"""Build a combined 11-class dataset only from explicitly signed SAFE image-QC rows.

The generated Vietnam Traffic QC starts MANUAL_REVIEW for every non-test image.
Changing that requires a human reviewer, timestamp, image-completeness attestation,
and per-instance mappings for every source class the converter cannot map directly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from collections import defaultdict
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import audit_vietnamtraffic as vt
from prepare_vietnam_seg_review_100 import parse_label_line as parse_v100

TARGETS = vt.TARGETS
VT_DIRECT = {1: 1, 2: 0}  # source Bus -> target Bus; source Car -> target Car
VT_ALLOWED_REVIEWED = {0: {6, 7}, 3: {4, 5}, 4: {8}}


def _read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _load_qc(path: Path):
    rows = _read_csv(path)
    result = {}
    for row in rows:
        key=(row.get("source_split", ""), row.get("image_name", ""))
        if key in result:
            raise ValueError(f"duplicate QC row: {key}")
        result[key]=row
    return result


def _attested_safe(row):
    from robotaxi_data.review import load_review
    try:
        record = load_review(row.get('review_record') or '{}')
        return record.get('schema_version') == 2 and record.get('qc_status') == 'SAFE'
    except (ValueError, TypeError, AttributeError):
        return False


def build_vietnam100_qc(old_source: Path, old_processed: Path, report_dir: Path):
    """Create a non-destructive QC template; never assumes the phase-1 candidates are visually safe."""
    path=report_dir/"vietnam100_image_qc.csv"
    if path.exists(): return path
    source_manifest=old_source/"manifest.csv"
    if not source_manifest.exists(): raise FileNotFoundError(source_manifest)
    manifest=_read_csv(source_manifest)
    polygon_issues=defaultdict(list)
    manual_path=report_dir/"vietnam100_manual_review.csv"
    moto_counts=Counter()
    if manual_path.exists():
        for row in _read_csv(manual_path): moto_counts[row.get("image","")]+=1
    processed={p.name for p in (old_processed/"images").glob("*") if p.is_file()}
    rows=[]
    for row in manifest:
        rel=row.get("image_path","")
        image_name=Path(rel).name if rel else ""
        split=row.get("source_split","")
        label_rel=row.get("label_path","")
        if label_rel:
            raw_label=old_source/label_rel
            try:
                for line_no,line in enumerate(raw_label.read_text(encoding="utf-8-sig").splitlines(),1):
                    if not line.strip(): continue
                    _,_,problem=parse_v100(line)
                    if problem: polygon_issues[image_name].append(f"line {line_no}: {problem}")
            except OSError as exc:
                polygon_issues[image_name].append(f"raw_label_unreadable: {exc}")
        if split=="test": status,reason="EXCLUDE","Source dataset test split held out from training."
        elif polygon_issues.get(image_name):
            status,reason="EXCLUDE",";".join(sorted(set(polygon_issues[image_name])))
        else:
            status,reason="MANUAL_REVIEW","No human image-level completeness review; confirm all target objects and unresolved motorcycle instances."
        rows.append({"image_name":image_name,"source_split":split,"candidate_in_phase1_processed":"yes" if image_name in processed else "no",
                     "visible_source_classes":"","mapped_target_classes":"Car;Bus;Truck","unresolved_instances":moto_counts[image_name],
                     "polygon_errors":";".join(sorted(set(polygon_issues.get(image_name,[])))),"qc_status":status,"reason":reason,
                     "reviewer":"","reviewed_at":"","reviewed_instance_mappings":"{}"})
    report_dir.mkdir(parents=True,exist_ok=True)
    vt._write_csv(path,rows)
    return path


def _yaml_text():
    return "path: .\ntrain: images\nval: images\nnames:\n" + "".join(f"  {i}: {name}\n" for i,name in enumerate(TARGETS))


def _write_target_chart(counts, out: Path):
    width,left,top,row=900,200,48,30
    height=top+len(TARGETS)*row+30
    peak=max(counts.values(),default=1) or 1
    items=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><text x="16" y="26" font-size="18" font-family="sans-serif">Combined target class distribution</text>']
    colors=["#4f8ef7","#20a778","#f0a32d","#9a69d0"]
    for i,name in enumerate(TARGETS):
        y=top+i*row;val=counts[i]
        bar=(width-left-60)*val/peak
        items.append(f'<text x="10" y="{y+17}" font-size="13" font-family="sans-serif">{i} {html.escape(name)}</text><rect x="{left}" y="{y}" width="{bar:.1f}" height="20" fill="{colors[i%len(colors)]}"/><text x="{left+bar+6:.1f}" y="{y+15}" font-size="12" font-family="sans-serif">{val}</text>')
    items.append("</svg>")
    out.write_text("\n".join(items),encoding="utf-8")


def _convert_vt_label(label_path: Path, qc: dict):
    source_names=["Bicycle","Bus","Car","Motorbike","Person"]
    try: overrides=json.loads(qc.get("reviewed_instance_mappings") or "{}")
    except json.JSONDecodeError as exc: raise ValueError(f"invalid reviewed_instance_mappings in {label_path}") from exc
    rows=[]
    lines=label_path.read_text(encoding="utf-8-sig").splitlines()
    for line_no,line in enumerate(lines,1):
        if not line.strip(): continue
        cls,pts,problem=vt.parse_polygon(line,5)
        if problem or cls is None or not pts:
            raise ValueError(f"{label_path}:{line_no}: {problem or 'invalid polygon'}")
        if cls in VT_DIRECT:
            target=VT_DIRECT[cls]
        else:
            raw=overrides.get(str(line_no))
            if raw is None:
                raise ValueError(f"{label_path}:{line_no}: source {source_names[cls]} needs an instance review mapping")
            try: target=int(raw)
            except (TypeError,ValueError) as exc: raise ValueError(f"{label_path}:{line_no}: target id is not an integer") from exc
            if target not in VT_ALLOWED_REVIEWED[cls]:
                raise ValueError(f"{label_path}:{line_no}: source {source_names[cls]} cannot safely map to target {target}")
        rows.append(f"{target} " + " ".join(line.split()[1:]))
    if not rows:
        raise ValueError(f"empty annotation file cannot be accepted as SAFE: {label_path}")
    return rows


def _label_v100(label_path: Path):
    rows=[]
    for line_no,line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(),1):
        if not line.strip(): continue
        cls,pts,problem=vt.parse_polygon(line,11)
        if problem or cls not in (0,1,2) or not pts:
            raise ValueError(f"{label_path}:{line_no}: non-approved target annotation {problem or cls}")
        rows.append(line)
    if not rows:
        raise ValueError(f"empty annotation file cannot be accepted as SAFE: {label_path}")
    return rows


def prepare_combined(vt_root, old_source, old_processed, report_dir, out, make_zip=True):
    from robotaxi_data.snapshot import build_snapshot
    return build_snapshot(vt_root, old_source, old_processed, report_dir, out, make_zip)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vietnamtraffic",type=Path,required=True)
    ap.add_argument("--vietnam100-source",type=Path,required=True)
    ap.add_argument("--vietnam100-processed",type=Path,required=True)
    ap.add_argument("--report-dir",type=Path,default=Path("report/individual"))
    ap.add_argument("--out",type=Path,default=Path("data/processed/thanhquang_combined_11class"))
    ap.add_argument("--no-zip",action="store_true")
    args=ap.parse_args()
    result,_,_=prepare_combined(args.vietnamtraffic,args.vietnam100_source,args.vietnam100_processed,args.report_dir,args.out,not args.no_zip)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
