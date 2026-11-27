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
    if row.get("qc_status", "").strip().upper() != "SAFE":
        return False
    if not row.get("reviewer", "").strip() or not row.get("reviewed_at", "").strip():
        return False
    return True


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


def prepare_combined(vt_root: Path, old_source: Path, old_processed: Path, report_dir: Path, out: Path, make_zip=True):
    vt_root,old_source,old_processed,report_dir,out=map(lambda p:p.resolve(),(vt_root,old_source,old_processed,report_dir,out))
    vt_qc_path=report_dir/"vietnamtraffic_image_qc.csv"
    old_qc_path=build_vietnam100_qc(old_source,old_processed,report_dir)
    if not vt_qc_path.exists(): raise FileNotFoundError(f"run audit_vietnamtraffic.py first: {vt_qc_path}")
    if not old_qc_path.exists():
        raise FileNotFoundError(f"review manifest is required; generate {old_qc_path} and attest image-level completeness before combining")
    vt_qc,old_qc=_load_qc(vt_qc_path),_load_qc(old_qc_path)
    source_names=vt.read_names(vt_root/"data.yaml")
    if source_names != ["Bicycle","Bus","Car","Motorbike","Person"]:
        raise ValueError(f"source class order changed: {source_names}")
    out_images,out_labels=out/"images",out/"labels"
    out_images.mkdir(parents=True,exist_ok=True);out_labels.mkdir(parents=True,exist_ok=True)
    for p in out_images.iterdir():
        if p.is_file() and p.suffix.lower() in vt.EXTS: p.unlink()
    for p in out_labels.glob("*.txt"): p.unlink()
    outputs=[]; decisions=[]; class_counts=Counter(); source_class_counts=Counter(); source_image_counts=Counter(); excluded_test=0; errors=[]

    # Vietnam source: only train and valid splits. Test is deliberately never looked up for copying.
    names=source_names
    source_target_counts=Counter()
    for split in ("train","valid"):
        for image in sorted(p for p in (vt_root/split/"images").glob("*") if p.is_file() and p.suffix.lower() in vt.EXTS):
            q=vt_qc.get((split,image.name))
            if q is None:
                decisions.append({"source":"vietnamtraffic","source_split":split,"image_name":image.name,"decision":"EXCLUDE","reason":"missing QC row"});continue
            if not _attested_safe(q):
                if q.get("qc_status","").upper()=="EXCLUDE": decision="EXCLUDE"
                else: decision="MANUAL_REVIEW"
                decisions.append({"source":"vietnamtraffic","source_split":split,"image_name":image.name,"decision":decision,"reason":q.get("reason","")});continue
            label=vt_root/split/"labels"/(image.stem+".txt")
            try:
                mapped=_convert_vt_label(label,q)
                out_name="vt5__"+image.name
                if (out_images/out_name).exists() or any(x["image_name"]==out_name for x in outputs): raise ValueError(f"output name collision: {out_name}")
                shutil.copy2(image,out_images/out_name)
                (out_labels/(Path(out_name).stem+".txt")).write_text("\n".join(mapped)+"\n",encoding="utf-8")
                outputs.append({"source":"vietnamtraffic","source_split":split,"image_name":out_name,"source_image":str(image),"source_label":str(label),"qc_status":"SAFE","reviewer":q["reviewer"],"reviewed_at":q["reviewed_at"],"source_sha256":hashlib.sha256(image.read_bytes()).hexdigest()})
                source_image_counts["vietnamtraffic"]+=1
                for row in mapped:
                    target_id=int(row.split()[0]);class_counts[target_id]+=1;source_target_counts[("vietnamtraffic",target_id)]+=1
                for line in label.read_text(encoding="utf-8-sig").splitlines():
                    if line.strip(): source_class_counts[names[int(line.split()[0])]]+=1
            except Exception as exc:
                errors.append({"source":"vietnamtraffic","image_name":image.name,"error":str(exc)})
                decisions.append({"source":"vietnamtraffic","source_split":split,"image_name":image.name,"decision":"EXCLUDE","reason":str(exc)})
    # Record every source test image as excluded without reading/copying its annotation into output.
    for image in sorted(p for p in (vt_root/"test"/"images").glob("*") if p.is_file() and p.suffix.lower() in vt.EXTS):
        excluded_test+=1
        decisions.append({"source":"vietnamtraffic","source_split":"test","image_name":image.name,"decision":"EXCLUDE","reason":"held-out source test split"})

    # Legacy candidate source: retain all phase-1 outputs; include only signed SAFE QC rows.
    old_image_dir=old_processed/"images"
    for (old_split,image_name),q in sorted(old_qc.items()):
        image=old_image_dir/image_name
        if not _attested_safe(q):
            decision=q.get("qc_status","MANUAL_REVIEW").upper()
            decisions.append({"source":"vietnam100","source_split":old_split,"image_name":image_name,"decision":decision if decision in {"EXCLUDE","MANUAL_REVIEW"} else "MANUAL_REVIEW","reason":q.get("reason","missing signed QC row")});continue
        if not image.exists():
            decisions.append({"source":"vietnam100","source_split":old_split,"image_name":image_name,"decision":"EXCLUDE","reason":"human SAFE row has no phase-1 processed candidate; regenerate through reviewed conversion"});continue
        label=old_processed/"labels"/(image.stem+".txt")
        try:
            mapped=_label_v100(label)
            out_name="v100__"+image.name
            if (out_images/out_name).exists() or any(x["image_name"]==out_name for x in outputs): raise ValueError(f"output name collision: {out_name}")
            shutil.copy2(image,out_images/out_name)
            (out_labels/(Path(out_name).stem+".txt")).write_text("\n".join(mapped)+"\n",encoding="utf-8")
            outputs.append({"source":"vietnam100","source_split":old_split,"image_name":out_name,"source_image":str(image),"source_label":str(label),"qc_status":"SAFE","reviewer":q["reviewer"],"reviewed_at":q["reviewed_at"],"source_sha256":hashlib.sha256(image.read_bytes()).hexdigest()})
            source_image_counts["vietnam100"]+=1
            for row in mapped:
                target_id=int(row.split()[0]);class_counts[target_id]+=1;source_target_counts[("vietnam100",target_id)]+=1
        except Exception as exc:
            errors.append({"source":"vietnam100","image_name":image.name,"error":str(exc)})
            decisions.append({"source":"vietnam100","source_split":q.get("source_split",""),"image_name":image.name,"decision":"EXCLUDE","reason":str(exc)})

    # Output contract and distributions.
    (out/"data.yaml").write_text(_yaml_text(),encoding="utf-8")
    manifest_fields=["source","source_split","image_name","source_image","source_label","qc_status","reviewer","reviewed_at","source_sha256"]
    with (out/"manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=manifest_fields);w.writeheader();w.writerows(outputs)
    class_dist=[{"target_id":i,"target_class":name,"instances":class_counts[i]} for i,name in enumerate(TARGETS)]
    _write=vt._write_csv
    _write(out/"class_distribution.csv",class_dist)
    _write(out/"source_distribution.csv",[{"source":name,"safe_images":source_image_counts[name],**{TARGETS[i]:source_target_counts[(name,i)] for i in range(11)}} for name in ("vietnamtraffic","vietnam100")])
    audit={"source_images_safe":dict(source_image_counts),"source_test_images_excluded":excluded_test,"safe_images":len(outputs),"class_instances":{TARGETS[i]:class_counts[i] for i in range(11)},
           "qc_decision_counts":dict(Counter(r["decision"] for r in decisions)),"mapping_errors":len(errors),"not_ready_reasons":[],"output_path":str(out),"zip_path":None}
    missing=[name for i,name in enumerate(TARGETS) if class_counts[i]==0]
    if not outputs: audit["not_ready_reasons"].append("No image has signed human SAFE QC; the image completeness and ambiguity reviews remain pending.")
    if missing: audit["not_ready_reasons"].append("Missing target classes: "+", ".join(missing))
    if errors: audit["not_ready_reasons"].append(f"{len(errors)} source image(s) failed conversion validation.")
    audit["training_status"]="NOT_READY_FOR_TRAINING" if audit["not_ready_reasons"] else "READY_FOR_DATA_REVIEW"
    (out/"manifest_qc.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf-8")
    _write_target_chart(class_counts,out/"class_distribution.svg")
    if make_zip and outputs and not errors and not audit["not_ready_reasons"]:
        zip_path=out.with_suffix(".zip")
        with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file() and p.name!="manifest_qc.json" and p.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp",".txt"} or (p.is_file() and p.name=="data.yaml"):
                    z.write(p,p.relative_to(out).as_posix())
        audit["zip_path"]=str(zip_path)
        (out/"manifest_qc.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf-8")
    _write(report_dir/"combined_image_decisions.csv",decisions)
    _write(report_dir/"combined_source_class_distribution.csv",[{"source_class":k,"instances":v} for k,v in source_class_counts.items()])
    return audit,outputs,decisions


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
