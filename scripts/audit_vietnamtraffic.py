#!/usr/bin/env python3
"""Audit the downloaded Vietnam Traffic 5Classes YOLO-seg export without editing it."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from prepare_vietnam_seg_review_100 import image_size, polygon_issues, segments_intersect

SPLITS = ("train", "valid", "test")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGETS = ["Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist", "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light"]
COLORS = ["#f3be24", "#54a9ff", "#50c878", "#ff6363", "#ed58c8"]


def read_names(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8-sig")
    match = re.search(r"(?ms)^names:\s*\[(.*?)\]\s*(?:\n|$)", text)
    if match:
        return [x.strip().strip("'\"") for x in match.group(1).split(",")]
    match = re.search(r"(?ms)^names:\s*\n((?:\s+\d+\s*:\s*[^\n]+\n?)+)", text)
    if match:
        rows = {int(i): name.strip().strip("'\"") for i, name in re.findall(r"(?m)^\s+(\d+)\s*:\s*(.+?)\s*$", match.group(1))}
        return [rows[i] for i in range(max(rows)+1)]
    raise ValueError(f"Could not read class names from {path}")


def parse_polygon(line: str, nc: int):
    fields = line.split()
    if not fields:
        return None, [], "empty_line"
    try:
        cls = int(fields[0])
        xy = [float(x) for x in fields[1:]]
    except ValueError:
        return None, [], "non_numeric_label"
    if not 0 <= cls < nc:
        return cls, [], "class_id_out_of_range"
    if len(xy) == 4:
        return cls, [], "detection_box_not_polygon"
    if len(xy) < 6 or len(xy) % 2:
        return cls, [], "invalid_polygon_coordinate_count"
    pts = list(zip(xy[::2], xy[1::2]))
    problems = polygon_issues(pts)
    return cls, pts, ";".join(problems)


def _dhash_distance(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): digest.update(chunk)
    return digest.hexdigest()


class BKTree:
    def __init__(self):
        self.root = None

    def add(self, value: int, payload: str):
        node = self.root
        if node is None:
            self.root = [value, [payload], {}]
            return
        while True:
            dist = (value ^ node[0]).bit_count()
            if dist == 0:
                node[1].append(payload)
                return
            if dist not in node[2]:
                node[2][dist] = [value, [payload], {}]
                return
            node = node[2][dist]

    def query(self, value: int, radius: int):
        if self.root is None:
            return []
        found, stack = [], [self.root]
        while stack:
            node = stack.pop()
            dist = (value ^ node[0]).bit_count()
            if dist <= radius:
                found.extend((dist, p) for p in node[1])
            stack.extend(child for d, child in node[2].items() if dist-radius <= d <= dist+radius)
        return found


def _read_hashes(path: Path | None):
    if not path or not path.exists():
        return {}, {}
    decoded, failures = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = Path(row["path"]).resolve()
            if row.get("decode_error"):
                failures[str(p)] = row["decode_error"]
            else:
                decoded[str(p)] = {"width": int(row["width"]), "height": int(row["height"]), "dhash": row["dhash"]}
    return decoded, failures


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def _contact_sheets(root: Path, dest: Path, groups: dict[str, list[dict]], max_pages: int = 2):
    dest.mkdir(parents=True, exist_ok=True)
    index = ["<!doctype html><meta charset='utf-8'><title>Vietnam Traffic review sheets</title><h1>Vietnam Traffic polygon review sheets</h1>",
             "<p>These are automated contact sheets. They are not evidence of human visual approval.</p><ul>"]
    for name, rows in groups.items():
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        pages_dir = dest / slug
        pages_dir.mkdir(parents=True, exist_ok=True)
        # Remove stale page files from older audit runs that generated full-dataset sheets.
        for old_page in pages_dir.glob("page*.html"):
            old_page.unlink()
        page_size = 32
        cap=page_size*max_pages
        stride=max(1,len(rows)//cap)
        sample=rows[::stride][:cap]
        n_pages = max(1, (len(sample)+page_size-1)//page_size)
        index.append(f"<li><b>{html.escape(name)}</b>: {len(rows)} images; showing {len(sample)} example(s) on {n_pages} page(s) <a href='{slug}/page001.html'>open</a>. Full list is in vietnamtraffic_image_qc.csv.</li>")
        for page_idx in range(n_pages):
            chunk = sample[page_idx*page_size:(page_idx+1)*page_size]
            cards = []
            for row in chunk:
                source_image = Path(row["absolute_image"])
                img_url = source_image.as_uri()
                label_path = Path(row["absolute_label"])
                shapes = []
                try:
                    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
                        cls, pts, problem = parse_polygon(line, 5)
                        if cls is None or not pts:
                            continue
                        poly_points = " ".join(f"{x:.8f},{y:.8f}" for x,y in pts)
                        color = COLORS[cls]
                        shapes.append(f"<polygon points='{poly_points}' fill='{color}' fill-opacity='.22' stroke='{color}' stroke-width='.003'><title>class {cls}</title></polygon>")
                except OSError:
                    pass
                cards.append(f"<article><h3>{html.escape(row['image_name'])}</h3><div class='frame'><img src='{html.escape(img_url, quote=True)}'><svg viewBox='0 0 1 1' preserveAspectRatio='none'>{''.join(shapes)}</svg></div><small>split={row['source_split']} · instances={row['instance_count']} · groups={html.escape(row['review_groups'])}</small></article>")
            prev_link = f"<a href='page{page_idx:03d}.html'>Previous</a>" if page_idx else ""
            next_link = f"<a href='page{page_idx+2:03d}.html'>Next</a>" if page_idx+1 < n_pages else ""
            page = "<!doctype html><meta charset='utf-8'><title>Review</title><style>body{font:14px system-ui;background:#eee;margin:16px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}article{background:white;padding:8px}h3{font-size:12px;overflow-wrap:anywhere}.frame{position:relative}.frame img{display:block;width:100%}.frame svg{position:absolute;inset:0;width:100%;height:100%}</style><h1>Automated preview · not human reviewed</h1><nav>"+prev_link+" "+next_link+"</nav><main>"+"".join(cards)+"</main>"
            (pages_dir / f"page{page_idx+1:03d}.html").write_text(page, encoding="utf-8")
    index.append("</ul>")
    (dest / "index.html").write_text("\n".join(index), encoding="utf-8")


def audit_dataset(root: Path, report_dir: Path, decoded_hashes: Path | None = None):
    root, report_dir = root.resolve(), report_dir.resolve()
    names = read_names(root / "data.yaml")
    if len(names) != 5:
        raise ValueError(f"Expected exactly 5 source class names; found {len(names)}")
    decoded, decode_failures = _read_hashes(decoded_hashes)
    counts = Counter()
    image_class = Counter()
    split_images, split_labels = Counter(), Counter()
    all_rows, issues, small_masks = [], [], []
    exact = defaultdict(list)
    hash_records = []
    img_stems_global = defaultdict(list)
    lab_stems_global = defaultdict(list)
    suspicious_boundary_images = set()
    split_reasons = {}

    for split in SPLITS:
        imroot, labroot = root / split / "images", root / split / "labels"
        images = sorted(p for p in imroot.rglob("*") if p.is_file() and p.suffix.lower() in EXTS) if imroot.exists() else []
        labels = sorted(labroot.rglob("*.txt")) if labroot.exists() else []
        split_images[split], split_labels[split] = len(images), len(labels)
        by_stem = defaultdict(list)
        for p in images:
            by_stem[p.stem].append(p); img_stems_global[(split,p.stem)].append(p)
        labels_by_stem = defaultdict(list)
        for p in labels:
            labels_by_stem[p.stem].append(p); lab_stems_global[(split,p.stem)].append(p)
        for label in labels:
            if label.stem not in by_stem:
                issues.append({"split":split,"image_name":"","label_name":label.name,"line":"","issue":"label_without_image"})
        for image in images:
            image_key = (split, image.stem)
            matching_labels = labels_by_stem.get(image.stem, [])
            row = {"source_split":split,"image_name":image.name,"label_name":matching_labels[0].name if len(matching_labels)==1 else "",
                   "absolute_image":str(image),"absolute_label":str(matching_labels[0]) if len(matching_labels)==1 else "",
                   "instance_count":0,"visible_source_classes":"","review_groups":"","qc_status":"MANUAL_REVIEW","reason":""}
            row_issues=[]; present=set(); line_classes=[]; small_for_image=0
            if len(by_stem[image.stem]) > 1:
                row_issues.append("duplicate_image_stem")
            if len(matching_labels) != 1:
                row_issues.append("missing_label" if not matching_labels else "ambiguous_duplicate_label")
            try:
                if str(image.resolve()) in decode_failures:
                    raise ValueError("image_decode_failed: " + decode_failures[str(image.resolve())])
                width,height = image_size(image)
                hash_records.append((split,str(image),_sha256(image)))
                exact[hash_records[-1][2]].append({"split":split,"image_name":image.name,"path":str(image)})
            except Exception as exc:
                width=height=0
                row_issues.append(f"image_corrupt_or_unreadable:{str(exc)[:160]}")
            if len(matching_labels)==1:
                try:
                    lines=matching_labels[0].read_text(encoding="utf-8-sig").splitlines()
                except (OSError,UnicodeError) as exc:
                    lines=[];row_issues.append(f"label_unreadable:{exc}")
                for line_no,line in enumerate(lines,1):
                    if not line.strip(): continue
                    cls,pts,problem=parse_polygon(line,len(names))
                    row["instance_count"]+=1
                    if cls is None or not 0<=cls<len(names):
                        row_issues.append(problem); issues.append({"split":split,"image_name":image.name,"label_name":matching_labels[0].name,"line":line_no,"issue":problem});continue
                    counts[(split,cls)]+=1;present.add(cls);line_classes.append(cls)
                    if problem:
                        row_issues.extend(problem.split(";"));suspicious_boundary_images.add(str(image))
                        issues.append({"split":split,"image_name":image.name,"label_name":matching_labels[0].name,"line":line_no,"issue":problem})
                    if pts and not problem and width and height:
                        area=abs(sum(x*pts[(i+1)%len(pts)][1]-pts[(i+1)%len(pts)][0]*y for i,(x,y) in enumerate(pts)))*width*height/2
                        area*= (640/max(width,height))**2
                        if area<64:
                            small_for_image+=1
                            small_masks.append({"source_split":split,"image_name":image.name,"label_name":matching_labels[0].name,"line":line_no,"source_id":cls,"source_class":names[cls],"area_at_640_px":round(area,3)})
            for cls in present: image_class[(split,cls)]+=1
            row["visible_source_classes"]=";".join(names[c] for c in sorted(present))
            row["mapped_target_classes"]=";".join(("Car" if c==2 else "Bus") for c in sorted(present) if c in (1,2))
            row["unresolved_instances"]=sum(1 for c in line_classes if c in (0,3,4))
            row["polygon_errors"]=";".join(sorted(set(row_issues)))
            groups=[]
            if 3 in present and 4 in present: groups.append("Motorbike + Person")
            if 0 in present and 4 in present: groups.append("Bicycle + Person")
            if 4 in present and 3 not in present and 0 not in present: groups.append("Person-only annotations (not visually confirmed independent)")
            if row["instance_count"]>=20: groups.append("Crowded annotations (>=20 instances)")
            if row_issues or small_for_image: groups.append("Polygon errors or small masks")
            if 3 in present and 4 not in present: groups.append("Motorbike without Person annotation")
            if 0 in present and 4 not in present: groups.append("Bicycle without Person annotation")
            if split=="test":
                row["qc_status"]="EXCLUDE";row["reason"]="Held-out source test split; never eligible for training/combined dataset. Automated audit only; not human visual review."
            elif row_issues:
                row["qc_status"]="EXCLUDE";row["reason"]=";".join(sorted(set(row_issues)))
            else:
                row["qc_status"]="MANUAL_REVIEW";row["reason"]="No signed human image-level completeness review; missing target objects/classes cannot be ruled out. Ambiguous source classes: "+(", ".join(names[c] for c in sorted(present & {0,3,4})) or "none detected by annotation IDs")
            row["review_groups"]=";".join(groups) if groups else "General image completeness review"
            all_rows.append(row)
        print(f"audited {split}: {len(images)} images, {len(labels)} label files",flush=True)
    # Cross split duplicate stems are not permitted to leak into train/valid.
    for (split,stem),paths in list(img_stems_global.items()):
        if len(paths)>1:
            for p in paths: issues.append({"split":split,"image_name":p.name,"label_name":"","line":"","issue":"duplicate_image_stem"})
    exact_groups=[values for values in exact.values() if len(values)>1]
    exact_pair_keys=set()
    for group in exact_groups:
        paths=[x["path"] for x in group]
        for i,a in enumerate(paths):
            for b in paths[i+1:]: exact_pair_keys.add(frozenset((a,b)))
    decoded_map={str(Path(k).resolve()):v for k,v in decoded.items()}
    # dHash nearest neighbors across every split, using a BK-tree to avoid quadratic pair comparison.
    near_pairs=[];tree=BKTree();prior=[]
    for row in all_rows:
        info=decoded_map.get(str(Path(row["absolute_image"]).resolve()))
        if not info: continue
        value=int(info["dhash"],16)
        for dist,other in tree.query(value,4):
            if row["absolute_image"] != other and frozenset((row["absolute_image"],other)) not in exact_pair_keys:
                near_pairs.append({"image_a":other,"image_b":row["absolute_image"],"hamming_distance":dist,"split_a":Path(other).parts[-3],"split_b":row["source_split"]})
        tree.add(value,row["absolute_image"])
    # Exact or near duplicates require review, especially across train/valid splits.
    flagged_paths=set()
    for group in exact_groups:
        flagged_paths.update(x["path"] for x in group)
    for pair in near_pairs:
        flagged_paths.add(pair["image_a"]);flagged_paths.add(pair["image_b"])
    for row in all_rows:
        if row["absolute_image"] in flagged_paths and row["source_split"]!="test" and row["qc_status"]=="MANUAL_REVIEW":
            row["qc_status"]="MANUAL_REVIEW"
            row["reason"] += " Exact or near duplicate requires split/leakage adjudication."
    class_rows=[]
    for split in SPLITS:
        for cls,name in enumerate(names):
            class_rows.append({"source_split":split,"source_id":cls,"source_class":name,"instances":counts[(split,cls)],"images_with_class":image_class[(split,cls)]})
    # Hold out test rows and quarantine incomplete annotations by default. SAFE requires explicit human attestation.
    manual_rows=[]
    for row in all_rows:
        present=[x for x in row["visible_source_classes"].split(";") if x]
        for cls_id,name in enumerate(names):
            if name in {"Motorbike","Person","Bicycle"} and name in present:
                manual_rows.append({"image_name":row["image_name"],"source_split":row["source_split"],"source_class":name,"decision":"MANUAL_REVIEW","target_id":"","target_class":"","reason":"Cannot establish mask scope/occupancy or independent pedestrian status from class name and polygon alone."})
    qc_rows=[{k:row[k] for k in ("image_name","source_split","visible_source_classes","mapped_target_classes","unresolved_instances","polygon_errors","review_groups","instance_count","qc_status","reason")} | {"reviewer":"","reviewed_at":"","reviewed_instance_mappings":"{}"} for row in all_rows]
    report_dir.mkdir(parents=True,exist_ok=True)
    _write_csv(report_dir/"vietnamtraffic_class_distribution.csv",class_rows)
    _write_csv(report_dir/"vietnamtraffic_polygon_issues.csv",issues,["split","image_name","label_name","line","issue"])
    _write_csv(report_dir/"vietnamtraffic_small_masks.csv",small_masks,["source_split","image_name","label_name","line","source_id","source_class","area_at_640_px"])
    duplicate_rows=[]
    for group in exact_groups:
        group_id=hashlib.sha256("\0".join(sorted(x["path"] for x in group)).encode()).hexdigest()[:16]
        duplicate_rows.extend({"duplicate_type":"sha256_exact","group_size":len(group),"duplicate_group_id":group_id,**entry} for entry in group)
    for pair in near_pairs:
        duplicate_rows.append({"duplicate_type":"dhash_hamming_le_4","group_size":"","duplicate_group_id":"",**pair})
    _write_csv(report_dir/"vietnamtraffic_duplicate_images.csv",duplicate_rows,["duplicate_type","group_size","duplicate_group_id","split","image_name","path","image_a","image_b","split_a","split_b","hamming_distance"])
    _write_csv(report_dir/"vietnamtraffic_manual_review.csv",manual_rows,["image_name","source_split","source_class","decision","target_id","target_class","reason"])
    _write_csv(report_dir/"vietnamtraffic_image_qc.csv",qc_rows)
    groups=defaultdict(list)
    for row in all_rows:
        for group in row["review_groups"].split(";"):
            groups[group].append(row)
    _contact_sheets(root,report_dir/"vietnamtraffic_contact_sheets",groups)
    split_summary={}
    for split in SPLITS:
        states=Counter(r["qc_status"] for r in all_rows if r["source_split"]==split)
        split_summary[split]={"images":split_images[split],"labels":split_labels[split],"qc":dict(states),"class_instances":{names[i]:counts[(split,i)] for i in range(len(names))}}
    summary={"source_root":str(root),"data_yaml":str(root/"data.yaml"),"source_class_names_in_id_order":names,
             "declared_images":13792,"actual_images":sum(split_images.values()),"actual_labels":sum(split_labels.values()),
             "split_summary":split_summary,"label_or_polygon_lines":sum(counts.values()),"source_instances":{names[i]:sum(counts[(s,i)] for s in SPLITS) for i in range(len(names))},
             "coordinate_format":"YOLO polygon candidate; every non-empty line validated for class, even xy list, >=3 points and normalized coordinates; bbox-only lines rejected",
             "polygon_issue_lines":len(issues),"small_masks_below_64_at_640":len(small_masks),"sha256_duplicate_groups":len(exact_groups),
             "near_duplicate_pairs_dhash_le_4":len(near_pairs),"image_decode_failures":len(decode_failures),"decode_hash_audit_provided":bool(decoded_hashes and decoded_hashes.exists()),
             "human_visual_review_completed":False,"qc_counts":dict(Counter(r["qc_status"] for r in all_rows)),
             "mapping":{"Car":{"source_id":2,"target_id":0,"policy":"candidate direct mapping; image-level visual completeness still requires human approval"},
                        "Bus":{"source_id":1,"target_id":1,"policy":"candidate direct mapping; verify instance and image completeness"},
                        "Bicycle":{"source_id":0,"target_id":None,"policy":"manual review; bare bicycle vs cyclist mask unresolved"},
                        "Motorbike":{"source_id":3,"target_id":None,"policy":"manual review; bare motorcycle vs motorcyclist scope unresolved"},
                        "Person":{"source_id":4,"target_id":None,"policy":"manual review; rider/cyclist versus independent pedestrian unresolved"},
                        "Truck":{"source_id":None,"target_id":None,"policy":"not annotated"},"Other vehicle":{"source_id":None,"target_id":None,"policy":"not annotated"},
                        "Sign":{"source_id":None,"target_id":None,"policy":"not annotated"},"Traffic light":{"source_id":None,"target_id":None,"policy":"not annotated"}},
             "artifacts":{},"contact_sheet_groups":{k:len(v) for k,v in groups.items()}}
    (report_dir/"vietnamtraffic_audit.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    return summary,all_rows


def write_audit_md(summary: dict, report_path: Path):
    splits=summary["split_summary"]
    text=["# Vietnam Traffic 5Classes v1 audit", "", f"Source: `{summary['source_root']}` · license declared in local data.yaml/README: CC BY 4.0.",
          "", "## Files and format", "", f"Actual image/label files: {summary['actual_images']} / {summary['actual_labels']} (Roboflow declares {summary['declared_images']}).",
          "Labels are YOLO-seg polygons: IDs 0–4; remaining fields are x/y coordinate pairs. A full-file validation summary appears below. PNG/JPEG image decode checks are reported separately; header parse alone is not a full decode.",
          "", "| Split | Images | Label files | QC SAFE | MANUAL_REVIEW | EXCLUDE | Instances by source class |", "|---|---:|---:|---:|---:|---:|---|"]
    for split in SPLITS:
        s=splits[split];qc=s["qc"]
        counts=", ".join(f"{k} {v}" for k,v in s["class_instances"].items())
        text.append(f"| {split} | {s['images']} | {s['labels']} | {qc.get('SAFE',0)} | {qc.get('MANUAL_REVIEW',0)} | {qc.get('EXCLUDE',0)} | {counts} |")
    text += ["", "## Quality findings", "", f"- Polygon/parser issue rows: {summary['polygon_issue_lines']}",f"- Masks below 64 px at 640 scale: {summary['small_masks_below_64_at_640']}",f"- Exact SHA-256 duplicate groups: {summary['sha256_duplicate_groups']}",f"- Near-duplicate dHash pairs (Hamming ≤ 4): {summary['near_duplicate_pairs_dhash_le_4']}",f"- Image decode failures: {summary['image_decode_failures']}",
             "- No human has visually reviewed these images. Non-test images remain MANUAL_REVIEW by default because class-name/polygon checks cannot prove full target-object annotation completeness. Test-split images are EXCLUDE from training.",
             "", "## Source-to-target policy", "", "- Bicycle (0), Motorbike (3) and Person (4) remain unresolved pending instance-level visual review; never infer occupancy or merge masks automatically.",
             "- Car (2) → target Car (0), Bus (1) → target Bus (1) are candidate mappings only and do not establish image-level SAFE status.",
             "- Truck, Other vehicle, Sign and Traffic light are absent as source labels. They must remain unannotated/absent until real labels are added.",
             "", "## Contact sheets", "", "Automated HTML contact sheets are under `vietnamtraffic_contact_sheets/`. Groups include Motorbike + Person, Bicycle + Person, Person-only annotations, crowded annotations (heuristic: at least 20 instances), and polygon errors/small masks. The sheets are previews, not human review evidence.",
             "", "## Files", "", "- `vietnamtraffic_audit.json` — machine-readable totals and mappings.","- `vietnamtraffic_class_distribution.csv` — counts by split/class.","- `vietnamtraffic_polygon_issues.csv` — validation issues.","- `vietnamtraffic_small_masks.csv` — masks below scorer threshold.","- `vietnamtraffic_duplicate_images.csv` — exact and perceptual near-duplicates.","- `vietnamtraffic_manual_review.csv` — ambiguous instances.","- `vietnamtraffic_image_qc.csv` — image-level status; edit to SAFE only after a documented human review.",
             "", "The raw downloaded dataset was read only. No training images have been approved or copied by this audit."]
    report_path.write_text("\n".join(text)+"\n",encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--report-dir",type=Path,default=Path("report/individual"))
    ap.add_argument("--decode-hashes",type=Path,default=Path("report/individual/vietnamtraffic_image_decode_hashes.csv"))
    a=ap.parse_args()
    summary,_=audit_dataset(a.root,a.report_dir,a.decode_hashes)
    write_audit_md(summary,a.report_dir/"vietnamtraffic_audit.md")
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
