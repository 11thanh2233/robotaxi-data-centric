#!/usr/bin/env python3
"""Audit and conservatively convert the 100-image Vietnam polygon dataset.

Raw labels are never edited. The four source classes are car, truck, bus and
motorcycle; motorcycle instances stay in the manual-review CSV until a person
confirms whether each mask is an unoccupied bike or a complete motorcyclist.
This module uses only the Python standard library so the audit can run offline.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
import shutil
import struct
from collections import Counter, defaultdict
from pathlib import Path

SOURCE_CLASSES = {0: "car", 1: "truck", 2: "bus", 3: "motorcycle"}
TARGET_CLASSES = ["Car", "Bus", "Truck", "Other vehicle", "Motorcycle", "Motorcyclist",
                  "Bicycle", "Cyclist", "Pedestrian", "Sign", "Traffic light"]
MAPPING = {0: 0, 1: 2, 2: 1}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = ["#ff4d4d", "#57d163", "#429bff", "#ffb020"]


def image_size(path: Path) -> tuple[int, int]:
    """Read common image dimensions without decoding pixels."""
    with path.open("rb") as fh:
        data = fh.read(1 << 20)
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:3] == b"\xff\xd8\xff":
        i = 2
        while i + 4 <= len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            while i < len(data) and data[i] == 0xFF:
                i += 1
            if i >= len(data):
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            if i + 2 > len(data):
                break
            size = int.from_bytes(data[i:i+2], "big")
            if size < 2 or i + size > len(data):
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                return int.from_bytes(data[i+5:i+7], "big"), int.from_bytes(data[i+3:i+5], "big")
            i += size
    raise ValueError(f"unsupported or damaged image header: {path}")


def orientation(a, b, c, eps=1e-12):
    v = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    return 0 if abs(v) <= eps else (1 if v > 0 else -1)


def segments_intersect(a, b, c, d):
    o1, o2, o3, o4 = orientation(a,b,c), orientation(a,b,d), orientation(c,d,a), orientation(c,d,b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    def on(p, q, r):
        return min(p[0],r[0])-1e-12 <= q[0] <= max(p[0],r[0])+1e-12 and min(p[1],r[1])-1e-12 <= q[1] <= max(p[1],r[1])+1e-12
    return (o1 == 0 and on(a,c,b)) or (o2 == 0 and on(a,d,b)) or (o3 == 0 and on(c,a,d)) or (o4 == 0 and on(c,b,d))


def polygon_issues(points):
    # YOLO exporters may repeat the first vertex as the final vertex to show closure.
    # It is redundant for an implicitly closed polygon and creates a zero-length edge.
    points = list(points)
    while len(points) > 1 and points[-1] == points[0]:
        points.pop()
    compact = []
    for point in points:
        if not compact or point != compact[-1]:
            compact.append(point)
    points = compact
    issues = []
    if len(points) < 3:
        return ["fewer_than_3_points"]
    if any(not math.isfinite(x) or not math.isfinite(y) or x < 0 or x > 1 or y < 0 or y > 1 for x,y in points):
        issues.append("coordinate_out_of_range")
    if len(set(points)) < 3:
        issues.append("fewer_than_3_unique_points")
    twice_area = sum(x*points[(i+1)%len(points)][1]-points[(i+1)%len(points)][0]*y for i,(x,y) in enumerate(points))
    if abs(twice_area) <= 1e-14:
        issues.append("zero_area")
    n = len(points)
    for i in range(n):
        a,b = points[i], points[(i+1)%n]
        for j in range(i+1,n):
            if j == i or j == (i+1)%n or i == (j+1)%n:
                continue
            if segments_intersect(a,b,points[j],points[(j+1)%n]):
                issues.append("self_intersection")
                return issues
    return issues


def parse_label_line(line):
    vals = line.split()
    if not vals:
        return None, [], "empty"
    try:
        cls = int(vals[0]); nums = [float(v) for v in vals[1:]]
    except ValueError:
        return None, [], "not_numeric"
    if cls not in SOURCE_CLASSES:
        return cls, [], "invalid_class_id"
    if len(nums) < 6 or len(nums) % 2:
        return cls, [], "invalid_polygon_length"
    pts = list(zip(nums[::2], nums[1::2]))
    issues = polygon_issues(pts)
    return cls, pts, ";".join(issues)


def _svg_chart(counts, out, title="Class distribution"):
    width, height, left, top, row = 900, max(440, 100+len(counts)*31), 190, 50, 31
    maxval = max(counts.values(), default=1) or 1
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#fff"/><text x="20" y="28" font-size="20" font-family="sans-serif">{html.escape(title)}</text>']
    for i,(name,val) in enumerate(counts.items()):
        y = top+i*row
        color=COLORS[i%len(COLORS)]
        parts.append(f'<text x="15" y="{y+17}" font-size="14" font-family="sans-serif">{html.escape(str(name))}</text><rect x="{left}" y="{y}" width="{(width-left-60)*val/maxval:.1f}" height="21" fill="{color}"/><text x="{left+(width-left-60)*val/maxval+7:.1f}" y="{y+16}" font-size="14" font-family="sans-serif">{val}</text>')
    parts.append('</svg>')
    out.write_text("\n".join(parts), encoding="utf-8")


def audit_and_prepare(source: Path, out: Path, report_dir: Path):
    source = source.resolve(); out = out.resolve(); report_dir = report_dir.resolve()
    images_dir, labels_dir = source / "images", source / "labels"
    imgs = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    labels = sorted(labels_dir.rglob("*.txt"))
    by_stem = defaultdict(list)
    for p in imgs: by_stem[p.stem].append(p)
    counts, images_with_class, line_count = Counter(), Counter(), Counter()
    issues, manual, small_masks = [], [], []
    unsafe_images = set()
    image_hashes = defaultdict(list)
    approved = defaultdict(list)
    stats = {"images": len(imgs), "labels": len(labels), "paired_images": 0, "polygons": 0,
             "valid_polygons": 0, "errors": [], "source_instances": {SOURCE_CLASSES[k]: 0 for k in SOURCE_CLASSES},
             "target_instances_in_training": {name: 0 for name in TARGET_CLASSES}, "class_images": {SOURCE_CLASSES[k]: 0 for k in SOURCE_CLASSES},
             "small_masks_below_64px_at_640": 0, "exact_duplicate_groups": [], "manual_review_instances": 0,
             "training_images_used": 0, "images_excluded_for_review_or_polygon_errors": 0}
    label_stems = Counter(p.stem for p in labels)
    for stem,n in label_stems.items():
        if n > 1: issues.append({"file": stem, "line": "", "issue": "duplicate_label_stem"})
    for p in imgs:
        try:
            image_size(p)
            image_hashes[hashlib.sha256(p.read_bytes()).hexdigest()].append(p.name)
        except Exception as exc:
            issues.append({"file": p.name, "line": "", "issue": f"damaged_image:{exc}"})
    for lab in labels:
        if lab.stem not in by_stem:
            issues.append({"file":lab.name,"line":"","issue":"label_without_image"})
    for digest, paths in image_hashes.items():
        if len(paths) > 1: stats["exact_duplicate_groups"].append(paths)
    label_by_stem = defaultdict(list)
    for p in labels: label_by_stem[p.stem].append(p)
    for img in imgs:
        labs = label_by_stem.get(img.stem, [])
        if len(labs) != 1:
            issues.append({"file": img.name, "line": "", "issue": "missing_label" if not labs else "ambiguous_duplicate_label"})
            unsafe_images.add(img.name)
            continue
        stats["paired_images"] += 1
        try: w,h = image_size(img)
        except Exception:
            unsafe_images.add(img.name)
            continue
        for lineno,line in enumerate(labs[0].read_text(encoding="utf-8-sig").splitlines(),1):
            if not line.strip(): continue
            cls, pts, problem = parse_label_line(line)
            stats["polygons"] += 1
            if cls is None or cls not in SOURCE_CLASSES:
                issues.append({"file": img.name, "line": lineno, "issue": problem}); unsafe_images.add(img.name); continue
            counts[cls] += 1; line_count[cls] += 1
            if pts:
                # Polygon area converted to 640-long-edge scorer coordinates.
                a = abs(sum(x*pts[(i+1)%len(pts)][1]-pts[(i+1)%len(pts)][0]*y for i,(x,y) in enumerate(pts))) * w*h/2
                a *= (640/max(w,h))**2
                if a < 64:
                    stats["small_masks_below_64px_at_640"] += 1
                    small_masks.append({"image": img.name,"line":lineno,"source_class":SOURCE_CLASSES[cls],"area_at_640_px":round(a,3)})
            if problem and problem != "empty":
                issues.append({"file": img.name,"line":lineno,"issue":problem})
            if cls == 3:
                unsafe_images.add(img.name)
                stats["manual_review_instances"] += 1
                manual.append({"image":img.name,"label_file":labs[0].name,"line":lineno,"source_id":3,"source_class":"motorcycle","decision":"PENDING_HUMAN_REVIEW","target_id":"","target_class":"","reason":"Source mask may be bare motorcycle or combined rider+motorcycle; inspect original image and polygon."})
            elif not problem:
                target = MAPPING[cls]
                approved[img.name].append(f"{target} " + " ".join(line.split()[1:]))
                stats["valid_polygons"] += 1
                stats["target_instances_in_training"][TARGET_CLASSES[target]] += 1
            else:
                unsafe_images.add(img.name)
        for cls in counts:
            pass
    for cls in SOURCE_CLASSES:
        stats["source_instances"][SOURCE_CLASSES[cls]] = counts[cls]
    for img in imgs:
        labs = label_by_stem.get(img.stem, [])
        if labs:
            present=set()
            for line in labs[0].read_text(encoding="utf-8-sig").splitlines():
                p=line.split()
                if p:
                    try:
                        c=int(p[0]); present.add(c)
                    except ValueError: pass
            for c in present:
                if c in SOURCE_CLASSES: images_with_class[c] += 1
    stats["class_images"] = {SOURCE_CLASSES[k]: images_with_class[k] for k in SOURCE_CLASSES}
    # Emit clean, approved data only. Preserve coordinate text exactly as stored.
    stats["target_instances_in_training"] = {name: 0 for name in TARGET_CLASSES}
    stats["valid_polygons"] = 0
    for directory in (out/"images", out/"labels"):
        directory.mkdir(parents=True, exist_ok=True)
    # This is a generated output folder. Clear only generated image/label files so reruns cannot retain stale rows.
    for p in (out/"images").rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS: p.unlink()
    for p in (out/"labels").rglob("*.txt"):
        p.unlink()
    for img in imgs:
        if img.name in unsafe_images: continue
        if img.name not in approved and not label_by_stem.get(img.stem): continue
        shutil.copy2(img, out/"images"/img.name)
        (out/"labels"/(img.stem+".txt")).write_text("\n".join(approved[img.name])+(("\n") if approved[img.name] else ""),encoding="utf-8")
        for row in approved[img.name]:
            target_id = int(row.split(maxsplit=1)[0])
            stats["target_instances_in_training"][TARGET_CLASSES[target_id]] += 1
            stats["valid_polygons"] += 1
    yaml = "path: .\ntrain: images\nval: images\nnames:\n" + "".join(f"  {i}: {name}\n" for i,name in enumerate(TARGET_CLASSES))
    (out/"data.yaml").write_text(yaml,encoding="utf-8")
    stats["training_images_used"] = sum(1 for img in imgs if img.name not in unsafe_images and img.stem in label_by_stem)
    stats["images_excluded_for_review_or_polygon_errors"] = len(unsafe_images)
    stats["errors"] = issues
    out_manifest = {"source_root":str(source),"target_root":str(out),"source_classes":SOURCE_CLASSES,
                    "mapping":{str(k):{"source":SOURCE_CLASSES[k],"target_id":v,"target":TARGET_CLASSES[v]} for k,v in MAPPING.items()},
                    "excluded_source_class":{"id":3,"name":"motorcycle","policy":"manual review; excluded from training until adjudicated"},"audit":stats}
    (out/"manifest.json").write_text(json.dumps(out_manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    report_dir.mkdir(parents=True,exist_ok=True)
    with (report_dir/"vietnam100_manual_review.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(manual[0]) if manual else ["image","label_file","line","source_id","source_class","decision","target_id","target_class","reason"]); writer.writeheader();writer.writerows(manual)
    with (report_dir/"vietnam100_polygon_issues.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=["file","line","issue"]);writer.writeheader();writer.writerows(issues)
    with (report_dir/"vietnam100_small_masks.csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=["image","line","source_class","area_at_640_px"];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(small_masks)
    (report_dir/"vietnam100_audit.json").write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding="utf-8")
    _svg_chart(stats["target_instances_in_training"],out/"class_distribution.svg","Approved target instances in processed training data")
    _svg_chart({SOURCE_CLASSES[k]:counts[k] for k in SOURCE_CLASSES},report_dir/"vietnam100_source_distribution.svg","Audited source instances")
    cards=[]
    for img in imgs:
        if img.name in unsafe_images: continue
        if img.stem not in label_by_stem: continue
        try: w,h=image_size(img)
        except Exception: continue
        polys=[]
        for line in label_by_stem[img.stem][0].read_text(encoding="utf-8-sig").splitlines():
            cls,pts,problem=parse_label_line(line)
            if cls is None or not pts: continue
            points=" ".join(f"{x:.8f},{y:.8f}" for x,y in pts)
            polys.append(f'<polygon points="{points}" fill="{COLORS[cls]}" fill-opacity=".24" stroke="{COLORS[cls]}" stroke-width=".003" vector-effect="non-scaling-stroke"><title>{html.escape(SOURCE_CLASSES[cls])}</title></polygon>')
        cards.append(f'<article><h3>{html.escape(img.name)}</h3><div class="view"><img src="images/{html.escape(img.name)}"><svg viewBox="0 0 1 1" preserveAspectRatio="none">{"".join(polys)}</svg></div><p>{len(polys)} polygons · dimensions {w}×{h}</p></article>')
    (out/"polygon_contact_sheet.html").write_text('<!doctype html><meta charset="utf-8"><title>Vietnam 100 polygon review</title><style>body{font:14px system-ui;background:#eee;margin:20px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}article{background:white;padding:10px;border-radius:8px}.view{position:relative}.view img{width:100%;display:block}.view svg{position:absolute;inset:0;width:100%;height:100%}h3{font-size:14px;overflow-wrap:anywhere}</style><h1>Polygon contact sheet</h1><p>Source masks overlaid. Motorcycle class (red) requires human class review; no inference is made here.</p><main>'+''.join(cards)+'</main>',encoding="utf-8")
    return stats


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path("data/processed/thanhquang_vietnam100"))
    ap.add_argument("--report-dir",type=Path,default=Path("report/individual"))
    a=ap.parse_args(); result=audit_and_prepare(a.source,a.out,a.report_dir)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
