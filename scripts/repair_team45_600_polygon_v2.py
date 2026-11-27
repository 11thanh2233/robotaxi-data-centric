"""Recover self-intersections as new DRAFT candidates without convex hulls."""
from __future__ import annotations
import argparse
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from robotaxi_data.geometry import parse_polygon
from robotaxi_data.yolo_seg import rasterize, mask_to_polygon, format_line
from robotaxi_data.review import sha256


def repair(class_id, line, width=640, height=640):
    points = np.asarray(list(map(float, line.split()[1:]))).reshape(-1, 2) * (width, height)
    before = rasterize([points], width, height)
    candidate = format_line(class_id, mask_to_polygon(before), width, height)
    _, pts, issue = parse_polygon(candidate)
    if issue:
        raise ValueError(issue)
    after = rasterize([np.asarray(pts) * (width, height)], width, height)
    if np.any(before != after):
        raise ValueError('repair changes rasterized visible pixels')
    return [candidate]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('data/review/team45_600_ai/xuat_yolo_seg_nhap'))
    ap.add_argument('--out', type=Path, default=Path('data/review/team45_600_candidate'))
    args = ap.parse_args(argv)
    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source in out.parents or out in source.parents or out.exists():
        ap.error('output must be a new directory separate from the original drafts')
    shutil.copytree(source, out)
    changes, failures = [], []
    for label in sorted(out.glob('*/labels/*.txt')):
        image = next((out / label.relative_to(out).parts[0] / 'images').glob(label.stem + '.*'))
        with Image.open(image) as im:
            w, h = im.size
        lines = label.read_text(encoding='utf-8').splitlines()
        result = []
        for number, line in enumerate(lines, 1):
            cls, _, issue = parse_polygon(line)
            if 'self_intersection' not in issue:
                result.append(line)
                continue
            try:
                replacement = repair(cls, line, w, h)
                result.extend(replacement)
                changes.append({'file':label.relative_to(out).as_posix(), 'source_instance_id':str(number),
                    'before':line, 'after':replacement, 'reason':'raster_equivalent_self_intersection_repair',
                    'changed_pixels':0, 'status':'DRAFT_REQUIRES_VISUAL_AND_HUMAN_REVIEW'})
            except ValueError as exc:
                result.append(line)
                failures.append({'file':label.relative_to(out).as_posix(), 'line':number, 'reason':str(exc)})
        label.write_text('\n'.join(result) + ('\n' if result else ''), encoding='utf-8')
    manifest = []
    for worker in sorted(out.glob('nguoi_*')):
        if not worker.is_dir(): continue
        archive = out / (worker.name + '_CANDIDATE_DRAFT.zip')
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            for p in sorted(worker.rglob('*')):
                if p.is_file():
                    z.write(p,p.relative_to(worker))
                    manifest.append({'path':p.relative_to(out).as_posix(),'sha256':sha256(p)})
    payload={'source':str(source),'status':'DRAFT','changes':changes,'failures':failures,'manifest':manifest}
    (out/'candidate_audit.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps({'changed':len(changes),'failures':len(failures),'out':str(out)}))
    return int(bool(failures))

if __name__ == '__main__':
    raise SystemExit(main())
