"""Run the local team-pool workflow without repeating inference or approving drafts.

Outputs are immutable per run; prepare copies and repairs DRAFT labels, finish
revalidates genuine human exports, and status reads the local audit.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from robotaxi_data.classes import CLASSES
from robotaxi_data.geometry import parse_polygon
from robotaxi_data.snapshot import decoded_hash, group_split
from review_team_pool import WORKERS, EXTS, digest, new_output, build_queue, export_workers
from repair_team45_600_polygon_v2 import repair

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "data" / "review"


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def source_images(source, worker):
    images = sorted(p for p in (source / worker).iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    if len(images) != 120 or len({p.stem.casefold() for p in images}) != 120:
        raise ValueError(f"{worker}: expected 120 unique source images")
    return images


def find_source(explicit, workers):
    paths = [explicit] if explicit else [ROOT / "gan_nhan_tong", ROOT / "gan_nhan_tong" / "gan_nhan_tong",
                                         Path("D:/gan_nhan_tong/gan_nhan_tong"), Path("D:/gan_nhan_tong"),
                                         Path.home() / "Downloads" / "gan_nhan_tong"]
    for p in paths:
        p = Path(p).resolve()
        if (p / "danh_sach.csv").is_file() and all((p / w).is_dir() for w in workers):
            return p
    raise ValueError("Raw pool not found; pass --source with danh_sach.csv and nguoi_X folders")


def candidate_complete(candidate, source, workers):
    if not candidate.is_dir():
        return False
    for w in workers:
        images = source_images(source, w)
        labels = candidate / w / "labels"
        expected = {p.stem for p in images}
        if {p.stem for p in labels.glob("*.txt")} != expected:
            return False
        if any(not (candidate / w / "images" / p.name).is_file() for p in images):
            return False
    return True


def find_candidate(explicit, source, workers):
    # Preserve a newer complete candidate when available; do not regenerate AI
    # masks just because old drafts exist. Never silently accept a partial batch.
    paths = [explicit] if explicit else [
        REVIEW / "team45_600_candidate_v4", REVIEW / "team45_600_candidate_v3",
        REVIEW / "team45_600_candidate_v2", REVIEW / "team45_600_candidate",
        REVIEW / "team45_600_ai" / "xuat_yolo_seg_nhap",
        REVIEW / "team45_600_ai" / "xuat_yolo_seg_nhap_v2",
    ]
    for p in paths:
        p = Path(p).resolve()
        if candidate_complete(p, source, workers):
            return p
    raise ValueError("No complete DRAFT candidate found; pass --candidate pointing to worker/images and worker/labels")


def repair_label(text, width, height):
    output, edits, problems = [], [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        cls, _, issue = parse_polygon(line)
        if "self_intersection" in issue and set(issue.split(";")) <= {"self_intersection", "zero_area"}:
            try:
                replacement = repair(cls, line, width, height)
                if len(replacement) != 1:
                    raise ValueError("repair would change instance count")
                output.extend(replacement)
                edits.append({"line": n, "before": line, "after": replacement[0],
                              "reason": "raster_equivalent_repair", "changed_pixels": 0})
                continue
            except (ValueError, TypeError, RuntimeError) as exc:
                problems.append({"line": n, "issue": issue, "reason": str(exc)})
        elif issue:
            problems.append({"line": n, "issue": issue})
        output.append(line)
    return output, edits, problems


def prepare(source, candidate, run, workers):
    source, candidate = Path(source).resolve(), Path(candidate).resolve()
    workers = tuple(workers)
    run = new_output(run, source, candidate)
    if not workers or len(set(workers)) != len(workers) or set(workers) - set(WORKERS):
        raise ValueError("Invalid worker selection")
    if not candidate_complete(candidate, source, workers):
        raise ValueError("Incomplete candidate; no output created")
    # Preflight all pairs before writing anything. Source images remain read-only.
    pairs = []
    for worker in workers:
        for image in source_images(source, worker):
            label = candidate / worker / "labels" / (image.stem + ".txt")
            copied = candidate / worker / "images" / image.name
            image_hash = digest(image)
            if digest(copied) != image_hash:
                raise ValueError(f"Candidate/source hash mismatch: {worker}/{image.name}")
            with Image.open(image) as im:
                width, height = im.size
                im.verify()
            pairs.append((worker, image, label, width, height, image_hash))
    run.mkdir(parents=True)
    repaired = run / "candidate"
    stats = Counter()
    classes = Counter()
    per_worker = defaultdict(Counter)
    tasks, changes, hashes = [], [], defaultdict(list)
    for worker, image, label, width, height, image_hash in pairs:
        out_image = repaired / worker / "images" / image.name
        out_label = repaired / worker / "labels" / label.name
        out_image.parent.mkdir(parents=True, exist_ok=True)
        out_label.parent.mkdir(parents=True, exist_ok=True)
        old_hash = digest(label)
        lines, edits, problems = repair_label(label.read_text(encoding="utf-8-sig"), width, height)
        shutil.copy2(image, out_image)
        out_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        flags = ["REVIEW_ALL_VISIBLE_INSTANCES"]
        group = image.stem.split("__", 1)[0]
        counts = Counter()
        for line in lines:
            cls, _, issue = parse_polygon(line)
            if issue:
                stats["invalid_polygons"] += 1
                per_worker[worker]["invalid_polygons"] += 1
            else:
                counts[cls] += 1
        classes.update(counts)
        if not lines:
            flags.append("EMPTY_LABEL_CHECK_MISSING_OBJECTS")
            stats["empty_labels"] += 1
            per_worker[worker]["empty_labels"] += 1
        if group in {"bagac", "xichlo", "dau_keo"} or any(counts[i] for i in (3, 9, 10)):
            flags.append("TWO_REVIEWERS_REQUIRED")
        if group in {"dem", "mua", "nga_tu_toi"}:
            flags.append("LOW_VISIBILITY")
        if any(counts[i] for i in (4, 5, 6, 7, 8)):
            flags.append("RIDER_ASSOCIATION_REVIEW")
        if edits:
            flags.append("REPAIRED_GEOMETRY_REVIEW")
        if problems:
            flags.append("UNRESOLVED_POLYGON")
        priority = 0 if not lines or problems else 1 if "TWO_REVIEWERS_REQUIRED" in flags else 2 if edits or "RIDER_ASSOCIATION_REVIEW" in flags else 3
        stats.update(images=1, polygons=len(lines), repaired_polygons=len(edits))
        per_worker[worker].update(images=1, polygons=len(lines), repaired_polygons=len(edits))
        identity = f"{worker}/{image.name}"
        hashes[decoded_hash(image)].append(identity)
        tasks.append({"worker":worker, "image_name":image.name, "priority":priority, "polygons":len(lines),
                      "flags":";".join(flags), "status":"MANUAL_REVIEW", "image_sha256":image_hash,
                      "old_label_sha256":old_hash, "candidate_label_sha256":digest(out_label)})
        if edits or problems:
            changes.append({"image":identity, "edits":edits, "unresolved":problems})
    duplicate_groups = [ids for ids in hashes.values() if len(ids) > 1]
    duplicate_ids = {x for ids in duplicate_groups for x in ids}
    for t in tasks:
        if f"{t['worker']}/{t['image_name']}" in duplicate_ids:
            t["flags"] += ";EXACT_DUPLICATE_REVIEW"
            t["priority"] = min(t["priority"], 1)
    tasks.sort(key=lambda t:(t["priority"], t["worker"], t["image_name"]))
    with (run / "review_tasks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(tasks[0]))
        w.writeheader()
        w.writerows(tasks)
    save_json(run / "repair_audit.json", {"status":"DRAFT", "changes":changes, "exact_duplicate_groups":duplicate_groups})
    queue = run / "queue"
    result = build_queue(source, repaired, queue, workers)
    (run / "exports").mkdir()
    summary = {"status":"MANUAL_REVIEW", "training_status":"NOT_READY_FOR_TRAINING", "source":str(source),
               "input_candidate":str(candidate), "workers":list(workers), "images":stats["images"],
               "polygons":stats["polygons"], "repaired_polygons":stats["repaired_polygons"],
               "invalid_polygons":stats["invalid_polygons"], "empty_labels":stats["empty_labels"],
               "class_counts":{name:classes[i] for i,name in enumerate(CLASSES)},
               "exact_duplicate_groups":len(duplicate_groups), "human_approved_images":0,
               "worker_stats":{k:dict(v) for k,v in per_worker.items()},
               "review_ui":result["ui"], "review_tasks":str(run / "review_tasks.csv"),
               "exports_dir":str(run / "exports")}
    save_json(run / "prepare_summary.json", summary)
    return summary


def finish(run, exports=None):
    run = Path(run).resolve()
    summary = json.loads((run / "prepare_summary.json").read_text(encoding="utf-8"))
    exports = Path(exports).resolve() if exports else run / "exports"
    if not exports.is_dir():
        raise ValueError("Exports folder missing")
    # Every finish creates a fresh output; keep past results for comparison.
    n = 1
    while (run / f"reviewed_{n:03d}").exists():
        n += 1
    out = run / f"reviewed_{n:03d}"
    result = export_workers(run / "queue" / "review_queue.json", exports, out)
    result["output"] = str(out)
    result["expected_workers"] = summary["workers"]
    result["complete_workers"] = sorted(k for k,v in result["packages"].items() if v["status"] == "REVIEWED_WORKER_NOT_TRAINING_READY")
    result["all_selected_workers_packaged"] = set(result["complete_workers"]) == set(summary["workers"])
    save_json(out / "finish_summary.json", result)
    return result


def status(run):
    run = Path(run).resolve()
    result = {"prepare":json.loads((run / "prepare_summary.json").read_text(encoding="utf-8"))}
    files = sorted(run.glob("reviewed_*/finish_summary.json"))
    if files:
        result["latest_finish"] = json.loads(files[-1].read_text(encoding="utf-8"))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--source", type=Path)
    a.add_argument("--candidate", type=Path)
    a.add_argument("--run-dir", type=Path, default=REVIEW / "automation")
    a.add_argument("--worker", action="append", choices=WORKERS)
    b = sub.add_parser("finish")
    b.add_argument("--run-dir", type=Path, default=REVIEW / "automation")
    b.add_argument("--exports", type=Path)
    c = sub.add_parser("status")
    c.add_argument("--run-dir", type=Path, default=REVIEW / "automation")
    args = p.parse_args(argv)
    try:
        if args.command == "prepare":
            workers = args.worker or WORKERS
            source = find_source(args.source, workers)
            candidate = find_candidate(args.candidate, source, workers)
            result = prepare(source, candidate, args.run_dir, workers)
        elif args.command == "finish":
            result = finish(args.run_dir, args.exports)
        else:
            result = status(args.run_dir)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
