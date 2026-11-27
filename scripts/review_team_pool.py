"""Prepare portable worker review queues and export only fully reviewed batches."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from robotaxi_data.classes import CLASSES
from robotaxi_data.geometry import parse_polygon
from robotaxi_data.review import safe_gate, apply_operations, valid_timestamp
from robotaxi_data.check_labels import check_dir

WORKERS = tuple(f"nguoi_{i}" for i in range(1, 6))
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(item):
    return "|".join(item[k] for k in ("source_dataset", "source_split", "image_name"))


def new_output(out, *inputs):
    out = Path(out).resolve()
    if out.exists() or any(out == Path(p).resolve() or out in Path(p).resolve().parents or Path(p).resolve() in out.parents for p in inputs):
        raise ValueError("Output must be a new directory separate from all inputs")
    return out


def read_instances(label, cache=None):
    result = []
    for n, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        if cache is None:
            cls, pts, issue = parse_polygon(line)
        else:
            if line not in cache:
                cache[line] = parse_polygon(line)
            cls, pts, issue = cache[line]
        result.append({"line": n, "source_instance_id": str(n), "source_class_id": cls,
                       "source_class_name": CLASSES[cls] if type(cls) is int and 0 <= cls < len(CLASSES) else "UNKNOWN",
                       "points": pts if all(math.isfinite(x) for pt in pts for x in pt) else [],
                       "issue_flags": issue.split(";") if issue else []})
    return result


def build_queue(source, candidate, out, workers=WORKERS):
    source, candidate = Path(source).resolve(), Path(candidate).resolve()
    out = new_output(out, source, candidate)
    workers = tuple(workers)
    if not workers or len(set(workers)) != len(workers) or set(workers) - set(WORKERS):
        raise ValueError("Invalid worker selection")
    with (source / "danh_sach.csv").open(encoding="utf-8-sig", newline="") as f:
        meta = {(r.get("thu_muc"), r.get("file")): r for r in csv.DictReader(f)}
    records, assets = [], []
    for worker in workers:
        images = sorted(p for p in (source / worker).iterdir() if p.is_file() and p.suffix.lower() in EXTS)
        if len(images) != 120 or len({p.stem.casefold() for p in images}) != 120:
            raise ValueError(f"{worker}: expected 120 uniquely named images")
        labels = candidate / worker / "labels"
        if {p.stem for p in labels.glob("*.txt")} != {p.stem for p in images}:
            raise ValueError(f"{worker}: image/label mismatch")
        for p in images:
            label = labels / (p.stem + ".txt")
            copied = candidate / worker / "images" / p.name
            sha = digest(p)
            if digest(copied) != sha:
                raise ValueError(f"Candidate image differs from original: {p}")
            with Image.open(p) as im:
                w, h = im.size
                im.verify()
            instances = read_instances(label)
            flags = ["review_all_11_classes", "check_missing_masks"]
            metadata = meta.get((worker, p.name), {})
            if not metadata.get("nguon") or not metadata.get("giay_phep_tac_gia"):
                flags.append("source_or_license_missing")
            for instance in instances:
                flags.extend(instance["issue_flags"])
            if not instances:
                flags.append("empty_annotation_check_completeness")
            group = p.stem.split("__", 1)[0]
            double = group in {"bagac", "xichlo", "dau_keo"} or any(i["source_class_id"] in (3, 9, 10) for i in instances)
            if double:
                flags.append("two_reviewers_required")
            asset = Path("assets") / worker / p.name
            records.append({"source_dataset": f"Team pool {worker}", "source_split": "pool", "image_name": p.name,
                            "batch_id": worker, "worker": worker, "source_image_path": str(p),
                            "source_label_path": str(label), "source_image_sha256": sha,
                            "source_label_sha256": digest(label), "review_image_path": asset.as_posix(),
                            "width": w, "height": h, "source_class_names": list(CLASSES), "instances": instances,
                            "source_class_distribution": dict(Counter(i["source_class_name"] for i in instances)),
                            "issue_flags": sorted(set(flags)), "source_metadata": metadata,
                            "requires_two_reviewers": double, "qc_status": "MANUAL_REVIEW"})
            assets.append((p, asset))
    records.sort(key=lambda r: (r["worker"], bool(r["instances"]), not r["requires_two_reviewers"], r["image_name"]))
    out.mkdir(parents=True)
    for p, rel in assets:
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    payload = json.dumps({"schema_version": 2, "target_classes": list(CLASSES), "images": records}, ensure_ascii=False, allow_nan=False)
    (out / "review_queue.json").write_text(payload, encoding="utf-8")
    (out / "review_queue.js").write_text("window.HUMAN_REVIEW_DATA=" + payload + ";\n", encoding="utf-8")
    ui = Path(__file__).resolve().parents[1] / "tools/human_review"
    (out / "index.html").write_text((ui / "index.html").read_text(encoding="utf-8").replace("../../data/review/review_queue.js", "review_queue.js"), encoding="utf-8")
    version = hashlib.sha256(payload.encode()).hexdigest()[:16]
    (out / "review_state.js").write_text((ui / "review_state.js").read_text(encoding="utf-8").replace("robotaxi-human-review-state-v1", "robotaxi-team-pool-" + version), encoding="utf-8")
    return {"images": len(records), "workers": list(workers), "status": "MANUAL_REVIEW", "ui": str(out / "index.html")}


def export_workers(queue_path, exports, out):
    queue_path, exports = Path(queue_path), Path(exports)
    out = new_output(out, queue_path.parent, exports)
    q = json.loads(queue_path.read_text(encoding="utf-8-sig"))
    index = {key(i): i for i in q["images"]}
    if q.get("schema_version") != 2 or len(index) != len(q["images"]):
        raise ValueError("Invalid queue schema or duplicate identity")
    reviews = defaultdict(list)
    for path in sorted(exports.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        if doc.get("schema_version") != 2 or not isinstance(doc.get("items"), dict):
            raise ValueError(f"{path.name}: expected schema-v2 export")
        for identity, record in doc["items"].items():
            if identity not in index or key(record) != identity:
                raise ValueError(f"{path.name}: unknown or mismatched identity")
            if record.get("reviewer") and record.get("reviewed_at"):
                reviews[identity].append(record)
    accepted, decisions = defaultdict(list), []
    for identity, item in index.items():
        worker = item["worker"]
        if worker not in WORKERS or item["source_dataset"] != f"Team pool {worker}" or item["source_split"] != "pool":
            raise ValueError("Invalid worker identity")
        image, label = Path(item["source_image_path"]), Path(item["source_label_path"])
        reason, approved = "", []
        try:
            if image.name != item["image_name"] or label.stem != image.stem:
                raise ValueError("Source filename mismatch")
            if digest(image) != item["source_image_sha256"] or digest(label) != item["source_label_sha256"]:
                raise ValueError("Source changed after queue creation")
            with Image.open(image) as im:
                w, h = im.size
                im.verify()
            actual = {**item, "width": w, "height": h, "instances": read_instances(label)}
            for record in reviews[identity]:
                ok, reasons = safe_gate(actual, record)
                if not ok:
                    raise ValueError("Unresolved review: " + ";".join(reasons))
                le = record.get("license_evidence", {})
                if not (isinstance(le, dict) and le.get("permitted") is True and all(le.get(k) for k in ("source_url", "license_url", "attribution", "confirmed_by")) and valid_timestamp(le.get("confirmed_at"))):
                    raise ValueError("License evidence incomplete")
                if "cityscapes" in json.dumps(le).lower() and not le.get("provider_permission_evidence"):
                    raise ValueError("Cityscapes permission unresolved")
                if not record.get("scene_group") or record.get("scene_group_confirmed") is not True or record.get("near_duplicates_resolved") is not True:
                    raise ValueError("Scene/duplicate review incomplete")
                lines, edits = apply_operations(actual, record)
                approved.append((record, lines, edits))
            if not approved:
                raise ValueError("No human SAFE approval")
            first = approved[0]
            if any(a[1] != first[1] or a[0].get("scene_group") != first[0].get("scene_group") or any(a[0]["license_evidence"].get(k) != first[0]["license_evidence"].get(k) for k in ("source_url", "license_url", "attribution", "provider_permission_evidence")) for a in approved):
                raise ValueError("Review conflict")
            group = image.stem.split("__", 1)[0]
            needs_two = item.get("requires_two_reviewers") or group in {"bagac", "xichlo", "dau_keo"} or any(i["source_class_id"] in (3, 9, 10) for i in actual["instances"]) or any(int(line.split()[0]) in (3, 9, 10) for line in first[1])
            reviewers = {a[0]["reviewer"].strip().casefold() for a in approved}
            if len(reviewers) < (2 if needs_two else 1):
                raise ValueError("Second independent reviewer required")
            accepted[worker].append((item, first[1], first[2], [a[0] for a in approved]))
        except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
            reason = str(exc)
        decisions.append({"image_id": identity, "worker": worker, "status": "MANUAL_REVIEW" if reason else "SAFE", "reason": reason})
    out.mkdir(parents=True)
    packages = {}
    expected = Counter(i["worker"] for i in index.values())
    for worker, count in expected.items():
        if count != 120 or len(accepted[worker]) != count:
            continue
        if len({Path(a[0]["image_name"]).stem.casefold() for a in accepted[worker]}) != count:
            packages[worker] = {"status": "BLOCKED_DUPLICATE_BASENAME"}
            continue
        folder = out / worker
        (folder / "images").mkdir(parents=True)
        (folder / "labels").mkdir()
        manifest = []
        for item, lines, edits, records in accepted[worker]:
            p = Path(item["source_image_path"])
            target = folder / "images" / p.name
            shutil.copy2(p, target)
            label = folder / "labels" / (p.stem + ".txt")
            label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            manifest.append({"image_name": p.name, "source_image_sha256": digest(target),
                             "source_label_sha256": item["source_label_sha256"], "output_label_sha256": digest(label),
                             "review_records": records, "edits": edits})
        errors, counts, small = check_dir(folder)
        if errors:
            packages[worker] = {"status": "BLOCKED_STRUCTURAL_QC", "errors": errors}
            continue
        (folder / "review_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        archive = out / (worker + "_REVIEWED.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(folder))
        packages[worker] = {"status": "REVIEWED_WORKER_NOT_TRAINING_READY", "images": count,
                            "class_counts": {c: counts[i] for i, c in enumerate(CLASSES)},
                            "small_masks": small, "zip_sha256": digest(archive)}
    result = {"status": "NOT_READY_FOR_TRAINING", "approved_images": sum(map(len, accepted.values())),
              "expected_images": len(index), "packages": packages, "decisions": decisions}
    (out / "review_export_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return {k: v for k, v in result.items() if k != "decisions"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="command", required=True)
    b = s.add_parser("queue")
    b.add_argument("--source", type=Path, required=True)
    b.add_argument("--candidate", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--worker", action="append", choices=WORKERS)
    e = s.add_parser("export")
    e.add_argument("--queue", type=Path, required=True)
    e.add_argument("--exports", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = build_queue(a.source, a.candidate, a.out, a.worker or WORKERS) if a.command == "queue" else export_workers(a.queue, a.exports, a.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
