#!/usr/bin/env python3
"""Khôi phục polygon tự cắt bằng raster hoá có kiểm soát, không động raw data."""
from __future__ import annotations

import csv
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

from qa_team45_600_ai import validate_line

SOURCE = Path("data/review/team45_600_ai/xuat_yolo_seg_nhap")
TARGET = Path("data/review/team45_600_ai/xuat_yolo_seg_nhap_v2")
ROOT = Path("data/review/team45_600_ai")
FOLDERS = tuple(f"nguoi_{i}" for i in range(1, 6))
SCALE = 10000


def repair(class_id: int, line: str) -> list[str]:
    values = [float(value) for value in line.split()[1:]]
    points = np.array(list(zip(values[::2], values[1::2])), dtype=np.float32)
    canvas = np.zeros((SCALE + 1, SCALE + 1), dtype=np.uint8)
    cv2.fillPoly(canvas, [np.round(points * SCALE).astype(np.int32)], 255)
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for contour in contours:
        epsilon = max(1.0, .001 * cv2.arcLength(contour, True))
        contour = cv2.approxPolyDP(contour, epsilon, True)
        # Contours reconstructed from a self-crossing source ring can retain a
        # crossing after simplification.  The convex hull is a deterministic
        # geometric repair: it removes only invalid edge ordering and never
        # introduces coordinates outside the original pixel extent.
        contour = cv2.convexHull(contour).reshape(-1, 2)
        if len(contour) < 3: continue
        values_out = [coord / SCALE for point in contour for coord in point]
        candidate = f"{class_id} " + " ".join(f"{value:.6f}" for value in values_out)
        _, issue = validate_line(candidate)
        if issue: raise ValueError(f"khong_khoi_phuc_duoc:{issue}")
        lines.append(candidate)
    if not lines: raise ValueError("khong_tao_duoc_contour_hop_le")
    return lines


def main() -> int:
    if TARGET.exists(): shutil.rmtree(TARGET)
    shutil.copytree(SOURCE, TARGET)
    changes = []
    for label in sorted(TARGET.glob("*/labels/*.txt")):
        old_lines = label.read_text(encoding="utf-8").splitlines()
        new_lines = []
        for number, line in enumerate(old_lines, 1):
            class_id, issue = validate_line(line)
            if issue != "polygon_tu_cat": new_lines.append(line); continue
            original_class = int(line.split()[0])
            repaired = repair(original_class, line)
            changes.append({"file": str(label.relative_to(TARGET)), "dong_cu": number, "gia_tri_cu": line, "gia_tri_moi": repaired, "ly_do": "polygon_tu_cat; raster_hoa_va_trich_xuat_lai_contour_de_khoi_phuc_hinh_hoc"})
            new_lines.extend(repaired)
        label.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
    for folder in FOLDERS:
        archive = ROOT / f"{folder}_done_DRAFT_v2.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted((TARGET / folder).rglob("*")):
                if item.is_file(): zf.write(item, item.relative_to(TARGET / folder))
    with (ROOT / "audit_trail_v2.json").open("w", encoding="utf-8") as stream: json.dump({"so_sua": len(changes), "sua_doi": changes}, stream, ensure_ascii=False, indent=2); stream.write("\n")
    with (ROOT / "audit_trail_v2.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["file", "dong_cu", "gia_tri_cu", "gia_tri_moi", "ly_do"]); writer.writeheader(); writer.writerows(changes)
    print(json.dumps({"so_sua": len(changes), "xuat": str(TARGET)}, ensure_ascii=False))
    return 0


if __name__ == "__main__": raise SystemExit(main())
