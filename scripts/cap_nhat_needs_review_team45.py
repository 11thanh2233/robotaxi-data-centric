#!/usr/bin/env python3
"""Bổ sung mức ưu tiên D duyệt cho needs_review.csv Team 45."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def main() -> int:
    path = Path("data/review/team45_600/needs_review.csv")
    summary = json.loads(Path("data/review/team45_600/qa_summary.json").read_text(encoding="utf-8"))
    empty = {(item["folder"], item["filename"]) for item in summary["anh_label_rong"]}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        key = (row["folder"], row["filename"])
        if key in empty:
            row["muc_uu_tien"] = "1_LABEL_RONG_CO_DOI_TUONG_CAN_D_XU_LY"
        elif row["group"] in {"bagac", "xichlo", "dau_keo"}:
            row["muc_uu_tien"] = "2_OTHER_VEHICLE_BA_GAC_XICH_LO_DAU_KEO"
        elif "CAN_KIEM_TRA_MASK_GOP_RIDER_BANG_OVERLAY" in row["ly_do"]:
            row["muc_uu_tien"] = "4_RIDER_GOP_HEURISTIC"
        elif "Sign" in row["ly_do"] or row["group"] == "dem":
            row["muc_uu_tien"] = "3_BIEN_BAO_DEN_GIAO_THONG"
        else:
            row["muc_uu_tien"] = "5_KIEM_TRA_SEMANTIC_CON_LAI"
    fields = ["muc_uu_tien", "filename", "folder", "group", "ly_do", "so_polygon", "duong_dan_nhan"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
