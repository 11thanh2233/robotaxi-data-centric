"""Bridge accepted schema-v2 reviews to snapshot input CSVs without granting approval."""
import argparse
import csv
import json
from pathlib import Path

SOURCES = {"Vietnam Traffic 5Classes v1": "vietnamtraffic_image_qc.csv",
           "Vietnam Seg Review 100": "vietnam100_image_qc.csv"}
FIELDS = ["image_name", "source_split", "review_record"]


def export_records(aggregate_path, out):
    aggregate_path, out = Path(aggregate_path), Path(out)
    payload = json.loads(aggregate_path.read_text(encoding="utf-8-sig"))
    if payload.get("schema_version") != 2 or not isinstance(payload.get("records"), list):
        raise ValueError("Expected schema-v2 accepted_reviews.json")
    if out.exists():
        raise ValueError("Use a new output directory")
    rows = {name: [] for name in SOURCES.values()}
    seen = set()
    for item in payload["records"]:
        source, split, name = (item.get(k) for k in ("source_dataset", "source_split", "image_name"))
        rec = item.get("review_record")
        if source not in SOURCES or split not in {"train", "valid", "val"} or not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError("Invalid source identity or held-out test")
        if not isinstance(rec, dict) or rec.get("schema_version") != 2 or rec.get("qc_status") != "SAFE":
            raise ValueError("Legacy or non-SAFE record")
        if any(rec.get(k) != v for k,v in (("source_dataset",source),("source_split",split),("image_name",name))):
            raise ValueError("Review identity mismatch")
        approval = rec.get("approval")
        if not isinstance(approval,dict) or approval.get("decision") != "HUMAN_APPROVED" or not rec.get("reviewer") or not rec.get("reviewed_at") or approval.get("reviewer") != rec["reviewer"] or approval.get("reviewed_at") != rec["reviewed_at"]:
            raise ValueError("Missing consistent human approval")
        key = source,split,name
        if key in seen:
            raise ValueError("Duplicate accepted review identity")
        seen.add(key)
        rows[SOURCES[source]].append({"image_name":name,"source_split":split,"review_record":json.dumps(rec,ensure_ascii=False,sort_keys=True)})
    out.mkdir(parents=True)
    for filename, records in rows.items():
        with (out/filename).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader();writer.writerows(records)
    return {name:len(records) for name,records in rows.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accepted",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(export_records(args.accepted,args.out)))

if __name__=="__main__":main()
