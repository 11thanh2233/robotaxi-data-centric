import csv
import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location("export_review_records",Path(__file__).resolve().parents[1]/"scripts/export_review_records.py")
bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)


def fixture(tmp_path):
    rec={"source_dataset":"Vietnam Traffic 5Classes v1","source_split":"train","image_name":"a.jpg","schema_version":2,"qc_status":"SAFE","reviewer":"Synthetic reviewer","reviewed_at":"2026-01-01T00:00:00Z"}
    rec["approval"]={"decision":"HUMAN_APPROVED","reviewer":rec["reviewer"],"reviewed_at":rec["reviewed_at"]}
    item={k:rec[k] for k in ("source_dataset","source_split","image_name")};item["review_record"]=rec
    return tmp_path/"accepted.json",{"schema_version":2,"records":[item]}


def test_bridge_preserves_record(tmp_path):
    path,payload=fixture(tmp_path);path.write_text(json.dumps(payload));out=tmp_path/"out"
    counts=bridge.export_records(path,out)
    assert counts["vietnamtraffic_image_qc.csv"]==1
    with (out/"vietnamtraffic_image_qc.csv").open() as f: row=next(csv.DictReader(f))
    assert json.loads(row["review_record"])==payload["records"][0]["review_record"]
    with pytest.raises(ValueError):bridge.export_records(path,out)


@pytest.mark.parametrize("problem",["test","duplicate","legacy","identity","approval"])
def test_bridge_rejects_unsafe(tmp_path,problem):
    path,payload=fixture(tmp_path);item=payload["records"][0];rec=item["review_record"]
    if problem=="test":item["source_split"]=rec["source_split"]="test"
    elif problem=="duplicate":payload["records"].append(item)
    elif problem=="legacy":rec["schema_version"]=1
    elif problem=="identity":rec["image_name"]="other.jpg"
    else:rec["approval"]=None
    path.write_text(json.dumps(payload));out=tmp_path/"out"
    with pytest.raises(ValueError):bridge.export_records(path,out)
    assert not out.exists()
