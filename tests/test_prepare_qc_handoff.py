import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_qc_handoff import rank


def test_priority_empty_rare_disagreement_and_agreement():
    item={"image_name":"camera__1.jpg","instances":[{"source_class_id":0}]}
    agreement={"flags":[{"issue":"prediction_agreement_not_ground_truth"}]}
    assert rank(item,agreement)==3
    assert rank(item,{"flags":[{"issue":"possible_split_or_merge"}]})==2
    assert rank({**item,"image_name":"bagac__1.jpg"},agreement)==1
    assert rank({**item,"instances":[]},agreement)==0
    assert rank(item,{"flags":[{"issue":"class_disagreement"}]})==0


def test_reuse_report_builds_overlay_without_recomputing(tmp_path,monkeypatch):
    import json
    from PIL import Image
    import prepare_qc_handoff as qc
    from review_team_pool import digest
    run=tmp_path/"run"
    (run/"queue").mkdir(parents=True)
    (run/"exports").mkdir()
    image=tmp_path/"a.png"
    label=tmp_path/"a.txt"
    Image.new("RGB",(64,48),"white").save(image)
    label.write_text("0 .1 .1 .8 .1 .8 .8 .1 .8\n")
    item={"source_dataset":"Team pool nguoi_4","source_split":"pool","image_name":"a.png","worker":"nguoi_4",
          "source_image_path":str(image),"source_label_path":str(label),"source_image_sha256":digest(image),
          "source_label_sha256":digest(label),"instances":[{"line":1,"source_class_id":0,"points":[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]}]}
    (run/"queue/review_queue.json").write_text(json.dumps({"images":[item]}))
    record={"image_id":qc.key(item),"flags":[],"alternative_operations":[],
            **{k:item[k] for k in ("source_image_sha256","source_label_sha256")}}
    report=tmp_path/"report.json"
    report.write_text(json.dumps({"summary":{"comparison_images":1},"records":[record]}))
    def fail(*a,**kw):
        raise AssertionError("comparison must not rerun")
    monkeypatch.setattr(qc,"compare",fail)
    output=tmp_path/"out"
    summary=qc.build(run,tmp_path/"comparison",output,reuse_report=report)
    assert summary["comparison_mode"]=="existing_comparison_report"
    assert summary["human_approved_images"]==0
    assert (output/"index.html").is_file()
    assert (output/"overlays/001.jpg").is_file()
    label.write_text("")
    import pytest
    with pytest.raises(ValueError,match="stale"):
        qc.build(run,tmp_path/"comparison",tmp_path/"new",reuse_report=report)
