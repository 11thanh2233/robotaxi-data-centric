import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import ai_assist_review as ai


def inst(i,cls,x0=.1,y0=.1,x1=.4,y1=.4):
    return {"source_instance_id":str(i),"source_class_id":cls,"points":[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],"issue_flags":[]}


def test_agreement_is_not_approval():
    ops,alts,flags=ai.compare_instances([inst(1,0)],[inst(1,0)],100,100)
    assert ops[0]["action"]=="KEEP"
    assert not alts
    assert flags[0]["issue"]=="prediction_agreement_not_ground_truth"


def test_missing_and_wrong_class_are_proposals_only():
    ops,alts,flags=ai.compare_instances([inst(1,0)],[inst(1,2),inst(2,9,.6,.6,.8,.8)],100,100)
    assert ops[0]["target_class_id"]==0
    assert {x["action"] for x in alts}=={"ADD","RELABEL"}
    assert {x["issue"] for x in flags}=={"possible_missing_instance","class_disagreement"}


def test_ambiguous_split_no_auto_merge():
    ops,alts,flags=ai.compare_instances([inst(1,5,.1,.1,.7,.7)],[inst(1,4,.1,.1,.4,.7),inst(2,8,.4,.1,.7,.7)],100,100)
    assert any(x["issue"]=="possible_split_or_merge" for x in flags)
    assert not alts


def test_empty_never_background_approved():
    ops,alts,flags=ai.compare_instances([],None,100,100)
    assert not ops and not alts
    assert {x["issue"] for x in flags}=={"empty_label_requires_visual_confirmation","no_second_prediction"}


def test_invalid_source_not_kept():
    bad=inst(1,0)
    bad["points"]=[]
    ops,alts,flags=ai.compare_instances([bad],None,100,100)
    assert not ops and not alts
    assert any(x["issue"]=="invalid_original_geometry" for x in flags)


def test_overlapping_but_individually_matching_objects_are_not_splits():
    objects=[inst(1,0,.1,.1,.5,.5),inst(2,0,.3,.1,.7,.5)]
    ops,alts,flags=ai.compare_instances(objects,objects,100,100)
    assert len(ops)==2 and not alts
    assert [x["issue"] for x in flags]==["prediction_agreement_not_ground_truth"]*2


def test_indistinguishable_duplicate_masks_stay_ambiguous():
    objects=[inst(1,0),inst(2,0)]
    ops,alts,flags=ai.compare_instances(objects,objects,100,100)
    assert any(x["issue"]=="possible_split_or_merge" for x in flags)
    assert not alts
