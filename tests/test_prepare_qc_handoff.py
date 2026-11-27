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
