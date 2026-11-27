import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import finalize_team_pool as final


def rec(id,group,digest,hash,label="same"):
    return {"id":id,"scene_group":group,"decoded_sha256":digest,"dhash":hash,"label_sha256":label}


def test_related_and_near_duplicates_stay_in_one_split():
    rows=[rec("a","scene-a","a",0),rec("b","scene-b","b",1),rec("c","scene-b","c",0xffff)]
    kept,audit=final.plan(rows,[])
    assert len(kept)==3 and len({r["split"] for r in kept})==1
    assert len(audit["near_duplicate_pairs"])==1


def test_holdout_excludes_entire_connected_scene():
    rows=[rec("a","s","a",0),rec("b","s","b",0xffff)]
    kept,audit=final.plan(rows,[{"decoded_sha256":"holdout","dhash":1}])
    assert not kept and len(audit["excluded"])==2


def test_conflicting_exact_duplicate_excluded():
    rows=[rec("a","s","same",0,"x"),rec("b","t","same",0,"y")]
    kept,audit=final.plan(rows,[])
    assert not kept and audit["duplicate_conflicts"]==[["a","b"]]


def test_identical_duplicate_only_retained_once():
    kept,audit=final.plan([rec("a","s","same",0),rec("b","t","same",0)],[])
    assert len(kept)==1 and len(audit["excluded"])==1


def test_empty_holdout_blocks(tmp_path):
    with pytest.raises(ValueError,match="missing or empty"):
        final.inventory_holdouts([tmp_path])


def test_blocked_candidate_never_packages(tmp_path):
    final.write_json(tmp_path/"snapshot_summary.json",{"status":"NOT_READY_FOR_TRAINING","blockers":["review pending"]})
    approval=tmp_path/"approval.json"
    final.write_json(approval,{})
    with pytest.raises(ValueError,match="unresolved blockers"):
        final.package(tmp_path,approval)
    assert not list(tmp_path.glob("*.zip"))
