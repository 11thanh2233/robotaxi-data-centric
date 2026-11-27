import copy
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from robotaxi_data.geometry import parse_polygon, polygon_issues
from robotaxi_data.merge_riders import merge_riders
from robotaxi_data.review import apply_operations, safe_gate, CHECKS
from robotaxi_data.yolo_seg import Instance, mask_to_polygon, rasterize, format_line

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
prelabel = importlib.import_module('ai_prelabel_team45_600')
repair = importlib.import_module('repair_team45_600_polygon_v2')


def rect(x0,y0,x1,y1):
    return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float)


@pytest.mark.parametrize('riders',[0,1,2,3])
def test_prelabel_tracks_exact_vehicle_and_all_riders(riders):
    # Parked instance is deliberately before the ridden instance of the same class.
    polys=[rect(5,130,35,170),rect(50,110,170,170)]
    polys += [rect(60+i*30,40,80+i*30,125) for i in range(riders)]
    inputs=[(rasterize([p],200,200),3 if i<2 else 0,.9,np.zeros(4)) for i,p in enumerate(polys)]
    lines,detected,flags=prelabel.convert_candidates(inputs)
    assert len(lines)==2
    assert [int(x.split()[0]) for x in lines].count(4)==(1 if riders else 2)
    all_ids=[i for x in detected for i in x['source_instance_ids']]
    assert sorted(all_ids)==list(range(len(polys)))
    if riders:assert max(len(x['source_instance_ids']) for x in detected)==riders+1


def test_standing_person_and_ambiguous_two_vehicles_remain_separate():
    bike=Instance(4,rect(50,100,150,150))
    standing=rect(90,40,110,180)
    assert [x.cls for x in merge_riders([standing],[bike],200,200)]==[4,8]
    flags=[]
    out=merge_riders([rect(80,30,120,115)],[bike,Instance(4,rect(55,100,155,150))],200,200,review_flags=flags)
    assert [x.cls for x in out]==[4,4,8]
    assert flags[0]['status']=='MANUAL_REVIEW'


def test_disconnected_concave_hole_and_single_pixel_survive_serialization():
    m=np.zeros((120,200),np.uint8)
    m[10:60,10:60]=1;m[20:50,20:60]=0
    m[70:110,130:190]=1;m[80:100,140:180]=0
    m[3,180]=1
    p=mask_to_polygon(m)
    line=format_line(5,p,200,120)
    _,pts,issue=parse_polygon(line)
    assert not issue
    assert np.array_equal(rasterize([np.array(pts)*(200,120)],200,120),m)
    assert not m[30,40] and not m[90,150]


@pytest.mark.parametrize('line,issue',[
    ('0 0.5 0.5 0.2 0.2','detection_box_not_polygon'),
    ('0 nan 0 1 0 1 1','non_finite_coordinate'),
    ('0 inf 0 1 0 1 1','non_finite_coordinate'),
    ('0 -0.01 0 1 0 1 1','coordinate_out_of_range'),
    ('0 0 0 1 1 0 1 1 0','self_intersection'),
])
def test_invalid_geometry(line,issue):
    assert issue in parse_polygon(line)[2]


def test_closed_polygon_and_rectangle_face_are_valid():
    assert not parse_polygon('9 0 0 1 0 1 1 0 1 0 0')[2]
    # Four true corners cannot be distinguished from a fake box by shape alone.
    assert not polygon_issues(rect(.1,.1,.2,.2))


def reviewed_fixture(background=False):
    item={'width':200,'height':200,'source_split':'train','source_image_sha256':'a'*64,'source_label_sha256':'b'*64,
          'instances':[] if background else [{'line':1,'points':rect(.25,.5,.75,.8).tolist()}, {'line':2,'points':rect(.4,.1,.6,.6).tolist()}]}
    record={'schema_version':2,'qc_status':'SAFE','reviewer':'Synthetic test reviewer','reviewed_at':'2026-01-01T00:00:00Z',
            'review_notes':'Synthetic fixture only','reviewed_image_sha256':'a'*64,'reviewed_label_sha256':'b'*64,
            'background_confirmed':background,**{k:True for k in CHECKS},
            'operations':[] if background else [{'action':'MERGE','source_instance_ids':['1','2'],'target_instance_id':'m1','target_class_id':5,'reason':'Synthetic seated rider'}]}
    record['approval']={'decision':'HUMAN_APPROVED','reviewer':record['reviewer'],'reviewed_at':record['reviewed_at']}
    return item,record


def test_multi_source_review_creates_one_real_union():
    item,record=reviewed_fixture()
    lines,audit=apply_operations(item,record)
    assert len(lines)==1 and audit[0]['source_instance_ids']==['1','2']
    _,points,issue=parse_polygon(lines[0]);assert not issue
    expected=rasterize([np.array(i['points'])*200 for i in item['instances']],200,200)
    assert np.array_equal(rasterize([np.array(points)*200],200,200),expected)
    assert safe_gate(item,record)[0]


def test_confirmed_background_and_missed_labels():
    item,record=reviewed_fixture(True)
    assert safe_gate(item,record)[0]
    record['background_confirmed']=False
    assert not safe_gate(item,record)[0]


@pytest.mark.parametrize('mutation',[
    {'approval':None}, {'reviewer':''}, {'schema_version':1}, {'reviewed_image_sha256':'changed'},
    {'reviewed_at':'2099-01-01T00:00:00Z'}, {'operations':[]}, {'polygon_quality_checked':False}])
def test_forged_incomplete_or_stale_safe_rejected(mutation):
    item,record=reviewed_fixture();record.update(mutation)
    assert not safe_gate(item,record)[0]


def test_consumed_source_cannot_be_emitted_twice():
    item,record=reviewed_fixture()
    record['operations'].append({'action':'KEEP','source_instance_ids':['1'],'target_instance_id':'m2','target_class_id':4,'reason':'duplicate'})
    with pytest.raises(ValueError,match='multiply consumed'):apply_operations(item,record)


def test_repair_preserves_concavity_and_instance_count():
    # Self-crossing tail, plus a deep concavity that convexHull would fill.
    line='0 .1 .1 .8 .1 .8 .3 .3 .3 .3 .8 .1 .8 .2 .5 .05 .5'
    old=np.array(list(map(float,line.split()[1:]))).reshape(-1,2)*200
    result=repair.repair(0,line,200,200)
    assert len(result)==1
    _,pts,issue=parse_polygon(result[0]);assert not issue
    assert np.array_equal(rasterize([np.array(pts)*200],200,200),rasterize([old],200,200))


def test_all_edit_actions_and_geometry_repairs():
    item,record=reviewed_fixture()
    record['operations']=[{'action':'DELETE','source_instance_ids':['1'],'reason':'false positive'},
        {'action':'REPAIR','source_instance_ids':['2'],'target_instance_id':'fixed','target_class_id':8,'polygon':rect(.1,.1,.2,.4).tolist(),'reason':'visible boundary'},
        {'action':'ADD','source_instance_ids':[],'target_instance_id':'sign','target_class_id':9,'polygon':rect(.7,.1,.9,.2).tolist(),'reason':'missed sign face'}]
    lines,audit=apply_operations(item,record)
    assert len(lines)==2 and len(audit)==3
    assert safe_gate(item,record)[0]
