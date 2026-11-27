import csv
import json
from pathlib import Path
from PIL import Image

from robotaxi_data.snapshot import build_snapshot, group_split
from robotaxi_data.review import sha256, CHECKS


def create_source(root, name, color, group='scene-1', split='train'):
    image=root/split/'images'/name
    label=root/split/'labels'/Path(name).with_suffix('.txt')
    image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
    Image.new('RGB',(100,80),color).save(image)
    label.write_text('2 .1 .1 .5 .1 .5 .5 .1 .5\n')
    rec={'schema_version':2,'qc_status':'SAFE','reviewer':'Synthetic fixture reviewer','reviewed_at':'2026-01-01T00:00:00Z',
         'review_notes':'Synthetic test only','reviewed_image_sha256':sha256(image),'reviewed_label_sha256':sha256(label),
         **{k:True for k in CHECKS},'operations':[{'action':'KEEP','source_instance_ids':['1'],'target_instance_id':'t1','target_class_id':0,'reason':'Synthetic car'}],
         'scene_group':group,'scene_group_confirmed':True,'near_duplicates_resolved':True,
         'license_evidence':{'permitted':True,'source_url':'https://example.invalid/fixture','license_url':'https://example.invalid/license',
                             'attribution':'Synthetic','confirmed_by':'Synthetic fixture reviewer','confirmed_at':'2026-01-01T00:00:00Z'}}
    rec['approval']={'decision':'HUMAN_APPROVED','reviewer':rec['reviewer'],'reviewed_at':rec['reviewed_at']}
    return {'source_split':split,'image_name':name,'review_record':json.dumps(rec)}


def build(tmp_path, rows):
    reports=tmp_path/'reports';reports.mkdir()
    with (reports/'vietnamtraffic_image_qc.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['source_split','image_name','review_record']);w.writeheader();w.writerows(rows)
    return build_snapshot(tmp_path/'raw',tmp_path/'old',tmp_path/'processed',reports,tmp_path/'snapshot')


def test_reviewed_snapshot_groups_related_images_and_deduplicates(tmp_path):
    root=tmp_path/'raw'
    rows=[create_source(root,'a.jpg','red'),create_source(root,'b.jpg','blue'),create_source(root,'copy.jpg','red',group='other')]
    audit,manifest,decisions=build(tmp_path,rows)
    assert audit['safe_images']==2
    assert len({r['split'] for r in manifest})==1
    assert len({r['decoded_sha256'] for r in manifest})==2
    assert any('exact duplicate' in d.get('reason','') for d in decisions)
    assert audit['training_status']=='NOT_READY_FOR_TRAINING'
    assert group_split('scene-1')==group_split('scene-1',50)


def test_test_content_never_crosses_into_training(tmp_path):
    root=tmp_path/'raw'
    train=create_source(root,'a.jpg','red')
    create_source(root,'holdout.jpg','red',split='test')
    audit,manifest,decisions=build(tmp_path,[train])
    assert audit['safe_images']==0 and not manifest
    assert any('overlaps source test' in d.get('reason','') for d in decisions)


def test_stale_hash_and_missing_license_rejected(tmp_path):
    root=tmp_path/'raw'
    a=create_source(root,'a.jpg','red')
    (root/'train/labels/a.txt').write_text('2 .2 .2 .5 .2 .5 .5\n')
    b=create_source(root,'b.jpg','blue')
    rec=json.loads(b['review_record']);rec['license_evidence']={};b['review_record']=json.dumps(rec)
    audit,manifest,decisions=build(tmp_path,[a,b])
    assert not manifest
    assert any('label_hash' in d['reason'] for d in decisions)
    assert any('license' in d['reason'] for d in decisions)
