"""Read-only evidence audit and portable overlay sheets; never human approval."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from robotaxi_data.classes import CLASSES
from robotaxi_data.geometry import parse_polygon
from robotaxi_data.review import sha256
from robotaxi_data.yolo_seg import rasterize, area_at_640

COLORS = ['#ff4444','#22bbff','#ffaa00','#bb55ee','#44ddaa','#ffee33','#dd99ff','#ff88bb','#ffffff','#22ffff','#99ff33']


def tile(image, label, title, size=(480,300), *, instances=None):
    with Image.open(image) as source:
        im = source.convert('RGB')
    original = im.copy()
    layer = Image.new('RGBA', im.size)
    draw = ImageDraw.Draw(layer)
    w,h=im.size
    if instances is None:
        parsed = ((n, *parse_polygon(line)[:2]) for n,line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(),1))
    else:
        # For the read-only QC renderer the caller has already hash-checked
        # the candidate and uses its prevalidated queue instances.
        parsed = ((x["line"], x["source_class_id"], x["points"]) for x in instances)
    for n,cls,pts in parsed:
        if not pts or cls is None or not 0 <= cls < len(CLASSES):continue
        xy=[(x*w,y*h) for x,y in pts]
        if not np.isfinite(xy).all():continue
        color=COLORS[cls]
        draw.polygon(xy,fill=color+'35',outline=color)
        draw.text(xy[0],f'{n}:{cls}',fill=color)
    overlay=Image.alpha_composite(im.convert('RGBA'),layer).convert('RGB')
    result=Image.new('RGB',size,'#20242a')
    # Side by side original and overlay; aspect ratio preserved.
    half=size[0]//2
    for x,picture in [(0,original),(half,overlay)]:
        picture=ImageOps.contain(picture,(half,size[1]-42))
        result.paste(picture,(x,(size[1]-42-picture.height)//2))
    ImageDraw.Draw(result).text((5,size[1]-38),title,fill='white')
    return result


def sheet(items, dest, columns=3, tile_size=(640,300)):
    dest.parent.mkdir(parents=True,exist_ok=True)
    rows=(len(items)+columns-1)//columns
    canvas=Image.new('RGB',(columns*tile_size[0],rows*tile_size[1]),'#20242a')
    for i,(image,label,title) in enumerate(items):
        canvas.paste(tile(image,label,title,tile_size),((i%columns)*tile_size[0],(i//columns)*tile_size[1]))
    canvas.save(dest)


def run(source, drafts, candidate, out):
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=json.loads((drafts/'checkpoint.json').read_text(encoding='utf-8'))['ban_ghi']
    records={r['khoa']:r for r in checkpoint}
    v2_trail=json.loads((drafts/'audit_trail_v2.json').read_text(encoding='utf-8'))['sua_doi']
    changed_paths={x['file'].replace('\\','/') for x in v2_trail}
    results, workers, changes=[],{},[]
    for worker in range(1,6):
        name=f'nguoi_{worker}'
        images=sorted((source/name).glob('*.jpg'))
        counts=Counter(); empty=[]; errors=[]; seen=set()
        for image in images:
            key=f'{name}/{image.name}'
            if image.stem in seen:errors.append('duplicate_basename:'+key)
            seen.add(image.stem)
            label=candidate/name/'labels'/(image.stem+'.txt')
            old=drafts/'xuat_yolo_seg_nhap'/name/'labels'/label.name
            v2=drafts/'xuat_yolo_seg_nhap_v2'/name/'labels'/label.name
            with Image.open(image) as im:w,h=im.size; im.verify()
            digest=sha256(image)
            original_match=records.get(key,{}).get('sha256_anh_nguon')==digest
            export_match=sha256(candidate/name/'images'/image.name)==digest
            if not original_match or not export_match:errors.append('hash_mismatch:'+key)
            lines=[line for line in label.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
            valid,issues,small=0,[],0
            distribution=Counter()
            for number,line in enumerate(lines,1):
                if not line.strip():continue
                cls,pts,issue=parse_polygon(line)
                if cls is not None and 0 <= cls < len(CLASSES):counts[cls]+=1;distribution[cls]+=1
                if issue:issues.append({'line':number,'issue':issue})
                else:
                    valid+=1
                    area=area_at_640(float(rasterize([np.array(pts)*(w,h)],w,h).sum()),w,h)
                    small+=int(area<64)
            if not lines:empty.append(image.name)
            flags=['ALL_11_CLASSES_COMPLETENESS','OTHER_VEHICLE_SEARCH','ALL_SIGN_TYPES_SEARCH','LIGHT_HOUSING_NOT_POLE','TRUCK_TRAILER_RULE_UNCONFIRMED']
            merged=sum(bool(x.get('gop_nguoi_lai')) for x in records.get(key,{}).get('instances',[]))
            rel=f'{name}/labels/{label.name}'
            priority=0 if not lines else 1 if image.name.startswith(('bagac__','xichlo__','dau_keo__')) else 2 if distribution[9] or distribution[10] else 3 if merged else 4 if rel in changed_paths else 5
            results.append({'key':key,'image':str(image),'label':str(label),'source_image_sha256':digest,'source_label_sha256':sha256(label),
                'width':w,'height':h,'polygons':len(lines),'class_counts':dict(distribution),'issues':issues,'small_masks':small,
                'legacy_rider_merges':merged,'priority':priority,'review_flags':flags,'status':'MANUAL_REVIEW','visual_review_completed':False})
        archive=candidate/(name+'_CANDIDATE_DRAFT.zip')
        with zipfile.ZipFile(archive) as z:
            members=z.namelist()
            zipped_images=[x for x in members if x.startswith('images/') and x.endswith('.jpg')]
            zipped_labels=[x for x in members if x.startswith('labels/') and x.endswith('.txt')]
            zip_errors=[]
            if z.testzip():zip_errors.append('CRC_failure')
            for f in zipped_images+zipped_labels:
                if hashlib.sha256(z.read(f)).hexdigest()!=sha256(candidate/name/f):zip_errors.append(f)
        workers[name]={'images':len(images),'labels':len(list((candidate/name/'labels').glob('*.txt'))),'empty':empty,
                       'class_counts':{c:counts[i] for i,c in enumerate(CLASSES)},'errors':errors,'zip_images':len(zipped_images),
                       'zip_labels':len(zipped_labels),'zip_errors':zip_errors,'zip_sha256':sha256(archive)}
    for change in v2_trail:
        rel=change['file'].replace('\\','/')
        image=next((candidate/Path(rel).parts[0]/'images').glob(Path(rel).stem+'.*'))
        with Image.open(image) as im:w,h=im.size
        def mask(line):return rasterize([np.array(list(map(float,line.split()[1:]))).reshape(-1,2)*(w,h)],w,h)
        before=mask(change['gia_tri_cu']).astype(bool); after=np.logical_or.reduce([mask(x).astype(bool) for x in change['gia_tri_moi']])
        changes.append({'file':rel,'line':change['dong_cu'],'v2_added_pixels':int((after & ~before.astype(bool)).sum()),
            'v2_lost_pixels':int((before.astype(bool)&~after).sum()),'status':'MANUAL_REVIEW'})
    ordered=sorted(results,key=lambda r:(r['priority'],r['key']))
    sheets=[]
    for start in range(0,len(ordered),12):
        batch=ordered[start:start+12]; target=out/'sheets'/f'page_{start//12+1:03d}.jpg'
        sheet([(Path(r['image']),Path(r['label']),r['key']+' | '+str(r['polygons'])+' masks') for r in batch],target)
        sheets.append({'file':target.relative_to(out).as_posix(),'images':[r['key'] for r in batch]})
    special=[r for r in results if r['key'] in {'nguoi_4/dau_keo__container_083.jpg','nguoi_4/dem__dem_095.jpg'}]
    for r in special:sheet([(Path(r['image']),Path(r['label']),r['key'])],out/(Path(r['key']).stem+'.jpg'),1,(1600,900))
    payload={'workers':workers,'records':results,'v2_repairs_reaudited':changes,'sheets':sheets,'legacy_rider_merges':sum(r['legacy_rider_merges'] for r in results),
             'polygons':sum(r['polygons'] for r in results),'structural_errors':sum(len(r['issues']) for r in results),'empty':sum(r['polygons']==0 for r in results),
             'status':'NOT_READY_FOR_TRAINING','human_approvals':0}
    (out/'audit.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    cards=''.join(f'<a href="{s["file"]}"><img width="960" src="{s["file"]}"></a>' for s in sheets)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Draft QA overlays</title><h1>Draft candidates: human approval pending</h1>'+cards,encoding='utf-8')
    print(json.dumps({k:payload[k] for k in ('polygons','structural_errors','empty','legacy_rider_merges','status')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('D:/gan_nhan_tong/gan_nhan_tong'))
    p.add_argument('--drafts',type=Path,default=Path('data/review/team45_600_ai'))
    p.add_argument('--candidate',type=Path,default=Path('data/review/team45_600_candidate'))
    p.add_argument('--out',type=Path,default=Path('data/review/final_audit'))
    a=p.parse_args();run(a.source,a.drafts,a.candidate,a.out)
