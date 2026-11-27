"""Build fresh, reviewed snapshots with scene-group splitting and holdout exclusion."""
from __future__ import annotations
import csv
import hashlib
import json
import shutil
from pathlib import Path
from collections import Counter
from PIL import Image

from .classes import CLASSES
from .geometry import parse_polygon
from .review import apply_operations, safe_gate, sha256, valid_timestamp


def decoded_hash(path):
    with Image.open(path) as im:
        im = im.convert('RGB')
        return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def group_split(group, seed=50):
    value = int(hashlib.sha256(f'{seed}|{group}'.encode()).hexdigest()[:8], 16)
    return 'val' if value % 5 == 0 else 'train'


def rows(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def build_snapshot(vt_root, old_source, old_processed, report_dir, out, make_zip=True):
    vt_root, old_source, old_processed, report_dir, out = map(Path, (vt_root, old_source, old_processed, report_dir, out))
    if out.exists():
        raise ValueError('snapshot output must be new; existing datasets are never overwritten')
    candidates, decisions = [], []
    # Include held-out content hashes, not just filenames, in the exclusion set.
    tests = list((vt_root / 'test/images').glob('*'))
    old_manifest = rows(old_source / 'manifest.csv')
    old_lookup = {}
    for row in old_manifest:
        split = row.get('source_split', '')
        image_rel, label_rel = row.get('image_path', ''), row.get('label_path', '')
        if not image_rel:
            continue
        image_path = old_source / image_rel
        if not image_path.resolve().is_relative_to(old_source.resolve()):
            raise ValueError('Vietnam100 image path escapes raw source')
        if split.lower() == 'test':
            tests.append(image_path)
        key = (split, image_path.name)
        if key in old_lookup:
            raise ValueError(f'duplicate Vietnam100 manifest entry: {key}')
        old_lookup[key] = (image_path, old_source / label_rel if label_rel else None)
    if any(not p.is_file() for p in tests):
        raise ValueError('held-out manifest image missing; cannot verify leakage')
    holdouts = {decoded_hash(p) for p in tests if p.is_file()}
    sources = [('vietnamtraffic', rows(report_dir/'vietnamtraffic_image_qc.csv')),
               ('vietnam100', rows(report_dir/'vietnam100_image_qc.csv'))]
    seen_keys = set()
    for source, records in sources:
        for qc in records:
            split, name = qc.get('source_split', ''), qc.get('image_name', '')
            key = (source, split, name)
            if key in seen_keys:
                raise ValueError(f'duplicate QC row: {key}')
            seen_keys.add(key)
            decision = {'source':source,'source_split':split,'image_name':name,'decision':'MANUAL_REVIEW'}
            if split.lower() == 'test':
                decisions.append({**decision,'decision':'EXCLUDE','reason':'held-out source test split'})
                continue
            if not name or Path(name).name != name:
                raise ValueError('invalid image name')
            if split not in ('train','valid','val'):
                decisions.append({**decision,'reason':'unknown source split'})
                continue
            try:
                rec = json.loads(qc.get('review_record') or '{}')
                if rec.get('schema_version') != 2:
                    raise ValueError('legacy QC cannot authorize SAFE; reapprove with schema v2')
                if source == 'vietnamtraffic':
                    image = vt_root/split/'images'/name
                    label = image.parent.parent/'labels'/(image.stem+'.txt')
                else:
                    image, label = old_lookup.get((split, name), (None, None))
                    if image is None or label is None:
                        raise ValueError('Vietnam100 raw manifest image/label missing')
                    if not label.resolve().is_relative_to(old_source.resolve()):
                        raise ValueError('Vietnam100 label path escapes raw source')
                with Image.open(image) as im:
                    width, height = im.size
                    im.verify()
                instances = []
                for line_no, line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
                    if not line.strip(): continue
                    cls, pts, issue = parse_polygon(line, 5 if source == 'vietnamtraffic' else 4)
                    instances.append({'source_instance_id':str(line_no),'line':line_no,'source_class_id':cls,'points':pts,'issue':issue})
                item = {'source_split':split,'width':width,'height':height,'instances':instances,
                        'source_image_sha256':sha256(image),'source_label_sha256':sha256(label)}
                ok, reasons = safe_gate(item, rec)
                if not ok:
                    raise ValueError(';'.join(reasons))
                license = rec.get('license_evidence', {})
                if not (isinstance(license, dict) and license.get('permitted') is True and all(license.get(k) for k in ('source_url','license_url','attribution','confirmed_by')) and valid_timestamp(license.get('confirmed_at'))):
                    raise ValueError('source/license/attribution evidence incomplete')
                if 'cityscapes' in json.dumps(license).lower() and not license.get('provider_permission_evidence'):
                    raise ValueError('Cityscapes provider permission unresolved')
                group = rec.get('scene_group')
                if not isinstance(group, str) or not group.strip() or rec.get('scene_group_confirmed') is not True:
                    raise ValueError('reviewed scene/video/related-frame group required')
                if rec.get('near_duplicates_resolved') is not True:
                    raise ValueError('near-duplicate review unresolved')
                digest = decoded_hash(image)
                if digest in holdouts:
                    raise ValueError('exact content overlaps source test split')
                converted, edits = apply_operations(item,rec)
                candidates.append({'source':source,'source_split':split,'image':image,'label':label,'scene_group':group,
                    'sha256':item['source_image_sha256'],'label_sha256':item['source_label_sha256'],'decoded_sha256':digest,
                    'lines':converted,'edits':edits,'review':rec})
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                decisions.append({**decision,'reason':str(exc)})
    seen, accepted = {}, []
    for c in sorted(candidates,key=lambda x:(x['source'],str(x['image']))):
        digest = c['decoded_sha256']
        if digest in seen:
            # Conflicting duplicate labels invalidate both candidates.
            previous = seen[digest]
            if c['lines'] != previous['lines']:
                if previous in accepted: accepted.remove(previous)
                previous['conflict'] = True
                reason = 'exact duplicate annotation conflict; both excluded'
            else:
                reason = 'exact duplicate excluded'
            decisions.append({'source':c['source'],'image_name':c['image'].name,'decision':'EXCLUDE','reason':reason})
            continue
        seen[digest] = c
        accepted.append(c)
    out.mkdir(parents=True)
    manifest, class_counts, split_counts = [], Counter(), {'train':Counter(),'val':Counter()}
    for c in accepted:
        split = group_split(c['scene_group'])
        name = c['source']+'__'+c['source_split']+'__'+c['image'].name
        dest_image, dest_label = out/'images'/split/name, out/'labels'/split/(Path(name).stem+'.txt')
        if dest_image.exists() or dest_label.exists():
            raise ValueError('output basename collision')
        dest_image.parent.mkdir(parents=True,exist_ok=True); dest_label.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(c['image'],dest_image)
        dest_label.write_text('\n'.join(c['lines'])+ ('\n' if c['lines'] else ''),encoding='utf-8')
        for line in c['lines']:
            cls = int(line.split()[0]); class_counts[cls]+=1; split_counts[split][cls]+=1
        manifest.append({'image_name':name,'source':c['source'],'source_split':c['source_split'],'split':split,
            'scene_group':c['scene_group'],'sha256':c['sha256'],'decoded_sha256':c['decoded_sha256'],
            'source_label_sha256':c['label_sha256'],'output_label_sha256':sha256(dest_label),'review':c['review'],'edits':c['edits']})
    manifest_text = json.dumps(manifest,sort_keys=True,indent=2)
    (out/'manifest.json').write_text(manifest_text,encoding='utf-8')
    (out/'data.yaml').write_text('path: .\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(CLASSES)),encoding='utf-8')
    reasons = ['Final snapshot requires full checker, tests and fixed validation approval.']
    for split, counts in split_counts.items():
        missing = [n for i,n in enumerate(CLASSES) if not counts[i]]
        if missing: reasons.append(split+' missing classes: '+', '.join(missing))
    if not manifest: reasons.append('No approved images with complete provenance and scene grouping.')
    audit = {'seed':50,'safe_images':len(manifest),'source_test_images_excluded':len(holdouts),
             'class_instances':{n:class_counts[i] for i,n in enumerate(CLASSES)},'training_status':'NOT_READY_FOR_TRAINING',
             'not_ready_reasons':reasons,'manifest_sha256':hashlib.sha256(manifest_text.encode()).hexdigest(),'zip_path':None}
    (out/'manifest_qc.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    (out/'decisions.json').write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    return audit,manifest,decisions
