"""Versioned instance-edit contract shared by human review and dataset conversion.

Review records are human attestations, not cryptographic identity verification.
Legacy mappings are readable but cannot authorize a training export.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import numpy as np

from .classes import CLASSES
from .geometry import polygon_issues
from .yolo_seg import format_line, mask_to_polygon, rasterize

SCHEMA_VERSION = 2
CHECKS = ('image_completeness_checked', 'polygon_quality_checked',
          'class_mapping_checked', 'issue_flags_checked')
ACTIONS = {'KEEP', 'MERGE', 'RELABEL', 'DELETE', 'ADD', 'REPAIR'}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_timestamp(value):
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return dt.utcoffset() is not None and dt.utcoffset().total_seconds() == 0 and dt <= datetime.now(timezone.utc)
    except (ValueError, TypeError, AttributeError):
        return False


def apply_operations(item, record):
    """Return one normalized polygon per target and an immutable edit audit.

    Every source ID must be consumed exactly once, including deleted instances.
    MERGE is a mask union, never a class-only substitution.
    """
    width, height = int(item['width']), int(item['height'])
    if width <= 0 or height <= 0:
        raise ValueError('invalid image dimensions')
    sources = {str(x.get('source_instance_id', x.get('line'))): x for x in item.get('instances', [])}
    if len(sources) != len(item.get('instances', [])):
        raise ValueError('duplicate source instance ID')
    operations = record.get('operations')
    if not isinstance(operations, list):
        raise ValueError('missing instance operations; legacy mappings require review')
    used, targets, output, audit = set(), set(), [], []
    for op in operations:
        if not isinstance(op, dict) or op.get('action') not in ACTIONS:
            raise ValueError('invalid edit action')
        action = op['action']
        ids = op.get('source_instance_ids')
        if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
            raise ValueError('source_instance_ids must be strings')
        if len(set(ids)) != len(ids) or used.intersection(ids) or set(ids) - sources.keys():
            raise ValueError('unknown or multiply consumed source instance')
        if (action == 'ADD' and ids) or (action != 'ADD' and not ids) or (action == 'MERGE' and len(ids) < 2):
            raise ValueError('invalid source count for action')
        if action not in {'MERGE', 'DELETE', 'ADD'} and len(ids) != 1:
            raise ValueError('single-source action has multiple sources')
        if not isinstance(op.get('reason'), str) or not op['reason'].strip():
            raise ValueError('edit reason required')
        used.update(ids)
        if action == 'DELETE':
            audit.append(dict(op))
            continue
        target = op.get('target_instance_id')
        cls = op.get('target_class_id')
        if not isinstance(target, str) or not target.strip() or target in targets:
            raise ValueError('missing or duplicate target instance ID')
        if type(cls) is not int or not 0 <= cls < len(CLASSES):
            raise ValueError('invalid target class ID')
        targets.add(target)
        points = op.get('polygon')
        if points is None and action in {'ADD', 'REPAIR'}:
            raise ValueError('ADD/REPAIR require a corrected polygon')
        if points is not None and action in {'KEEP', 'RELABEL'}:
            raise ValueError('geometry changes require REPAIR')
        if points is None:
            parts = []
            for source_id in ids:
                part = sources[source_id].get('points', [])
                issue = polygon_issues(part)
                if issue:
                    raise ValueError('source geometry requires REPAIR or DELETE: ' + ';'.join(issue))
                parts.append(np.array(part) * (width, height))
            if action == 'MERGE':
                mask = rasterize(parts, width, height)
                points = (mask_to_polygon(mask) / (width, height)).tolist()
            else:
                points = sources[ids[0]]['points']
        issues = polygon_issues(points)
        if issues:
            raise ValueError('invalid target geometry: ' + ';'.join(issues))
        line = format_line(cls, np.array(points) * (width, height), width, height)
        output.append(line)
        audit.append({**op, 'polygon': points, 'target_class_name': CLASSES[cls], 'output_line': len(output)})
    if used != set(sources):
        raise ValueError('not all source instances have a decision')
    if not output and record.get('background_confirmed') is not True:
        raise ValueError('empty labels require explicit background confirmation')
    if output and record.get('background_confirmed') is True:
        raise ValueError('background confirmation conflicts with target instances')
    return output, audit


def safe_gate(item, record):
    reasons = []
    if record.get('schema_version') != SCHEMA_VERSION:
        reasons.append('legacy_review_requires_reapproval')
    if record.get('qc_status') != 'SAFE':
        reasons.append('not_SAFE')
    if not isinstance(record.get('reviewer'), str) or not record['reviewer'].strip():
        reasons.append('missing_reviewer')
    if not valid_timestamp(record.get('reviewed_at')):
        reasons.append('invalid_review_timestamp')
    if any(record.get(k) is not True for k in CHECKS):
        reasons.append('incomplete_review_checks')
    if not isinstance(record.get('review_notes'), str) or not record['review_notes'].strip():
        reasons.append('missing_review_notes')
    approval = record.get('approval', {})
    if not isinstance(approval, dict) or approval.get('decision') != 'HUMAN_APPROVED' or approval.get('reviewer') != record.get('reviewer') or approval.get('reviewed_at') != record.get('reviewed_at'):
        reasons.append('missing_or_inconsistent_human_approval')
    if str(item.get('source_split', '')).lower() == 'test':
        reasons.append('test_split_excluded')
    for name in ('image', 'label'):
        expected = item.get(f'source_{name}_sha256')
        if not expected or record.get(f'reviewed_{name}_sha256') != expected:
            reasons.append(f'{name}_hash_missing_or_changed')
    try:
        apply_operations(item, record)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        reasons.append('operations:' + str(exc))
    return not reasons, reasons


def load_review(value):
    return json.loads(value) if isinstance(value, str) else value
