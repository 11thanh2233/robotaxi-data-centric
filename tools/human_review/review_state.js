/* Schema-v1 review state persistence shared by the offline UI and Node tests. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.HumanReviewState = api;
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';
  const STORAGE_KEY = 'robotaxi-human-review-state-v1';
  const TARGETS = ['Car','Bus','Truck','Other vehicle','Motorcycle','Motorcyclist','Bicycle','Cyclist','Pedestrian','Sign','Traffic light'];
  const CHECKS = ['image_completeness_checked','polygon_quality_checked','class_mapping_checked','issue_flags_checked'];
  const STATUSES = ['MANUAL_REVIEW','SAFE','EXCLUDE'];

  function imageId(item) {
    const values = [item && item.source_dataset, item && item.source_split, item && item.image_name];
    if (values.some(v => typeof v !== 'string' || !v.trim() || v.includes('|'))) throw new Error('Image identity requires source_dataset, source_split, and image_name.');
    return values.join('|');
  }
  function emptyRecord(item) {
    return {image_name:item.image_name,source_dataset:item.source_dataset,source_split:item.source_split,
      reviewer:'',reviewed_at:'',image_completeness_checked:false,polygon_quality_checked:false,
      class_mapping_checked:false,issue_flags_checked:false,qc_status:'MANUAL_REVIEW',review_notes:'',
      issue_flags:Array.isArray(item.issue_flags)?[...item.issue_flags]:[],instance_mappings:{}};
  }
  function validTimestamp(value) {
    if (typeof value !== 'string' || !value.trim()) return false;
    const date = new Date(value);
    return Number.isFinite(date.getTime()) && /(?:Z|\+00:00)$/.test(value);
  }
  function normalizeRecord(key, raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    let derived;
    try { derived = imageId(raw); } catch (_) { return null; }
    if (derived !== key || !STATUSES.includes(raw.qc_status || 'MANUAL_REVIEW')) return null;
    const base = emptyRecord(raw);
    const maps = raw.instance_mappings && typeof raw.instance_mappings === 'object' && !Array.isArray(raw.instance_mappings) ? raw.instance_mappings : {};
    const normalizedMappings = {};
    for (const [line, mapping] of Object.entries(maps)) {
      if (!mapping || typeof mapping !== 'object' || Array.isArray(mapping)) continue;
      const rawId = mapping.target_class_id;
      const id = rawId === null || rawId === '' || rawId === undefined ? null : Number(rawId);
      normalizedMappings[String(line)] = {
        target_class_id: Number.isInteger(id) ? id : null,
        target_class_name: typeof mapping.target_class_name === 'string' ? mapping.target_class_name : ''
      };
    }
    return {...base,...raw,
      reviewer:typeof raw.reviewer === 'string' ? raw.reviewer.trim() : '',
      reviewed_at:typeof raw.reviewed_at === 'string' ? raw.reviewed_at : '',
      qc_status:raw.qc_status || 'MANUAL_REVIEW',
      review_notes:typeof raw.review_notes === 'string' ? raw.review_notes : '',
      ...Object.fromEntries(CHECKS.map(k => [k,raw[k] === true])),
      instance_mappings:normalizedMappings};
  }
  function load(storage, initialItems = {}) {
    let saved = {};
    try { saved = JSON.parse(storage.getItem(STORAGE_KEY) || '{}') || {}; } catch (_) { saved = {}; }
    const storedItems = saved.items && typeof saved.items === 'object' && !Array.isArray(saved.items) ? saved.items : {};
    const items = {};
    for (const [key, raw] of Object.entries(storedItems)) {
      const normalized = normalizeRecord(key, raw);
      if (normalized) items[key] = normalized;
    }
    for (const item of Object.values(initialItems)) {
      try {
        const key = imageId(item);
        if (!items[key]) items[key] = emptyRecord(item);
        else if (Array.isArray(item.issue_flags)) items[key].issue_flags = [...item.issue_flags];
      } catch (_) { /* invalid queue entries are ignored by the UI */ }
    }
    return {items, reviewerIdentity:typeof saved.reviewer_identity === 'string' ? saved.reviewer_identity.trim() : ''};
  }
  function save(storage, state, reviewerIdentity) {
    const items = {};
    for (const [key, raw] of Object.entries(state.items || {})) {
      const normalized = normalizeRecord(key, raw);
      if (normalized) items[key] = normalized;
    }
    storage.setItem(STORAGE_KEY, JSON.stringify({schema_version:1,reviewer_identity:String(reviewerIdentity || '').trim(),items}));
  }
  function mergeImport(state, payload) {
    if (!payload || payload.schema_version !== 1 || !payload.items || typeof payload.items !== 'object' || Array.isArray(payload.items)) {
      throw new Error('Expected a schema-version-1 JSON object with an items dictionary.');
    }
    const items = {...state.items};
    let imported = 0, rejected = 0;
    for (const [key, raw] of Object.entries(payload.items)) {
      const normalized = normalizeRecord(key, raw);
      if (!normalized) { rejected++; continue; }
      if (!Array.isArray(raw.issue_flags) && Array.isArray(items[key] && items[key].issue_flags)) {
        normalized.issue_flags = [...items[key].issue_flags];
      }
      items[key] = normalized;
      imported++;
    }
    return {state:{items,reviewerIdentity:typeof payload.reviewer_identity === 'string' && payload.reviewer_identity.trim()
      ? payload.reviewer_identity.trim() : state.reviewerIdentity}, imported, rejected};
  }
  function safeGate(item, record) {
    const reasons = [];
    if (!record.reviewer || !record.reviewer.trim()) reasons.push('missing_reviewer');
    if (!CHECKS.every(field => record[field] === true)) reasons.push('checks_incomplete');
    if (!record.review_notes || !record.review_notes.trim()) reasons.push('missing_notes');
    const instances = Array.isArray(item.instances) ? item.instances : [];
    const validLines = new Set(instances.map(ins => String(ins.line)));
    if (Object.keys(record.instance_mappings || {}).some(line => !validLines.has(line))) reasons.push('mapping_for_unknown_instance');
    if (instances.some(ins => {
      const mapping = record.instance_mappings[String(ins.line)];
      return !mapping || !Number.isInteger(mapping.target_class_id) || mapping.target_class_id < 0 || mapping.target_class_id >= TARGETS.length
        || mapping.target_class_name !== TARGETS[mapping.target_class_id];
    })) reasons.push('unresolved_or_invalid_instance_mapping');
    return {ok:reasons.length === 0,reasons};
  }
  function confirmStatus(item, record, status, now = () => new Date().toISOString()) {
    if (!STATUSES.includes(status)) throw new Error('Invalid review status.');
    if (!record.reviewer || !record.reviewer.trim()) throw new Error('Enter reviewer name before saving a review status.');
    if (status === 'SAFE') {
      const gate = safeGate(item, record);
      if (!gate.ok) throw new Error('SAFE gate failed: ' + gate.reasons.join(', '));
    }
    record.qc_status = status;
    record.reviewed_at = now();
    if (!validTimestamp(record.reviewed_at)) throw new Error('Review timestamp must be ISO 8601 UTC.');
    return record;
  }
  function exportPayload(state, exportedAt = new Date().toISOString()) {
    return {schema_version:1,exported_at:exportedAt,reviewer_identity:String(state.reviewerIdentity || '').trim(),items:state.items};
  }
  return {STORAGE_KEY,TARGETS,CHECKS,STATUSES,imageId,emptyRecord,validTimestamp,normalizeRecord,load,save,mergeImport,safeGate,confirmStatus,exportPayload};
});
