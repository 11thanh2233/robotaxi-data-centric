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
    return {schema_version:2,operations:[],background_confirmed:false,approval:null,reviewed_image_sha256:"",reviewed_label_sha256:"",image_name:item.image_name,source_dataset:item.source_dataset,source_split:item.source_split,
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
    return {...base,...raw,schema_version:raw.schema_version || 1,
      reviewer:typeof raw.reviewer === 'string' ? raw.reviewer.trim() : '',
      reviewed_at:typeof raw.reviewed_at === 'string' ? raw.reviewed_at : '',
      qc_status:raw.qc_status === 'SAFE' && (raw.schema_version !== 2 || !raw.approval || raw.approval.decision !== 'HUMAN_APPROVED') ? 'MANUAL_REVIEW' : raw.qc_status || 'MANUAL_REVIEW',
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
    storage.setItem(STORAGE_KEY, JSON.stringify({schema_version:2,reviewer_identity:String(reviewerIdentity || '').trim(),items}));
  }
  function mergeImport(state, payload) {
    if (!payload || ![1,2].includes(payload.schema_version) || !payload.items || typeof payload.items !== 'object' || Array.isArray(payload.items)) {
      throw new Error('Expected a schema-version-1 JSON object with an items dictionary.');
    }
    const items = {...state.items};
    let imported = 0, rejected = 0;
    for (const [key, raw] of Object.entries(payload.items)) {
      const normalized = normalizeRecord(key, {...raw,schema_version:payload.schema_version});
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
  function validPolygon(poly) {
    if (!Array.isArray(poly) || poly.some(p=>!Array.isArray(p)||p.length!==2||p.some(v=>typeof v!=='number'||!Number.isFinite(v)||v<0||v>1)))return false;
    const eq=(a,b)=>a[0]===b[0]&&a[1]===b[1];
    let p=poly.filter((x,i)=>!i||!eq(x,poly[i-1]));
    while(p.length>1&&eq(p[0],p[p.length-1]))p.pop();
    if(p.length<3)return false;
    const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
    const on=(a,b,c,o)=>Math.abs(o)<=1e-12&&b[0]>=Math.min(a[0],c[0])-1e-12&&b[0]<=Math.max(a[0],c[0])+1e-12&&b[1]>=Math.min(a[1],c[1])-1e-12&&b[1]<=Math.max(a[1],c[1])+1e-12;
    let area=0;
    for(let i=0;i<p.length;i++) {
      const a=p[i],b=p[(i+1)%p.length];area+=a[0]*b[1]-b[0]*a[1];
      for(let j=i+2;j<p.length-(i===0?1:0);j++) {
        const c=p[j],d=p[(j+1)%p.length];
        const o1=cross(a,b,c),o2=cross(a,b,d),o3=cross(c,d,a),o4=cross(c,d,b);
        const proper=o1*o2 < -1e-24 && o3*o4 < -1e-24;
        const touching=on(a,c,b,o1)||on(a,d,b,o2)||on(c,a,d,o3)||on(c,b,d,o4);
        if(proper||(touching&&![eq(a,c),eq(a,d),eq(b,c),eq(b,d)].some(Boolean)))return false;
      }
    }
    return Math.abs(area)>1e-14;
  }
  function safeGate(item, record) {
    const reasons = [];
    if (!record.reviewer || !record.reviewer.trim()) reasons.push('missing_reviewer');
    if (!CHECKS.every(field => record[field] === true)) reasons.push('checks_incomplete');
    if (!record.review_notes || !record.review_notes.trim()) reasons.push('missing_notes');
    if (record.schema_version !== 2) reasons.push('legacy_review_requires_reapproval');
    if (String(item.source_split).toLowerCase() === 'test') reasons.push('test_split_excluded');
    if (!item.source_image_sha256 || !item.source_label_sha256) reasons.push('missing_source_hashes');
    const instances = Array.isArray(item.instances) ? item.instances : [];
    const known = new Set(instances.map(x => String(x.source_instance_id ?? x.line)));
    const consumed = new Set(), targets = new Set();
    let outputs = 0;
    if (!Array.isArray(record.operations)) reasons.push('missing_operations');
    for (const op of record.operations || []) {
      if (!['KEEP','MERGE','RELABEL','DELETE','ADD','REPAIR'].includes(op.action)) reasons.push('invalid_action');
      const ids = op.source_instance_ids;
      if (!Array.isArray(ids)) { reasons.push('invalid_sources'); continue; }
      if ((op.action === 'ADD' && ids.length) || (op.action !== 'ADD' && !ids.length) || (op.action === 'MERGE' && ids.length < 2)
        || (!['MERGE','DELETE','ADD'].includes(op.action) && ids.length !== 1)) reasons.push('invalid_source_count');
      for (const id of ids) {
        if (typeof id !== 'string' || !known.has(id) || consumed.has(id)) reasons.push('unknown_or_duplicate_source');
        consumed.add(id);
      }
      if (typeof op.reason !== 'string' || !op.reason.trim()) reasons.push('missing_edit_reason');
      if (op.action === 'DELETE') continue;
      outputs++;
      if (typeof op.target_instance_id !== 'string' || !op.target_instance_id.trim() || targets.has(op.target_instance_id)) reasons.push('invalid_target_id');
      targets.add(op.target_instance_id);
      if (!Number.isInteger(op.target_class_id) || op.target_class_id < 0 || op.target_class_id >= TARGETS.length) reasons.push('invalid_target_class');
      if (['ADD','REPAIR'].includes(op.action) && !op.polygon) reasons.push('corrected_polygon_required');
      if (['KEEP','RELABEL'].includes(op.action) && op.polygon) reasons.push('geometry_change_requires_REPAIR');
      const polygons = op.polygon ? [op.polygon] : ids.map(id => (instances.find(x => String(x.source_instance_id ?? x.line) === id) || {}).points);
      for (const poly of polygons) {
        if (!validPolygon(poly)) reasons.push('invalid_polygon');
      }
    }
    if ([...known].some(id => !consumed.has(id))) reasons.push('unresolved_source_instances');
    if (!outputs && record.background_confirmed !== true) reasons.push('background_confirmation_required');
    if (outputs && record.background_confirmed === true) reasons.push('background_conflicts_with_instances');
    return {ok:reasons.length === 0,reasons};
  }
  function confirmStatus(item, record, status, now = () => new Date().toISOString()) {
    if (!STATUSES.includes(status)) throw new Error('Invalid review status.');
    if (!record.reviewer || !record.reviewer.trim()) throw new Error('Enter reviewer name before saving a review status.');
    if (status === 'SAFE') {
      const gate = safeGate(item, record);
      if (!gate.ok) throw new Error('SAFE gate failed: ' + gate.reasons.join(', '));
    }
    const stamp = now();
    if (!validTimestamp(stamp)) throw new Error('Review timestamp must be ISO 8601 UTC.');
    record.qc_status = status;
    record.reviewed_at = stamp;
    record.reviewed_image_sha256 = item.source_image_sha256 || '';
    record.reviewed_label_sha256 = item.source_label_sha256 || '';
    record.approval = status === 'SAFE' ? {decision:'HUMAN_APPROVED',reviewer:record.reviewer,reviewed_at:stamp} : null;
    return record;
  }
  function exportPayload(state, exportedAt = new Date().toISOString()) {
    return {schema_version:2,exported_at:exportedAt,reviewer_identity:String(state.reviewerIdentity || '').trim(),items:state.items};
  }
  return {STORAGE_KEY,TARGETS,CHECKS,STATUSES,imageId,emptyRecord,validTimestamp,normalizeRecord,load,save,mergeImport,validPolygon,safeGate,confirmStatus,exportPayload};
});
