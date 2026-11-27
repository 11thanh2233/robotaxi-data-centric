const test = require('node:test');
const assert = require('node:assert/strict');
const Review = require('../tools/human_review/review_state.js');

function memoryStorage() {
  const values = new Map();
  return {getItem:key=>values.has(key)?values.get(key):null,
    setItem:(key,value)=>values.set(key,String(value)), values};
}
function image() {
  return {source_dataset:'Demo',source_split:'train',image_name:'one.jpg',issue_flags:[],
    source_image_sha256:'a'.repeat(64),source_label_sha256:'b'.repeat(64),instances:[{line:3,source_class_name:'Motorbike',source_class_id:3,points:[[.1,.1],[.4,.1],[.4,.4]]}]};
}

test('opening and exporting untouched state never stamps a review time', () => {
  const item=image(), storage=memoryStorage();
  const state=Review.load(storage,[item]);
  const id=Review.imageId(item), record=state.items[id];
  assert.equal(record.qc_status,'MANUAL_REVIEW');
  assert.equal(record.reviewed_at,'');
  Review.save(storage,state,'Reviewer A');
  const reread=Review.load(storage,[item]);
  const payload=Review.exportPayload(reread,'2026-01-01T00:00:00.000Z');
  assert.equal(payload.schema_version,2);
  assert.equal(payload.items[id].reviewed_at,'');
  assert.equal(payload.items[id].reviewer,'');
});

test('status action requires reviewer and stamps ISO UTC only on confirmation', () => {
  const item=image(), record=Review.emptyRecord(item);
  assert.throws(()=>Review.confirmStatus(item,record,'EXCLUDE'),/reviewer name/);
  assert.equal(record.reviewed_at,'');
  record.reviewer='Reviewer A';
  Review.confirmStatus(item,record,'MANUAL_REVIEW',()=> '2026-02-03T04:05:06.000Z');
  assert.equal(record.qc_status,'MANUAL_REVIEW');
  assert.equal(Review.validTimestamp(record.reviewed_at),true);
});

test('SAFE requires complete checks, notes, and an explicit valid instance mapping', () => {
  const item=image(), record=Review.emptyRecord(item);
  record.reviewer='Reviewer A';
  for (const check of Review.CHECKS) record[check]=true;
  record.review_notes='Reviewed image, masks, flags, and mapping.';
  assert.throws(()=>Review.confirmStatus(item,record,'SAFE'),/unresolved_source_instances/);
  record.operations=[{action:'KEEP',source_instance_ids:['3'],target_instance_id:'t1',target_class_id:4,reason:'Synthetic review fixture'}];
  assert.equal(Review.safeGate(item,record).ok,true);
  Review.confirmStatus(item,record,'SAFE',()=> '2026-02-03T04:05:06.000Z');
  assert.equal(record.qc_status,'SAFE');
});

test('localStorage reload and schema-v1 import preserve identity, status, notes, time, checks, mappings', () => {
  const item=image(), id=Review.imageId(item), storage=memoryStorage();
  const state=Review.load(storage,[item]);
  const record=state.items[id];
  Object.assign(record,{reviewer:'Reviewer A',reviewed_at:'2026-02-03T04:05:06.000Z',qc_status:'EXCLUDE',
    review_notes:'Occluded mask requires exclusion.',image_completeness_checked:true,polygon_quality_checked:true,
    class_mapping_checked:true,issue_flags_checked:true,
    instance_mappings:{'3':{target_class_id:5,target_class_name:'Motorcyclist'}}});
  state.reviewerIdentity='Reviewer A';
  Review.save(storage,state,state.reviewerIdentity);
  const reloaded=Review.load(storage,[item]);
  assert.deepEqual(reloaded.items[id],record);
  assert.equal(reloaded.reviewerIdentity,'Reviewer A');
  const imported=Review.mergeImport({items:{},reviewerIdentity:''},Review.exportPayload(reloaded,'2026-02-04T00:00:00.000Z'));
  assert.equal(imported.imported,1);
  assert.equal(imported.rejected,0);
  assert.equal(imported.state.items[id].reviewer,'Reviewer A');
  assert.equal(imported.state.items[id].reviewed_at,'2026-02-03T04:05:06.000Z');
  assert.equal(imported.state.items[id].instance_mappings['3'].target_class_name,'Motorcyclist');
});

test('invalid and mismatched imported image IDs are rejected without discarding existing state', () => {
  const item=image(), id=Review.imageId(item), keep=Review.emptyRecord(item);
  const merged=Review.mergeImport({items:{[id]:keep},reviewerIdentity:'X'},
    {schema_version:1,items:{'Demo|train|wrong.jpg':{...keep,image_name:'one.jpg'},bad:keep}});
  assert.equal(merged.imported,0);
  assert.equal(merged.rejected,2);
  assert.ok(merged.state.items[id]);
});

test('queue issue flags survive old schema-v1 imports without issue_flags field', () => {
  const item={...image(),issue_flags:['detection_box_not_polygon']};
  const id=Review.imageId(item), state=Review.load(memoryStorage(),[item]);
  assert.deepEqual(state.items[id].issue_flags,['detection_box_not_polygon']);
  const oldRecord={...state.items[id]};
  delete oldRecord.issue_flags;
  const imported=Review.mergeImport(state,{schema_version:1,items:{[id]:oldRecord}});
  assert.deepEqual(imported.state.items[id].issue_flags,['detection_box_not_polygon']);
});
