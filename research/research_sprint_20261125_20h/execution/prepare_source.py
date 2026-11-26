"""Freeze unused storms and copy acquisition code into this sprint's C directory."""
from pathlib import Path
import json, re, hashlib, shutil, time
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;OLD=ROOT/'research/final_round_20261112/execution/source';DEST=HERE/'source'
DEST.mkdir(exist_ok=True)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
oldplan=json.loads((OLD/'PLAN.json').read_text());touched=set();evidence=[]
for sub in ['metadata_QC','storm_results','failures','input_scenes','passes','sealed_external_test/raw_GMI','sealed_external_test/labels','additional_development/raw_GMI','additional_development/labels']:
 for p in (OLD/sub).glob('*'):
  ids=re.findall(r'WP\d{6}',p.name);touched.update(ids)
  if ids:evidence.append({'path':str(p),'storms':ids})
q=json.loads((OLD/'TOUCHED_SOURCE_EXCLUSIONS.json').read_text());touched.update(v[0] for v in q['orbits'].values());touched.update(v[0] for v in q['HSD_objects'].values())
candidates=[dict(c,sprint_rank=i+1) for i,c in enumerate(c for c in oldplan['candidates'] if c['ATCF_ID'] not in touched)]
assert len(candidates)==44
plan={k:v for k,v in oldplan.items() if k not in ['audit','candidates','UTC','full_acquisition_status']}
plan.update(status='FROZEN_BEFORE_NEW_NETWORK_READS',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),candidates=candidates,prior_plan_sha256=sha(OLD/'PLAN.json'),excluded_this_round=sorted(touched),candidate_order='Preserve previous fixed candidate order after excluding every previous metadata probe, source attempt, label admission and touched dependency storm',stage='sprint_20261125_fresh_confirmation',maximum_full_DPR_admissions=26,maximum_total_full_DPR_admissions=26,role_caps={'additional_development':0,'sealed_external_test':26},acquisition_cutoff_UTC='2026-11-26T03:03:35+00:00',full_acquisition_status='AUTHORIZED_NEW_20H_SPRINT',source_budget={'download_bytes':60*1024**3,'new_sprint_storage_bytes':100*1024**3,'C_free_floor_bytes':100*1024**3})
assert not (DEST/'PLAN.json').exists();save(DEST/'PLAN.json',plan);save(DEST/'EXCLUSION_AUDIT.json',{'source':str(OLD),'excluded':sorted(touched),'evidence':evidence,'prior_excluded_storms':oldplan['excluded_storms']})
idx=json.loads((OLD/'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json').read_text());idx['GPM_orbits']=sorted(set(idx['GPM_orbits'])|set(map(int,q['orbits'])));idx['HSD_object_basenames']=sorted(set(idx['HSD_object_basenames'])|set(q['HSD_objects']));idx['added_prior_round_touch_sha256']=sha(OLD/'TOUCHED_SOURCE_EXCLUSIONS.json');save(DEST/'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json',idx)
copies=[]
for name in ['acquire_pairs.py','runtime_v6.py','catalog_and_metadata.py','c_grid.py','original_band.py','parallel_range_download_v7.py','range_download_v5.py','window_prefix_download_v8.py']:
 shutil.copy2(OLD/name,DEST/name);copies.append({'name':name,'source_sha256':sha(OLD/name)})
p=DEST/'runtime_v6.py';s=p.read_text()
s=s.replace("sys.path.insert(0,str(ROOT/'research/auto_research'))\nfrom persistent_coordinator_disk_guard_v1 import PersistentDiskGate", "class SprintDiskGate:\n def check(self):\n  if shutil.disk_usage(ROOT).free < 100*1024**3:raise RuntimeError('New sprint C free space floor100GiB')")
s=s.replace("gate=PersistentDiskGate(ROOT/'research/auto_research/PAUSED_DISK_LATCH.json')","gate=SprintDiskGate()")
s=s.replace('LIMIT=20*1024**3','LIMIT=60*1024**3')
s=s.replace("if shutil.disk_usage('F:/').free<15*1024**3:raise StopWork('F drive15GiB free floor')","if DEADLINE is not None and time.time()>=DEADLINE:raise StopWork('New sprint acquisition cutoff for final3h reserve')")
s=s.replace("if charged>=19*1024**3:raise StopWork('19GiB charged download stop before20GiB hard limit')","if charged>=59*1024**3:raise StopWork('59GiB download guard before60GiB hard limit')")
s=s.replace("scratch=Path('F:/CodexScratch/random_signal_final_round_20261112')","scratch=HERE.parent")
s=s.replace("if storage>=28*1024**3:raise StopWork('Final round combined new storage28GiB hard limit')","if storage>=100*1024**3:raise StopWork('New sprint100GiB storage limit')")
s=s.replace("deadline_UTC=None,combined_new_storage_limit_bytes=28*1024**3,F_minimum_free_bytes=15*1024**3","deadline_UTC=DEADLINE,combined_new_storage_limit_bytes=100*1024**3,C_minimum_free_bytes=100*1024**3")
p.write_text(s,encoding='utf8')
for c in copies:c['new_sha256']=sha(DEST/c['name'])
save(DEST/'SOURCE_LOCK.json',{'UTC':plan['UTC'],'plan_sha256':sha(DEST/'PLAN.json'),'files':copies,'old_source_unchanged':True,'destination_drive':'C','fresh_candidates':len(candidates),'no_fresh_label_read_yet':True})
print('FROZEN',len(candidates),sha(DEST/'PLAN.json'))
