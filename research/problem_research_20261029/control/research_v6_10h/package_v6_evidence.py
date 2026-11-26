"""Compact reproducibility bundle; preserve raw data/checkpoints in workspace."""
from pathlib import Path
import json,hashlib,zipfile,sys,datetime,shutil
ROOT=Path.cwd();BASE=ROOT/'research/problem_research_20261029';HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/research_temporal_v6';PDF=ROOT/'output/pdf/temporal_precipitation_composition_v6.pdf'
sys.path.insert(0,str(ROOT/'research/auto_research'));from persistent_coordinator_disk_guard_v1 import PersistentDiskGate
gate=PersistentDiskGate(ROOT/'research/auto_research/PAUSED_DISK_LATCH.json');gate.check()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
 return h.hexdigest()
qa=json.loads((OUT/'VISUAL_QA.json').read_text());assert qa['status']=='PASS' and qa['pdf_sha256']==sha(PDF)
assert qa['english_pdf_sha256']==sha(OUT/'ENGLISH_MANUSCRIPT.pdf') and qa['english_pages_reviewed']>0
files=set([PDF]);files.update(p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.json','.txt','.png','.pdf'] and p.name not in ['EVIDENCE_MANIFEST.json','ARCHIVE_RECEIPT.json'])
for p in HERE.rglob('*'):
 if not p.is_file() or '__pycache__' in p.parts or '.git' in p.parts:continue
 rel=p.relative_to(HERE)
 if len(rel.parts)>1 and rel.parts[0]=='prior_code' and rel.parts[1] in ['gprof_ir','PRE-Net','PRE-Net_source','pytorch_retrieve_source','wheels']:continue
 if p.suffix in ['.py','.json','.txt','.toml'] and 'adapter_smoke' not in p.parts:files.add(p)
 if p.suffix=='.log' and p.stat().st_size<10*1024**2:files.add(p)
 if p.name in ['OOF.npz','PREDICTIONS_AND_REFERENCE.npz','FRESH_EXTERNAL_PREDICTIONS.npz']:files.add(p)
# Current modules import earlier project data/geometry/metric implementations.
# Preserve authored source dependencies without copying third-party environments.
excluded={'deps','envs','site-packages','__pycache__','prior_code','node_modules','.git','runtime','.venv','venv'}
for branch in ['control','design','execution']:
 for p in (BASE/branch).rglob('*.py'):
  if not excluded.intersection(p.relative_to(BASE).parts):files.add(p)
files.add(ROOT/'research/auto_research/persistent_coordinator_disk_guard_v1.py')
literature=BASE/'literature/research_v6_10h';files.update(p for p in literature.glob('*') if p.is_file() and p.suffix in ['.txt','.json','.py'])
cpu=BASE/'design/research_v6_10h'
for folder in [cpu,cpu/'expanded_training_v1',cpu/'catboost128_original_v1',cpu/'catboost_standard_v1']:
 for p in folder.rglob('*') if folder!=cpu else folder.glob('*'):
  if p.is_file() and (p.suffix in ['.py','.json','.txt'] or p.name in ['OOF.npz','OOF_PREDICTIONS.npz','EXTERNAL_FEATURE_ONLY_PREDICTIONS.npz']):files.add(p)
execution=BASE/'execution/research_v6_10h'
for name in ['FINAL_DELIVERY_INTEGRITY.json','FINAL_INPUT_AUDIT.json','FINAL_MANIFEST.json','STAGE1_TRAINING_READY.json','READY_FINAL_STORMS.json','RESOURCE_LEDGER.json','V5_CACHE_CLEANUP.json','V5_POST_CLEANUP_INTEGRITY.json','LEGACY_FOURBAND_TRAINING_INVENTORY.json']:
 p=execution/name
 if p.exists():files.add(p)
inventory=[]
for p in sorted(HERE.rglob('*.pt')):inventory.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)))
checkpoint=OUT/'CHECKPOINT_INVENTORY.json';checkpoint.write_text(json.dumps(dict(status='RETAINED_IN_WORKSPACE_NOT_DUPLICATED_IN_ZIP',checkpoints=inventory),indent=2),encoding='utf8');files.add(checkpoint)
run=OUT/'REPRODUCTION.txt';run.write_text('V6 reproducibility entry points\n\nRun from the original workspace root. The bundle contains code, immutable configurations, source hashes, full OOF/fresh predictions and metrics. Large public-source input banks and model checkpoints remain in the workspace; their paths and hashes are retained. This is an evidence bundle, not a standalone copy of every raw observation.\n\nGPU Python: .venv-sam31/Scripts/python.exe (PyTorch2.10, CUDA12.8). CPU tree environment: research/auto_research/envs/cpu_v1/Scripts/python.exe.\n\nTraining membership: control/research_v6_10h/expanded_v1/formal87/MEMBERSHIP.json.\nOriginal fixed models: run_* scripts and model PLAN.json. Formal shared-cohort runs: run_expanded_neural.py, run_motion_confirmation_controls.py, run_pointmatched_control.py, run_final_information_controls.py, run_raw_motion_combination.py. These queues are serialized through completion markers. The GPROF baseline uses the equivalent stable log-area-mean cross entropy and learning rate 0.0003; GPROF_STABILITY_REPAIR.json preserves the failed earlier attempt and numerical checks. INFORMATION_ABLATION_SELECTION.json records the development-selected common backbone for the spectral/history controls. Final selection/prediction/evaluation: CONFIRMATION_LOCK.json, MOTION_SECONDARY_LOCK.json, train_expanded.py --stage final, evaluate_fresh.py, analyze_motion_confirmation.py.\n\nDo not use exposed external labels to change the frozen historical comparison. Existing completion markers skip completed work; use a separate output location for a new scientific experiment. Seeds are recorded, but exact floating-point/GPU bit reproducibility is not asserted.\n\nThe original10hour coordinator window was interrupted by model-servicecapacity failure. Background work continued; remaining shared-cohort fitting and one new external confirmation were completed after recovery.\n',encoding='utf8');files.add(run)
manifest=OUT/'EVIDENCE_MANIFEST.json';records=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)];manifest.write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=records,checkpoint_count=len(inventory),raw_data_duplicated=False),indent=2),encoding='utf8');files.add(manifest)
archive=ROOT/'output/temporal_precipitation_v6_evidence.zip';gate.check()
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(files):z.write(p,str(p.relative_to(ROOT)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None;count=len(z.namelist())
receipt=dict(status='COMPLETE_VERIFIED_EVIDENCE_ARCHIVE',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive=str(archive.resolve()),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),files=count,pdf_sha256=sha(PDF),free_disk_GiB=shutil.disk_usage(ROOT).free/1024**3,checkpoints_retained=len(inventory));(OUT/'ARCHIVE_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf8');print(json.dumps(receipt),flush=True)
