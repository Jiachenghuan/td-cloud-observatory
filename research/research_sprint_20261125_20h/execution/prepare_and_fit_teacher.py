"""Validate completed repaired geometry bank before any CPU teacher fit."""
from pathlib import Path
import time,json,hashlib,subprocess,sys
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'teacher'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
while not (OUT/'FEATURE_AUDIT.json').exists():
 assert time.time()<1795662215;time.sleep(5)
audit=json.loads((OUT/'FEATURE_AUDIT.json').read_text());assert audit['builder_sha256']==sha(HERE/'build_teacher_features.py');assert audit['feature_sha256']==sha(OUT/'FEATURES.npz')
assert '(gd[1]<=8)' in (HERE/'build_teacher_features.py').read_text()
with np.load(OUT/'FEATURES.npz') as z:
 d=z['D'];e=z['extension'];valid=z['feature_valid'];target=z['teacher_target'];features=z['features'];assert not (d&e).any();assert (valid|~d).all() and (valid|~e).all();assert np.isfinite(features).all();np.testing.assert_allclose(target.sum(1)[d],1,atol=1e-6)
 dc=d.sum((1,2));ec=e.sum((1,2));assert (dc>=10).sum()>=150,'Repaired geometry insufficient; report before fit'
 lock=dict(status='READY_FOR_TEACHER',S1_center_tolerance_km=8,S2_center_tolerance_km=8,DPR_clock_seconds=180,nominal_AHI_clock_seconds=900,min_queries=52,feature_sha256=sha(OUT/'FEATURES.npz'),audit_sha256=sha(OUT/'FEATURE_AUDIT.json'),builder_sha256=sha(HERE/'build_teacher_features.py'),supplement_sha256=sha(HERE.parent/'design/CORE_SUPPLEMENT_V2.json'),D_cell_quantiles=np.quantile(dc,[0,.25,.5,.75,1]).tolist(),extension_cell_quantiles=np.quantile(ec,[0,.25,.5,.75,1]).tolist(),passes_D_below10=int((dc<10).sum()),passes_extension_below10=int((ec<10).sum()),original_class_mapping_mismatches=sum(r['original_class_mapping_mismatches'] for r in audit['records']),geometry_repair_before_teacher_fit=True,no_confirmation_labels_read=True)
(OUT/'FEATURE_LOCK.json').write_text(json.dumps(lock,indent=2));print(json.dumps(lock),flush=True)
subprocess.run([sys.executable,str(HERE/'fit_teacher.py')],check=True)
