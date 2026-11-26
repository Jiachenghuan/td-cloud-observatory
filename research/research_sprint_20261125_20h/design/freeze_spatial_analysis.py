"""Freeze tested exploratory companion without modifying primary analysis."""
from pathlib import Path
from datetime import datetime, timezone
import json
from evaluation_core import read, sha
from select_development import save_once
from analyze_spatial_exploration import protocol_hashes

HERE=Path(__file__).resolve().parent
test=read(HERE/'SPATIAL_EXPLORATION_TEST_RESULT.json')
assert test['status']=='PASS' and test['new_confirmation_labels_read'] is False
assert test['code_sha256']==sha(HERE/'analyze_spatial_exploration.py') and test['protocol_hashes']==protocol_hashes()
primary=read(HERE/'ANALYSIS_IMPLEMENTATION_LOCK.json')
for name,digest in primary['code_hashes'].items():assert sha(HERE/name)==digest
protocol=read(HERE/'SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json')
assert protocol['base_teacher']['lock_sha256']==sha(HERE.parent/'execution/teacher/PSEUDO_LOCK.json')
assert protocol['base_teacher']['probability_sha256']==sha(HERE.parent/'execution/teacher/PSEUDO.npz')
lock=dict(status='TESTED_FROZEN_EXPLORATORY_IMPLEMENTATION',UTC=datetime.now(timezone.utc).isoformat(),code_sha256=sha(HERE/'analyze_spatial_exploration.py'),protocol_hashes=protocol_hashes(),
          primary_implementation_lock_sha256=sha(HERE/'ANALYSIS_IMPLEMENTATION_LOCK.json'),test_result_sha256=sha(HERE/'SPATIAL_EXPLORATION_TEST_RESULT.json'),test_code_sha256=sha(HERE/'test_spatial_exploration.py'),
          primary_numerical_scripts_unchanged=True,trigger='Exact predeclared conjunction, teacher G/MSE tolerance1e-8, no other scientific condition',secondary='J40−E40 and J40−frozenBstar, paired descriptive CIs only, no p-values or adoption/reselection',new_confirmation_labels_read=False)
save_once(HERE/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json',lock)
print(json.dumps(dict(status=lock['status'],sha256=sha(HERE/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json')),indent=2))
