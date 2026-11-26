"""Seal tested numerical implementation before confirmation reference access."""
from pathlib import Path
from datetime import datetime, timezone
import json
from evaluation_core import read, sha
from select_development import contract_hashes, save_once
from analyze_confirmation import CODE_FILES

HERE=Path(__file__).resolve().parent
code={name:sha(HERE/name) for name in CODE_FILES}
tests=['ANALYSIS_TEST_RESULT.json','PIPELINE_TEST_RESULT.json']
for name in tests:
    result=read(HERE/name)
    assert result['status']=='PASS' and result['new_confirmation_labels_read'] is False
    assert result['analysis_code_hashes']==code
lock=dict(status='TESTED_AND_FROZEN_BEFORE_CONFIRMATION_ACCESS',UTC=datetime.now(timezone.utc).isoformat(),
          code_hashes=code,contract_hashes=contract_hashes(),test_result_hashes={name:sha(HERE/name) for name in tests},
          PMW_diagnostic_supplement_sha256=sha(HERE/'PMW_DIAGNOSTIC_SUPPLEMENT.json'),
          bootstrap=dict(unit='paired storm',replicates=100000,seed=2026112505,method='percentile95'),
          signflip=dict(exact_N_at_most=24,MC_draws=1000000,MC_seed=2026112506,correction='+1'),
          main='E vs Bstar selected once from B0/C/D/I using all27 exposed-development predictions',
          mechanism_family=['D-C','E-D','E-C','I-C','E-I'],mechanism_policy='40epoch three-seed probability ensemble; two-sided Holm5',
          new_confirmation_labels_read=False)
save_once(HERE/'ANALYSIS_IMPLEMENTATION_LOCK.json',lock)
print(json.dumps(dict(status=lock['status'],sha256=sha(HERE/'ANALYSIS_IMPLEMENTATION_LOCK.json')),indent=2))
