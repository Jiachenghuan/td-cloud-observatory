"""Independent post-construction checks before formal training lock."""
from pathlib import Path
import json,hashlib,time
import numpy as np
HERE=Path(__file__).resolve().parent;BANK=HERE/'bank_local'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    start=time.perf_counter();ready=read(BANK/'READY.json');m=read(HERE.parent/'design/EXPOSED107_PASS_MAP.json');mapping={r['pass_id']:r for r in m['records']}
    x=np.load(BANK/'X.npy',mmap_mode='r');checks=[]
    with np.load(BANK/'ROWS.npz') as z:rows={k:z[k].copy() for k in z.files}
    assert len(np.unique(rows['tie']))==124105
    for r in ready['records']:
        expected=r['input_sha256'];actual=sha(r['input_file']);assert actual==expected
        ref=mapping[r['pass_id']]
        if ref.get('target_sha256'):assert sha(ref['target_file'])==ref['target_sha256']
        for path,digest in zip(r['source_files'],r['source_sha256']):
            if ref.get('raw_reference_file')==path:assert digest==ref['raw_reference_sha256']
            if ref.get('label_support_file')==path:assert digest==ref['label_support_sha256']
        i=r['index'];assert np.isfinite(x[i]).all();take=rows['row_scene']==i
        assert (rows['pass_id'][take]==r['pass_id']).all() and (rows['storm'][take]==r['storm']).all() and take.sum()==r['rows']
        checks.append(dict(pass_id=r['pass_id'],input_actual_sha256=actual,target_source_verified=True,finite_X=True,row_identity_verified=True))
        if (i+1)%30==0:print('AUDIT_PASS',i+1,flush=True)
    for name,record in ready['files'].items():assert sha(BANK/name)==record['sha256']
    receipt=dict(status='PASS_ALL_INPUT_HASHES_TARGET_HASHES_FINITE_X_AND_UNIQUE_IDENTITIES',ready_sha256=sha(BANK/'READY.json'),records=checks,seconds=time.perf_counter()-start,post_build_audit_of_bank_created_before_builder_hash_assert_amendment=True)
    (BANK/'VALIDATION.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print('BANK_VALIDATION_PASS',receipt['seconds'],flush=True)
if __name__=='__main__':main()
