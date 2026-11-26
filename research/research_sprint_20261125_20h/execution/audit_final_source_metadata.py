"""Post-acquisition provenance audit. Reads JSON receipts only, never label payloads."""
from pathlib import Path
import argparse,collections,hashlib,json,time

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'source'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');args=ap.parse_args()
    final=SOURCE/'FINAL_MANIFEST.json'
    while args.wait and not final.exists():
        assert time.time()<1795662215;time.sleep(10)
    assert final.exists()
    manifest=read(final);ready=read(SOURCE/'READY.json');plan=read(SOURCE/'PLAN.json')
    rows=manifest['rows'];assert rows==ready['rows']
    old=read(SOURCE/'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json')
    excluded=set(plan['excluded_storms'])|set(plan['excluded_this_round'])
    candidates=[x['ATCF_ID'] for x in plan['candidates']]
    storms=list(dict.fromkeys(r['storm'] for r in rows))
    assert not set(storms)&excluded
    assert set(storms)<=set(candidates)
    assert storms==[s for s in candidates if s in storms]
    assert len({r['pass_id'] for r in rows})==len(rows)
    assert len(storms)==manifest['storms'] and len(rows)==manifest['passes']
    assert manifest['source_plan_sha256']==sha(SOURCE/'PLAN.json')
    old_orbits=set(old['GPM_orbits']);old_objects=set(old['HSD_object_basenames'])
    receipt_hashes={};new_objects=set();new_orbits=set();perstorm=[]
    for storm in storms:
        passes=[r for r in rows if r['storm']==storm]
        assert 1<=len(passes)<=plan['max_passes_per_storm']
        epochs=[r['overpass_epoch'] for r in passes]
        assert epochs==sorted(epochs)
        assert all(b-a>=plan['minimum_pass_spacing_seconds'] for a,b in zip(epochs,epochs[1:]))
        for r in passes:
            assert r['allocation']=='sealed_external_test'
            assert r['orbit'] not in old_orbits;new_orbits.add(r['orbit'])
            receipt_path=SOURCE/r['source_receipt'];receipt=read(receipt_path)
            assert receipt['pass_id']==r['pass_id'] and receipt['storm']==storm
            assert receipt['label_datasets_read'] is False
            assert receipt['all_histories_strictly_past'] is True
            for observation in receipt['observations']:
                for obj in observation['objects']:
                    basename=Path(obj['key']).name
                    assert basename not in old_objects,basename
                    new_objects.add(basename)
            receipt_hashes[r['source_receipt']]=sha(receipt_path)
        perstorm.append(dict(storm=storm,passes=len(passes),pass_spacing_seconds=None if len(epochs)==1 else epochs[1]-epochs[0]))
    report=dict(status='PASS_FINAL_SOURCE_METADATA_INDEPENDENCE',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),storms=len(storms),passes=len(rows),years=dict(sorted(collections.Counter(s[-4:] for s in storms).items())),ordered_storms=storms,perstorm=perstorm,unique_GPM_orbits=len(new_orbits),unique_HSD_objects=len(new_objects),historical_excluded_storm_count=len(excluded),historical_GPM_orbits=len(old_orbits),historical_HSD_objects=len(old_objects),overlap_storms=0,overlap_GPM_orbits=0,overlap_HSD_objects=0,source_plan_sha256=sha(SOURCE/'PLAN.json'),final_manifest_sha256=sha(final),source_ready_sha256=sha(SOURCE/'READY.json'),dependency_index_sha256=sha(SOURCE/'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json'),input_receipt_hashes=receipt_hashes,script_sha256=sha(Path(__file__)),reference_payloads_opened=False,model_predictions_opened=False,scope='Metadata-only independence audit; acquisition mechanical support QC is separately disclosed and is not claimed label-blind')
    dest=HERE/'FINAL_SOURCE_METADATA_AUDIT.json';assert not dest.exists();dest.write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in report.items() if k not in ['input_receipt_hashes','perstorm','ordered_storms']}),flush=True)
if __name__=='__main__':main()
