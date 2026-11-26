"""Version an isolated source pipeline; preserve historical implementation/evidence."""
from pathlib import Path
import json, shutil, hashlib
from prepare_new_confirmation import ROOT,HERE,OLD,read,sha

def main():
    assert shutil.disk_usage('C:/').free>=50*2**30
    dest=HERE/'source'
    assert dest.is_dir() and dest.resolve().is_relative_to(Path('F:/CodexScratch/random_signal_final_round_20261112').resolve())
    frozen=read(HERE/'NEW_CONFIRMATION_CANDIDATES.json')
    plan=dict(frozen,stage='final_confirmation',maximum_total_full_DPR_admissions=24,role_caps=dict(additional_development=0,sealed_external_test=24),target_total_ready_storms=20,target_minimum_external_ready_storms=20)
    plan['proposed_maximum_full_DPR_admissions']=24
    if (dest/'PLAN.json').exists():assert read(dest/'PLAN.json')==plan
    else:(dest/'PLAN.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    receipt=[]
    for name in ['runtime_v6.py','catalog_and_metadata.py','acquire_pairs.py','window_prefix_download_v8.py','parallel_range_download_v7.py','range_download_v5.py','original_band.py','c_grid.py']:
        original=(OLD/name).read_text(encoding='utf-8');code=original
        if name=='runtime_v6.py':
            code=code.replace('import os,sys,json,time,hashlib,threading,ctypes,urllib.request,traceback','import os,sys,json,time,hashlib,threading,ctypes,urllib.request,traceback,shutil')
            code=code.replace('DEADLINE=datetime(2026,11,5,23,26,tzinfo=timezone.utc).timestamp();LIMIT=20*1024**3','DEADLINE=None;LIMIT=20*1024**3')
            code=code.replace(" if time.time()>=DEADLINE:raise StopWork('Authorized deadline reached')", " if shutil.disk_usage('F:/').free<15*1024**3:raise StopWork('F drive15GiB free floor')")
            code=code.replace("   for p in HERE.rglob('*'):","   scratch=Path('F:/CodexScratch/random_signal_final_round_20261112')\n   for p in scratch.rglob('*'):")
            code=code.replace('     if p.is_file():total+=p.stat().st_size',"     if 'preserved_caches' not in p.relative_to(scratch).parts and p.is_file():total+=p.stat().st_size")
            code=code.replace(" if storage>=19*1024**3:raise StopWork('19GiB storage stop before20GiB hard limit')", " if storage>=28*1024**3:raise StopWork('Final round combined new storage28GiB hard limit')")
            code=code.replace('deadline_UTC=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat()', 'deadline_UTC=None,combined_new_storage_limit_bytes=28*1024**3,F_minimum_free_bytes=15*1024**3')
        if name=='acquire_pairs.py':
            code=code.replace("  rt.check();role=storm['allocation'];limit=ROLE_CAPS[role]", "  rt.check()\n  if len(completed)>=PLAN['target_total_ready_storms']:break\n  role=storm['allocation'];limit=ROLE_CAPS[role]")
            code=code.replace(" roots += list((rt.BASE/'execution').glob('*/independent_source_cohort_v1/objects'))", " roots += list((rt.BASE/'execution').glob('*/independent_source_cohort_v1/objects'))\n roots.append(rt.BASE/'execution/research_v6_10h/objects')")
        (dest/name).write_text(code,encoding='utf-8')
        receipt.append(dict(name=name,source_sha256=sha(OLD/name),new_sha256=sha(dest/name),modified=code!=original))
    for folder in ['catalog','metadata_QC']:(dest/folder).mkdir(exist_ok=True)
    for storm in plan['candidates']:
        sid=storm['ATCF_ID'];cat=OLD/'catalog'/f'{sid}.json';shutil.copy2(cat,dest/'catalog'/cat.name)
        for obj in read(cat)['files']:
            q=OLD/'metadata_QC'/(obj['key'].split('/')[-1]+'.json')
            if q.exists():shutil.copy2(q,dest/'metadata_QC'/q.name)
    (HERE/'SOURCE_RUNTIME_RECEIPT.json').write_text(json.dumps(dict(status='ISOLATED_NEW_RUNTIME_OLD_DEADLINE_REMOVED',root=str(dest.resolve()),files=receipt,old_evidence_modified=False,plan_sha256=sha(dest/'PLAN.json')),indent=2),encoding='utf-8')
    print('SOURCE_RUNTIME_READY',dest.resolve(),flush=True)

if __name__=='__main__':main()
