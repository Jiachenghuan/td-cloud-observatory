"""Freeze conservative storm order from existing metadata, without opening labels."""
from pathlib import Path
from datetime import datetime, timezone
import json, subprocess, re, hashlib, shutil

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OLD=ROOT/'research/problem_research_20261029/execution/research_v6_10h'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert shutil.disk_usage('C:/').free>=50*2**30
    plan=read(OLD/'PLAN.json');admit=read(OLD/'DPR_STORM_ADMISSIONS.json')
    result=subprocess.run(['rg','--files','research','-g','*.nc'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',check=True)
    excluded=set(plan['excluded_storms'])|set(admit['storms'])
    for f in result.stdout.splitlines():excluded.update(re.findall(r'WP\d{6}',f))
    candidates=[];audit=[]
    for s in plan['candidates']:
        sid=s['ATCF_ID']
        if sid in excluded:continue
        row=dict(s);row.update(allocation='sealed_external_test',final_round_rank=len(candidates)+1)
        candidates.append(row);cat=read(OLD/'catalog'/f'{sid}.json');checked=eligible=0
        for obj in cat['files']:
            q=OLD/'metadata_QC'/(obj['key'].split('/')[-1]+'.json')
            if q.exists():checked+=1;eligible+=int(read(q)['metadata']['eligible_metadata'])
        audit.append(dict(storm=sid,rank=row['final_round_rank'],old_rank=s['v6_candidate_rank'],catalog_files=len(cat['files']),metadata_checked=checked,metadata_eligible=eligible,unprobed=len(cat['files'])-checked))
    frozen=dict(status='CANDIDATE_ORDER_FROZEN_BEFORE_NEW_NETWORK_METADATA_AND_LABELS',UTC=datetime.now(timezone.utc).isoformat(),candidates=candidates,excluded_storms=sorted(excluded),old_plan_sha256=sha(OLD/'PLAN.json'),old_admissions_sha256=sha(OLD/'DPR_STORM_ADMISSIONS.json'),raw_nc_inventory_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),candidate_order='Preserve old frozen order after all historical-touch, full-DPR admission, and present raw .nc storm exclusions',target_ready_storms=20,proposed_maximum_full_DPR_admissions=24,max_passes_per_storm=2,minimum_pass_spacing_seconds=21600,metadata_rule=plan['metadata_rule'],source_rule=plan['source_rule'],failed_reference_QC_consumes_admission=True,no_class_proportion_or_prediction_selection=True,all_historical_20_confirmation_storms_now_exposed=True,full_acquisition_status='AWAIT_COORDINATOR_QUEUE_LOCK',physical_overlap_exclusion='Union all prior full GPM orbits and all retained HSD object basenames; exclude any same-orbit or same-object dependency before new reference admission',audit=audit)
    frozen['full_acquisition_status']='AUTHORIZED_BY_COORDINATOR_20261112_AFTER_C50_F15_GUARDS'
    frozen['maximum_full_DPR_admissions']=24
    path=HERE/'NEW_CONFIRMATION_CANDIDATES.json'
    if path.exists():
        old=read(path)
        assert old['candidates']==candidates and old['excluded_storms']==sorted(excluded)
    else:path.write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(path=str(path),sha256=sha(path),candidates=len(candidates),metadata_eligible_storms=sum(r['metadata_eligible']>0 for r in audit),unprobed_storms=sum(r['unprobed']>0 for r in audit))))

if __name__=='__main__':main()
