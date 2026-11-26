"""Separate scientific fits, conditional exploration, and delivery verification costs."""
from pathlib import Path
import argparse,hashlib,json,shutil,time
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def receipt(p):return dict(file=str(p.relative_to(HERE)),sha256=sha(p),data=read(p)) if p.exists() else None
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');args=ap.parse_args()
    groups={name:dict(fits=[],predictions=[]) for name in ['core','conditional_J']}
    for p in sorted((HERE/'models').glob('*/seed*/RESULT.json')):
        d=read(p);assert d['status']=='COMPLETE'
        key='conditional_J' if d['config']=='J' else 'core';assert key=='conditional_J' or d['config'] in ['C','D','E','I']
        plan=read(p.parent/'PLAN.json')
        groups[key]['fits'].append(dict(config=d['config'],seed=d['seed'],epochs=d['epochs'],training_seconds=d['training_seconds'],fit_wall_seconds=d['wall_seconds'],result_sha256=sha(p),training_lock_sha256=plan['lock_sha256'],peak_allocated_bytes=d['peak_allocated_bytes']))
    for kind in ['development_predictions','confirmation_predictions']:
        for p in sorted((HERE/kind).glob('*/seed*/PRED_epoch*.json')):
            d=read(p);key='conditional_J' if d['config']=='J' else 'core'
            groups[key]['predictions'].append(dict(kind=kind,config=d['config'],seed=d['seed'],epoch=d['epoch'],wall_seconds=d['seconds'],sidecar_sha256=sha(p),prediction_sha256=d['prediction_sha256']))
    for g in groups.values():
        g['fit_count']=len(g['fits']);g['prediction_count']=len(g['predictions']);g['training_seconds']=sum(x['training_seconds'] for x in g['fits']);g['fit_wall_seconds']=sum(x['fit_wall_seconds'] for x in g['fits']);g['prediction_wall_seconds']=sum(x['wall_seconds'] for x in g['predictions'])
    reproduction=receipt(HERE/'REPRODUCTION_STUDENT_VALIDATION.json');spatial=receipt(HERE/'SPATIAL_TEACHER_ALLOCATION.json');branch=receipt(HERE/'SPATIAL_QUEUE_COMPLETE.json')
    if args.final:
        assert (HERE/'CORE_QUEUE_COMPLETE.json').exists() and (HERE/'BLIND_QUEUE_COMPLETE.json').exists()
        assert groups['core']['fit_count']==12 and reproduction and branch
        assert sum(x['kind']=='development_predictions' for x in groups['core']['predictions'])==27
        if branch['data']['status']=='TERMINAL_NO_J':assert groups['conditional_J']['fit_count']==0
        else:assert branch['data']['status']=='COMPLETE_CONDITIONAL_J_TRAINING_AND_BLIND_PREDICTIONS' and groups['conditional_J']['fit_count']==3
    total=sum(g['fit_wall_seconds']+g['prediction_wall_seconds'] for g in groups.values())
    total+=reproduction['data']['wall_seconds'] if reproduction else 0
    total+=spatial['data']['allocated_wall_seconds'] if spatial else 0
    s1=read(HERE/'teacher_s1_probe/RESULT.json')
    result=dict(status='FINAL_SEPARATED_RESOURCE_ACCOUNT' if args.final else 'PARTIAL_COMPLETED_JOBS_ONLY',UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),groups=groups,delivery_reproduction=reproduction,spatial_teacher_allocation=spatial,conditional_branch=branch,accounted_GPU_process_wall_seconds=total,engineering_probe_reserved_seconds=60,accounted_GPU_process_hours_including_probe_reserve=(total+60)/3600,PMW_teacher_CPU_wall_seconds=read(HERE/'teacher/PSEUDO_LOCK.json')['seconds'],S1_probe_timing={k:v for k,v in s1.items() if 'seconds' in k},source_resource_receipt=receipt(HERE/'source/RESOURCE_LEDGER.json'),C_free_bytes=shutil.disk_usage(HERE).free,script_sha256=sha(Path(__file__)),new_confirmation_outcomes_read=False,accounting_notes=['Training wall timers include CPU and IO overhead; prediction wall timers include compression. These are exclusive GPU process costs, not utilization-integrated GPU hours.','Only completed job receipts counted; partial report excludes an active job until its completion.','Delivery reproduction is not an additional scientific replicate or candidate. Spatial teacher and conditional J are kept separate from core experiments.','The 60-second engineering GPU reserve is conservative; other CPU-only audits and manuscript work are outside the GPU total.'])
    result['accounting_notes'].append('Student fit timers start after initialization and bank/checkpoint verification; unrecorded startup and post-timer hashing are not included. Reported GPU process hours are the sum of available phase timers, not an exact end-to-end device-occupancy measurement.')
    result['PMW_teacher_successful_CPU_wall_seconds']=result.pop('PMW_teacher_CPU_wall_seconds')
    result['PMW_teacher_failed_attempt']=receipt(HERE/'teacher/TEACHER_ATTEMPT_1_FAILURE.json')
    result['accounting_notes'].append('This is the current sprint account. Historical training of reused B0 full models and the fifteen archived fold models used by the IR teacher is not charged again and is not included in these hours.')
    result['additional_CPU_diagnostics']=[]
    for name in ['teacher_joint_probe','teacher_geometry_probe']:
        p=HERE/name/'RESULT.json'
        if p.exists():
            d=read(p);result['additional_CPU_diagnostics'].append(dict(directory=name,result_sha256=sha(p),status=d['status'],timing={k:v for k,v in d.items() if 'seconds' in k},included_in_GPU_total=False))
    dest=HERE/('FINAL_RESOURCE_PHASES.json' if args.final else 'RESOURCE_PHASES_RUNNING.json')
    if args.final:assert not dest.exists()
    dest.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(dict(status=result['status'],core_fits=groups['core']['fit_count'],J_fits=groups['conditional_J']['fit_count'],GPU_process_hours=result['accounted_GPU_process_hours_including_probe_reserve'])),flush=True)
if __name__=='__main__':main()
