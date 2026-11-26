"""Single bounded residual teacher, then only the prespecified conditional J branch."""
from pathlib import Path
import time,json,hashlib,subprocess,sys,traceback
HERE=Path(__file__).resolve().parent;DESIGN=HERE.parent/'design'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(name,d):(HERE/name).write_text(json.dumps(d,indent=2,allow_nan=False))
def run(script,args,logname):
    t=time.perf_counter()
    with (HERE/logname).open('w',encoding='utf8') as stream:r=subprocess.run([sys.executable,str(HERE/script),*args],stdout=stream,stderr=subprocess.STDOUT)
    return r.returncode,time.perf_counter()-t
def main():
    while not (HERE/'REPRODUCTION_STUDENT_VALIDATION.json').exists():
        assert time.time()<1795662215;time.sleep(10)
    assert read(HERE/'REPRODUCTION_STUDENT_VALIDATION.json')['status']=='COMPLETE_DELIVERY_REPRODUCTION_VALIDATION';assert (HERE/'BLIND_QUEUE_COMPLETE.json').exists();assert (DESIGN/'DEVELOPMENT_SELECTION.json').exists()
    code=read(HERE/'SPATIAL_CODE_LOCK.json')
    for name,digest in code['code_hashes'].items():assert sha(HERE/name)==digest
    save('SPATIAL_QUEUE_PLAN.json',dict(status='STARTING_AFTER_CORE_BLIND_AND_REPRODUCTION',code_lock_sha256=sha(HERE/'SPATIAL_CODE_LOCK.json'),selection_sha256=sha(DESIGN/'DEVELOPMENT_SELECTION.json'),blind_queue_sha256=sha(HERE/'BLIND_QUEUE_COMPLETE.json'),reproduction_validation_sha256=sha(HERE/'REPRODUCTION_STUDENT_VALIDATION.json'),teacher_budget_seconds=3600,J_budget_seconds=3600,new_confirmation_outcomes_read=False))
    exitcode,teacher_seconds=run('fit_spatial_teacher.py',[],'spatial_teacher_fit.log');save('SPATIAL_TEACHER_ALLOCATION.json',dict(returncode=exitcode,allocated_wall_seconds=teacher_seconds,cap_seconds=3600,success=exitcode==0))
    if exitcode!=0:assert read(HERE/'teacher_spatial_probe/RESULT.json')['status'] in ['INCOMPLETE_BUDGET_FAILURE','INCOMPLETE_INTEGRITY_FAILURE']
    decision_path=DESIGN/'SPATIAL_EXPLORATION_DECISION.json'
    while not decision_path.exists():
        assert time.time()<1795662215;time.sleep(5)
    decision=read(decision_path);assert decision['selection_sha256']==sha(DESIGN/'DEVELOPMENT_SELECTION.json');assert decision['implementation_lock_sha256']==sha(DESIGN/'SPATIAL_EXPLORATION_IMPLEMENTATION_LOCK.json')
    for name,digest in decision['protocol_hashes'].items():assert sha(DESIGN/name)==digest
    for name,digest in decision['teacher_input_hashes'].items():assert sha(HERE/name)==digest
    if decision['trigger_J'] is not True:
        save('SPATIAL_QUEUE_COMPLETE.json',dict(status='TERMINAL_NO_J',decision_sha256=sha(decision_path),decision_status=decision['status'],teacher_allocation_wall_seconds=teacher_seconds,J_allocation_wall_seconds=0,new_confirmation_outcomes_read=False));return
    assert exitcode==0 and teacher_seconds<=3600;assert decision['status']=='COMPLETE_SPATIAL_TRIGGER_EVALUATION';teacherlock=read(HERE/'teacher_spatial_probe/PSEUDO_LOCK.json');assert teacherlock['status']=='READY_CROSSFITTED_SPATIAL_RESIDUAL'
    original=read(HERE/'STUDENT_LOCK_v2.json');lock=dict(original);lock.update(status='FROZEN_CONDITIONAL_EXPLORATORY_J_BEFORE_FIT',configs=['J'],checkpoints=[40],trainer_sha256=sha(HERE/'train_student_J.py'),decision_sha256=sha(decision_path),spatial_protocol_sha256=sha(DESIGN/'SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json'),teacher_lock_sha256=sha(HERE/'teacher_spatial_probe/PSEUDO_LOCK.json'),parent_lock_sha256=sha(HERE/'STUDENT_LOCK_v2.json'),student_policy='Fixed40; no selection; sameE except pseudo probability',primary_selection_changed=False)
    assert not (HERE/'STUDENT_LOCK_J.json').exists();save('STUDENT_LOCK_J.json',lock);jstart=time.time();save('J_ALLOCATION_BUDGET.json',dict(start_unix_time=jstart,cap_seconds=3600,teacher_allocated_wall_seconds=teacher_seconds))
    timings=[]
    for seed in lock['seeds']:
        for script,args,name in [('train_student_J.py',['--config','J','--seed',str(seed)],f'train_J_{seed}.log'),('predict_development.py',['--config','J','--seed',str(seed),'--epoch','40'],f'predict_development_J_{seed}_40.log'),('predict_confirmation_blind.py',['--config','J','--seed',str(seed),'--epoch','40'],f'predict_confirmation_J_{seed}_40.log')]:
            assert time.time()-jstart<3540 and time.time()<1795662215;assert sha(decision_path)==lock['decision_sha256'];assert sha(HERE/script)==code['code_hashes'][script];returncode,elapsed=run(script,args,name);timings.append(dict(job=name,seconds=elapsed,returncode=returncode));save('J_EXECUTION_PROGRESS.json',dict(timings=timings,elapsed_seconds=time.time()-jstart));assert returncode==0,name
    jseconds=time.time()-jstart;assert jseconds<=3600 and jseconds+teacher_seconds<=7200;save('SPATIAL_QUEUE_COMPLETE.json',dict(status='COMPLETE_CONDITIONAL_J_TRAINING_AND_BLIND_PREDICTIONS',decision_sha256=sha(decision_path),teacher_allocation_wall_seconds=teacher_seconds,J_allocation_wall_seconds=jseconds,timings=timings,primary_selection_changed=False,new_confirmation_outcomes_read=False))
if __name__=='__main__':
    try:main()
    except Exception as error:
        save('SPATIAL_QUEUE_FAILURE.json',dict(status='INCOMPLETE_OPERATIONAL_FAILURE',error=repr(error),traceback=traceback.format_exc(),new_confirmation_outcomes_read=False));raise
