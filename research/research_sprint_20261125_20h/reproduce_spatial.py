"""Reproduce the separately declared spatial exploration in a new directory.

Default verifies dependencies only. --run uses the unchanged fixed-epoch
trainer. The original one-hour allocation limit per stage is retained; only
the expired calendar cutoff and storage floor are replaced. This never
changes the released E/Bstar decision or retriggers a different experiment.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,importlib.util,json,os,shutil,sys,time
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EX=HERE/'execution';DES=HERE/'design'
SEEDS=[2026111201,2026111211,2026111221]
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',choices=['teacher','student'],default='teacher');ap.add_argument('--seed',type=int,choices=SEEDS);ap.add_argument('--output',type=Path);ap.add_argument('--minimum-free-gib',type=float,default=5);ap.add_argument('--run',action='store_true');a=ap.parse_args()
    if a.minimum_free_gib<1:raise ValueError('Retain at least one GiB for outputs')
    destination=(a.output or ROOT/'reproductions'/('spatial_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))).resolve()
    if not destination.is_relative_to((ROOT/'reproductions').resolve()):raise ValueError('Use a new directory under project/reproductions')
    code=read(EX/'SPATIAL_CODE_LOCK.json');protocol=read(DES/'SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json');checked=[]
    def verify(path,expected):
        actual=sha(path)
        if actual!=expected:raise ValueError('Changed reproduction dependency: '+str(path))
        checked.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=actual))
    for name,digest in code['code_hashes'].items():verify(EX/name,digest)
    verify(DES/'SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json',code['protocol_sha256'])
    verify(DES/'evaluation_core.py',code['evaluation_core_sha256'])
    verify(EX/'teacher_spatial_probe/CPU_ENGINEERING_CHECK.json',code['CPU_engineering_check_sha256'])
    seeds=[a.seed] if a.seed else SEEDS
    if a.stage=='teacher':
        for name,key in [('FEATURES.npz','features_sha256'),('PSEUDO.npz','probability_sha256'),('PSEUDO_LOCK.json','lock_sha256')]:verify(EX/'teacher'/name,protocol['base_teacher'][key])
        verify(ROOT/'research/final_round_20261112/execution/bank_local/X.npy',protocol['input']['bank_sha256'])
        for fold in range(5):
            part=read(EX/'teacher'/f'TEACHER_fold{fold}.json');verify(EX/'teacher'/f'TEACHER_fold{fold}.pt',part['checkpoint_sha256'])
        script=EX/'fit_spatial_teacher.py';work_units='Five fixed 50-epoch residual teachers, original partitions and independent calibration'
    else:
        decision=read(DES/'SPATIAL_EXPLORATION_DECISION.json')
        if not decision['trigger_J']:raise ValueError('J was not triggered; there is no released J student experiment to reproduce')
        lock=read(EX/'STUDENT_LOCK_J.json');verify(DES/'SPATIAL_EXPLORATION_DECISION.json',lock['decision_sha256'])
        verify(EX/'train_student_J.py',lock['trainer_sha256']);verify(EX/'teacher_spatial_probe/PSEUDO_LOCK.json',lock['teacher_lock_sha256'])
        teacher=read(EX/'teacher_spatial_probe/PSEUDO_LOCK.json');verify(EX/'teacher_spatial_probe/PSEUDO.npz',teacher['file_sha256'])
        for name,digest in lock['bank_hashes'].items():verify(ROOT/'research/final_round_20261112/execution/bank_local'/name,digest)
        for seed in seeds:verify(EX/'checkpoints'/f'B0_seed{seed}_epoch160.pt',lock['initial_checkpoints'][str(seed)])
        script=EX/'train_student_J.py';work_units=[dict(config='J',seed=seed,epochs=40) for seed in seeds]
    plan=dict(status='VERIFIED_SPATIAL_REPRODUCTION_PLAN',stage=a.stage,work_units=work_units,dependencies=checked,output=str(destination),adapter_sha256=sha(Path(__file__)),scientific_changes=False,operational_changes=['New output directory','Expired calendar cutoff removed',f'Free-space floor {a.minimum_free_gib:g} GiB'],allocation_cap_seconds=3600,original_artifacts_overwritten=False,will_train=a.run,requires_GPU_for_actual_fit=True)
    if not a.run:print(json.dumps(plan,indent=2));return
    if destination.exists():raise FileExistsError('Preserve earlier reproduction outputs')
    destination.mkdir(parents=True);work=destination/'execution';work.mkdir();(destination/'REPRODUCTION_PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
    os.chdir(ROOT);sys.path.insert(0,str(EX));spec=importlib.util.spec_from_file_location('spatial_reproduction_'+script.stem,script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    started=time.perf_counter()
    def guard():
        if shutil.disk_usage(destination).free<a.minimum_free_gib*2**30:raise RuntimeError('Reproduction output-space floor reached')
        if time.perf_counter()-started>=3540:raise RuntimeError('Original one-hour allocation limit reached; incomplete run retained')
    module.guard=guard
    if a.stage=='teacher':
        module.OUT=work/'teacher_spatial_probe';module.main()
    else:
        def copy(relative):
            target=work/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(EX/relative,target)
        copy(Path('STUDENT_LOCK_J.json'))
        for name in ['PSEUDO.npz','PSEUDO_LOCK.json']:copy(Path('teacher_spatial_probe')/name)
        for seed in seeds:copy(Path('checkpoints')/f'B0_seed{seed}_epoch160.pt')
        (destination/'design').mkdir();shutil.copy2(DES/'SPATIAL_EXPLORATION_DECISION.json',destination/'design/SPATIAL_EXPLORATION_DECISION.json')
        module.HERE=work
        for seed in seeds:guard();sys.argv=[str(script),'--config','J','--seed',str(seed)];module.main()
    (destination/'REPRODUCTION_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE',stage=a.stage,scientific_changes=False,original_artifacts_overwritten=False,plan_sha256=sha(destination/'REPRODUCTION_PLAN.json')),indent=2),encoding='utf8')
    print('SPATIAL_REPRODUCTION_COMPLETE',destination)
if __name__=='__main__':main()
