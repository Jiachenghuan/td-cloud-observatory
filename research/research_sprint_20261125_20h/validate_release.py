"""Verify the archive and execute its extracted inference/statistics entry points.

The original checkout's source/data files are blocked in child processes; only
the installed Python environment is shared. No GPU computation is requested.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os, subprocess, sys, zipfile
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=ROOT/'output/research_sprint_20261125_20h'

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

WRAPPER='''from pathlib import Path
import os,runpy,sys
sys.dont_write_bytecode=True
original=Path(sys.argv.pop(1)).resolve()
extracted=Path(sys.argv.pop(1)).resolve()
environment=Path(sys.argv.pop(1)).resolve()
base_environment=Path(sys.base_prefix).resolve()
script=Path(sys.argv[1]).resolve()
def audit(event,args):
    if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=Path(os.fsdecode(args[0])).resolve()
    if path.is_relative_to(original) and not path.is_relative_to(extracted) and not path.is_relative_to(environment) and not path.is_relative_to(base_environment):
        raise RuntimeError('Extracted execution attempted original checkout access: '+str(path))
sys.addaudithook(audit)
sys.path.insert(0,str(script.parent))
sys.argv=sys.argv[1:]
runpy.run_path(str(script),run_name='__main__')
'''

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=OUT/'完整研究Project.zip')
    parser.add_argument('--destination',type=Path,default=ROOT/'reproductions/final_archive_validation')
    args=parser.parse_args()
    target=args.destination.resolve()
    if not target.is_relative_to((ROOT/'reproductions').resolve()):raise ValueError('Validation destination must be under this project/reproductions')
    if target.exists():raise FileExistsError('Preserve earlier validation; choose a new destination')
    archive=args.archive.resolve();build=read(OUT/'PACKAGE_BUILD.json')
    if sha(archive)!=build['sha256']:raise ValueError('Archive hash differs from build receipt')
    target.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate archive entries')
        for entry in z.infolist():
            destination=(target/entry.filename).resolve()
            if not destination.is_relative_to(target) or '\\' in entry.filename:raise ValueError('Unsafe archive path')
            if (entry.external_attr>>16)&0o170000==0o120000:raise ValueError('Archive symlink is not allowed')
        z.extractall(target)
    project=target/'Project';inventory=read(project/'PROJECT_CONTENTS.json')
    if sha(project/'PROJECT_CONTENTS.json')!=build['inventory_sha256']:raise ValueError('Inventory hash mismatch')
    actual={p.relative_to(project).as_posix() for p in project.rglob('*') if p.is_file()}
    expected={r['path'] for r in inventory['members']}|{'PROJECT_CONTENTS.json'}
    if actual!=expected:raise ValueError('Extracted member inventory mismatch')
    for i,row in enumerate(inventory['members']):
        path=project/row['path']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Extracted member corrupt: '+row['path'])
        if i%100==0:print('VERIFIED',i+1,len(inventory['members']),flush=True)
    sprint=project/'research/research_sprint_20261125_20h'
    validation=project/'reproductions/release_checks';validation.mkdir(parents=True)
    wrapper=validation/'restricted_entry.py';wrapper.write_text(WRAPPER,encoding='utf8')
    interpreter=ROOT/'.venv-sam31/Scripts/python.exe';environment=ROOT/'.venv-sam31'
    env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1';env['CUDA_VISIBLE_DEVICES']=''
    commands=[
      ('all_frozen_model_manifests',[str(sprint/'build_model_catalog.py'),'--verify']),
      ('independent_confirmation_replay',[str(sprint/'replay_project.py'),'--output',str(validation/'REPLAY.json')]),
      ('independent_teacher_replay',[str(sprint/'replay_project.py'),'--teacher','--output',str(validation/'TEACHER_REPLAY.json')]),
      ('independent_exploration_replay',[str(sprint/'replay_spatial.py'),'--output',str(validation/'SPATIAL_REPLAY.json')]),
      ('selected_model_cpu_inference',[str(sprint/'infer_project.py'),'--input',str(sprint/'sample/sample_ir_input.npz'),'--output',str(validation/'prediction.npz'),'--device','cpu']),
      ('student_reproduction_plan',[str(sprint/'reproduce_training.py'),'--stage','student','--config','I','--seed','2026111201','--output',str(project/'reproductions/student_dry_plan')]),
      ('teacher_reproduction_plan',[str(sprint/'reproduce_training.py'),'--stage','teacher','--output',str(project/'reproductions/teacher_dry_plan')]),
      ('spatial_teacher_reproduction_plan',[str(sprint/'reproduce_spatial.py'),'--stage','teacher','--output',str(project/'reproductions/spatial_teacher_dry_plan')])]
    if read(sprint/'design/SPATIAL_EXPLORATION_DECISION.json')['trigger_J']:
        commands.append(('J_student_reproduction_plan',[str(sprint/'reproduce_spatial.py'),'--stage','student','--seed','2026111201','--output',str(project/'reproductions/J_student_dry_plan')]))
    steps=[]
    for label,arguments in commands:
        log=validation/(label+'.log');command=[str(interpreter),'-B',str(wrapper),str(ROOT),str(project),str(environment),*arguments]
        print('RUNNING',label,flush=True)
        with log.open('w',encoding='utf8') as stream:
            completed=subprocess.run(command,cwd=project,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
        steps.append(dict(name=label,exit_code=completed.returncode,log=str(log.relative_to(project)),log_sha256=sha(log)))
        if completed.returncode:raise RuntimeError('Extracted validation failed: '+label+'; '+str(log))
    import numpy as np
    with np.load(validation/'prediction.npz') as z:pred=z['probability']
    with np.load(sprint/'sample/selected_model_prediction.npz') as z:expected_pred=z['probability']
    max_error=float(np.max(np.abs(pred-expected_pred)))
    np.testing.assert_allclose(pred,expected_pred,rtol=0,atol=2e-6)
    result=dict(status='PASS_EXTRACTED_PROJECT_RUNTIME_VALIDATION',UTC=datetime.now(timezone.utc).isoformat(),archive_sha256=sha(archive),inventory_sha256=build['inventory_sha256'],verified_files=len(inventory['members']),destination=str(project),original_checkout_source_and_data_reads_blocked=True,shared_environment=str(environment),GPU_used=False,steps=steps,selected_prediction_max_absolute_error=max_error,code_sha256=sha(Path(__file__)),scope='Archive hashes, independent statistical replay, teacher replay, selected CPU inference and training dependency dry plans. Actual teacher/student reruns are separately documented; the entire core matrix is not retrained here.')
    (OUT/'PACKAGE_RUNTIME_VALIDATION.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
