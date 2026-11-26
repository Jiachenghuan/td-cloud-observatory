"""Run the published research entry points in a restored standalone package."""
from pathlib import Path
import argparse, datetime, json, os, subprocess, sys

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--forbid-original',type=Path,help='For local release tests: block access to original project files')
    args=parser.parse_args();root=args.project.resolve();out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sprint=root/'research/research_sprint_20261125_20h'
    jobs=[
        ('model_catalog',['build_model_catalog.py','--verify']),
        ('confirmation_replay',['replay_project.py','--output',str(out/'confirmation.json')]),
        ('teacher_replay',['replay_project.py','--teacher','--output',str(out/'teacher.json')]),
        ('spatial_replay',['replay_spatial.py','--output',str(out/'spatial.json')]),
        ('student_inputs',['reproduce_training.py','--stage','student','--config','all']),
        ('teacher_inputs',['reproduce_training.py','--stage','teacher']),
        ('spatial_inputs',['reproduce_spatial.py','--stage','teacher']),
        ('cpu_inference',['infer_project.py','--input',str(sprint/'sample/sample_ir_input.npz'),'--output',str(out/'prediction.npz'),'--device','cpu'])]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='');env.pop('PYTHONPATH',None)
    wrapper=out/'restricted_entry.py'
    if args.forbid_original:
        wrapper.write_text('''from pathlib import Path
import os,runpy,sys
original,project,output=map(lambda p:Path(p).resolve(),sys.argv[1:4])
sys.argv=sys.argv[4:]
allowed=[project,output,Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve()]
def guard(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to(original) and not any(p.is_relative_to(a) for a in allowed):
            raise RuntimeError('Original workspace access blocked: '+str(p))
sys.addaudithook(guard)
sys.path.insert(0,str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0],run_name='__main__')
''',encoding='utf8')
    steps=[]
    for name,arguments in jobs:
        arguments[0]=str(sprint/arguments[0])
        command=[sys.executable,'-B']
        if args.forbid_original:command += [str(wrapper),str(args.forbid_original.resolve()),str(root),str(out)]
        command+=arguments
        print('RUNNING',name,flush=True)
        with (out/(name+'.log')).open('w',encoding='utf8') as log:
            result=subprocess.run(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        steps.append(dict(name=name,exit_code=result.returncode))
        (out/'STEPS.json').write_text(json.dumps(steps,indent=2),encoding='utf8')
        if result.returncode:raise RuntimeError('Failed '+name+'; see '+str(out/(name+'.log')))
    import numpy as np
    with np.load(out/'prediction.npz') as z:actual=z['probability']
    with np.load(sprint/'sample/selected_model_prediction.npz') as z:expected=z['probability']
    np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=0)
    report=dict(status='PASS_STANDALONE_REPRODUCTION',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        steps=steps,prediction_max_absolute_error=float(np.abs(actual-expected).max()),
        original_workspace_reads_blocked=bool(args.forbid_original),full_training_rerun=False)
    (out/'VERIFICATION.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
