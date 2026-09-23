"""Resume CPU training and final verification after the running SAM batch.

The long GPU batch is monitored through committed status files; errors are not
turned into fabricated results. This script never starts a second SAM batch.
"""
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from baseline.common import read_json,save_json
from baseline.sam31_dataset import OUT as MASK_ROOT


def command(name,args):
    log=ROOT/f'runs/pre_reconstruction/{name}.log'
    print('START',name,flush=True)
    with log.open('w',encoding='utf-8') as f:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                              env=dict(os.environ,PYTHONUTF8='1'))
    if result.returncode: raise RuntimeError(f'{name} failed; see {log}')
    print('DONE',name,flush=True)


def main():
    plan=read_json(MASK_ROOT/'jobs.json')
    start=time.time();last=-1
    while True:
        done=sum((MASK_ROOT/j['source']/j['key']/'status.json').exists() for j in plan['jobs'])
        if done!=last:
            print('SAM committed',done,'/',len(plan['jobs']),flush=True);last=done
        if done==len(plan['jobs']):break
        if time.time()-start>4*3600:raise TimeoutError('SAM batch did not complete; preserve logs and inspect manually')
        time.sleep(20)
    # Last model process should have exited before any new GPU pipeline starts.
    while 'All requested SAM jobs completed' not in (ROOT/'runs/pre_reconstruction/sam31_dataset.log').read_text(encoding='utf-8',errors='replace')[-1000:]:
        time.sleep(2)
    if not (ROOT/'runs/pre_reconstruction/forecast_regions/summary.json').exists():
        command('forecast_regions',['-m','baseline.forecast_regions'])
    for name,recipe in [('A','runs/pre_reconstruction/locked_pipeline.json'),
                        ('B','runs/pre_reconstruction/forecast_regions/pipeline_B.json')]:
        path=f'runs/pre_reconstruction/inference/verified_{name}.json'
        if not (ROOT/path).exists():
            command('pipeline_'+name,['-m','baseline.pipeline_run','--sequence','runs/detection_improvement/input_example.npy',
                                    '--recipe',recipe,'--with-sam','--output',path])
    command('final_verify',['-m','baseline.pre_reconstruction_verify'])
    command('final_report',['-m','baseline.pre_reconstruction_report'])
    command('final_dashboard',['-m','baseline.build_research_dashboard'])
    save_json(ROOT/'runs/pre_reconstruction/finish_status.json',dict(status='completed_scripts',
              browser_final_review_pending=True,seconds=time.time()-start))
    print('Final numerical/artifact steps complete; browser review remains for the agent.',flush=True)


if __name__=='__main__':main()
