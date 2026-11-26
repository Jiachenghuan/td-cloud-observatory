"""Finish the pre-specified v5 comparisons; no adaptive candidate expansion."""
from pathlib import Path
import argparse, subprocess, time, json, sys
HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
GPU=ROOT/'.venv-sam31/Scripts/python.exe'
CPU=ROOT/'research/auto_research/envs/cpu_v1/Scripts/python.exe'
sys.path.insert(0,str(ROOT/'research/auto_research'))
from persistent_coordinator_disk_guard_v1 import PersistentDiskGate
gate=PersistentDiskGate(ROOT/'research/auto_research/PAUSED_DISK_LATCH.json')
def wait(p):
    start=time.monotonic()
    while not p.exists():
        if time.monotonic()-start>7200:raise TimeoutError(str(p))
        time.sleep(10)
def run(py,script,args,done):
    if done.exists():return
    gate.check()
    print('START',script,*args,flush=True)
    name=script.replace('.py','')+'_'+'_'.join(args).replace('--','')
    with (HERE/'finish_logs'/f'{name}.log').open('w',encoding='utf8') as log:
        subprocess.run([str(py),str(HERE/script),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert done.exists(),str(done)
    print('COMPLETE',str(done.relative_to(HERE)),flush=True)
def main(lane):
    (HERE/'finish_logs').mkdir(exist_ok=True)
    if lane=='gpu':
        wait(HERE/'neural_v1/short_current_w16_R0/RESULT.json')
        for mode in ['wv_current','wv_time','wv_motion']:
            run(GPU,'train_composition.py',['--mode',mode,'--radial','0'],HERE/'neural_v1'/f'{mode}_w16_R0/RESULT.json')
        wait(HERE/'wv_temporal_inputs_v1/COMPLETE_test.json')
        for mode,lam in [('current',0),('current',5),('time',0),('time',5),('motion',0),('motion',5),('short_current',0),('short_time',0),('short_motion',0),('wv_current',0),('wv_time',0),('wv_motion',0)]:
            run(GPU,'train_composition.py',['--mode',mode,'--radial',str(lam),'--final'],HERE/'neural_v1'/f'{mode}_w16_R{lam}/RETRO_RESULT.json')
    elif lane=='cpu_a':
        wait(HERE/'compact_short_rf_v1/motion/RESULT.json')
        for mode in ['motion','eulerian']:
            wait(HERE/'compact_short_rf_v1'/mode/'RESULT.json')
            run(CPU,'final_feature_rf.py',['--short','--mode',mode],HERE/'compact_short_rf_v1'/mode/'RETRO_RESULT.json')
        wait(HERE/'compact_wv_inputs_v1/motion/COMPLETE_test.json')
        for mode in ['motion','eulerian']:
            run(CPU,'train_compact_rf.py',['--wv','--mode',mode],HERE/'compact_wv_rf_v1'/mode/'RESULT.json')
            run(CPU,'final_feature_rf.py',['--wv','--mode',mode],HERE/'compact_wv_rf_v1'/mode/'RETRO_RESULT.json')
    elif lane=='cpu_b':
        wait(HERE/'compact_short_rf_v1/eulerian/RESULT.json')
        for mode in ['repeat_current','eulerian','translation']:
            run(CPU,'final_feature_rf.py',['--mode',mode],HERE/'compact_rf_v1'/mode/'RETRO_RESULT.json')
        wait(HERE/'compact_wv_inputs_v1/repeat_current/COMPLETE_test.json')
        run(CPU,'train_compact_rf.py',['--wv','--mode','repeat_current'],HERE/'compact_wv_rf_v1/repeat_current/RESULT.json')
        run(CPU,'final_feature_rf.py',['--wv','--mode','repeat_current'],HERE/'compact_wv_rf_v1/repeat_current/RETRO_RESULT.json')
    elif lane=='build_wv':
        wait(HERE/'wv_temporal_inputs_v1/COMPLETE_test.json')
        run(GPU,'build_compact.py',['--wv'],HERE/'compact_wv_inputs_v1/motion/COMPLETE_test.json')
    (HERE/'finish_logs'/f'COMPLETE_{lane}.json').write_text(json.dumps({'status':'COMPLETE','lane':lane}),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('lane',choices=['gpu','cpu_a','cpu_b','build_wv']);main(ap.parse_args().lane)
