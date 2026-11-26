"""Single sequential GPU owner; firstC seed was started before this queue."""
from pathlib import Path
import subprocess,sys,time,json
HERE=Path(__file__).resolve().parent
def run(script,args,name):
 with (HERE/(name+'.log')).open('w',encoding='utf8') as out:
  p=subprocess.run([sys.executable,str(HERE/script),*args],stdout=out,stderr=subprocess.STDOUT)
 assert p.returncode==0,f'GPU queue stopped on {name}: code{p.returncode}'
def main():
 seeds=[2026111201,2026111211,2026111221]
 first=HERE/'models/C/seed2026111201/RESULT.json'
 while not first.exists():
  assert time.time()<1795662215;time.sleep(5)
 for config in ['C','D','E','I']:
  if config!='C':
   while not (HERE/'teacher/PSEUDO_LOCK.json').exists():
    assert time.time()<1795662215;time.sleep(5)
  for seed in seeds:
   if not (HERE/f'models/{config}/seed{seed}/RESULT.json').exists():run('train_student.py' if config=='C' else 'train_student_v2.py',['--config',config,'--seed',str(seed)],f'train_{config}_{seed}')
   for ep in [20,40]:run('predict_development.py',['--config',config,'--seed',str(seed),'--epoch',str(ep)],f'predict_development_{config}_{seed}_{ep}')
 for seed in seeds:run('predict_development.py',['--config','B0','--seed',str(seed),'--epoch','160'],f'predict_development_B0_{seed}_160')
 (HERE/'CORE_QUEUE_COMPLETE.json').write_text(json.dumps({'status':'COMPLETE','UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'fits':12,'development_predictions':27,'new_confirmation_labels_read':False},indent=2))
if __name__=='__main__':main()
