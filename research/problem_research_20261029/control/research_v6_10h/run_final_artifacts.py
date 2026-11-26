from pathlib import Path
import json,time,subprocess,sys
HERE=Path(__file__).resolve().parent;ROOT=Path.cwd();logs=HERE/'artifact_logs';logs.mkdir(exist_ok=True)
while not ((HERE/'fresh_confirmation_v1/RESULT.json').exists() and (HERE/'fresh_confirmation_v1/MOTION_SECONDARY_RESULT.json').exists()):time.sleep(15)
python=Path('C:/Users/Chenghuan Jia/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe')
for script in ['build_v6_figures.py','build_v6_report.py']:
 with (logs/(Path(script).stem+'.log')).open('w',encoding='utf8') as f:r=subprocess.run([str(python),'-X','utf8',str(HERE/script)],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'Artifact build failed:{script}')
 print('ARTIFACT_COMPLETE',script,flush=True)
poppler=Path('C:/Users/Chenghuan Jia/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe');out=ROOT/'output/research_temporal_v6/rendered';out.mkdir(exist_ok=True)
with (logs/'render.log').open('w',encoding='utf8') as f:r=subprocess.run([str(poppler),'-scale-to','1400','-png',str(ROOT/'output/pdf/temporal_precipitation_composition_v6.pdf'),str(out/'page')],stdout=f,stderr=subprocess.STDOUT)
if r.returncode:raise RuntimeError('PDF rendering failed')
(logs/'READY_FOR_VISUAL_QA.json').write_text(json.dumps(dict(status='REPORT_RENDERED_REQUIRES_VISUAL_INSPECTION',finished_unix=time.time(),pages=len(list(out.glob('page-*.png'))))));print('REPORT_READY_FOR_VISUAL_QA',flush=True)
