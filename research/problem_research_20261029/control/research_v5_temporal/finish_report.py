"""Build final artifacts only after every frozen comparison has completed."""
from pathlib import Path
import subprocess, sys, time, json, hashlib
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;BASE=ROOT/'research/problem_research_20261029'
RUNTIME=Path('C:/Users/Chenghuan Jia/.cache/codex-runtimes/codex-primary-runtime/dependencies')
OUT=ROOT/'output/research_temporal_v5'
required=[HERE/'finish_logs'/f'COMPLETE_{lane}.json' for lane in ['gpu','cpu_a','cpu_b','build_wv']]
required += [BASE/'design/research_v5_temporal'/f'{mode}_v1/RESULT.json' for mode in ['short_current','short_long_time','short_time','short_motion','wv_current','wv_time','wv_motion']]
start=time.monotonic()
while not all(p.exists() for p in required):
    if time.monotonic()-start>10800:raise TimeoutError([str(p) for p in required if not p.exists()])
    time.sleep(10)
print('ALL_FIXED_EXPERIMENTS_COMPLETED',flush=True)
for py,script in [(ROOT/'.venv-sam31/Scripts/python.exe','aggregate_v5.py'),(ROOT/'.venv-sam31/Scripts/python.exe','run_fusion_v5.py'),(ROOT/'.venv-sam31/Scripts/python.exe','aggregate_v5.py'),(RUNTIME/'python/python.exe','build_v5_report.py')]:
    subprocess.run([str(py),str(HERE/script)],check=True)
qa=OUT/'pdf_qa';qa.mkdir(exist_ok=True)
subprocess.run([str(RUNTIME/'native/poppler/Library/bin/pdftoppm.exe'),'-r','90','-png',str(ROOT/'output/pdf/temporal_precipitation_composition_v5.pdf'),str(qa/'page')],check=True)
files=[]
for parent in [HERE,BASE/'design/research_v5_temporal']:
    for p in parent.rglob('*'):
        if not p.is_file():continue
        if p.suffix=='.py' or p.name in {'RESULT.json','RETRO_RESULT.json','PLAN.json','PROTOCOL_FREEZE.json','SELECTION_FREEZE.json','FINAL_SELECTION.json','OOF_EVALUATION.json','RETROSPECTIVE_EVALUATION.json','OOF.npz','OOF_PREDICTIONS.npz','RETRO_PREDICTIONS.npz','FEATURE_ONLY_RETROSPECTIVE_PREDICTIONS.npz'}:
            digest=hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
            files.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest.hexdigest()))
(OUT/'EXPERIMENT_MANIFEST.json').write_text(json.dumps(dict(status='ALL_FIXED_COMPARISONS_COMPLETE',files=files,visual_QA='Rendered; requires assistant visual review before delivery',notes='Checkpoints and full-fit models remain in original run folders; no original files overwritten'),ensure_ascii=False,indent=2),encoding='utf8')
(OUT/'BUILD_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_PENDING_VISUAL_QA',pages=len(list(qa.glob('page-*.png'))),manifest_entries=len(files))),encoding='utf8')
print('REPORT_RENDERED',len(list(qa.glob('page-*.png'))),flush=True)
