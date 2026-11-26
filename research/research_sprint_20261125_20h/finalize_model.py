"""Release the project-rule-selected checkpoint ensemble after fixed confirmation."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EX=HERE/'execution'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    stats=read(HERE/'design/FINAL_STATISTICS.json');assert stats['status']=='COMPLETE_FIXED_CONFIRMATION_STATISTICS'
    selection=read(HERE/'design/DEVELOPMENT_SELECTION.json');assert stats['selection_sha256']==sha(HERE/'design/DEVELOPMENT_SELECTION.json')
    choice=stats['final_model_choice'];expected=selection['candidate' if choice['candidate_adopted'] else 'baseline']
    assert all(choice[key]==expected[key] for key in ['config','epoch','tta'])
    assert choice['seeds']==[2026111201,2026111211,2026111221]
    prediction_lock=read(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json')
    assert stats['predictions_lock_sha256']==sha(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json')
    frozen={(r['config'],r['seed'],r['epoch']):r['checkpoint_sha256'] for r in prediction_lock['predictions']}
    models=[]
    for seed in choice['seeds']:
        p=EX/'checkpoints'/f'B0_seed{seed}_epoch160.pt' if choice['config']=='B0' else EX/'models'/choice['config']/f'seed{seed}'/f'MODEL_epoch{choice["epoch"]}.pt'
        digest=sha(p);assert digest==frozen[(choice['config'],seed,choice['epoch'])]
        models.append(dict(seed=seed,checkpoint_relative=p.relative_to(ROOT).as_posix(),checkpoint_sha256=digest,weight=1/len(choice['seeds'])))
    manifest=dict(status='RELEASED_BY_PRESPECIFIED_PROJECT_RULE',choice=choice,models=models,final_statistics_sha256=sha(HERE/'design/FINAL_STATISTICS.json'),selection_sha256=sha(HERE/'design/DEVELOPMENT_SELECTION.json'),input_contract_sha256=sha(HERE/'FEATURE_CONTRACT.json'),inference_code_sha256=sha(HERE/'infer_project.py'),classes=[0,1,2,4],input_channels=22,output_cell_km=16,new_confirmation_reselection=False,scope='IR-only inputs plus supplied geometry and storm center; western North Pacific sampled weak stages; satellite-reference agreement on eligible observed support')
    path=EX/'ADOPTED_MODEL_MANIFEST.json'
    if path.exists():assert read(path)==manifest,'Cannot silently change the released model'
    else:path.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
