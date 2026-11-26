"""Expose every frozen comparison ensemble without changing the default policy."""
from pathlib import Path
import argparse,hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EX=HERE/'execution'
SEEDS=[2026111201,2026111211,2026111221]
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def store(p,data,verify):
    if p.exists():assert read(p)==data,'Existing catalog evidence changed: '+str(p)
    elif verify:raise FileNotFoundError(p)
    else:p.write_text(json.dumps(data,indent=2),encoding='utf8')
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    default=read(EX/'ADOPTED_MODEL_MANIFEST.json');stats=read(HERE/'design/FINAL_STATISTICS.json')
    assert default['final_statistics_sha256']==sha(HERE/'design/FINAL_STATISTICS.json')
    core=read(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json')
    secondary=read(HERE/'design/SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json')
    assert secondary['core_predictions_lock_sha256']==sha(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json')
    entries=core['predictions']+secondary['predictions'];policies=sorted({(r['config'],r['epoch']) for r in entries});catalog=[]
    for config,epoch in policies:
        chosen=sorted([r for r in entries if (r['config'],r['epoch'])==(config,epoch)],key=lambda r:r['seed'])
        assert [r['seed'] for r in chosen]==SEEDS
        models=[]
        for row in chosen:
            path=EX/'checkpoints'/f'B0_seed{row["seed"]}_epoch160.pt' if config=='B0' else EX/'models'/config/f'seed{row["seed"]}'/f'MODEL_epoch{epoch}.pt'
            assert sha(path)==row['checkpoint_sha256']
            models.append(dict(seed=row['seed'],checkpoint_relative=path.relative_to(ROOT).as_posix(),checkpoint_sha256=row['checkpoint_sha256'],weight=1/3))
        is_default=(config,epoch)==(default['choice']['config'],default['choice']['epoch'])
        data=dict(status='FROZEN_RESEARCH_COMPARISON_ENSEMBLE',choice=dict(config=config,epoch=epoch,tta='tta',seeds=SEEDS),models=models,is_project_default=is_default,exploratory=config=='J',input_contract_sha256=sha(HERE/'FEATURE_CONTRACT.json'),inference_code_sha256=sha(HERE/'infer_project.py'),core_predictions_lock_sha256=sha(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json'),classes=[0,1,2,4],input_channels=22,output_cell_km=16,scope='All frozen ensembles are exposed for research comparison. The default remains governed solely by ADOPTED_MODEL_MANIFEST; catalog membership is not adoption or evidence of superiority.')
        if config=='J':data['companion_predictions_lock_sha256']=sha(HERE/'design/SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json')
        path=EX/f'MODEL_MANIFEST_{config}_epoch{epoch}.json';store(path,data,args.verify)
        catalog.append(dict(config=config,epoch=epoch,manifest_relative=path.relative_to(ROOT).as_posix(),manifest_sha256=sha(path),is_project_default=is_default,exploratory=config=='J'))
    assert sum(r['is_project_default'] for r in catalog)==1
    result=dict(status='COMPLETE_FROZEN_ENSEMBLE_CATALOG',default_manifest_relative=(EX/'ADOPTED_MODEL_MANIFEST.json').relative_to(ROOT).as_posix(),default_manifest_sha256=sha(EX/'ADOPTED_MODEL_MANIFEST.json'),statistics_sha256=sha(HERE/'design/FINAL_STATISTICS.json'),policies=catalog,new_confirmation_reselection=False)
    store(EX/'MODEL_CATALOG.json',result,args.verify);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
