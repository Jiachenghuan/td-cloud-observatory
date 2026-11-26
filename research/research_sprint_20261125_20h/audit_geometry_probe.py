"""Read-only check of the fixed coordinate diagnostic; never opens fresh data."""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
import numpy as np
import torch
from replay_project import measures
HERE=Path(__file__).resolve().parent;EX=HERE/'execution';OUT=EX/'teacher_geometry_probe'
torch.set_num_threads(2)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    protocol=read(OUT/'PROTOCOL.json');result=read(OUT/'RESULT.json')
    assert protocol['feature_columns']==[26,27]
    assert protocol['code_sha256']==sha(EX/'probe_geometry_teacher.py')
    assert result['protocol_sha256']==sha(OUT/'PROTOCOL.json')
    assert result['pseudo_sha256']==sha(OUT/'PSEUDO.npz')
    assert protocol['formal_pseudo_sha256']==sha(EX/'teacher/PSEUDO.npz')
    assert protocol['source_feature_sha256']==sha(EX/'teacher/FEATURES.npz')
    with np.load(EX/'teacher/FEATURES.npz') as z:features={k:z[k].copy() for k in z.files}
    with np.load(EX/'teacher/PSEUDO.npz') as z:formal={k:z[k].copy() for k in z.files}
    with np.load(OUT/'PSEUDO.npz') as z:geometry={k:z[k].copy() for k in z.files}
    keys=['D','extension','feature_valid','teacher_target','storm','pass_id','class_order']
    for k in keys:np.testing.assert_array_equal(geometry[k],formal[k])
    storm=features['storm'];mask=features['D'];x=features['features'][...,[26,27]]
    fold_audits=[]
    for fold in range(5):
        record=read(OUT/f'TEACHER_fold{fold}.json');base=read(EX/f'teacher/TEACHER_fold{fold}.json')
        for k in ['fit_storms','calibration_storms','heldout_storms']:assert record[k]==base[k]
        fit,cal,held=[set(record[k]) for k in ['fit_storms','calibration_storms','heldout_storms']]
        assert not fit&cal and not (fit|cal)&held and fit|cal|held==set(storm)
        values=[];weights=[]
        for name in sorted(fit):
            passes=np.flatnonzero(storm==name)
            for i in passes:
                cell=x[i][mask[i]].astype(float);values.append(cell)
                weights.append(np.full(len(cell),1/(len(fit)*len(passes)*len(cell)),dtype=np.float32))
        xx=np.concatenate(values);ww=np.concatenate(weights)
        mean=np.average(xx,axis=0,weights=ww);std=np.sqrt(np.average((xx-mean)**2,axis=0,weights=ww)).clip(1e-6)
        # Independent storm-sorted reduction changes the floating-point summation order.
        np.testing.assert_allclose(mean,record['mean'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(std,record['std'],rtol=0,atol=1e-12)
        checkpoint=OUT/f'TEACHER_fold{fold}.pt';assert sha(checkpoint)==record['checkpoint_sha256']
        data=torch.load(checkpoint,map_location='cpu',weights_only=False)
        net=torch.nn.Sequential(torch.nn.Linear(2,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,4))
        net.load_state_dict(data['model']);net.eval();assert sum(p.numel() for p in net.parameters())==4612
        assert .5<=record['temperature']<=5 and record['temperature']==data['temperature']
        maximum=0.
        with torch.no_grad():
            for i in np.flatnonzero(np.isin(storm,list(held))):
                inp=((x[i].reshape(-1,2)-mean)/std).astype(np.float32)
                prob=(net(torch.from_numpy(inp))/record['temperature']).softmax(1).numpy().T.reshape(4,65,65)
                prob[:,~features['feature_valid'][i]]=.25
                maximum=max(maximum,float(np.max(np.abs(prob-geometry['prob'][i]))))
        assert maximum<1e-6
        fold_audits.append(dict(fold=fold,fit=len(fit),calibration=len(cal),heldout=len(held),maximum_probability_difference=maximum))
    coords=np.stack(np.meshgrid(np.arange(-32,33)*16,np.arange(-32,33)*16),-1)
    xy=np.broadcast_to(coords,(len(mask),65,65,2))[mask];ids=np.nonzero(mask)[0]
    y=np.moveaxis(geometry['teacher_target'],1,-1)[mask].astype(float);y/=y.sum(1,keepdims=True)
    metrics={}
    for name,data in [('geometry_calibrated',geometry),('formal13_calibrated',formal)]:
        p=np.moveaxis(data['prob'],1,-1)[mask].astype(float);p/=p.sum(1,keepdims=True)
        perstorm=measures(y,p,storm[ids],features['pass_id'][ids],xy);macro=np.mean(list(perstorm.values()),axis=0)
        expected=result['evaluations'][name]['macro']
        np.testing.assert_allclose(macro,[expected['radial_G'],expected['cell_MSE'],expected['soft_CE']],rtol=0,atol=1e-12)
        metrics[name]=dict(G=macro[0],MSE=macro[1],CE=macro[2],storms=len(perstorm))
    audit=dict(status='PASS_COORDINATE_PROBE_INDEPENDENT_REPLAY_AND_PARTITION_CHECK',protocol_sha256=sha(OUT/'PROTOCOL.json'),result_sha256=sha(OUT/'RESULT.json'),audit_code_sha256=sha(Path(__file__)),independent_metric_code_sha256=sha(HERE/'replay_project.py'),same_support_arrays=keys,folds=fold_audits,metrics=metrics,design_evaluator_imported=False,new_confirmation_read=False,new_fit_performed=False,primary_or_J_rule_changed=False)
    destination=HERE/'ROOT_GEOMETRY_PROBE_AUDIT.json';assert not destination.exists()
    destination.write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
