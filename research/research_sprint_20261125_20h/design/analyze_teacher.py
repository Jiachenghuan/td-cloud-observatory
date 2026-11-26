"""OOF teacher calibration and support-shift diagnostics, training cohort only."""
from pathlib import Path
from datetime import datetime, timezone
import json, math
import numpy as np
from evaluation_core import read, sha, evaluate, calibration, canonical_probability

HERE=Path(__file__).resolve().parent;EX=HERE.parent/'execution'

def nested(rows, keys):
    storms=sorted({r['storm'] for r in rows})
    return {key:np.mean([np.mean([r[key] for r in rows if r['storm']==sid],axis=0) for sid in storms],axis=0).tolist() for key in keys}

def main():
    lock=read(EX/'teacher/PSEUDO_LOCK.json')
    assert lock['status']=='READY_CROSSFITTED_CALIBRATED' and sha(EX/'teacher/PSEUDO.npz')==lock['file_sha256']
    assert sha(HERE/'CORE_SUPPLEMENT_V2.json')==lock['supplement_sha256']
    with np.load(EX/'teacher/FEATURES.npz') as z:a={k:z[k].copy() for k in z.files}
    with np.load(EX/'teacher/PSEUDO.npz') as z:q={k:z[k].copy() for k in z.files}
    with np.load(EX/'teacher_ir/OOF_PROB.npz') as z:ir=z['prob'].copy()
    for k in ['D','extension','feature_valid','teacher_target','storm','pass_id','class_order']:
        np.testing.assert_array_equal(a[k],q[k])
    fitlock=read(EX/'teacher/TEACHER_TRAINING_LOCK.json')
    assert fitlock['feature_sha256']==sha(EX/'teacher/FEATURES.npz')
    feature=a['features'];D=a['D'];E=a['extension'];p=np.moveaxis(q['prob'],1,-1);raw=np.moveaxis(q['uncalibrated_prob'],1,-1);irp=np.moveaxis(ir,1,-1)
    for x in [p,raw,irp]:canonical_probability(x)
    y=np.moveaxis(a['teacher_target'],1,-1).astype(np.float64)
    # Input composition is float32: normalize only its verified rounding error on D.
    y[D]=canonical_probability(y[D])
    grid=np.arange(-32,33)*16;xx,yy=np.meshgrid(grid,grid);xy=np.stack([xx,yy],axis=-1)
    indices=np.nonzero(D);scene=indices[0];flat=indices[1]*65+indices[2]
    d=dict(Yclasses=y[D],storm=a['storm'][scene],pass_id=a['pass_id'][scene],tie=np.array([f'{a["pass_id"][s]}::{c}' for s,c in zip(scene,flat)]),xy=xy[indices[1],indices[2]])
    evaluations={name:dict(metrics=evaluate(d,x[D],perpass=True),calibration=calibration(d,x[D])) for name,x in [('PMW_calibrated',p),('PMW_uncalibrated',raw),('IR_OOF_ensemble_T1',irp)]}
    partitions=[];heldout={}
    storms=set(a['storm'].tolist())
    for fold in range(5):
        record=read(EX/f'teacher/TEACHER_fold{fold}.json')
        fit,cal,held=[set(record[k]) for k in ['fit_storms','calibration_storms','heldout_storms']]
        assert not fit&cal and not (fit|cal)&held and fit|cal|held==storms
        assert sha(EX/f'teacher/TEACHER_fold{fold}.pt')==record['checkpoint_sha256']
        assert .5<=record['temperature']<=5
        for sid in held:
            assert sid not in heldout;heldout[sid]=record
        # Reconstruct weighted fit-only moments independently, including storm/pass/cell nesting.
        rows=np.flatnonzero(np.isin(a['storm'],list(fit)));counts={sid:int((a['storm'][rows]==sid).sum()) for sid in fit}
        means=[];seconds=[];weights=[]
        for i in rows:
            cells=feature[i][D[i]].astype(np.float64);means.append(cells.mean(0));seconds.append((cells*cells).mean(0));weights.append(1/(len(fit)*counts[a['storm'][i]]))
        mean=np.average(means,axis=0,weights=weights);std=np.sqrt(np.maximum(np.average(seconds,axis=0,weights=weights)-mean**2,0)).clip(1e-6)
        # Producer weights are float32; tolerance only covers accumulated rounding.
        np.testing.assert_allclose(record['mean'],mean,rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(record['std'],std,rtol=1e-5,atol=1e-6)
        partitions.append(dict(fold=fold,fit_storms=len(fit),calibration_storms=len(cal),heldout_storms=len(held),temperature=record['temperature'],calibration_softCE_before=record['calibration_softCE_before'],calibration_softCE_after=record['calibration_softCE_after'],fit_only_normalization_verified=True))
    assert set(heldout)==storms
    support=[];risk=[]
    for i,sid in enumerate(a['storm']):
        model=heldout[sid];mean=np.array(model['mean']);std=np.array(model['std'])
        for name,mask in [('D',D[i]),('extension',E[i])]:
            cells=feature[i][mask];z=(cells-mean)/std;pr=p[i][mask];entropy=-(pr*np.log(np.clip(pr,1e-12,1))).sum(1)
            support.append(dict(pass_id=str(a['pass_id'][i]),storm=str(sid),support=name,cells=int(mask.sum()),predicted_composition=pr.mean(0).tolist(),mean_entropy=float(entropy.mean()),mean_absolute_standardized_feature=float(np.abs(z).mean()),fraction_cells_any_TB_feature_abs_z_gt3=float((np.abs(z[:,:26])>3).any(1).mean()),mean_maxprob=float(pr.max(1).mean())))
        pr=p[i][D[i]];target=y[i][D[i]];entropy=-(pr*np.log(np.clip(pr,1e-12,1))).sum(1);order=np.argsort(entropy,kind='stable')
        for fraction in [.25,.5,.75,1.]:
            take=order[:math.ceil(len(order)*fraction)];pc=pr[take];yc=target[take]
            risk.append(dict(pass_id=str(a['pass_id'][i]),storm=str(sid),retained_fraction=fraction,cells=len(take),MSE=float(np.square(pc-yc).mean()),soft_CE=float(-(yc*np.log(np.clip(pc,1e-7,1))).sum(1).mean()),target_composition=yc.mean(0).tolist(),predicted_composition=pc.mean(0).tolist()))
    result=dict(status='COMPLETE_TRAINING_ONLY_TEACHER_QA',UTC=datetime.now(timezone.utc).isoformat(),pseudo_sha256=lock['file_sha256'],feature_sha256=sha(EX/'teacher/FEATURES.npz'),analysis_code_sha256=sha(Path(__file__)),
                partitions=partitions,OOF_D_evaluations=evaluations,
                support_macro={name:nested([r for r in support if r['support']==name],['cells','predicted_composition','mean_entropy','mean_absolute_standardized_feature','fraction_cells_any_TB_feature_abs_z_gt3','mean_maxprob']) for name in ['D','extension']},
                support_perpass=support,entropy_risk_coverage=[dict(retained_fraction=fraction,**nested([r for r in risk if r['retained_fraction']==fraction],['MSE','soft_CE','target_composition','predicted_composition'])) for fraction in [.25,.5,.75,1.]],
                uncertainty_scope='Entropy curves use outer-heldout training D support only. Low entropy can preferentially select norain; target composition reported. No verified extension risk or calibrated uncertainty guarantee.',
                comparison_scope='PMW small calibrated MLP versus IR three-CNN OOF ensemble T1 is a teacher-package comparison; architecture/capacity/calibration differ. OOF reference is overlap-query composition, not independent ground truth.',
                fitting_and_calibration_and_heldout_storms_disjoint=True,fit_only_normalization_verified=True,development_data_used=False,new_confirmation_labels_read=False)
    (HERE/'TEACHER_DIAGNOSTICS.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(dict(status=result['status'],partitions=partitions,metrics={k:v['metrics']['macro'] for k,v in evaluations.items()},support_macro=result['support_macro'],risk=result['entropy_risk_coverage']),indent=2))

if __name__=='__main__':main()
