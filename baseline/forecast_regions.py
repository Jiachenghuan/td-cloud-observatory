"""Paired A/B experiment: same real crops, with/without SAM 3.1 descriptors.

No reconstruction or segmentation supervision. Fit on original training labels;
choose all hyperparameters, calibration and operating points on validation only.
"""
from datetime import datetime, timezone
import argparse
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler
import torch

from .common import ROOT, read_json, save_json, manifest, fingerprint
from .forecast import metrics, select_threshold
from .forecast_regularized import summarize_features, event_weights, predict_from_state
from .pre_reconstruction_eval import evaluate_system, select_detection_threshold
from .proposal_detector import file_sha256
from .sam31_dataset import OUT as MASK_ROOT


def collect(source, plan):
    jobs = [j for j in plan['jobs'] if j['source'] == source]
    cache = torch.load(ROOT/jobs[0]['feature_cache'], map_location='cpu', weights_only=False)
    indices, regions, resources = [], [], []
    for job in jobs:
        folder = MASK_ROOT/source/job['key']
        status = read_json(folder/'status.json')
        if status['plan_signature'] != plan['signature'] or status['job_signature'] != fingerprint(job):
            raise ValueError('SAM cache provenance mismatch')
        if not status['actual_segmentation_verified']:
            raise ValueError('Unverified segmentation')
        with np.load(folder/'masks.npz', allow_pickle=False) as data:
            r = data['region_features']
        if r.shape != (len(job['proposals']), 7, 8):
            raise ValueError('Wrong mask descriptor shape')
        regions.extend(r)
        resources.append(dict(seconds=status['seconds'], peak_reserved_gib=status['peak_reserved_gib']))
        for p in job['proposals']:
            index = p['record_index']
            if cache['records'][index]['id'] != p['record_id']:
                raise ValueError('Feature record alignment changed')
            indices.append(index)
    records = [cache['records'][i] for i in indices]
    return dict(features=cache['features'][indices].float().numpy(), region=np.stack(regions),
                records=records, signature=cache['signature'], model_commit=cache['model_commit'], resources=resources)


def feature_matrix(cache, ids, use_masks):
    visual = cache['features'][ids]
    return np.concatenate([visual, cache['region'][ids]], -1) if use_masks else visual


def fit_paired(oracle, oof, use_masks, out, plan):
    ids = [i for i,r in enumerate(oracle['records']) if r['split'] == 'train']
    vids = [i for i,r in enumerate(oracle['records']) if r['split'] == 'val']
    x = np.concatenate([feature_matrix(oracle,ids,use_masks), feature_matrix(oof, np.arange(len(oof['records'])),use_masks)])
    records = [oracle['records'][i] for i in ids] + oof['records']
    y = np.array([r['label'] for r in records])
    w = event_weights(records)
    vx = feature_matrix(oracle,vids,use_masks)
    vy = np.array([oracle['records'][i]['label'] for i in vids])
    best, best_key, experiments = None, None, []
    for mode in ('current','mean','temporal'):
        features = summarize_features(x,mode)
        scaler = StandardScaler().fit(features,sample_weight=w)
        z = scaler.transform(features)
        vz = scaler.transform(summarize_features(vx,mode))
        for c in (.0001,.001,.01,.1):
            model = LogisticRegression(C=c,max_iter=1500,random_state=42).fit(z,y,sample_weight=w)
            p = model.predict_proba(vz)[:,1]
            ap, nll = float(average_precision_score(vy,p)),float(log_loss(vy,p,labels=[0,1]))
            row = dict(mode=mode,C=c,val_ap=ap,val_nll=nll,masks=use_masks)
            experiments.append(row)
            print(row,flush=True)
            if best_key is None or (ap,-nll,-c)>best_key:
                best_key=(ap,-nll,-c)
                best=dict(mode=mode,C=c,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                          coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),temperature=1.)
    pv = predict_from_state(best,vx)
    logits = np.log(np.clip(pv,1e-12,1-1e-12)/np.clip(1-pv,1e-12,1))
    loss=lambda temp: log_loss(vy,expit(logits/temp),labels=[0,1])
    opt=minimize_scalar(loss,bounds=(.25,8),method='bounded')
    best['temperature']=float(opt.x) if opt.fun<loss(1.) else 1.
    pv=predict_from_state(best,vx)
    best.update(threshold=select_threshold(vy,pv),use_region_features=use_masks,
                feature_signature=oracle['signature'],feature_model_commit=oracle['model_commit'],
                model='DINOv3 + SAM 3.1 descriptors' if use_masks else 'DINOv3 paired control',
                train_views=len(y),training='911 clean train crops + 641 event/time-disjoint OOF matched crops; event-weighted',
                selection='Validation oracle AP, then NLL; same search budget for both arms',
                locked_at_utc=datetime.now(timezone.utc).isoformat(),mask_plan_signature=plan['signature'],
                truth_reconstruction=False)
    label='B' if use_masks else 'A'
    path=out/f'selected_{label}.json'
    save_json(path,best)  # Lock before any test evaluation.
    results=dict(experiments=experiments,metrics={},head=str(path.relative_to(ROOT)),
                 head_sha256=file_sha256(path),use_masks=use_masks)
    for split in ('val','test'):
        ids=[i for i,r in enumerate(oracle['records']) if r['split']==split]
        y=[oracle['records'][i]['label'] for i in ids]
        p=predict_from_state(best,feature_matrix(oracle,ids,use_masks))
        results['metrics'][split]=metrics(y,p,best['threshold'])
        save_json(out/f'{label}_{split}_predictions.json',[
            dict(**oracle['records'][i],probability=float(prob)) for i,prob in zip(ids,p)])
    save_json(out/f'results_{label}.json',results)
    return best,results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='runs/pre_reconstruction/forecast_regions')
    a=parser.parse_args()
    out=ROOT/a.output
    if (out/'summary.json').exists():
        raise FileExistsError('Paired evaluation already complete')
    torch.set_num_threads(4)
    plan=read_json(MASK_ROOT/'jobs.json')
    oracle,oof,yoloe=(collect(name,plan) for name in ('oracle','oof','yoloe'))
    for cache in (oof,yoloe):
        if cache['signature']['base'] != oracle['signature'] or cache['model_commit'] != oracle['model_commit']:
            raise ValueError('Paired experiment mixed incompatible visual feature encoders')
    m=manifest()
    summary=dict(manifest=m['fingerprint'],mask_plan_signature=plan['signature'],paired={},systems={})
    for label, use_masks in [('A',False),('B',True)]:
        state,result=fit_paired(oracle,oof,use_masks,out,plan)
        summary['paired'][label]=result['metrics']
        vix=[i for i,r in enumerate(yoloe['records']) if r['split']=='val']
        valprob=predict_from_state(state,feature_matrix(yoloe,vix,use_masks))
        vp=[dict(**yoloe['records'][i],probability=float(p)) for i,p in zip(vix,valprob)]
        vs=[s for s in m['samples'] if s['split']=='val']; vt=[t for t in m['targets'] if t['split']=='val']
        threshold,working=select_detection_threshold(vp,vs,vt,state['threshold'])
        recipe=read_json(ROOT/'runs/pre_reconstruction/locked_pipeline.json')
        recipe.update(head=result['head'],head_sha256=result['head_sha256'],forecast=f'paired_{label}',
                      forecast_threshold=state['threshold'],balanced_detection_threshold=threshold,
                      validation_working_point=working,locked_at_utc=datetime.now(timezone.utc).isoformat(),
                      note='Paired ordinary baseline. SAM masks are predictions, not reconstructed truth.')
        recipe['segmentation'].update(status='verified_official_weights',mode='tracking',
            checkpoint_sha256=plan['checkpoint_sha256'],required_for_this_head=use_masks)
        save_json(out/f'pipeline_{label}.json',recipe)
        system={}
        for split in ('val','test'):
            ids=[i for i,r in enumerate(yoloe['records']) if r['split']==split]
            p=predict_from_state(state,feature_matrix(yoloe,ids,use_masks))
            preds=[dict(**yoloe['records'][i],probability=float(prob)) for i,prob in zip(ids,p)]
            save_json(out/f'{label}_yoloe_{split}_predictions.json',preds)
            samples=[s for s in m['samples'] if s['split']==split]; targets=[t for t in m['targets'] if t['split']==split]
            system[split]={mode:evaluate_system(preds,samples,targets,state['threshold'],cut)
                           for mode,cut in [('coverage',0.),('balanced',threshold)]}
        save_json(out/f'system_{label}.json',system)
        summary['systems'][label]={s:{k:{a:b for a,b in value.items() if a!='details'} for k,value in modes.items()}
                                   for s,modes in system.items()}
    summary['region_diagnostics']={name:dict(histories=len(c['records']),
        nonempty_frame_fraction=float(c['region'][:,:,0].mean()),
        all_empty_histories=int((c['region'][:,:,0].sum(1)==0).sum()),
        mean_mask_area_fraction=float(c['region'][:,:,1].mean()),
        mean_sequence_seconds=float(np.mean([r['seconds'] for r in c['resources']])),
        max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in c['resources']))
        for name,c in [('oracle',oracle),('oof',oof),('yoloe',yoloe)]}
    summary['mask_warning']='No pixel-level ground truth; mask availability and temporal statistics are diagnostics, not segmentation accuracy.'
    save_json(out/'summary.json',summary)
    print(summary['paired'],flush=True)


if __name__=='__main__':
    main()
