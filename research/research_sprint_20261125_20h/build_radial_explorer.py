"""Export all-storm reference-supported radial curves for the offline report.

Display only: per-ring pass means can cancel errors and do not replace the
prespecified pass-wise absolute-error endpoint. No new model selection.
"""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EX=HERE/'execution'
OUT=ROOT/'output/research_sprint_20261125_20h'
from replay_spatial import extract
from replay_project import read,sha,check,SEEDS

def main():
    stats=read(HERE/'design/FINAL_STATISTICS.json');assert stats['status']=='COMPLETE_FIXED_CONFIRMATION_STATISTICS'
    selection=read(HERE/'design/DEVELOPMENT_SELECTION.json');check(HERE/'design/DEVELOPMENT_SELECTION.json',stats['selection_sha256'])
    lock=read(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json');check(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json',stats['predictions_lock_sha256'])
    reference=EX/'confirmation_reference/REFERENCE.npz';check(reference,stats['reference_sha256'])
    with np.load(reference) as z:d={k:z[k].copy() for k in ['Yclasses','storm','pass_id','xy']}
    entries={(e['config'],e['seed'],e['epoch']):e for e in lock['predictions']}
    probabilities={'reference':d['Yclasses']}
    for role,key in [('baseline','baseline'),('candidate','candidate')]:
        c=selection[key]
        probabilities[role]=np.mean([extract(entries[(c['config'],seed,c['epoch'])],d) for seed in SEEDS],axis=0)
    radius=np.hypot(d['xy'][:,0],d['xy'][:,1]);storms=[]
    for sid in sorted(set(d['storm'])):
        passes=[]
        for pid in sorted(set(d['pass_id'][d['storm']==sid])):
            ringdata=[]
            for ring in range(5):
                take=(d['pass_id']==pid)&(radius>=ring*100)&((radius<=500) if ring==4 else (radius<(ring+1)*100))
                count=int(take.sum())
                ringdata.append(dict(cells=count,eligible=count>=10,**{key:(p[take].mean(0).tolist() if count>=10 else None) for key,p in probabilities.items()}))
            passes.append(dict(pass_id=str(pid),rings=ringdata))
        rings=[]
        for ring in range(5):
            available=[p['rings'][ring] for p in passes if p['rings'][ring]['eligible']]
            rings.append(dict(center_km=50+ring*100,available_passes=len(available),cells=sum(r['cells'] for r in available),**{key:(np.mean([r[key] for r in available],axis=0).tolist() if available else None) for key in probabilities}))
        index=stats['primary_comparison']['storms'].index(str(sid))
        storms.append(dict(storm=str(sid),passes=len(passes),radial_G_difference=stats['primary_comparison']['storm_differences'][index],rings=rings,pass_profiles=passes))
    data=dict(status='COMPLETE_ALL_STORM_DESCRIPTIVE_RADIAL_PROFILES',class_order=[0,1,2,4],class_names=['无雨','层状','对流','浅雨'],baseline=selection['baseline'],candidate=selection['candidate'],storms=storms,scope='Each ring averages the per-pass mean composition on the same eligible cells. Missing rings remain missing. Pooled curves can cancel errors and cannot reconstruct the primary pass-wise G.',statistics_sha256=sha(HERE/'design/FINAL_STATISTICS.json'),reference_sha256=sha(reference),builder_sha256=sha(Path(__file__)),plan_sha256=sha(HERE/'RADIAL_EXPLORER_PLAN.json'))
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'RADIAL_PROFILES.json';path.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    print(json.dumps(dict(status=data['status'],storms=len(storms),file=str(path),sha256=sha(path)),ensure_ascii=False))

if __name__=='__main__':main()
