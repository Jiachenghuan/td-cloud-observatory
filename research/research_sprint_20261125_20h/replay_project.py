"""Independent, portable numerical replay from released predictions and reference.

No training or network access. Confirmation replay is enabled only after the
completed, hash-bound result exists. Paths are resolved within this project,
not through the original computer's absolute evidence paths.
"""
from pathlib import Path
import argparse, hashlib, json, sys
sys.dont_write_bytecode=True
import numpy as np
HERE=Path(__file__).resolve().parent
EX=HERE/'execution'
SEEDS=[2026111201,2026111211,2026111221]

def read(path): return json.loads(Path(path).read_text(encoding='utf8'))

def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()

def check(path,digest):
    if sha(path)!=digest: raise ValueError('Artifact changed: '+str(path))

def measures(y,p,storms,pids,xy):
    radius=np.hypot(xy[:,0],xy[:,1]); result={}
    for storm in sorted(set(storms)):
        rows=[]
        for pid in sorted(set(pids[storms==storm])):
            take=pids==pid; yy=y[take]; pp=p[take]; rr=radius[take]; rings=[]
            for lo in range(0,500,100):
                m=(rr>=lo)&((rr<=500) if lo==400 else (rr<lo+100))
                if m.sum()>=10: rings.append(float(np.abs(pp[m,1:3].mean(0)-yy[m,1:3].mean(0)).mean()))
            if not rings: raise ValueError('No eligible ring in '+str(pid))
            rows.append([np.mean(rings),np.square(pp-yy).mean(),-(yy*np.log(np.clip(pp,1e-7,1))).sum(1).mean()])
        result[str(storm)]=np.mean(rows,axis=0)
    return result

def paired(a,b):
    if set(a)!=set(b): raise ValueError('Storm identities differ')
    return np.array([a[s]-b[s] for s in sorted(a)])

def interval(delta):
    gen=np.random.default_rng(2026112505); values=[]
    for start in range(0,100000,4096):
        ix=gen.integers(0,len(delta),size=(min(4096,100000-start),len(delta)))
        values.append(delta[ix].mean(1))
    return np.quantile(np.concatenate(values),[.025,.975])

def signflip(delta,two_sided=False):
    n=len(delta); exact=n<=24; count=2**n if exact else 1000000
    rng=np.random.default_rng(2026112506); extreme=0; observed=delta.mean()
    for start in range(0,count,8192):
        size=min(8192,count-start)
        bits=((np.arange(start,start+size,dtype=np.uint32)[:,None]>>np.arange(n,dtype=np.uint32))&1) if exact else rng.integers(0,2,size=(size,n),dtype=np.int8)
        simulated=np.mean((2*bits.astype(float)-1)*delta,axis=1)
        extreme+=np.count_nonzero(np.abs(simulated)>=abs(observed)-1e-14) if two_sided else np.count_nonzero(simulated<=observed+1e-14)
    return float(extreme/count if exact else (extreme+1)/(count+1))

def teacher_replay():
    with np.load(EX/'teacher/PSEUDO.npz') as z: data={k:z[k].copy() for k in ['prob','teacher_target','D','storm','pass_id']}
    with np.load(EX/'teacher_ir/OOF_PROB.npz') as z: ir=z['prob']
    coords=np.stack(np.meshgrid(np.arange(-32,33)*16,np.arange(-32,33)*16),-1)
    mask=data['D']; ids=np.nonzero(mask)[0]; xy=np.broadcast_to(coords,(len(mask),65,65,2))[mask]
    y=data['teacher_target'].transpose(0,2,3,1)[mask].astype(float)
    reports={}
    for name,q in [('PMW',data['prob']),('IR',ir)]:
        p=q.transpose(0,2,3,1)[mask].astype(float);p/=p.sum(1,keepdims=True)
        metrics=measures(y,p,data['storm'][ids],data['pass_id'][ids],xy)
        macro=np.mean(list(metrics.values()),axis=0)
        reports[name]=dict(G=float(macro[0]),MSE=float(macro[1]),CE=float(macro[2]),storms=len(metrics),passes=len(data['pass_id']))
    return dict(status='COMPLETE_INDEPENDENT_TEACHER_REPLAY',results=reports,design_evaluator_imported=False,new_confirmation_read=False)

def confirmation_replay():
    stats=read(HERE/'design/FINAL_STATISTICS.json')
    if stats['status']!='COMPLETE_FIXED_CONFIRMATION_STATISTICS': raise ValueError('No completed confirmation release')
    check(HERE/'design/DEVELOPMENT_SELECTION.json',stats['selection_sha256'])
    check(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json',stats['predictions_lock_sha256'])
    selection=read(HERE/'design/DEVELOPMENT_SELECTION.json'); lock=read(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json')
    reference=EX/'confirmation_reference/REFERENCE.npz';check(reference,stats['reference_sha256'])
    with np.load(reference) as z: d={k:z[k].copy() for k in ['Yclasses','storm','pass_id','xy']}
    cache={}; predictions=[]
    for entry in lock['predictions']:
        m,s,e=entry['config'],entry['seed'],entry['epoch']
        path=EX/'confirmation_predictions'/m/f'seed{s}'/f'PRED_epoch{e}.npz'
        check(path,entry['prediction_sha256']);check(path.with_suffix('.json'),entry['sidecar_sha256'])
        p=np.full(d['Yclasses'].shape,np.nan,dtype=np.float64)
        with np.load(path) as z:
            np.testing.assert_array_equal(z['class_order'],[0,1,2,4])
            fine=z['fine_prob'];pids=z['pass_id'];storms=z['storm']
            for j,pid in enumerate(pids):
                take=np.flatnonzero(d['pass_id']==pid); assert (d['storm'][take]==storms[j]).all()
                pixel=fine[j].astype(float)
                if pixel.min() < -1e-7 or not np.allclose(pixel.sum(0),1,atol=2e-5,rtol=0): raise ValueError('Invalid simplex')
                pixel=np.maximum(pixel,0);pixel/=pixel.sum(0,keepdims=True)
                grid=pixel.reshape(4,65,4,65,4).mean((2,4))
                x=(d['xy'][take,0]/16+32).astype(int);y=(d['xy'][take,1]/16+32).astype(int)
                p[take]=grid[:,y,x].T
        assert np.isfinite(p).all();cache[(m,s,e)]=p;predictions.append(dict(config=m,seed=s,epoch=e,sha256=entry['prediction_sha256']))
    policies={}
    for m,e in sorted({(m,e) for m,_,e in cache}):
        p=np.mean([cache[(m,s,e)] for s in SEEDS],axis=0)
        policies[(m,e)]=measures(d['Yclasses'],p,d['storm'],d['pass_id'],d['xy'])
        expected=stats['policy_evaluations'][f'{m}_{e}']['full']['perstorm']
        for r in expected: np.testing.assert_allclose(policies[(m,e)][r['storm']], [r['radial_G'],r['cell_MSE'],r['soft_CE']],atol=2e-10,rtol=0)
    a,b=[policies[(selection[r]['config'],selection[r]['epoch'])] for r in ['candidate','baseline']]
    delta=paired(a,b)[:,0];ci=interval(delta);p=signflip(delta);primary=stats['primary_comparison']
    np.testing.assert_allclose([delta.mean(),*ci,p],[primary['mean_difference'],*primary['CI95'],primary['signflip']['p_value']],atol=2e-10,rtol=0)
    mechanisms=[]
    for expected in stats['mechanism_family']['results']:
        m,c=expected['candidate'],expected['comparator'];diff=paired(policies[(m,40)],policies[(c,40)])[:,0]
        bounds=interval(diff);pv=signflip(diff,True)
        np.testing.assert_allclose([diff.mean(),*bounds,pv],[expected['mean_difference'],*expected['CI95'],expected['p_value']],atol=2e-10,rtol=0)
        mechanisms.append(dict(candidate=m,comparator=c,mean_difference=float(diff.mean()),CI95=bounds.tolist(),p_value=pv))
    values=np.array([r['p_value'] for r in mechanisms]);order=np.argsort(values,kind='stable');adjusted=np.zeros(5);maximum=0
    for rank,ix in enumerate(order):maximum=max(maximum,(5-rank)*values[ix]);adjusted[ix]=min(1,maximum)
    np.testing.assert_allclose(adjusted,[r['p_Holm'] for r in stats['mechanism_family']['results']],atol=2e-10,rtol=0)
    for row,adj in zip(mechanisms,adjusted):row['p_Holm']=float(adj)
    return dict(status='PASS_INDEPENDENT_PORTABLE_CONFIRMATION_REPLAY',storms=len(a),predictions=len(predictions),primary=dict(mean_difference=float(delta.mean()),CI95=ci.tolist(),p_value=p),mechanisms=mechanisms,all_policy_storm_G_MSE_CE_matched=True,design_evaluator_imported=False,original_absolute_paths_used=False,reference_sha256=sha(reference),final_statistics_sha256=sha(HERE/'design/FINAL_STATISTICS.json'),prediction_manifest=predictions)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--teacher',action='store_true');parser.add_argument('--output',type=Path);args=parser.parse_args()
    result=teacher_replay() if args.teacher else confirmation_replay();result['replay_code_sha256']=sha(Path(__file__))
    if args.output:
        if args.output.exists(): raise FileExistsError('Preserve the existing replay receipt')
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='prediction_manifest'},indent=2))

if __name__=='__main__':main()
