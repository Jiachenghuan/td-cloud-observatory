"""Matched 446-feature evolution controls, preserving the complete current X366."""
import build_temporal as b
import numpy as np,argparse

def run(short=False,wv=False):
    src=b.HERE/('wv_temporal_inputs_v1' if wv else 'short_temporal_inputs_v1' if short else 'temporal_inputs_v1');root=b.HERE/('compact_wv_inputs_v1' if wv else 'compact_short_inputs_v1' if short else 'compact_inputs_v1');root.mkdir(exist_ok=True)
    b.core.save(root/'PLAN.json',dict(current_features=422 if wv else 366,evolution_features=104 if wv else 80,representations=['repeat_current','eulerian','motion']+([] if short or wv else ['translation']),same_forest='500 trees,leaf16,sqrt',purpose='Retain current morphology; test alignment without 1464 additional history/feature-difference columns',selection='old40 only; adaptive development branch after full-history baselines showed no gain'))
    for tag in ['dev','test']:
        if not (src/f'COMPLETE_{tag}.json').exists():continue
        with np.load(src/f'trees_{tag}.npz') as z:
            d={k:z[k].copy() for k in ['storm','pass_id','tie','xy']};xt=z['Xtime'];cur=xt[:,732:1098].copy()
            if wv:cur=np.c_[cur,xt[:,1942:1998]]
            del xt
            xm=z['Xmotion'];motion=np.c_[xm[:,1830:1910],xm[:,2190:2214]] if wv else xm[:,1830:].copy();del xm
        mats={'motion':motion,'eulerian':np.empty_like(motion),'repeat_current':np.empty_like(motion)}
        if not short and not wv:
            with np.load(b.HERE/'translation_inputs_v1'/f'{tag}.npz') as z:np.testing.assert_array_equal(z['tie'],d['tie']);mats['translation']=z['X'][:,1830:].copy()
        for pid in np.unique(d['pass_id']):
            ids=np.flatnonzero(d['pass_id']==pid);flat=(d['xy'][ids,1]//16+32)*65+d['xy'][ids,0]//16+32
            with np.load(src/'passes'/f'{pid}.npz') as z:
                raw=z['time'];im=raw[:12,:520,:520].reshape(3,4,520,520).astype(np.float32);cells=z['cells'].copy()
                if wv:wvimages=raw[12:15,:520,:520].astype(np.float32);wvmasks=raw[15:18,:520,:520].astype(np.float32)
            take=np.searchsorted(cells,flat);np.testing.assert_array_equal(cells[take],flat)
            for mode in ['eulerian','repeat_current']:
                extras=[]
                for t in range(2):
                    past=im[2] if mode=='repeat_current' else im[t];valid=(past[3]>.999)&(im[2,3]>.999)
                    extras.append(np.concatenate([past,(im[2,:3]-past[:3])*valid,np.zeros((2,520,520),np.float32),valid[None].astype(np.float32)]))
                ex=b.unpack(np.concatenate(extras),cells)
                feats=np.concatenate([ex.mean(2).T,ex.std(2).T,np.quantile(ex,.1,axis=2).T,np.quantile(ex,.9,axis=2).T],axis=1)
                if wv:
                    ex=[]
                    for t in range(2):
                        pt=2 if mode=='repeat_current' else t;ok=(wvmasks[pt]>.999)&(wvmasks[2]>.999);ex.extend([wvimages[pt]*ok,(wvimages[2]-wvimages[pt])*ok,ok.astype(np.float32)])
                    ex=b.unpack(np.stack(ex),cells);feats=np.c_[feats,ex.mean(2).T,ex.std(2).T,np.quantile(ex,.1,axis=2).T,np.quantile(ex,.9,axis=2).T]
                mats[mode][ids]=feats[take]
        for mode,ex in mats.items():
            b.core.GATE.check();folder=root/mode;folder.mkdir(exist_ok=True);np.savez_compressed(folder/f'{tag}.npz',X=np.c_[cur,ex],**d)
            b.core.save(folder/f'COMPLETE_{tag}.json',dict(status='COMPLETE',features=526 if wv else 446,rows=len(cur),input_only=True))
        print('COMPACT_BUILT',str(root.name),tag,len(cur),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--short',action='store_true');ap.add_argument('--wv',action='store_true');a=ap.parse_args();assert not(a.short and a.wv);run(a.short,a.wv)
