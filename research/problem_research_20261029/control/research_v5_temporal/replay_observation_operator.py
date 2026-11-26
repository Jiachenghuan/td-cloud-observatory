import train_subcell as f
import torch,numpy as np,json,argparse

def run(mode):
    s,d=f.data(mode);s['_Xgpu']=torch.tensor(s['X'],device='cuda');s['_Lgpu']=torch.tensor(s['L'],device='cuda')
    path=f.H/'neural_v1'/f'{mode}_w16_R0';r=json.loads((path/'RESULT.json').read_text());ep=r['selected_epoch'];full=np.full((len(d['Y']),4),np.nan,np.float32);obs=full.copy()
    for fold in range(5):
        va=np.flatnonzero(s['fold']==fold);mask=d['fold']==fold;net=f.FineUNet(s['X'].shape[1],16).cuda();blob=torch.load(path/f'epoch{ep}_fold{fold}.pt',map_location='cpu',weights_only=False);net.load_state_dict(blob['model']);a,b=f.evaluate(net,s,va);full[mask]=a[mask];obs[mask]=b[mask];del net
    with np.load(path/'OOF.npz') as z:err=float(np.max(abs(z[str(ep)]-full)))
    assert err<2e-6
    out=f.H/'subcell_reference_v1';np.savez_compressed(out/f'COARSE_OPERATOR_REPLAY_{mode}.npz',full=full,observed=obs,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    f.t.core.save(out/f'COARSE_OPERATOR_REPLAY_{mode}.json',dict(status='PASS',original_pooling_replay_max_abs_error=err,epoch=ep,full=f.t.metrics(d,full),observed=f.t.metrics(d,obs),primary_comparison='full64 to full64, observed-support operator is secondary; unchanged model weights'))
    print(json.dumps(dict(mode=mode,replay_error=err,full_G=f.t.metrics(d,full)['macro']['radial_G'],observed_G=f.t.metrics(d,obs)['macro']['radial_G'])),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='current');a=ap.parse_args();run(a.mode)
