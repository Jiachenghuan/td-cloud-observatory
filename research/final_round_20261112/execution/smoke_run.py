"""Real deterministic data -> forward -> stable loss -> backward -> prediction proof."""
import os
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys, json, time, hashlib, shutil
import numpy as np
import torch
from torch.nn import functional as F
from shared_model import SharedGprof, supported_log_mean, footprint_losses, query_log_probs, rotate_geometry, log_mean_probabilities, ROOT, V6

HERE = Path(__file__).resolve().parent
V5 = V6.parent / 'research_v5_temporal'
torch.set_num_threads(2)

def mosaic(cells, vals, fill):
    a = np.full((4225, 64), fill, dtype=vals.dtype)
    a[cells] = vals
    return a.reshape(65,65,8,8).transpose(0,2,1,3).reshape(520,520)

def numerical_audit():
    torch.manual_seed(2026111201)
    z = torch.randn(1,4,260,260,device='cuda',requires_grad=True)
    known = torch.rand(1,520,520,device='cuda') > .3
    # Include truly empty cell to test safe masking and its backward path.
    known[:, :8, :8] = False
    c = torch.zeros((1,520,520),device='cuda',dtype=torch.long).masked_fill(~known,255)
    nid = torch.arange(520*520,device='cuda').reshape(1,520,520)//13
    a, mask = supported_log_mean(z,known)
    qp=query_log_probs(z).exp()
    direct=F.avg_pool2d(qp*known[:,None],8)/F.avg_pool2d(known[:,None].float(),8).clamp_min(1/64)
    torch.testing.assert_close(a.exp().permute(0,2,3,1)[mask],direct.permute(0,2,3,1)[mask],atol=1e-6,rtol=2e-5)
    f,p,j=footprint_losses(z,c,nid)
    valid=known[0];ids,inv,counts=torch.unique(nid[0][valid],return_inverse=True,return_counts=True)
    ordinary=torch.zeros(len(ids),device='cuda').scatter_add_(0,inv,qp[0,0][valid])/counts
    reference=-ordinary.log().mean()
    g1=torch.autograd.grad(f.sum(),z,retain_graph=True)[0]
    g2=torch.autograd.grad(reference,z,retain_graph=True)[0]
    torch.testing.assert_close(g1,g2,atol=2e-7,rtol=1e-4)
    torch.testing.assert_close(f[0],reference)
    assert j.min()>=-1e-6
    extreme=torch.zeros(1,4,260,260,device='cuda');extreme[:,0]=-1000;extreme.requires_grad_()
    ef,ep,ej=footprint_losses(extreme,c,nid)
    es,_=supported_log_mean(extreme,known)
    eg=torch.autograd.grad(ef.sum()+ep.sum()-es[:,0][mask].mean(),extreme)[0]
    assert torch.isfinite(eg).all() and eg.abs().max()>0
    return dict(normal_value_abs_error=float(abs(f[0]-reference)),gradient_max_abs_error=float((g1-g2).abs().max()),jensen_gap=float(j[0]),extreme_loss=float(ef[0]),extreme_gradient_max=float(eg.abs().max()),empty_support_backward_finite=True)

def load_fixed_passes():
    start=time.perf_counter()
    with np.load(V6/'parallax_geometry_v1/DEV.npz') as z:
        pids=z['pass_id'].astype(str); chosen=sorted(pids)[:4]
        geometry=z['displacement_pixels_per_km'][[list(pids).index(p) for p in chosen]].copy()
    with np.load(V6/'profile_queries_v1/DEV.npz') as z:
        d={k:z[k].copy() for k in ['classes','native_id','pass_id','storm','xy']}
    with np.load(ROOT/'research/problem_research_20261029/design/research_v3/development_v1/DEVELOPMENT_40STORM_v1.npz') as z:
        rows={k:z[k].copy() for k in ['pass_id','xy','Yclasses']}
    xs=[];ys=[];ms=[];cs=[];ns=[];records=[]
    for k,pid in enumerate(chosen):
        path=V5/'wv_temporal_inputs_v1/passes'/f'{pid}.npz'
        with np.load(path) as z: x=z['time'].copy()
        xs.append(np.concatenate([x,np.pad(geometry[k],((0,0),(0,8),(0,8)))],axis=0).astype(np.float16))
        ix=np.flatnonzero(d['pass_id']==pid);cells=((d['xy'][ix,1]//16+32)*65+d['xy'][ix,0]//16+32).astype(int)
        c=mosaic(cells,d['classes'][ix],255);n=mosaic(cells,d['native_id'][ix].astype(np.int64),-1)
        _, inv = np.unique(n[c<4],return_inverse=True)
        lo=np.full(inv.max()+1,255,np.uint8);hi=np.zeros_like(lo)
        np.minimum.at(lo,inv,c[c<4]);np.maximum.at(hi,inv,c[c<4]);assert np.array_equal(lo,hi)
        cknown=(c<4).reshape(65,8,65,8).sum((1,3))
        ri=np.flatnonzero(rows['pass_id']==pid);rc=((rows['xy'][ri,1]//16+32)*65+rows['xy'][ri,0]//16+32).astype(int)
        y=np.zeros((4,4225),np.float32);y[:,rc]=rows['Yclasses'][ri].T
        m=np.zeros(4225,np.float32);m[rc]=1
        assert np.all(cknown.reshape(-1)[rc]>0)
        reconstructed=np.stack([(c==j).reshape(65,8,65,8).sum((1,3))/np.maximum(cknown,1) for j in range(4)])
        np.testing.assert_allclose(reconstructed,y.reshape(4,65,65),atol=1e-6,rtol=0)
        assert np.array_equal(cknown>0,m.reshape(65,65)>0)
        ys.append(y.reshape(4,65,65));ms.append(m.reshape(65,65));cs.append(c);ns.append(n)
        records.append(dict(pass_id=pid,storm=str(d['storm'][ix[0]]),complete_cells=int((cknown==64).sum()),incomplete_cells=int(((cknown>0)&(cknown<64)).sum()),selection='first four lexicographic original-development pass IDs; no prediction scores used',input_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return [torch.tensor(np.stack(a),device='cuda') for a in [xs,ys,ms,cs,ns]], records, time.perf_counter()-start

def main():
    assert shutil.disk_usage('C:/').free >= 50*2**30, 'C disk guard'
    assert shutil.disk_usage('F:/').free >= 15*2**30, 'F disk guard'
    assert not (ROOT/'research/auto_research/PAUSED_DISK_LATCH.json').exists(), 'persistent disk latch'
    report=dict(status='RUNNING',gpu=torch.cuda.get_device_name(),torch=torch.__version__,seed=2026111201)
    report['numerical_audit']=numerical_audit(); print('NUMERICAL_AUDIT',report['numerical_audit'],flush=True)
    (x,y,m,c,nid),records,read_s=load_fixed_passes();report.update(passes=records,input_read_seconds=read_s)
    net=SharedGprof().cuda();opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.001)
    before=net.head[-1].weight.detach().clone();timings=[];losses=[]
    torch.cuda.reset_peak_memory_stats()
    for step in range(24):
        ids=[(2*step)%4,(2*step+1)%4];k=step%4;flip=bool(step%2)
        xb=rotate_geometry(x[ids].float(),k,flip)
        yb,mb,cb,nb=[torch.rot90(a[ids],k,(-2,-1)) for a in [y,m,c,nid]]
        if flip:yb,mb,cb,nb=[a.flip(-1) for a in [yb,mb,cb,nb]]
        torch.cuda.synchronize();start=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(xb,return_fine=True)
        full=log_mean_probabilities(z,4);observed,valid=supported_log_mean(z,cb<4)
        f,p,j=footprint_losses(z,cb,nb)
        b0=(-(yb*full).sum(1)*mb).sum((1,2))/mb.sum((1,2))
        s=(-(yb*observed).sum(1)*mb).sum((1,2))/mb.sum((1,2))
        # This is a combined engineering stress test, not a selected formal configuration.
        loss=(b0+s+f+p).mean();opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5);assert torch.isfinite(grad)
        opt.step();torch.cuda.synchronize();timings.append(time.perf_counter()-start);losses.append(float(loss))
        if step%4==0:print('STEP',step,'loss',float(loss),'seconds',timings[-1],flush=True)
    assert not torch.equal(before,net.head[-1].weight)
    net.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):z=net(x[:2].float(),return_fine=True)
    full=log_mean_probabilities(z,4).exp();observed,valid=supported_log_mean(z,c[:2]<4);observed=observed.exp()
    assert torch.isfinite(full).all() and torch.isfinite(observed).all()
    torch.testing.assert_close(full.sum(1),torch.ones_like(full[:,0]),atol=2e-6,rtol=0)
    torch.testing.assert_close(observed.sum(1),torch.ones_like(full[:,0]),atol=2e-6,rtol=0)
    direct=F.avg_pool2d(z.softmax(1),4);torch.testing.assert_close(full,direct,atol=2e-6,rtol=1e-5)
    np.savez_compressed(HERE/'SMOKE_PREDICTIONS.npz',p_full=full.detach().cpu().numpy(),p_observed=observed.detach().cpu().numpy(),valid=valid.cpu().numpy(),pass_id=np.array([r['pass_id'] for r in records[:2]]))
    report.update(status='PASS_ACTUAL_READ_FORWARD_LOSS_BACKWARD_PREDICTION',steps=24,batch=2,seconds_per_step_warm=np.mean(timings[4:]),step_seconds=timings,losses=losses,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),head_weight_changed=True,fine_shape=list(z.shape),formal_model_selection=False,checkpoint_written=False,p_full_vs_observed_mean_abs=float((full-observed).abs().mean()),c_free_bytes=shutil.disk_usage('C:/').free,f_free_bytes=shutil.disk_usage('F:/').free)
    (HERE/'SMOKE_RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
