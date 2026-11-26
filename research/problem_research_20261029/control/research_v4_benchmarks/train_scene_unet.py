"""Retrospective full-scene U-Net benchmark; all selection uses the old40 OOF set."""
import os
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
import sys, json, time, hashlib, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path.cwd()
BASE = ROOT / 'research/problem_research_20261029'
HERE = Path(__file__).resolve().parent
OUT = HERE / 'scene_unet_v1'
sys.path.insert(0, str(BASE / 'design/research_v3'))
import v3_core as core
torch.set_num_threads(2)
SEED = 2026110501
EPOCHS = 80
CHECKPOINTS = (20, 40, 80)
LOSS_KIND = 'bce'

def save(p, obj):
    core.save(p, obj)

def load_rows(test=False):
    p = BASE / ('execution/research_v3/independent_source_cohort_v1/sealed_reference/confirmation_bank_v1.npz' if test else 'design/research_v3/development_v1/DEVELOPMENT_40STORM_v1.npz')
    with np.load(p) as z:
        return {k: z[k].copy() for k in ('Y', 'storm', 'pass_id', 'tie', 'xy') + (() if test else ('fold',))}

def mosaic(a, valid, cells):
    valid = valid & np.isfinite(a).all(0)
    raw = np.zeros((4, 65 * 65, 64), np.float32)
    t, w, s = (a[1] - 235) / 30, (a[0] - a[1]) / 20, (a[1] - a[2]) / 5
    raw[:3, cells] = np.where(valid[None], np.stack([t, w, s]), 0)
    raw[3, cells] = valid
    image = raw.reshape(4,65,65,8,8).transpose(0,1,3,2,4).reshape(4,520,520)
    # Round-trip verifies the subpixel order and prevents accidental transpose.
    np.testing.assert_array_equal(image.reshape(4,65,8,65,8).transpose(0,1,3,2,4).reshape(4,4225,64)[:,cells], raw[:,cells])
    yy, xx = np.mgrid[:520,:520]
    coords = np.stack([(xx - 259.5)/250, (yy - 259.5)/250]).astype(np.float32)
    return np.pad(np.concatenate([image, coords]), ((0,0),(0,8),(0,8))).astype(np.float16)

def build(test=False):
    core.GATE.check()
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / ('TEST_SCENES.npz' if test else 'DEV_SCENES.npz')
    if dst.exists():
        return
    d = load_rows(test)
    if test:
        src = BASE / 'execution/research_v3/IR_subcell_statistics_v1/confirmation_bank_v1.npz'
        with np.load(src) as z:
            cells = z['grid_circle_cells'].copy()
            order = z['pass_order'].copy()
            raw = z['IR_subcell_K_all_circle'].copy()
            valid = z['subcell_IR_valid'].copy()
        sources = ((str(pid),raw[i],valid[i]) for i,pid in enumerate(order))
    else:
        with np.load(BASE/'control/sprint3h_v2/DEVELOPMENT_BANK_v1.npz') as z:
            cells = z['grid_circle_cells'].copy()
        ready = json.loads((BASE/'control/research_v3/microtexture_v1/READY.json').read_text())
        def source_iter():
            for r in ready['source_files']:
                with np.load(ROOT/r['file']) as z:
                    yield r['pass_id'],z['IR_subcell_K_all_circle'].copy(),z['subcell_IR_valid'].copy()
        sources = source_iter()
    images=[]; targets=[]; masks=[]; passes=[]; storms=[]; folds=[]; row_scene=np.full(len(d['Y']),-1,np.int64)
    rc = ((d['xy'][:,1]//16+32)*65 + d['xy'][:,0]//16+32).astype(np.int64)
    assert np.isin(rc,cells).all()
    for pid,a,v in sources:
        ix=np.flatnonzero(d['pass_id']==pid)
        assert len(ix)>0 and len(set(d['storm'][ix]))==1
        images.append(mosaic(a,v,cells))
        y=np.zeros(4225,np.float32); m=np.zeros(4225,np.float32)
        y[rc[ix]]=d['Y'][ix];m[rc[ix]]=1
        np.testing.assert_allclose(y[rc[ix]],d['Y'][ix],atol=3e-8,rtol=0)
        assert m.sum()==len(ix)
        row_scene[ix]=len(passes);targets.append(y.reshape(65,65));masks.append(m.reshape(65,65))
        passes.append(pid);storms.append(str(d['storm'][ix[0]]));folds.append(-1 if test else int(d['fold'][ix[0]]))
    assert (row_scene>=0).all()
    # No radar mask or label is contained in X; M is solely used by the loss/evaluator.
    np.savez_compressed(dst, X=np.stack(images),Y=np.stack(targets),M=np.stack(masks),pass_id=np.array(passes),storm=np.array(storms),fold=np.array(folds),row_scene=row_scene,row_cell=rc)
    save(OUT/('TEST_INPUT_AUDIT.json' if test else 'DEV_INPUT_AUDIT.json'),dict(scenes=len(images),rows=len(rc),X_shape=list(np.stack(images).shape),channels=['(T13-235)/30','(T08-T13)/20','(T13-T15)/5','joint IR-valid mask','x coordinate /500km','y coordinate /500km'],mosaic_round_trip='PASS',label_scatter='PASS',radar_mask_as_input=False,source='existing calibrated 2km subcells; 520x520 image padded only on bottom/right to528'))

class Block(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(ci,co,3,padding=1,bias=False),nn.GroupNorm(4,co),nn.ReLU(),nn.Conv2d(co,co,3,padding=1,bias=False),nn.GroupNorm(4,co),nn.ReLU())
    def forward(self,x): return self.net(x)

class UNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        channels=[width*2**i for i in range(5)]
        self.down=nn.ModuleList([Block(6 if i==0 else channels[i-1],c) for i,c in enumerate(channels)])
        self.up=nn.ModuleList([Block(channels[i]+channels[i-1],channels[i-1]) for i in range(4,0,-1)])
        self.head=nn.Conv2d(width,1,1)
    def forward(self,x):
        skips=[]
        for i,block in enumerate(self.down):
            x=block(x if i==0 else F.max_pool2d(x,2));skips.append(x)
        for block,skip in zip(self.up,reversed(skips[:-1])):
            x=block(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        # Coarse supervision: mean fine-grid probability inside the 16km cell.
        return F.avg_pool2d(torch.sigmoid(self.head(x).float())[:,:,:520,:520],8)[:,0]

def batch(s,ids,augment=False,rng=None):
    x=torch.as_tensor(s['X'][ids].astype(np.float32),device='cuda')
    y=torch.as_tensor(s['Y'][ids],device='cuda');m=torch.as_tensor(s['M'][ids],device='cuda')
    if augment:
        # Rotate the 520x520 domain BEFORE bottom/right padding. Labels rotate as65x65.
        k=int(rng.integers(4));flip=bool(rng.integers(2))
        xx=torch.rot90(x[:,:,:520,:520],k,(-2,-1));y=torch.rot90(y,k,(-2,-1));m=torch.rot90(m,k,(-2,-1))
        if flip: xx=xx.flip(-1);y=y.flip(-1);m=m.flip(-1)
        x=F.pad(xx,(0,8,0,8))
    return x,y,m

def predict(model,s,ids,batch_size=2):
    model.eval();out=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for start in range(0,len(ids),batch_size):
            # Inference accepts X alone; targets and reference masks are not read.
            x=torch.as_tensor(s['X'][ids[start:start+batch_size]].astype(np.float32),device='cuda')
            out.append(model(x).cpu().numpy())
    return np.concatenate(out)

def row_predictions(s,scene_ids,pred,nrows):
    full=np.full((len(s['X']),4225),np.nan,np.float32);full[scene_ids]=pred.reshape(len(scene_ids),4225)
    out=full[s['row_scene'],s['row_cell']];assert len(out)==nrows
    return out

def train_one(s,tr,width,epochs,seed,callback):
    rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=UNet(width).cuda()
    pass_counts={st:sum(s['storm'][tr]==st) for st in set(s['storm'][tr])}
    weights=np.array([1/pass_counts[st] for st in s['storm'][tr]],np.float32)
    weights/=weights.mean();weight_map=dict(zip(tr,weights))
    prior=sum(float((s['Y'][i]*s['M'][i]).sum()/s['M'][i].sum())*w for i,w in zip(tr,weights))/weights.sum()
    nn.init.constant_(model.head.bias,float(np.log(prior/(1-prior))))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=.00005)
    t=time.monotonic();bs=2
    for epoch in range(1,epochs+1):
        model.train();loss_sum=0.
        for start in range(0,len(tr),bs):
            if start==0: order=rng.permutation(tr)
            ids=order[start:start+bs];x,y,m=batch(s,ids,True,rng)
            w=torch.tensor([weight_map[i] for i in ids],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16): p=model(x)
            bce=(F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y,reduction='none')*m).sum((1,2))/m.sum((1,2))
            if LOSS_KIND == 'fss':
                # Known-support normalization: absent reference pixels are never treated as zero rain.
                count=F.avg_pool2d(m[:,None],3,1,1)[:,0]
                smooth_p=F.avg_pool2d((p*m)[:,None],3,1,1)[:,0]/count.clamp_min(1e-6)
                smooth_y=F.avg_pool2d((y*m)[:,None],3,1,1)[:,0]/count.clamp_min(1e-6)
                numerator=((smooth_p-smooth_y).square()*m).sum((1,2))
                denominator=((smooth_p.square()+smooth_y.square())*m).sum((1,2))
                per_scene=numerator/(denominator+1e-6)+.1*bce
            else: per_scene=bce
            loss=(per_scene*w).mean()
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();loss_sum+=float(loss.detach())
        scheduler.step()
        if epoch in CHECKPOINTS or epoch==epochs:
            core.GATE.check();callback(model,epoch)
            print(json.dumps(dict(width=width,epoch=epoch,train_scenes=len(tr),loss=loss_sum/((len(tr)+bs-1)//bs),elapsed=round(time.monotonic()-t,1))),flush=True)
        elif epoch%5==0: print(json.dumps(dict(width=width,epoch=epoch,elapsed=round(time.monotonic()-t,1))),flush=True)
    return model

def train_cv(width):
    build(False);s=dict(np.load(OUT/'DEV_SCENES.npz'));d=load_rows(False)
    prefix='UNET_FSS' if LOSS_KIND=='fss' else 'UNET'
    suffix=f'FSS_w{width}' if LOSS_KIND=='fss' else f'w{width}'
    scores={f'{prefix}_w{width}_e{ep}':np.full(len(d['Y']),np.nan,np.float32) for ep in CHECKPOINTS}
    t=time.monotonic()
    for fold in range(5):
        tr=np.flatnonzero(s['fold']!=fold);va=np.flatnonzero(s['fold']==fold)
        def cb(model,epoch):
            name=f'{prefix}_w{width}_e{epoch}';pred=row_predictions(s,va,predict(model,s,va),len(d['Y']));take=d['fold']==fold
            assert np.isfinite(pred[take]).all();scores[name][take]=pred[take]
            torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},width=width,epoch=epoch,fold=fold),OUT/f'{name}_fold{fold}.pt')
        model=train_one(s,tr,width,EPOCHS,SEED+fold,cb);del model;torch.cuda.empty_cache()
    results=[]
    for name,p in scores.items():
        assert np.isfinite(p).all();results.append(dict(name=name,**core.metrics(d,p)))
    np.savez_compressed(OUT/f'OOF_{suffix}.npz',**scores,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    save(OUT/f'RESULT_{suffix}.json',dict(status='COMPLETE',results=results,loss=LOSS_KIND,actual_fits=5,wall_seconds=time.monotonic()-t,parameters=sum(p.numel() for p in UNet(width).parameters()),GPU_peak_bytes=torch.cuda.max_memory_allocated()))

def final():
    global LOSS_KIND
    results=[]
    for p in OUT.glob('RESULT_*.json'): results.extend(json.loads(p.read_text())['results'])
    assert len(results)>=3
    selected={metric: min(results,key=lambda r:r[metric] if metric=='Brier' else -r[metric])['name'] for metric in ('precision20','Brier')}
    selection=dict(selected=selected,protocol='old40 OOF only; exposed40 evaluation is retrospective, not independent confirmation',candidates=[{k:r[k] for k in ('name','precision20','Brier')} for r in results])
    assert not (OUT/'SELECTION.json').exists();save(OUT/'SELECTION.json',selection)
    # Test labels are loaded only after the selection has been written.
    build(True);s=dict(np.load(OUT/'DEV_SCENES.npz'));ts=dict(np.load(OUT/'TEST_SCENES.npz'));d=load_rows(True)
    preds={};results=[]
    for name in sorted(set(selected.values())):
        LOSS_KIND='fss' if '_FSS_' in name else 'bce'
        width=int(name.split('_w')[1].split('_')[0]);epochs=int(name.split('_e')[1])
        model=train_one(s,np.arange(len(s['X'])),width,epochs,SEED,lambda model,ep:None)
        torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},width=width,epoch=epochs),OUT/f'{name}_FINAL.pt')
        pred=row_predictions(ts,np.arange(len(ts['X'])),predict(model,ts,np.arange(len(ts['X']))),len(d['Y']))
        assert np.isfinite(pred).all();preds[name]=pred;results.append(dict(name=name,**core.metrics(d,pred)))
        del model;torch.cuda.empty_cache()
    np.savez_compressed(OUT/'TEST_PREDICTIONS.npz',**preds,storm=d['storm'],pass_id=d['pass_id'],tie=d['tie'])
    save(OUT/'TEST_RESULT.json',dict(status='COMPLETE',selected=selected,results=results,selection_file_sha256=hashlib.sha256((OUT/'SELECTION.json').read_bytes()).hexdigest(),test_status='previously exposed40, retrospective benchmark',actual_final_fits=len(preds)))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['build','cv','final']);ap.add_argument('--width',type=int,default=16);ap.add_argument('--loss',choices=['bce','fss'],default='bce');args=ap.parse_args()
    LOSS_KIND=args.loss
    core.GATE.check();OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'PLAN.json').exists():
        save(OUT/'PLAN.json',dict(architecture='U-Net four encoder downsamplings + symmetric decoder, GroupNorm/ReLU, bilinear upsampling',input='3 spectral channels + IR mask + xy, full2km520x520 domain',target='average sigmoid output per8x8 fine pixels; softclass2 fraction on16km cells',supervision='eligible radar cells only, radar mask excluded from model input',widths=[16,32],epochs=EPOCHS,checkpoints=CHECKPOINTS,loss='masked softBCE; equal storms, passes, cells',optimizer='AdamW lr.001 wd.0001 cosine80epochs to.00005, batch2',augmentation='D4 of entire image including coordinates and target mask, before padding',selection='separate OOF precision20 and OOF MSE winners; fixed old40 folds',test_status='already exposed40 retrospective only',seed=SEED,not_exact_paper_reproduction=True))
    if LOSS_KIND=='fss' and not (OUT/'FSS_EXTENSION_PLAN.json').exists():
        save(OUT/'FSS_EXTENSION_PLAN.json',dict(reason='Lagerquist et al2021 uses FSS training; include spatial objective rather than only generic BCE U-Net',doi='10.1175/MWR-D-21-0096.1',widths=[16],epochs=80,checkpoints=CHECKPOINTS,loss='per-scene 1-FSS at3x3 coarse cells plus0.1 softBCE',mask_rule='local averages normalized by known reference count; loss only at known central cells',adaptation='single-frame3bands;16km soft targets;masked48km neighborhood;GN;BCE stability term; not an exact reproduction',selection='same old40 OOF only, before retrospective test evaluation'))
    if args.mode=='build':build(False)
    elif args.mode=='cv':train_cv(args.width)
    else:final()
