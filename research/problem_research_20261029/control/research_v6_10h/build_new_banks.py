"""Consume immutable acquisition batches; keep fresh external labels unopened."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import argparse,json,sys,hashlib,time,warnings
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent;BASE=HERE.parent.parent
sys.path.insert(0,str(HERE.parent/'research_v5_temporal'))
import build_temporal as b
import build_wv_temporal as w
import build_profile_targets as pt
import build_parallax_geometry as geo
SOURCE=BASE/'execution/research_v6_10h';OUT=HERE/'additional_banks_v1'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def convert(d):
 a=d['IR_subcell_K'];cells=d['grid_circle_cells'];m3=d['band_valid'][:,[0,2,3]].all(1);valid=d['IR_valid']
 assert a.shape==(3,4,3069,64);np.testing.assert_array_equal(d['channel_order'],['B08','B10','B13','B15']);np.testing.assert_array_equal(d['time_offsets_minutes'],[-20,-10,0])
 a3=a[:,[0,2,3]]
 ims=np.stack([b.mosaic(a3[t],m3[t],cells)[:4,:520,:520].astype(np.float32) for t in range(3)])
 cur=ims[2];xy=b.mosaic(a3[2],m3[2],cells)[4:,:520,:520].astype(np.float32);raw=np.concatenate([ims.reshape(12,520,520),xy]);extras=[]
 for t in range(2):
  current=np.where(cur[3]>0,cur[0]*30+235,310);past=np.where(ims[t,3]>0,ims[t,0]*30+235,310);f=b.flow(current,past);back=b.flow(past,current)
  aligned=np.stack([b.warp(c,f) for c in ims[t]]);ok=(aligned[3]>.999)&(cur[3]>.999);aligned[:3]*=ok;aligned[3]=ok
  error=np.linalg.norm(f+np.stack([b.warp(back[:,:,k],f) for k in range(2)],-1),axis=-1);confidence=np.exp(-error/4)*ok
  extras.append(np.concatenate([aligned,(cur[:3]-aligned[:3])*ok,f.transpose(2,0,1)/30*ok,confidence[None]]))
 oldmotion=np.concatenate([raw,*extras]).astype(np.float16);oldtime=raw.astype(np.float16)
 fs=[b.scene_inputs(a3[t],m3[t],cells)[0] for t in range(3)];xt=np.concatenate([*fs,fs[2]-fs[0],fs[2]-fs[1]],1)
 ex=b.unpack(np.concatenate(extras),cells);stats=np.concatenate([ex.mean(2).T,ex.std(2).T,np.quantile(ex,.1,axis=2).T,np.quantile(ex,.9,axis=2).T],1).astype(np.float32);xm=np.c_[xt,stats]
 wvd=a[:,0]-a[:,1];images=np.stack([w.scalar_image(wvd[i]/20,valid[i],cells) for i in range(3)]);masks=np.stack([w.scalar_image(valid[i],valid[i],cells) for i in range(3)])
 xx=np.concatenate([oldtime[:12],images,masks,oldtime[12:14]]);wextra=[]
 for i in range(2):
  start=14+i*10;flow=oldmotion[start+7:start+9].astype(np.float32).transpose(1,2,0)*30;past=b.warp(images[i],flow);pm=b.warp(masks[i],flow);ok=(pm>.999)&(masks[2]>.999)&(oldmotion[start+3]>.999)
  wextra.extend([past*ok,(images[2]-past)*ok,ok.astype(np.float32)])
 wextra=np.stack(wextra);mm=np.concatenate([xx,oldmotion[14:],wextra]);wf=[w.features(wvd[i],valid[i],cells) for i in range(3)];wf=np.concatenate([*wf,wf[2]-wf[0],wf[2]-wf[1]],1)
 ex=b.unpack(wextra,cells);stats=np.concatenate([ex.mean(2).T,ex.std(2).T,np.quantile(ex,.1,axis=2).T,np.quantile(ex,.9,axis=2).T],1)
 def pad(x):return np.pad(x,((0,0),(0,8),(0,8))).astype(np.float16)
 return dict(time=pad(xx),motion=pad(mm),Xtime=np.c_[xt,wf].astype(np.float32),Xmotion=np.c_[xm,wf,stats].astype(np.float32),cells=cells)

def audit_existing():
 out=OUT/'CONVERTER_EQUIVALENCE.json'
 if out.exists():return
 with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/time_dev.npz') as z:pid=str(z['pass_id'][0])
 d=w.load_merged(BASE/'execution/research_v5_short_wv/passes'/f'{pid}.npz');new=convert(d);errors={}
 with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/passes'/f'{pid}.npz') as z:
  for k,v in new.items():
   np.testing.assert_allclose(v,z[k],rtol=0,atol=0,equal_nan=True);errors[k]=0.
 out.write_text(json.dumps(dict(status='PASS_BITWISE_NUMERIC_EQUIVALENCE',pass_id=pid,errors=errors,scope='One existing complete four-band scene; identical old feature conversion before any new-data training'),indent=2),encoding='utf8')
 print('CONVERTER_EQUIVALENCE_PASS',flush=True)

def development_targets(row,inp):
 source=SOURCE/row['sealed_label_file'];assert row['allocation']=='additional_development';assert sha(source)==row['sealed_label_sha256']
 with np.load(source) as z:lab={k:z[k].copy() for k in z.files}
 for k in ['tie','pass_id','storm','xy']:np.testing.assert_array_equal(lab[k],inp[k])
 flat=((inp['xy'][:,1]//16+32)*65+inp['xy'][:,0]//16+32).astype(int);cells=inp['grid_circle_cells'];ci=np.searchsorted(cells,flat);np.testing.assert_array_equal(cells[ci],flat)
 Y=np.zeros((4,4225),np.float32);Y[:,flat]=lab['Yclasses'].T;M=np.zeros(4225,np.float32);M[flat]=1
 raw=SOURCE/row['raw_reference_file'];assert sha(raw)==row['raw_reference_sha256']
 with pt.h5py.File(raw,'r') as f:
  g=f['radar_radiometer/KuGMI'];lat=pt.decode(g['latitude']);lon=pt.decode(g['longitude']);cl=pt.decode(g['mainprecipitationType']);h=pt.decode(g['binHeight']);rate=pt.decode(g['precipTotRate']);surf=pt.decode(g['nearSurfPrecipTotRate'])
 goodgeo=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360);rx,ry=pt.laea(lat[goodgeo],lon[goodgeo],*inp['center_latlon']);_,near=cKDTree(np.c_[rx,ry]).query(pt.circle_queries,workers=1)
 joint=lab['subcell_joint']&lab['grid_eligible'][:,None];cat=cl[goodgeo][near].reshape(-1,64);n=joint.sum(1)
 yc=np.stack([np.divide(((cat==k)&joint).sum(1),n,out=np.zeros(len(n)),where=n>0) for k in [0,1,2,4]],1);np.testing.assert_allclose(yc[ci],lab['Yclasses'],rtol=0,atol=1e-12)
 values=[np.where(np.isfinite(surf)&(surf>=0)&(surf<=300),surf,np.nan)]
 for lo,hi in pt.LAYERS:
  bins=np.isfinite(h)&(h>=lo)&(h<hi);good=bins&np.isfinite(rate)&(rate>=0)&(rate<=300);n=good.sum(0);req=np.maximum(1,np.ceil(.5*bins.sum(0)))
  values.append(np.divide(np.where(good,rate,0).sum(0),n,out=np.full(n.shape,np.nan),where=n>=req))
 A=np.zeros((7,4225),np.float32);AM=np.zeros_like(A)
 for k,value in enumerate(values):
  v=value[goodgeo][near].reshape(-1,64);known=joint&np.isfinite(v);n=known.sum(1);av=np.divide(np.where(known,v,0).sum(1),n,out=np.zeros(len(n)),where=n>=52);A[k,cells]=np.log1p(av)/3;AM[k,cells]=(n>=52)&lab['grid_eligible']
 assert (AM<=M).all()
 return dict(Y=Y.reshape(4,65,65),M=M.reshape(65,65),A=A.reshape(7,65,65),AM=AM.reshape(7,65,65),Yclasses=lab['Yclasses'],**{k:inp[k] for k in ['tie','pass_id','storm','xy']})

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--receipt',default='FIRST4_READY.json');args=ap.parse_args();receipt=(SOURCE/args.receipt).resolve();assert receipt.is_relative_to(SOURCE.resolve());manifest=json.loads(receipt.read_text(encoding='utf8'))
 OUT.mkdir(exist_ok=True);(OUT/'inputs').mkdir(exist_ok=True);(OUT/'development_targets').mkdir(exist_ok=True);b.core.GATE.check();audit_existing();records=[]
 for row in manifest['rows']:
  pid=row['pass_id'];dest=OUT/'inputs'/f'{pid}.npz';record=dest.with_suffix('.json')
  if record.exists():records.append(json.loads(record.read_text(encoding='utf8')));continue
  source=SOURCE/row['input_file'];assert sha(source)==row['input_sha256']
  with np.load(source) as z:inp={k:z[k].copy() for k in z.files}
  features=convert(inp)
  sr=json.loads((SOURCE/row['source_receipt']).read_text(encoding='utf8'));projection=geo.projection(sr);assert projection is not None
  yy,xx=np.mgrid[:520,:520];xx=(xx-259.5)*2;yy=(yy-259.5)*2;lat,lon=geo.inverse(xx,yy,*inp['center_latlon']);alat,alon=geo.apparent(lat,lon,18,projection);ax,ay=geo.laea(alat,alon,*inp['center_latlon']);field=np.stack([(ax-xx)/36,(ay-yy)/36]).astype(np.float32)
  b.core.GATE.check();np.savez_compressed(dest,**features,geometry=field,**{k:inp[k] for k in ['tie','pass_id','storm','xy','center_latlon']})
  result=dict(pass_id=pid,storm=row['storm'],allocation=row['allocation'],input_file=str(dest.relative_to(OUT)),input_sha256=sha(dest),rows=len(inp['tie']),source_input_sha256=row['input_sha256'],parallax_corrected=False,geometry_included=True,source_projection=projection,labels_read=False)
  if row['allocation']=='additional_development':
   target=development_targets(row,inp);targetpath=OUT/'development_targets'/f'{pid}.npz';np.savez_compressed(targetpath,**target);result.update(target_file=str(targetpath.relative_to(OUT)),target_sha256=sha(targetpath),labels_read=True,profile_support_cells=target['AM'].sum((1,2)).tolist())
  record.write_text(json.dumps(result,indent=2),encoding='utf8');records.append(result);print('NEW_BANK_PASS',pid,row['allocation'],flush=True)
 result=dict(status='COMPLETE_BATCH',source_receipt=str(receipt),source_receipt_sha256=sha(receipt),records=records,external_labels_read=False,converter_equivalence='CONVERTER_EQUIVALENCE.json')
 (OUT/f'{receipt.stem}_COMPLETE.json').write_text(json.dumps(result,indent=2),encoding='utf8');print('NEW_BANK_BATCH_COMPLETE',len(records),flush=True)

if __name__=='__main__':main()
