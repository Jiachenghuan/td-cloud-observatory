"""Label-free22channel conversion from already-sealed IR scenes only."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
BASE=ROOT/'research/problem_research_20261029';V6=BASE/'control/research_v6_10h'
sys.path.insert(0,str(V6.parent/'research_v5_temporal'));import build_temporal as b;import build_wv_temporal as w
sys.path.insert(0,str(V6));import build_parallax_geometry as geo

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def convert_ir(d,source_receipt):
    a=d['IR_subcell_K'];cells=d['grid_circle_cells'];valid=d['IR_valid'];m3=d['band_valid'][:,[0,2,3]].all(1)
    np.testing.assert_array_equal(d['channel_order'],['B08','B10','B13','B15']);np.testing.assert_array_equal(d['time_offsets_minutes'],[-20,-10,0])
    a3=a[:,[0,2,3]];ims=np.stack([b.mosaic(a3[t],m3[t],cells)[:4,:520,:520].astype(np.float32) for t in range(3)])
    xy=b.mosaic(a3[2],m3[2],cells)[4:,:520,:520].astype(np.float32);oldtime=np.concatenate([ims.reshape(12,520,520),xy]).astype(np.float16)
    wvd=a[:,0]-a[:,1];images=np.stack([w.scalar_image(wvd[i]/20,valid[i],cells) for i in range(3)]);masks=np.stack([w.scalar_image(valid[i],valid[i],cells) for i in range(3)])
    features=np.pad(np.concatenate([oldtime[:12],images,masks,oldtime[12:14]]),((0,0),(0,8),(0,8))).astype(np.float16)
    projection=geo.projection(source_receipt);assert projection is not None
    yy,xx=np.mgrid[:520,:520];xx=(xx-259.5)*2;yy=(yy-259.5)*2;lat,lon=geo.inverse(xx,yy,*d['center_latlon']);alat,alon=geo.apparent(lat,lon,18,projection);ax,ay=geo.laea(alat,alon,*d['center_latlon']);field=np.stack([(ax-xx)/36,(ay-yy)/36]).astype(np.float32)
    x=np.concatenate([features,np.pad(field,((0,0),(0,8),(0,8))).astype(np.float16)])
    assert x.shape==(22,528,528) and np.isfinite(x).all()
    return x

def equivalence():
    old=BASE/'execution/research_v6_10h';manifest=read(old/'FINAL_MANIFEST.json');row=manifest['rows'][0];source=read(old/row['source_receipt']);raw=old/source['file']
    with np.load(raw) as z:d={k:z[k].copy() for k in z.files}
    x=convert_ir(d,source);expected=V6/'additional_banks_v1/inputs'/f"{row['pass_id']}.npz"
    with np.load(expected) as z:truth=np.concatenate([z['time'],np.pad(z['geometry'],((0,0),(0,8),(0,8))).astype(np.float16)])
    np.testing.assert_array_equal(x,truth)
    result=dict(status='BITWISE_IDENTICAL22CHANNELS_TO_OLD_VALIDATED_CONVERTER',pass_id=row['pass_id'],ir_scene_sha256=sha(raw),old_features_sha256=sha(expected),new_converter_sha256=sha(Path(__file__)),target_labels_read=False)
    (HERE/'CONFIRMATION_CONVERTER_EQUIVALENCE.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('CONVERTER_EQUIVALENCE_PASS',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--audit-only',action='store_true');args=ap.parse_args();b.core.GATE.check();equivalence()
    if args.audit_only:return
    source=HERE/'source';manifest=read(source/'FINAL_MANIFEST.json');out=HERE/'confirmation_inputs';out.mkdir(exist_ok=True);records=[]
    for row in manifest['rows']:
        pid=row['pass_id'];receipt=read(source/row['source_receipt']);raw=source/receipt['file'];assert sha(raw)==receipt['sha256'];dest=out/(pid+'.npz')
        with np.load(raw) as z:
            assert 'Yclasses' not in z and 'subcell_joint' not in z and 'grid_eligible' not in z
            d={k:z[k].copy() for k in z.files}
        if not dest.exists():b.core.GATE.check();np.savez_compressed(dest,X=convert_ir(d,receipt),pass_id=np.array(pid),storm=np.array(row['storm']))
        records.append(dict(pass_id=pid,storm=row['storm'],file=str(dest.resolve()),sha256=sha(dest),ir_scene_sha256=sha(raw)))
        print('CONFIRM_IR_ONLY',pid,flush=True)
    result=dict(status='COMPLETE_IR_ONLY_NO_NEW_REFERENCE_READ',records=records,passes=len(records),storms=len({r['storm'] for r in records}),source_manifest_sha256=sha(source/'FINAL_MANIFEST.json'),converter_equivalence_sha256=sha(HERE/'CONFIRMATION_CONVERTER_EQUIVALENCE.json'),target_labels_or_masks_read=False)
    (out/'READY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
