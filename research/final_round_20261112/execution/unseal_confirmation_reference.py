"""Run only after coordinator's explicit hash-bound one-time unseal receipt."""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np
from scipy.spatial import cKDTree
from build_exposed_bank import HERE,h5py,decode,circle_queries,circle_cells,laea,guard

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--authorization',required=True);args=ap.parse_args();guard();auth_path=Path(args.authorization);auth=read(auth_path)
    assert auth['authorized'] is True and auth['predictions_lock_sha256']==sha(HERE/'CONFIRMATION_PREDICTIONS_LOCK.json')
    assert auth['source_manifest_sha256']==sha(HERE/'source/FINAL_MANIFEST.json')
    assert auth['protocol_sha256']==sha(HERE.parent/'design/EXPERIMENT_PROTOCOL.json')
    source=HERE/'source';manifest=read(source/'FINAL_MANIFEST.json');out=HERE/'confirmation_reference';out.mkdir(exist_ok=True)
    if (out/'READY.json').exists():assert read(out/'READY.json')['authorization_sha256']==sha(auth_path);print('REFERENCE_ALREADY_READY');return
    rows={k:[] for k in ['Yclasses','storm','pass_id','tie','xy','query_classes','native_id']};audit=[]
    for record in manifest['rows']:
        pid=record['pass_id'];label=source/record['sealed_label_file'];raw=source/record['raw_reference_file']
        assert sha(label)==record['sealed_label_sha256'] and sha(raw)==record['raw_reference_sha256']
        with np.load(label) as z:
            d={k:z[k].copy() for k in ['Yclasses','storm','pass_id','tie','xy','grid_eligible','subcell_joint','center_latlon']}
        with h5py.File(raw,'r') as f:
            g=f['radar_radiometer/KuGMI'];lat,lon,cl=[decode(g[k]) for k in ['latitude','longitude','mainprecipitationType']]
        good=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=360);rx,ry=laea(lat[good],lon[good],*d['center_latlon']);_,near=cKDTree(np.c_[rx,ry]).query(circle_queries,workers=1)
        cat=cl[good][near].reshape(-1,64);joint=d['subcell_joint']&d['grid_eligible'][:,None];classes=np.full(cat.shape,255,np.uint8)
        for k,j in enumerate([0,1,2,4]):classes[joint&(cat==j)]=k
        classes=classes[d['grid_eligible']];native=near.reshape(-1,64)[d['grid_eligible']].astype(np.int32);native[classes>=4]=-1
        cells=((d['xy'][:,1]//16+32)*65+d['xy'][:,0]//16+32).astype(int);np.testing.assert_array_equal(cells,circle_cells[d['grid_eligible']]);assert (d['pass_id']==pid).all() and (d['storm']==record['storm']).all()
        count=(classes<4).sum(1);y=np.stack([(classes==k).sum(1)/count for k in range(4)],1);np.testing.assert_allclose(y,d['Yclasses'],atol=1e-12,rtol=0)
        known=classes<4;ids,inv=np.unique(native[known],return_inverse=True);lo=np.full(len(ids),255,np.uint8);hi=np.zeros_like(lo);np.minimum.at(lo,inv,classes[known]);np.maximum.at(hi,inv,classes[known]);np.testing.assert_array_equal(lo,hi)
        for k in ['Yclasses','storm','pass_id','tie','xy']:rows[k].append(d[k])
        rows['query_classes'].append(classes);rows['native_id'].append(native)
        audit.append(dict(pass_id=pid,storm=record['storm'],rows=len(cells),native_footprints=len(ids),label_sha256=sha(label),raw_reference_sha256=sha(raw),support_and_fractions_identical=True,same_native_id_one_class=True))
    arrays={k:np.concatenate(v) for k,v in rows.items()};assert len(np.unique(arrays['tie']))==len(arrays['tie']);np.savez_compressed(out/'REFERENCE.npz',**arrays,class_order=np.array([0,1,2,4]))
    receipt=dict(status='COMPLETE_AUTHORIZED_ONE_TIME_REFERENCE_UNSEAL',authorization_sha256=sha(auth_path),predictions_lock_sha256=sha(HERE/'CONFIRMATION_PREDICTIONS_LOCK.json'),reference_sha256=sha(out/'REFERENCE.npz'),records=audit,rows=len(arrays['tie']),storms=len(np.unique(arrays['storm'])),passes=len(audit),new_reference_labels_read=True,unseal_unix_time=time.time())
    (out/'READY.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print('AUTHORIZED_REFERENCE_READY',receipt['storms'],receipt['passes'],receipt['rows'],flush=True)

if __name__=='__main__':main()
