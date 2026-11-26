"""Descriptive geographic audit of frozen training support; never opens new data."""
import sys, json, hashlib, time, importlib.util
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EX = HERE / 'execution'
sys.path.insert(0, str(EX / 'source'))

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    begin = time.perf_counter()
    spec = importlib.util.spec_from_file_location('frozen_pmw_features', EX / 'build_teacher_features.py')
    builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
    audit = json.loads((EX / 'teacher/FEATURE_AUDIT.json').read_text())
    with np.load(EX / 'teacher/PSEUDO.npz') as z:
        data = {k: z[k].copy() for k in z.files if k != 'uncalibrated_prob'}
    assert sha(EX / 'teacher/FEATURES.npz') == audit['feature_sha256']
    n = len(data['storm']); land = np.full((n,65,65), np.nan, np.float32)
    valid_counts = np.zeros_like(land, np.int16); raw_records = []
    inside = np.zeros(4225, bool); inside[builder.circle_cells] = True
    for i, rec in enumerate(audit['records']):
        assert rec['storm'] == data['storm'][i] and rec['pass_id'] == data['pass_id'][i]
        raw = ROOT / rec['raw']; assert sha(raw) == rec['raw_sha256']
        with builder.h5py.File(raw, 'r') as f:
            lat0 = builder.decode(f['overpass_storm_metadata/storm_latitude']).item()
            lon0 = builder.decode(f['overpass_storm_metadata/storm_longitude']).item()
            nominal = rec['nominal_AHI_epoch']; groups = []
            for group in ['S1','S2']:
                g=f['passive_microwave/'+group]; dist, ix, times = builder.match(g, lat0, lon0)
                tb=np.stack([builder.decode(g[k]).ravel()[ix] for k in sorted(g) if k.startswith('TB_')],-1)
                groups.append((dist, ix, times, tb))
            a,b=groups
            good=np.isfinite(a[3]).all(1)&np.isfinite(b[3]).all(1)&(a[0]<=8)&(b[0]<=8)&(np.abs(a[2]-b[2])<=180)&(np.abs(a[2]-nominal)<=900)&(np.abs(b[2]-nominal)<=900)
            calculated=((good.reshape(4225,64).sum(1)>=52)&inside).reshape(65,65)
            np.testing.assert_array_equal(calculated,data['feature_valid'][i])
            surface=builder.decode(f['passive_microwave/S1/surface_type']).ravel()[a[1]]
            known=good&np.isin(surface,[0,1]); count=known.reshape(4225,64).sum(1)
            num=(known&(surface==1)).reshape(4225,64).sum(1)
            fraction=np.divide(num,count,out=np.full(4225,np.nan),where=count>0)
            land[i]=fraction.reshape(65,65); valid_counts[i]=count.reshape(65,65)
            raw_records.append(dict(storm=rec['storm'],pass_id=rec['pass_id'],raw=rec['raw'],raw_sha256=rec['raw_sha256'],unknown_surface_on_valid_PMW_queries=int((good&~np.isin(surface,[0,1])).sum())))
        if (i+1)%40==0: print('SURFACE',i+1,n,round(time.perf_counter()-begin,1),flush=True)
    xx,yy=np.meshgrid(np.arange(-32,33)*16,np.arange(-32,33)*16); radius=np.hypot(xx,yy)
    summaries={}
    for support in ['D','extension']:
        summaries[support]={}
        categories={'all': np.isfinite(land), 'all_matched_centers_water':land==0, 'any_matched_center_land':land>0, 'majority_matched_centers_land':land>=.5}
        for name,category in categories.items():
            mask=data[support]&category; rows=[]
            for i in range(n):
                take=mask[i]
                if not take.any(): continue
                row=dict(storm=str(data['storm'][i]),pass_id=str(data['pass_id'][i]),cells=int(take.sum()),mean_land_fraction=float(land[i][take].mean()),mean_radius_km=float(radius[take].mean()),teacher_composition=data['prob'][i][:,take].mean(1).tolist())
                if support=='D':
                    p=data['prob'][i][:,take]; y=data['teacher_target'][i][:,take]
                    row.update(reference_composition=y.mean(1).tolist(),class_MSE=((p-y)**2).mean(1).tolist())
                rows.append(row)
            keys=['mean_land_fraction','mean_radius_km','teacher_composition'] + (['reference_composition','class_MSE'] if support=='D' else [])
            storms=sorted({r['storm'] for r in rows}); macro={}
            for key in keys:
                if storms: macro[key]=np.mean([np.mean([r[key] for r in rows if r['storm']==s],axis=0) for s in storms],axis=0).tolist()
            summaries[support][name]=dict(cells=int(mask.sum()),passes=len(rows),storms=len(storms),macro=macro,per_pass=rows)
    output=EX/'teacher/TRAINING_SURFACE.npz'
    assert not output.exists(), 'Keep the first completed audit immutable'
    np.savez_compressed(output,land_fraction=land,known_query_count=valid_counts,storm=data['storm'],pass_id=data['pass_id'])
    report=dict(status='COMPLETE_DESCRIPTIVE_TRAINING_AUDIT',field='passive_microwave/S1/surface_type',mapping={'0':'ocean_or_lake','1':'land'},unit='Mapped S1 IFOV-center land fraction among common valid PMW query associations',not_footprint_land_fraction=True,not_precipitation_retrieval=True,weights='Equal cells within retained pass, equal retained passes within storm, equal retained storms; subgroup membership differs and is explicitly counted',categories_overlap='Any-land includes majority-land; these are descriptive summaries, not disjoint hypothesis tests',fresh_confirmation_read=False,model_inputs_changed=False,source_pseudo_sha256=sha(EX/'teacher/PSEUDO.npz'),code_sha256=sha(Path(__file__)),array_sha256=sha(output),seconds=time.perf_counter()-begin,summary=summaries,source_records=raw_records,interpretation='Geographic and class composition differences alone do not identify a land-surface retrieval bias. Water includes lakes; a water IFOV center does not establish an all-water radiometric footprint.')
    (HERE/'ROOT_TRAINING_SURFACE_AUDIT.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({support:{k:{x:v[x] for x in ['cells','passes','storms','macro']} for k,v in s.items()} for support,s in summaries.items()}),flush=True)

if __name__=='__main__': main()
