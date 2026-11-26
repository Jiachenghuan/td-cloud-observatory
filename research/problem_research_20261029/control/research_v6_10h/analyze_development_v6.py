"""Complete exploratory evidence, including failed controls and common epochs."""
from pathlib import Path
import json,datetime,numpy as np
import train_multiscale as b
from organization_diagnostics import evaluate
HERE=Path(__file__).resolve().parent;FAMILIES=['multiscale_v1','profile_v1','gprof_v1','measure_v1','parallax_v1','subtypes_v1','native_v1','radial_v1'];rng=np.random.default_rng(2026110626)

def paired(a,c,key):
 aa={v['storm']:v[key] for v in a if key in v};cc={v['storm']:v[key] for v in c if key in v};storms=sorted(aa.keys()&cc.keys());av=np.array([aa[s] for s in storms]);cv=np.array([cc[s] for s in storms]);delta=av-cv;ix=rng.integers(0,len(storms),(20000,len(storms)))
 return dict(storms=len(storms),candidate=float(av.mean()),baseline=float(cv.mean()),difference=float(delta.mean()),relative_reduction=float(1-av.mean()/cv.mean()),paired_storm_CI95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())

def main():
 d0=b.old.rows(False);lookup={str(t):i for i,t in enumerate(d0['tie'])};models={}
 for family in FAMILIES:
  for path in sorted((HERE/family).glob('*/RESULT.json')):
   result=json.loads(path.read_text());folder=path.parent;fp=folder/'OOF.npz'
   if not fp.exists():continue
   with np.load(fp) as z:
    ix=np.array([lookup[str(t)] for t in z['tie']]);d={k:v[ix] for k,v in d0.items()};ev={}
    for ep in [40,80,160]:
     p=z[str(ep)];assert np.isfinite(p).all();np.testing.assert_allclose(p.sum(1),1,atol=2e-6);ev[str(ep)]=dict(composition=b.old.metrics(d,p),organization=evaluate(d,p))
   models[folder.name]=dict(family=family,selected_epoch=result['selected_epoch'],parameters=result['parameters'],evaluations=ev)
 tests=[('spectral_extra_band','wv_time_aux7_L1_ce_shuffle0_w64_s2026110601','wv_time_spectral_duplicate_aux7_L1_ce_shuffle0_w64_s2026110601'),('temporal_information','wv_time_aux7_L1_ce_shuffle0_w64_s2026110601','wv_time_current_repeat_aux7_L1_ce_shuffle0_w64_s2026110601'),('global_vs_equal_capacity_local','wv_time_ce_C1_H0_w64_s2026110601','wv_time_ce_C0_H0_w144_s2026110601'),('joint_subpixel_vs_marginal','wv_time_direct_marginal0_ce_s2026110601','wv_time_direct_marginal1_ce_s2026110601'),('vertical_vs_repeated_surface','wv_time_aux7_L1_ce_shuffle0_w64_s2026110601','wv_time_aux7_L1_ce_shuffle0_w64_s2026110601_surface_repeat'),('vertical_vs_location_null','wv_time_aux7_L1_ce_shuffle0_w64_s2026110601','wv_time_aux7_L1_ce_shuffle2_w64_s2026110601'),('native_vs_spatial_null','measure_native1_profile0_shuffle0_s2026110601','measure_native1_profile0_shuffle1_s2026110601'),('geometry_learned_vs_none','measure_native0_profile0_shuffle0_s2026110601_alignlearned','measure_native0_profile0_shuffle0_s2026110601_alignnone'),('joint_geometry_native_vs_none','measure_native1_profile0_shuffle0_s2026110601_alignlearned','measure_native0_profile0_shuffle0_s2026110601_alignnone')]
 comparisons=[]
 for label,a,c in tests:
  if a not in models or c not in models:continue
  for setting in ['selected_G',80,160]:
   ae=models[a]['selected_epoch'] if setting=='selected_G' else setting;ce=models[c]['selected_epoch'] if setting=='selected_G' else setting;aa=models[a]['evaluations'][str(ae)];cc=models[c]['evaluations'][str(ce)];metrics={}
   for group,key in [('composition','radial_G'),('composition','cell_MSE'),('organization','radial_shape_MAE'),('organization','inner_outer_G'),('organization','rain_conditional_MSE')]:metrics[key]=paired(aa[group]['perstorm'],cc[group]['perstorm'],key)
   comparisons.append(dict(comparison=label,candidate=a,baseline=c,checkpoint_setting=setting,candidate_epoch=ae,baseline_epoch=ce,metrics=metrics))
 seeds=[];agg={}
 for seed in [2026110601,2026110611,2026110621]:
  a=models[f'wv_time_aux7_L1_ce_shuffle0_w64_s{seed}'];c=models[f'wv_time_ce_C1_H0_w64_s{seed}'];aa=a['evaluations'][str(a['selected_epoch'])]['composition']['perstorm'];cc=c['evaluations'][str(c['selected_epoch'])]['composition']['perstorm'];seeds.append(dict(seed=seed,G=paired(aa,cc,'radial_G'),MSE=paired(aa,cc,'cell_MSE')))
  for role,rows in [('candidate',aa),('baseline',cc)]:
   for row in rows:agg.setdefault((role,row['storm']),[]).append(row)
 aggregated={role:[dict(storm=s,**{k:float(np.mean([v[k] for v in values])) for k in ['radial_G','cell_MSE']}) for (r,s),values in agg.items() if r==role] for role in ['candidate','baseline']}
 seed_average={k:paired(aggregated['candidate'],aggregated['baseline'],k) for k in ['radial_G','cell_MSE']}
 table=[]
 for name,v in models.items():
  selected=v['evaluations'][str(v['selected_epoch'])];table.append(dict(model=name,family=v['family'],epoch=v['selected_epoch'],parameters=v['parameters'],**selected['composition']['macro'],organization=selected['organization']['macro']))
 table.sort(key=lambda x:x['radial_G']);b.save(HERE/'DEVELOPMENT_COMPLETE_ANALYSIS.json',dict(status='COMPLETE_CURRENT_EXPLORATORY_RESULTS',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed_models=len(models),completed_fold_fits=len(models)*5,table=table,comparisons=comparisons,auxiliary_three_seeds=seeds,auxiliary_seed_average=seed_average,models=models,inference='All original40developmentstorms participated in repeated research selection. Confidence intervals describe paired stability; not confirmatory discoveries and not corrected for broad search.',fresh_external_labels_read=False));print(json.dumps(dict(models=len(models),top=table[:3],auxiliary_seed_average=seed_average)),flush=True)

if __name__=='__main__':main()
