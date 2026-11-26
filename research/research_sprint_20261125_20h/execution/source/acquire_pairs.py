from pathlib import Path
from datetime import datetime,timezone,timedelta
from types import SimpleNamespace
import sys,json,re,hashlib,struct,urllib.parse,xml.etree.ElementTree as ET,traceback,subprocess,time
from concurrent.futures import ThreadPoolExecutor
import runtime_v6 as rt
from runtime_v6 import np,h5py,decode
from catalog_and_metadata import catalog,probe,NS
from window_prefix_download_v8 import download
from original_band import band
from reader import lonlat_native
from c_grid import circle_queries,circle_cells,inverse,laea,flatx,flaty
from scipy.spatial import cKDTree
PLAN_PATH=rt.HERE/rt.os.environ.get('V6_SOURCE_PLAN','PLAN.json');PLAN=rt.read(PLAN_PATH);BANDS=[8,10,13,15];OFFSETS=[-20,-10,0]
STAGE=PLAN.get('stage','phase1');MAX_FULL_STORMS=PLAN.get('maximum_total_full_DPR_admissions',20);ROLE_CAPS=PLAN.get('role_caps',dict(additional_development=12,sealed_external_test=8))
if PLAN.get('acquisition_cutoff_UTC'):rt.DEADLINE=datetime.fromisoformat(PLAN['acquisition_cutoff_UTC']).timestamp()

def admissions():
 p=rt.HERE/'DPR_STORM_ADMISSIONS.json'
 if p.exists():
  existing=rt.read(p)
  if existing['maximum_full_DPR_storms']<MAX_FULL_STORMS:
   assert STAGE=='extension_external' and (rt.HERE/'PHASE1_DPR_ADMISSIONS.json').exists()
   existing.update(maximum_full_DPR_storms=MAX_FULL_STORMS,role_caps=ROLE_CAPS,extension_plan_sha256=rt.sha(PLAN_PATH));rt.save(p.name,existing)
  return existing
 roles={s['ATCF_ID']:s['allocation'] for s in PLAN['candidates']};rows={}
 for role in ['additional_development','sealed_external_test']:
  for raw in (rt.HERE/role/'raw_GMI').glob('*.nc'):
   match=re.search(r'WP\d{6}',raw.name);assert match;sid=match[0];assert roles[sid]==role;rows[sid]=dict(storm=sid,allocation=role,admission_basis='Recovered completed source already acquired under frozen allocation')
 result=dict(status='FROZEN_SOURCE_ADMISSIONS_BEFORE_LABEL_BASED_REPLACEMENT',maximum_full_DPR_storms=MAX_FULL_STORMS,role_caps=ROLE_CAPS,storms=rows)
 rt.save(p.name,result);return result

def admit(storm,obj):
 a=admissions();sid=storm['ATCF_ID'];role=storm['allocation']
 if sid not in a['storms']:
  assert len(a['storms'])<MAX_FULL_STORMS and sum(r['allocation']==role for r in a['storms'].values())<a['role_caps'][role],'Full DPR storm admission cap reached'
  a['storms'][sid]=dict(storm=sid,allocation=role,candidate_rank=storm['v6_candidate_rank'],first_reference_key=obj['key'],UTC=datetime.now(timezone.utc).isoformat(),admission_basis='Metadata and exact IR sources/quality passed; admitted before full DPR download and classification pairing. Failed reference QC still consumes this slot.')
  rt.save('DPR_STORM_ADMISSIONS.json',a)
 return a

def inventory_dependencies():
 p=rt.HERE/'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json'
 if p.exists():return rt.read(p)
 paths=subprocess.run(['rg','--files','research','-g','*.nc','-g','*.bz2'],capture_output=True,text=True,encoding='utf8',check=True).stdout.splitlines();orbits=set();hsd=set()
 for path in paths:
  m=re.search(r'_GMI_GPM_(\d+)_',path)
  if m:orbits.add(int(m[1]))
  name=Path(path).name
  if name.startswith('HS_H') and '.DAT.bz2' in name:hsd.add(name.split('.bz2')[0]+'.bz2')
 roots=[rt.BASE/'execution'/n/'objects' for n in ['research_v5_temporal','research_v5_short_temporal','research_v5_short_wv']]
 roots += list((rt.BASE/'execution').glob('*/independent_source_cohort_v1/objects'))
 roots.append(rt.BASE/'execution/research_v6_10h/objects')
 for directory in roots:
  for f in directory.glob('*.json'):
   d=rt.read(f);key=d.get('key',d.get('object',{}).get('key',''))
   if key.split('/')[-1].startswith('HS_H'):hsd.add(key.split('/')[-1])
 data=dict(status='CONSERVATIVE_PRIOR_SOURCE_DEPENDENCY_INDEX',GPM_orbits=sorted(orbits),HSD_object_basenames=sorted(hsd),method='NC filenames and archived HSD object receipts only; no prior label payloads. Any shared orbit or HSD object excludes external admission, even if physical footprints might not overlap.');rt.save(p.name,data);return data

def frame_plan(storm,obj,m,offset,projection):
 pid=Path(obj['key']).stem;p=rt.HERE/'plans'/f'{pid}_{offset}.json'
 if p.exists():return rt.read(p)
 dt=datetime.fromtimestamp(600*int((m['overpass_epoch']+300)//600),timezone.utc)+timedelta(minutes=offset)
 bucket='noaa-himawari9' if dt>=datetime(2022,12,13,5,tzinfo=timezone.utc) else 'noaa-himawari8';prefix=dt.strftime('AHI-L1b-FLDK/%Y/%m/%d/%H%M/');url='https://'+bucket+'.s3.amazonaws.com/?'+urllib.parse.urlencode({'list-type':2,'prefix':prefix,'max-keys':1000})
 body,status,head=rt.request(url,1000000);assert status==200;tree=ET.fromstring(body);assert tree.findtext('s:IsTruncated',namespaces=NS)=='false'
 lat,lon=inverse(circle_queries[:,0],circle_queries[:,1],*m['center_overpass_latlon']);rows,cols,visible=lonlat_native(lon,lat,projection);assert visible.all();needed=list(range(int(np.floor(rows.min())//550)+1,int((np.floor(rows.max())+1)//550)+2));objects=[]
 for item in tree.findall('s:Contents',NS):
  key=item.findtext('s:Key',namespaces=NS)
  if any('_B%02d_FLDK_R20_'%b in key for b in BANDS) and ('_S0101.' in key or any('_S%02d10.'%n in key for n in needed)):objects.append(dict(key=key,size_bytes=int(item.findtext('s:Size',namespaces=NS)),ETag=item.findtext('s:ETag',namespaces=NS),window_center_latlon=m['center_overpass_latlon']))
 chosen=[];complete=True
 for b in BANDS:
  group=[o for o in objects if '_B%02d_'%b in o['key']];whole=[o for o in group if '_S0101.' in o['key']]
  use=whole if len(whole)==1 else [o for o in group if any('_S%02d10.'%n in o['key'] for n in needed)]
  if len(use)!=(1 if len(whole)==1 else len(needed)):complete=False
  chosen.extend(use)
 result=dict(pass_id=pid,storm=storm['ATCF_ID'],allocation=storm['allocation'],offset_minutes=offset,nominal_UTC=dt.isoformat(),needed_segments=needed,objects=chosen,exact_fourband_available=complete,listing_URL=url,listing_sha256=hashlib.sha256(body).hexdigest())
 rt.gate.check();p.parent.mkdir(exist_ok=True);p.with_suffix('.xml').write_bytes(body);rt.save(str(p.relative_to(rt.HERE)),result);return result

def fetch_object(o,storm):
 r=download(rt,o,'raw_HSD','HSD',storm);rt.cleanup_object(r);return r

def source_arrays(storm,obj,m,plans):
 pid=Path(obj['key']).stem;file=rt.HERE/'input_scenes'/(pid+'.npz');receipt=file.with_suffix('.json')
 if file.exists() and receipt.exists():
  r=rt.read(receipt);assert rt.sha(file)==r['sha256']
  with np.load(file,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files},r
 lat,lon=inverse(circle_queries[:,0],circle_queries[:,1],*m['center_overpass_latlon']);worker=SimpleNamespace(check=rt.check,lat0=m['center_overpass_latlon'][0],lon0=m['center_overpass_latlon'][1]);values=[];masks=[];clocks=[];audits=[]
 for plan in plans:
  with ThreadPoolExecutor(max_workers=2) as pool:objects=list(pool.map(lambda o:fetch_object(o,storm['ATCF_ID']),plan['objects']))
  vv=[];mm=[];tt=[];qa=[]
  for b in BANDS:
   v,mask,t,a=band(worker,objects,b,lat,lon);vv.append(v.reshape(3069,64));mm.append(mask.reshape(3069,64));tt.append(t.reshape(3069,64));qa.append(a)
   expected_timeline=int(plan['nominal_UTC'][11:13]+plan['nominal_UTC'][14:16]);assert all(h['timeline']==expected_timeline for h in a['headers'])
  assert all(a['projection']==qa[0]['projection'] for a in qa);values.append(np.stack(vv));masks.append(np.stack(mm));clocks.append(np.stack(tt));audits.append(dict(offset_minutes=plan['offset_minutes'],nominal_UTC=plan['nominal_UTC'],objects=objects,bands=qa))
 x=np.stack(values);bm=np.stack(masks);t=np.stack(clocks);joint=bm.all(1);assert np.all(joint.mean((1,2))>=.95),'Fixed95pct IR quality gate';assert np.isfinite(t).all() and np.all(np.diff(t,axis=0)>0),'Strict historical UTC order';x=np.where(joint[:,None],x,np.nan).astype(np.float32)
 d=dict(IR_subcell_K=x,IR_valid=joint,band_valid=bm,pixel_observation_epoch=t,time_offsets_minutes=np.array(OFFSETS),channel_order=np.array(['B08','B10','B13','B15']),grid_circle_cells=circle_cells,center_latlon=np.array(m['center_overpass_latlon']))
 rt.check();file.parent.mkdir(exist_ok=True)
 rt.save_npz(file,d)
 result=dict(status='IR_INPUT_SEALED_BEFORE_LABEL_ACCESS',pass_id=pid,storm=storm['ATCF_ID'],allocation=storm['allocation'],file=str(file.relative_to(rt.HERE)),sha256=rt.sha(file),shape=list(x.shape),IR_valid_fraction=joint.mean((1,2)).tolist(),all_histories_strictly_past=True,label_datasets_read=False,observations=audits)
 rt.save(str(receipt.relative_to(rt.HERE)),result);return d,result

def attach_and_seal(storm,obj,m,scene,source):
 pid=Path(obj['key']).stem;role=storm['allocation'];admit(storm,obj);raw=download(rt,obj,role+'/raw_GMI','GMI',storm['ATCF_ID']);rt.cleanup_object(raw)
 path=Path(raw['path']);assert rt.sha(path)==raw['sha256'];orbit=int(re.search(r'_GMI_GPM_(\d+)_',obj['key'])[1])
 with h5py.File(path,'r') as f:
  native=f['overpass_metadata'].attrs['automated_tropical_cyclone_forecasting_system_storm_identifier'];native=native.decode() if isinstance(native,bytes) else str(native);assert native.upper()==storm['ATCF_ID'];assert int(decode(f['overpass_metadata/granule_number']).ravel()[0])==orbit
  assert abs(float(decode(f['overpass_metadata/time']).ravel()[0])-m['overpass_epoch'])<1e-3
  rr=f['radar_radiometer/KuGMI'];cl=decode(rr['mainprecipitationType']);rlat=decode(rr['latitude']);rlon=decode(rr['longitude']);scantime=decode(rr['ScanTime'])
 rg=np.isfinite(rlat)&np.isfinite(rlon)&(abs(rlat)<=90)&(abs(rlon)<=360);assert rg.any();rx,ry=laea(rlat[rg],rlon[rg],*m['center_overpass_latlon']);dist,nearest=cKDTree(np.c_[rx,ry]).query(circle_queries,workers=1);native_time=np.broadcast_to(scantime[:,None],cl.shape)[rg];native_cl=cl[rg];known=np.isin(native_cl[nearest],[0,1,2,4]);geo=dist<=4;delta=scene['pixel_observation_epoch'][2].reshape(4,-1)-native_time[nearest];tv=np.all(np.isfinite(delta)&(abs(delta)<=900),axis=0);ir=scene['IR_valid'][2].ravel();joint=ir&geo&known&tv
 counts=joint.reshape(3069,64).sum(1);ircount=ir.reshape(3069,64).sum(1);geoknown=(geo&known).reshape(3069,64).sum(1);eligible=(counts>=52)&(ircount>=52);N=int(eligible.sum());den=int((geoknown>=52).sum());ratio=N/den if den else 0
 if N<100 or ratio<.8:raise ValueError('Fixed reference-support quality gate not met')
 labels=np.stack([((joint&(native_cl[nearest]==c)).reshape(3069,64).sum(1)/np.maximum(counts,1))[eligible] for c in [0,1,2,4]],axis=1);np.testing.assert_allclose(labels.sum(1),1,atol=1e-12)
 cells=circle_cells[eligible];xy=np.c_[flatx[cells],flaty[cells]];ties=np.array([f'{pid}|cell{int(c):04d}' for c in cells]);meta=dict(storm=np.repeat(storm['ATCF_ID'],N),pass_id=np.repeat(pid,N),tie=ties,xy=xy,grid_circle_cells=circle_cells,grid_eligible=eligible,center_latlon=np.array(m['center_overpass_latlon']))
 used=np.unique(nearest[joint]);la=rlat[rg];lo=rlon[rg];keys=np.array([hashlib.sha256(struct.pack('<ffq',float(la[i]),float(lo[i]),int(native_time[i]))).hexdigest() for i in used],dtype='U64')
 label_file=rt.HERE/role/'labels'/(pid+'.npz');rt.check();label_file.parent.mkdir(parents=True,exist_ok=True)
 rt.save_npz(label_file,dict(Yclasses=labels,Y=labels[:,2],class_order=np.array([0,1,2,4]),subcell_joint=joint.reshape(3069,64),common_count=counts,native_reference_keys=keys,corresponding_GMI_ScanTime=native_time[nearest].reshape(3069,64),**meta))
 # Inputs remain the previously sealed IR arrays. Row selectors are separate from the image/mask itself.
 input_file=rt.HERE/'passes'/(pid+'.npz');rt.check();input_file.parent.mkdir(exist_ok=True)
 rt.save_npz(input_file,dict(**scene,**{k:v for k,v in meta.items() if k not in scene}))
 result=dict(status='READY',storm=storm['ATCF_ID'],pass_id=pid,allocation=role,candidate_rank=storm['v6_candidate_rank'],input_file=str(input_file.relative_to(rt.HERE)),input_sha256=rt.sha(input_file),source_receipt=source['file'].replace('.npz','.json'),sealed_label_file=str(label_file.relative_to(rt.HERE)),sealed_label_sha256=rt.sha(label_file),raw_reference_file=str(path.relative_to(rt.HERE)),raw_reference_sha256=raw['sha256'],rows=N,retained_support_ratio=ratio,orbit=orbit,overpass_epoch=m['overpass_epoch'],metadata=m,source_nominal_UTC=[x['nominal_UTC'] for x in source['observations']],class_statistics_disclosed=role=='additional_development',input_sealed_before_label_read=True,reference_rule='Known classes0/1/2/4; <=4km nearest; all4 current clocks within900s; >=52/64 joint points, >=100cells, retention>=.8',label_read_purpose='Mechanical fixed support pairing and sealing, no model/outcome selection',parallax_corrected=False)
 if role=='additional_development':result['development_class_fraction_mean']=labels.mean(0).tolist()
 rt.save('passes/'+pid+'.json',result);return result

def publish(completed,failures,state='ACQUIRING'):
 rows=[p for s in completed for p in s['passes']];counts={role:dict(storms=len({r['storm'] for r in rows if r['allocation']==role}),passes=sum(r['allocation']==role for r in rows),rows=sum(r['rows'] for r in rows if r['allocation']==role)) for role in ['additional_development','sealed_external_test']}
 manifest=dict(status='READY' if len(completed)>=4 else 'PARTIAL_PRE_FIRST4',data_state=state,storms=len(completed),passes=len(rows),counts=counts,rows=rows,failures=failures,source_plan_sha256=rt.sha(rt.HERE/'PLAN.json'),class_order=[0,1,2,4],channel_order=['B08','B10','B13','B15'],time_offsets_minutes=OFFSETS,external_labels='SEALED: do not compute external class statistics or model effects until final model/analysis freeze; raw_GMI and labels contain targets.',input_interface='Input NPZ IR_subcell_K[3,4,3069,64],IR_valid[3,3069,64],pixel_observation_epoch[3,4,3069,64],grid_eligible plus aligned storm/pass_id/tie/xy. Label NPZ Yclasses[N,4],Y=class2; do not use label-derived support as network input.',independence='Storm-disjoint from all prior touch list; conservative prior/new cross-allocation GPM-orbit and HSD-object exclusion. No fresh external effects inspected.')
 a=admissions();manifest['full_DPR_admitted_storms']=len(a['storms']);manifest['full_DPR_storm_cap']=MAX_FULL_STORMS;manifest['full_DPR_role_admissions']={s:sum(r['allocation']==s for r in a['storms'].values()) for s in a['role_caps']};manifest.update(stage=STAGE,source_plan_file=PLAN_PATH.name,source_plan_sha256=rt.sha(PLAN_PATH),parallax_corrected=False)
 rt.save('MANIFEST_RUNNING.json',manifest);rt.save('PROGRESS.json',dict(status=state,stage=STAGE,completed_storms=len(completed),completed_passes=len(rows),counts=counts,failures=len(failures),full_DPR_admitted_storms=len(a['storms'])))
 if len(completed)>=4:
  rt.save('READY.json',manifest)
  if not (rt.HERE/'FIRST4_READY.json').exists():rt.save('FIRST4_READY.json',manifest);print('FIRST4_READY',len(completed),len(rows),flush=True)
 if state=='COMPLETE':rt.save('FINAL_MANIFEST.json',manifest)
 rt.persist_charge();return manifest

def main():
 rt.check();index=inventory_dependencies();priororbits=set(index['GPM_orbits']);priorhsd=set(index['HSD_object_basenames']);neworbits={};newhsd={};completed=[];failures=[]
 rt.save('RUN_OWNER.json',dict(PID=rt.os.getpid(),started_UTC=datetime.now(timezone.utc).isoformat(),source_sha256=rt.sha(Path(__file__)),runtime_sha256=rt.sha(rt.HERE/'runtime_v6.py')))
 a=admissions();roles={s['ATCF_ID']:s['allocation'] for s in PLAN['candidates']}
 # Preserve every source exposure, including attempts that failed reference support QC.
 touched=rt.HERE/'TOUCHED_SOURCE_EXCLUSIONS.json'
 if touched.exists():
  q=rt.read(touched);neworbits.update({int(k):tuple(v) for k,v in q['orbits'].items()});newhsd.update({k:tuple(v) for k,v in q['HSD_objects'].items()})
 for sourcefile in (rt.HERE/'input_scenes').glob('*.json'):
  q=rt.read(sourcefile);sid=q['storm'];role=roles[sid]
  if sid not in a['storms']:continue
  orbit=int(re.search(r'_GMI_GPM_(\d+)_',q['pass_id'])[1]);neworbits[orbit]=(sid,role)
  for frame in q['observations']:
   for o in frame['objects']:newhsd[o['key'].split('/')[-1]]=(sid,role)
 initial=rt.read(rt.BASE/'execution/research_v5_short_wv/PLAN.json')['all_passes'][0];projection=initial['projection']
 rt.save('SOURCE_METHOD.json',dict(class_definition_source='https://rammb-data.cira.colostate.edu/tcprimed/TCPRIMED_v01r01_documentation.pdf',classes={'0':'no rain','1':'stratiform','2':'convective','3':'other/unknown excluded','4':'shallow rain'},labels_dataset='radar_radiometer/KuGMI/mainprecipitationType',no_rain_rate_target=True,strict_past_reference='Historical AHI pixel times before current AHI pixel times, not guaranteed pre-DPR forecast',selection_rain_statistics=False))
 # Recover completed storm receipts without opening any label arrays.
 for storm in PLAN['candidates']:
  done=rt.HERE/'storm_results'/(storm['ATCF_ID']+'.json')
  if done.exists():
   result=rt.read(done)
   failures.extend(result.get('issues',[]))
   if result['status']=='READY':
    completed.append(result)
    for p in result['passes']:
     neworbits[p['orbit']]=(storm['ATCF_ID'],storm['allocation'])
     source=rt.read(rt.HERE/p['source_receipt'])
     for frame in source['observations']:
      for o in frame['objects']:newhsd[o['key'].split('/')[-1]]=(storm['ATCF_ID'],storm['allocation'])
  elif (rt.HERE/'passes').exists():
   # Pass receipts support resumption if interrupted before the per-storm commit.
   pass
 publish(completed,failures)
 for storm in PLAN['candidates']:
  rt.check()
  if len(completed)>=PLAN['target_total_ready_storms']:break
  role=storm['allocation'];limit=ROLE_CAPS[role]
  if STAGE=='extension_external' and len(completed)>=PLAN['target_total_ready_storms'] and sum(s['allocation']=='sealed_external_test' for s in completed)>=PLAN['target_minimum_external_ready_storms']:break
  a=admissions()
  if len(a['storms'])>=MAX_FULL_STORMS and storm['ATCF_ID'] not in a['storms']:continue
  if sum(s['allocation']==role for s in a['storms'].values())>=limit and storm['ATCF_ID'] not in a['storms']:continue
  sid=storm['ATCF_ID'];done=rt.HERE/'storm_results'/(sid+'.json')
  if done.exists() and rt.read(done)['status'] in ['READY','NO_ELIGIBLE_SOURCE']:continue
  accepted=[];issues=[];cat=catalog(storm)
  for rank,obj in enumerate(cat['files']):
   if len(accepted)>=2:break
   rt.check();pid=Path(obj['key']).stem;receipt=rt.HERE/'passes'/(pid+'.json')
   if receipt.exists():
    result=rt.read(receipt);assert rt.sha(rt.HERE/result['input_file'])==result['input_sha256'];accepted.append(result);neworbits[result['orbit']]=(sid,role)
    source=rt.read(rt.HERE/result['source_receipt'])
    for frame in source['observations']:
     for o in frame['objects']:newhsd[o['key'].split('/')[-1]]=(sid,role)
    continue
   try:
    m=probe(storm,obj)
    if not m['eligible_metadata']:continue
    if any(abs(m['overpass_epoch']-q['overpass_epoch'])<21600 for q in accepted):continue
    orbit=int(re.search(r'_GMI_GPM_(\d+)_',obj['key'])[1]);plans=[frame_plan(storm,obj,m,o,projection) for o in OFFSETS]
    if not all(p['exact_fourband_available'] for p in plans):raise ValueError('Missing exact4band history/current source; no substitution')
    names={o['key'].split('/')[-1] for p in plans for o in p['objects']};cross_orbit=orbit in neworbits and neworbits[orbit][0]!=sid;cross_hsd=[n for n in names if n in newhsd and newhsd[n][0]!=sid]
    if role=='sealed_external_test':overlap=orbit in priororbits or bool(names&priorhsd) or cross_orbit or bool(cross_hsd)
    else:overlap=(cross_orbit and neworbits[orbit][1]=='sealed_external_test') or any(newhsd[n][1]=='sealed_external_test' for n in cross_hsd)
    if overlap:raise ValueError('Conservative orbit/IR-source physical independence exclusion')
    rt.save('CURRENT_WORK.json',dict(storm=sid,allocation=role,pass_id=pid,stage='IR_SOURCE_DOWNLOAD',metadata=m))
    scene,source=source_arrays(storm,obj,m,plans);neworbits[orbit]=(sid,role)
    for n in names:newhsd[n]=(sid,role)
    rt.save('TOUCHED_SOURCE_EXCLUSIONS.json',dict(orbits={str(k):list(v) for k,v in neworbits.items()},HSD_objects={k:list(v) for k,v in newhsd.items()},scope='Every IR-ready pass attempted for pairing, including later source-QC failures; no class proportions used'))
    result=attach_and_seal(storm,obj,m,scene,source);accepted.append(result)
    print('PASS_READY',sid,role,pid,'rows',result['rows'],flush=True)
   except rt.StopWork:raise
   except Exception as e:
    error=dict(storm=sid,allocation=role,pass_id=pid,file_order=rank,error=repr(e),traceback=traceback.format_exc());issues.append(error);rt.save('failures/'+pid+'.json',error);print('PASS_UNAVAILABLE',sid,pid,repr(e),flush=True)
    if not any(s in str(e) for s in ['Missing exact4band','Conservative orbit/IR-source','Fixed reference-support','Fixed95pct IR quality','Strict historical UTC']):
     rt.save('ENGINEERING_RETRY_REQUIRED.json',error);raise
  result=dict(status='READY' if accepted else 'NO_ELIGIBLE_SOURCE',storm=sid,allocation=role,candidate_rank=storm['v6_candidate_rank'],passes=accepted,issues=issues);rt.save(str(done.relative_to(rt.HERE)),result);failures.extend(issues)
  if accepted:completed.append(result)
  publish(completed,failures);print('STORM_FINISHED',sid,len(accepted),'total_ready',len(completed),flush=True)
 manifest=publish(completed,failures,'COMPLETE');rt.save('RESULT.json',dict(status='COMPLETE_SOURCE_PAIRING',stage=STAGE,storms=manifest['storms'],passes=manifest['passes'],counts=manifest['counts'],manifest='FINAL_MANIFEST.json',new_test_label_statistics_viewed=False,model_fits=0,parallax_corrected=False,resources=rt.read(rt.HERE/'RESOURCE_LEDGER.json')))
if __name__=='__main__':
 try:main()
 except rt.StopWork as e:rt.save('STOPPED.json',dict(status='RESOURCE_OR_DEADLINE_STOP',reason=str(e)));print('STOPPED',str(e),flush=True)
