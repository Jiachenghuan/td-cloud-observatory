from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,time,hashlib,threading,ctypes,urllib.request,traceback,shutil
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');sys.dont_write_bytecode=True
import numpy as np
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;BASE=ROOT/'research/problem_research_20261029'
class SprintDiskGate:
 def check(self):
  if shutil.disk_usage(ROOT).free < 100*1024**3:raise RuntimeError('New sprint C free space floor100GiB')
sys.path.insert(0,str(BASE/'control/sprint5h_v1/optional_environment_probe_v1/deps'))
import h5py
sys.path.insert(0,str(ROOT/'research/center_structure/autoresearch_v6/B08_current_source_pilot_v1'))
gate=SprintDiskGate();lock=threading.RLock();NET=threading.BoundedSemaphore(4);STOP=threading.Event();object_locks={};active=0;peak_active=0;charged=0;received=0;CPU_SEED=0;storage=0;last_storage=0
DEADLINE=None;LIMIT=60*1024**3
class StopWork(RuntimeError):pass
class M(ctypes.Structure):
 _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
k32=ctypes.WinDLL('kernel32');k32.GetCurrentProcess.restype=ctypes.c_void_p;k32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t];assert k32.SetProcessAffinityMask(k32.GetCurrentProcess(),15)
ps=ctypes.WinDLL('psapi');ps.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(M),ctypes.c_ulong]
def ram():
 m=M();m.cb=ctypes.sizeof(m);assert ps.GetProcessMemoryInfo(k32.GetCurrentProcess(),ctypes.byref(m),m.cb);return max(m.PeakWorkingSetSize,m.PeakPagefileUsage)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(name,obj):
 gate.check();p=HERE/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(tmp,p)
def save_npz(path,arrays):
 path=Path(path);check();path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  with np.load(path,allow_pickle=False) as z:
   assert set(z.files)==set(arrays)
   for k,v in arrays.items():np.testing.assert_array_equal(z[k],v)
  return
 temp=path.with_suffix('.working.tmp')
 with temp.open('wb') as f:np.savez_compressed(f,**arrays)
 gate.check();os.replace(temp,path)
def check():
 global last_storage,storage
 gate.check()
 if STOP.is_set():raise StopWork('STOP')
 if DEADLINE is not None and time.time()>=DEADLINE:raise StopWork('New sprint acquisition cutoff for final3h reserve')
 if ram()>=6*1024**3:raise StopWork('6GiB memory guard')
 if charged>=59*1024**3:raise StopWork('59GiB download guard before60GiB hard limit')
 with lock:
  if time.monotonic()-last_storage>30:
   total=0
   scratch=HERE.parent
   for p in scratch.rglob('*'):
    try:
     if 'preserved_caches' not in p.relative_to(scratch).parts and p.is_file():total+=p.stat().st_size
    except FileNotFoundError:pass
   storage=total;last_storage=time.monotonic()
 if storage>=100*1024**3:raise StopWork('New sprint100GiB storage limit')
def persist_charge():
 if charged>LIMIT:raise StopWork('Download hard budget; reservation rejected before request')
 save('RESOURCE_LEDGER.json',dict(charged_HTTP_upper_bytes=charged,received_HTTP_bytes=received,task_storage_bytes=storage,CPU_seconds=CPU_SEED+time.process_time(),peak_RAM_bytes=ram(),peak_HTTP_streams=peak_active,logical_CPU_limit=4,GPU=0,storage_limit_bytes=LIMIT,download_limit_bytes=LIMIT,deadline_UTC=DEADLINE,combined_new_storage_limit_bytes=100*1024**3,C_minimum_free_bytes=100*1024**3))
if (HERE/'RESOURCE_LEDGER.json').exists():
 prior=read(HERE/'RESOURCE_LEDGER.json');charged=prior['charged_HTTP_upper_bytes'];received=prior['received_HTTP_bytes'];CPU_SEED=prior['CPU_seconds']
def request(url,maxbytes,headers=None):
 global charged,received,active,peak_active
 for attempt in range(4):
  check()
  try:
   with NET:
    with lock:charged+=maxbytes;active+=1;peak_active=max(peak_active,active);persist_charge()
    try:
     with urllib.request.urlopen(urllib.request.Request(url,headers=headers or {}),timeout=25) as response:
      data=response.read(maxbytes+1);assert len(data)<=maxbytes;status=response.status;head=dict(response.headers)
     with lock:received+=len(data);charged-=maxbytes-len(data);persist_charge()
     return data,status,head
    finally:
     with lock:active-=1
  except (OSError,TimeoutError):
   if attempt==3:raise
   time.sleep(2*(attempt+1))
def decode(d):
 raw=np.asarray(d[...]);a=raw.astype(float);valid=np.isfinite(a)
 for k in ['_FillValue','missing_value']:
  if k in d.attrs:valid &= raw!=np.asarray(d.attrs[k]).ravel()[0]
 if 'valid_range' in d.attrs:
  lo,hi=np.asarray(d.attrs['valid_range']).ravel()[:2];valid &= (raw>=lo)&(raw<=hi)
 a=a*float(np.asarray(d.attrs.get('scale_factor',1)).ravel()[0])+float(np.asarray(d.attrs.get('add_offset',0)).ravel()[0]);a[~valid]=np.nan;return a
def cleanup_object(obj):
 import re
 keep=Path(obj['path']).resolve();assert sha(keep)==obj['sha256'];oid=hashlib.sha256((obj['kind']+'|'+obj['key']).encode()).hexdigest()[:20];removed=[]
 for cache in ['window_prefix_cache_v8','transport_range_cache_v7']:
  directory=(HERE/cache/oid).resolve()
  for p in directory.glob('*'):
   if not p.is_file() or p.resolve()==keep:continue
   m=re.match(r'^(\d+)_(\d+)(?:\.|$)',p.name);start=int(m.group(1)) if m and p.suffix=='.part' else (0 if p.name.startswith('header_') and p.name.endswith('.prefix.bz2') else None)
   if start is None or start+p.stat().st_size>keep.stat().st_size:continue
   data=p.read_bytes()
   with keep.open('rb') as f:f.seek(start);same=f.read(len(data))==data
   if not same:continue
   assert p.resolve().is_relative_to(HERE.resolve());gate.check();digest=hashlib.sha256(data).hexdigest();p.unlink();removed.append(dict(path=str(p.relative_to(HERE)),bytes=len(data),sha256=digest,retained_start=start))
 if removed:save('cache_cleanup/'+oid+'.json',dict(retained_source=str(keep),retained_sha256=obj['sha256'],deleted_duplicate_ranges=removed,released_bytes=sum(p['bytes'] for p in removed)))
