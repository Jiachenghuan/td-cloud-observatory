"""Exact original HSD rows from immutable compressed prefixes; no pixel omission."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import bz2,io,json,hashlib,shutil,time,urllib.request
import numpy as np
from c_grid import circle_queries,inverse
import sys
sys.path.insert(0,str(Path.cwd()/'research/center_structure/autoresearch_v6/B08_current_source_pilot_v1'))
from reader import parse_header,lonlat_native
from range_download_v5 import endpoint,ENDPOINTS
from parallel_range_download_v7 import download as full_download
def download(rt,obj,folder,kind,storm):
 if kind!='HSD' or '_S0101.' not in obj['key'] or 'window_center_latlon' not in obj:return full_download(rt,obj,folder,kind,storm)
 key=obj['key'];size=obj['size_bytes'];etag=obj.get('ETag');name=key.split('/')[-1];oid=hashlib.sha256((kind+'|'+key).encode()).hexdigest()[:20]
 with rt.lock:guard=rt.object_locks.setdefault(kind+'|'+key,rt.threading.RLock())
 with guard:
  target=rt.HERE/folder/name;record=rt.HERE/'objects'/(oid+'.json');cache=rt.HERE/'S3_VERIFIED_REGION_ENDPOINTS_v7.json'
  if cache.exists():ENDPOINTS.update(json.loads(cache.read_text()))
  if target.exists() and target.stat().st_size==size:
   if record.exists():old=json.loads(record.read_text())
   else:old={}
   if old.get('path')==str(target) and old.get('sha256')==rt.sha(target):return old
   result=dict(**obj,status='REUSED_COMPLETE_PRIOR_BYTES',path=str(target),sha256=rt.sha(target),kind=kind,storm=storm);rt.save('objects/'+oid+'.json',result);return result
  directory=rt.HERE/'window_prefix_cache_v8'/oid;rt.gate.check();directory.mkdir(parents=True,exist_ok=True);available=[]
  def add(path,start=0,limit=None):
   path=Path(path)
   if path.exists():
    n=path.stat().st_size if limit is None else min(path.stat().st_size,limit)
    if n:available.append((int(start),path,int(n)))
  for path in target.parent.glob(name+'.attempt*.part'):add(path)
  prior_manifest=rt.HERE/'transport_range_cache_v7'/oid/'manifest.json'
  if prior_manifest.exists():
   plan=json.loads(prior_manifest.read_text());assert plan['key']==key and plan['ETag']==etag and plan['size']==size;add(plan['prefix_file'],0,plan['prefix_bytes'])
   for chunk in plan['chunks']:add(chunk['file'],chunk['start'],chunk['end']-chunk['start']+1)
  if record.exists():
   prior=json.loads(record.read_text())
   if prior.get('required_window_prefix_complete'):add(prior['path'],0,prior['downloaded_prefix_bytes'])
  for meta in directory.glob('*.range.json'):
   q=json.loads(meta.read_text());assert q['key']==key and q['ETag']==etag;add(q['path'],q['start'],q['end']-q['start']+1)
  def collect():
   data=bytearray();position=0
   while True:
    options=[x for x in available if x[0]<=position<x[0]+x[2]]
    if not options:break
    start,path,n=max(options,key=lambda x:x[0]+x[2]);last=start+n
    with path.open('rb') as stream:stream.seek(position-start);block=stream.read(last-position)
    assert len(block)==last-position;data.extend(block);position=last
   return bytes(data[:size])
  bucket='noaa-himawari9' if 'HS_H09_' in key else 'noaa-himawari8'
  def fetch(bounds):
   begin,end=bounds;path=directory/('%d_%d.%d.part'%(begin,end,time.time_ns()));meta=path.with_suffix('.range.json');rt.save(str(meta.relative_to(rt.HERE)),dict(key=key,ETag=etag,start=begin,end=end,path=str(path)))
   position=begin;rec=dict(start=begin,end=end)
   for attempt in range(1,7):
    rt.check();position=begin+(path.stat().st_size if path.exists() else 0)
    if position>end:break
    amount=end-position+1
    try:
     with rt.NET:
      with rt.lock:
       rt.check();assert amount>0;rt.charged+=amount;rt.active+=1;rt.peak_active=max(rt.peak_active,rt.active);rt.persist_charge()
      try:
       url=endpoint(rt,bucket,key,etag,size,rec);headers={'Accept-Encoding':'identity','Range':'bytes=%d-%d'%(position,end),'If-Match':etag,'User-Agent':'original-observation-window/1.0'}
       with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=25) as response:
        assert response.status==206 and response.headers['ETag']==etag and response.headers['Content-Range']=='bytes %d-%d/%d'%(position,end,size) and int(response.headers['Content-Length'])==amount
        rt.gate.check()
        with path.open('ab') as stream:
         remain=amount
         while remain:
          rt.check();block=response.read(min(16384,remain))
          if not block:raise IOError('EOF before original required prefix range completed')
          stream.write(block);remain-=len(block)
          with rt.lock:rt.received+=len(block)
       rec.update(actual_endpoint_URL=url,status=206,ETag=etag)
      finally:
       with rt.lock:rt.active-=1
     break
    except BaseException as e:
     rt.save(str((directory/('%d_%d.attempt%d.FAILURE.json'%(begin,end,attempt))).relative_to(rt.HERE)),dict(key=key,error=repr(e),prefix_bytes=path.stat().st_size if path.exists() else 0))
     if isinstance(e,rt.StopWork) or rt.STOP.is_set():raise
     if attempt==6:raise
     time.sleep(min(attempt*2,8))
   assert path.stat().st_size==end-begin+1;return (begin,path,end-begin+1)
  def extend(prefix,max_ranges):
   position=len(prefix);wanted=[]
   while position<size and len(wanted)<max_ranges:
    covers=[x for x in available if x[0]<=position<x[0]+x[2]]
    if covers:position=max(x[0]+x[2] for x in covers);continue
    next_known=min([x[0] for x in available if x[0]>position]+[size]);end=min(size,position+1024**2,next_known)-1;wanted.append((position,end));position=end+1
   assert wanted,'Original object exhausted before all required native rows decoded'
   with ThreadPoolExecutor(max_workers=4) as pool:received=list(pool.map(fetch,wanted))
   available.extend(received);return collect()
  prefix=collect()
  while len(prefix)<min(size,1024**2):prefix=extend(prefix,1)
  headerfile=directory/('header_%d.prefix.bz2'%time.time_ns());rt.gate.check();headerfile.write_bytes(prefix);_,info=parse_header(headerfile)
  assert info['segment_total']==1 and info['first_line_1based']==1 and info['bits_per_pixel']==16 and info['compression_flag']==0
  lat,lon=inverse(circle_queries[:,0],circle_queries[:,1],*obj['window_center_latlon']);row,col,visible=lonlat_native(lon,lat,info['projection']);assert visible.all();stop=min(info['shape'][0],int(np.floor(row.max()))+2);need=info['header_bytes']+2*stop*info['shape'][1]
  while True:
   rt.check()
   try:
    with bz2.BZ2File(io.BytesIO(prefix),'rb') as stream:decoded=stream.read(need)
   except EOFError:decoded=b''
   if len(decoded)==need:break
   prefix=extend(prefix,4)
  path=directory/('required_rows_%d_%d.prefix.bz2'%(stop,time.time_ns()));rt.gate.check();path.write_bytes(prefix)
  result=dict(**obj,status='HSD_ORIGINAL_REQUIRED_WINDOW_COMPLETE',path=str(path),sha256=rt.sha(path),kind=kind,storm=storm,required_window_prefix_complete=True,downloaded_prefix_bytes=len(prefix),native_row_stop_exclusive=stop,required_uncompressed_bytes=need,required_uncompressed_sha256=hashlib.sha256(decoded).hexdigest(),original_object_size_bytes=size,original_object_ETag=etag,source_byte_extent=[0,len(prefix)-1],all_original_circle_subpoints_and_neighbors_available=True,byte_equivalence_proof=str(rt.HERE/'window_prefix_equivalence_v8/RESULT.json'))
  rt.save('objects/'+oid+'.json',result);return result
