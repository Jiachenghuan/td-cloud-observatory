"""Transport-only bounded-range recovery. Preserve every prefix and reservation."""
from pathlib import Path
import hashlib,re,shutil,time,urllib.request,urllib.error
ENDPOINTS={}
def endpoint(rt,bucket,key,etag,size,rec):
 if bucket in ENDPOINTS:return ENDPOINTS[bucket]+key
 bases=['https://'+bucket+'.s3.amazonaws.com/','https://s3.amazonaws.com/'+bucket+'/'];last=None
 for base in bases:
  try:
   headers={'Accept-Encoding':'identity'}
   if etag:headers['If-Match']=etag
   start=time.monotonic()
   with urllib.request.urlopen(urllib.request.Request(base+key,headers=headers,method='HEAD'),timeout=12) as response:
    assert response.status==200 and int(response.headers['Content-Length'])==size
    if etag:assert response.headers['ETag']==etag
    region=response.headers.get('x-amz-bucket-region')
    if not region:
     try:
      with urllib.request.urlopen(urllib.request.Request(base,method='HEAD'),timeout=12) as bucket_response:region=bucket_response.headers.get('x-amz-bucket-region')
     except urllib.error.HTTPError as e:region=e.headers.get('x-amz-bucket-region')
     except OSError as e:rec.setdefault('endpoint_probes',[]).append(dict(URL=base,error=repr(e),purpose='HeadBucket region only'))
    chosen=('https://'+bucket+'.s3.'+region+'.amazonaws.com/') if region else base
    rec.setdefault('endpoint_probes',[]).append(dict(URL=base+key,status=200,region=region,ETag=response.headers.get('ETag'),seconds=time.monotonic()-start))
    ENDPOINTS[bucket]=chosen;return chosen+key
  except OSError as e:
   last=e;rec.setdefault('endpoint_probes',[]).append(dict(URL=base+key,error=repr(e)))
 raise last

def download(rt,obj,folder,kind,storm):
 key=obj['key'];size=obj.get('bytes',obj.get('size_bytes'));name=key.split('/')[-1];oid=hashlib.sha256((kind+'|'+key).encode()).hexdigest()[:20]
 with rt.lock:guard=rt.object_locks.setdefault(kind+'|'+key,rt.threading.Lock())
 with guard:
  rt.gate.check();target=rt.HERE/folder/name;target.parent.mkdir(parents=True,exist_ok=True);record=rt.HERE/'objects'/(oid+'.json')
  if target.exists() and target.stat().st_size==size and record.exists():
   old=rt.json.loads(record.read_text());assert rt.sha(target)==old['sha256'];return old
  if target.exists() and target.stat().st_size==size:
   result=dict(**obj,status='REUSED_COMPLETE_PRIOR_BYTES',path=str(target),sha256=rt.sha(target),kind=kind,storm=storm,engineering_note='Complete file retained across interrupted object-record write; no data overwrite')
   rt.save('objects/'+oid+'.json',result);return result
  etag=obj.get('ETag',obj.get('etag'));bucket='noaa-nesdis-tcprimed-pds' if kind=='GMI' else ('noaa-himawari9' if 'HS_H09_' in key else 'noaa-himawari8');url='https://s3.amazonaws.com/'+bucket+'/'+key
  prior=list(target.parent.glob(name+'.attempt*.part'));slots=[]
  for path in prior+list((rt.HERE/'objects').glob(oid+'.attempt*.FAILURE.json')):
   m=re.search(r'\.attempt(\d+)',path.name)
   if m:slots.append(int(m[1]))
  first=max(slots+[0])+1;attempts=[]
  for attempt in range(first,first+6):
   rt.check();prefixes=[p for p in target.parent.glob(name+'.attempt*.part') if p.stat().st_size<=size];prefix=max(prefixes,key=lambda p:p.stat().st_size) if prefixes else None;offset=prefix.stat().st_size if prefix else 0;part=target.with_name(name+'.attempt%d.part'%attempt)
   rt.gate.check()
   if prefix:shutil.copyfile(prefix,part)
   else:part.touch(exist_ok=False)
   rec=dict(attempt=attempt,new_bytes=0,reused_prefix_bytes=offset,URL=url,ranges=[],transport='4MiB exact Range, ETag, ContentRange, no source substitution')
   try:
    with part.open('ab') as stream:
     while offset<size:
      rt.check();begin=offset;end=min(size,begin+4*1024**2)-1;amount=end-begin+1
      with rt.NET:
       with rt.lock:
        rt.check();assert amount>0;rt.charged+=amount;rt.active+=1;rt.peak_active=max(rt.peak_active,rt.active);rt.persist_charge()
       try:
        headers={'Accept-Encoding':'identity','User-Agent':'independent-source-range-recovery/1.0','Range':'bytes=%d-%d'%(begin,end)}
        if etag:headers['If-Match']=etag
        actual_url=endpoint(rt,bucket,key,etag,size,rec);rec['actual_endpoint_URL']=actual_url
        with urllib.request.urlopen(urllib.request.Request(actual_url,headers=headers),timeout=25) as response:
         assert response.status==206 and response.headers['Content-Range']=='bytes %d-%d/%d'%(begin,end,size) and int(response.headers['Content-Length'])==amount
         if etag:assert response.headers['ETag']==etag
         remain=amount
         while remain:
          rt.check();block=response.read(min(65536,remain))
          if not block:raise IOError('Premature EOF inside bounded source range')
          stream.write(block);offset+=len(block);remain-=len(block);rec['new_bytes']+=len(block)
          with rt.lock:rt.received+=len(block)
         stream.flush();rec['ranges'].append(dict(start=begin,end=end,bytes=amount,status=206,ETag=response.headers.get('ETag')))
       finally:
        with rt.lock:rt.active-=1
      rt.save('objects/'+oid+'.attempt%d.PROGRESS.json'%attempt,dict(object=obj,attempt=rec,kind=kind,storm=storm,preserved_prefix_bytes=offset))
    assert part.stat().st_size==size;digest=rt.sha(part);rt.gate.check();part.rename(target);rec.update(status='COMPLETE',sha256=digest);attempts.append(rec)
    result=dict(**obj,status='DOWNLOADED_BOUNDED_RANGE',path=str(target),sha256=digest,kind=kind,storm=storm,attempts=attempts)
    rt.save('objects/'+oid+'.json',result);return result
   except BaseException as e:
    rec.update(status='FAILED_RETAINED',error=repr(e),preserved_prefix_bytes=part.stat().st_size);attempts.append(rec);rt.save('objects/'+oid+'.attempt%d.FAILURE.json'%attempt,dict(object=obj,attempt=rec,kind=kind,storm=storm))
    if isinstance(e,rt.StopWork) or rt.STOP.is_set():raise
    if attempt<first+5:time.sleep(min((attempt-first+1)*2,8))
  raise RuntimeError('Bounded-range engineering retries exhausted '+key)
