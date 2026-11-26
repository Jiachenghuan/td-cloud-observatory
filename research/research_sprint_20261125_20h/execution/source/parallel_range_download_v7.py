"""Parallel disjoint missing ranges, four shared HTTP slots, immutable prefixes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,re,shutil,time,urllib.request
from range_download_v5 import endpoint,ENDPOINTS
def download(rt,obj,folder,kind,storm):
 key=obj['key'];size=obj.get('bytes',obj.get('size_bytes'));name=key.split('/')[-1];oid=hashlib.sha256((kind+'|'+key).encode()).hexdigest()[:20];etag=obj.get('ETag',obj.get('etag'))
 with rt.lock:guard=rt.object_locks.setdefault(kind+'|'+key,rt.threading.Lock())
 with guard:
  rt.gate.check();target=rt.HERE/folder/name;target.parent.mkdir(parents=True,exist_ok=True);record=rt.HERE/'objects'/(oid+'.json')
  if target.exists() and target.stat().st_size==size:
   if record.exists():old=json.loads(record.read_text());assert rt.sha(target)==old['sha256'];return old
   result=dict(**obj,status='REUSED_COMPLETE_PRIOR_BYTES',path=str(target),sha256=rt.sha(target),kind=kind,storm=storm);rt.save('objects/'+oid+'.json',result);return result
  cache=rt.HERE/'S3_VERIFIED_REGION_ENDPOINTS_v7.json'
  if cache.exists():ENDPOINTS.update(json.loads(cache.read_text()))
  bucket='noaa-nesdis-tcprimed-pds' if kind=='GMI' else ('noaa-himawari9' if 'HS_H09_' in key else 'noaa-himawari8');directory=rt.HERE/'transport_range_cache_v7'/oid;rt.gate.check();directory.mkdir(parents=True,exist_ok=True);manifest=directory/'manifest.json'
  if manifest.exists():
   plan=json.loads(manifest.read_text());assert plan['key']==key and plan['size']==size and plan['ETag']==etag
  else:
   old=[p for p in target.parent.glob(name+'.attempt*.part') if p.stat().st_size<=size];prefix=max(old,key=lambda p:p.stat().st_size) if old else None;have=prefix.stat().st_size if prefix else 0;prefixfile=directory/('prefix_%d.bin'%time.time_ns())
   rt.gate.check()
   if prefix:shutil.copy2(prefix,prefixfile)
   else:prefixfile.touch(exist_ok=False)
   chunks=[dict(start=s,end=min(size,s+1024**2)-1,file=str(directory/('%d_%d.part'%(s,min(size,s+1024**2)-1)))) for s in range(have,size,1024**2)]
   plan=dict(key=key,size=size,ETag=etag,prefix_file=str(prefixfile),prefix_bytes=have,prefix_sha256=rt.sha(prefixfile),chunks=chunks)
   rt.save(str(manifest.relative_to(rt.HERE)),plan)
  prefixfile=Path(plan['prefix_file']);assert prefixfile.stat().st_size==plan['prefix_bytes'] and rt.sha(prefixfile)==plan['prefix_sha256']
  def piece(chunk):
   path=Path(chunk['file']);total=chunk['end']-chunk['start']+1
   for attempt in range(1,7):
    rt.check();received=path.stat().st_size if path.exists() else 0;assert 0<=received<=total
    if received==total:return dict(start=chunk['start'],end=chunk['end'],sha256=rt.sha(path),bytes=total)
    begin=chunk['start']+received;end=chunk['end'];amount=end-begin+1;rec=dict(start=begin,end=end,previous_piece_bytes=received,attempt=attempt)
    try:
     with rt.NET:
      with rt.lock:
       rt.check();assert amount>0;rt.charged+=amount;rt.active+=1;rt.peak_active=max(rt.peak_active,rt.active);rt.persist_charge()
      try:
       url=endpoint(rt,bucket,key,etag,size,rec);rec['actual_endpoint_URL']=url;headers={'Accept-Encoding':'identity','Range':'bytes=%d-%d'%(begin,end),'User-Agent':'independent-source-disjoint-ranges/1.0'}
       if etag:headers['If-Match']=etag
       with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=25) as response:
        assert response.status==206 and response.headers['Content-Range']=='bytes %d-%d/%d'%(begin,end,size) and int(response.headers['Content-Length'])==amount
        if etag:assert response.headers['ETag']==etag
        rt.gate.check()
        with path.open('ab') as stream:
         remain=amount
         while remain:
          rt.check();block=response.read(min(16384,remain))
          if not block:raise IOError('Premature EOF in disjoint source range')
          stream.write(block);remain-=len(block)
          with rt.lock:rt.received+=len(block)
      finally:
       with rt.lock:rt.active-=1
     assert path.stat().st_size==total;rec.update(status='COMPLETE',sha256=rt.sha(path));rt.save(str((directory/('%d_%d.COMPLETE.json'%(chunk['start'],chunk['end']))).relative_to(rt.HERE)),rec)
     return dict(start=chunk['start'],end=chunk['end'],sha256=rec['sha256'],bytes=total)
    except BaseException as e:
     rec.update(status='FAILED_PREFIX_RETAINED',error=repr(e),preserved_piece_bytes=path.stat().st_size if path.exists() else 0);rt.save(str((directory/('%d_%d.attempt%d.FAILURE.json'%(chunk['start'],chunk['end'],attempt))).relative_to(rt.HERE)),rec)
     if isinstance(e,rt.StopWork) or rt.STOP.is_set():raise
     if attempt==6:raise RuntimeError('Disjoint range retries exhausted '+repr(e)) from e
     time.sleep(min(attempt*2,8))
  with ThreadPoolExecutor(max_workers=4) as pool:
   futures=[pool.submit(piece,c) for c in plan['chunks']];pieces=[f.result() for f in as_completed(futures)]
  rt.check();assembled=target.with_name(name+'.assembled_%d.part'%time.time_ns());rt.gate.check()
  with assembled.open('xb') as output:
   with prefixfile.open('rb') as source:shutil.copyfileobj(source,output)
   for chunk in plan['chunks']:
    with Path(chunk['file']).open('rb') as source:shutil.copyfileobj(source,output)
  assert assembled.stat().st_size==size;digest=rt.sha(assembled);rt.gate.check();assembled.rename(target)
  result=dict(**obj,status='DOWNLOADED_PARALLEL_RANGE_V7',path=str(target),sha256=digest,kind=kind,storm=storm,transport_manifest=str(manifest),prefix_bytes_reused=plan['prefix_bytes'],disjoint_pieces=pieces,HTTP_total_bound=4)
  rt.save('objects/'+oid+'.json',result);return result
