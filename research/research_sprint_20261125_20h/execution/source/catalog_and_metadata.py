import io,re,json,hashlib,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import runtime_v6 as rt
from runtime_v6 import np,h5py,decode
NS={'s':'http://s3.amazonaws.com/doc/2006-03-01/'}
def catalog(storm):
 p=rt.HERE/'catalog'/(storm['ATCF_ID']+'.json')
 if p.exists():return rt.read(p)
 prefix=storm['prefix'];url='https://noaa-nesdis-tcprimed-pds.s3.amazonaws.com/?'+urllib.parse.urlencode({'list-type':2,'prefix':prefix,'max-keys':1000});body,status,headers=rt.request(url,3000000);assert status==200;tree=ET.fromstring(body);assert tree.findtext('s:IsTruncated',namespaces=NS)=='false';files=[]
 for item in tree.findall('s:Contents',NS):
  key=item.findtext('s:Key',namespaces=NS);m=re.search(r'_(\d{14})\.nc$',key)
  if '_GMI_GPM_' in key and m:files.append(dict(key=key,bytes=int(item.findtext('s:Size',namespaces=NS)),UTC=m[1],ETag=item.findtext('s:ETag',namespaces=NS)))
 rt.gate.check();p.parent.mkdir(exist_ok=True);p.with_suffix('.xml').write_bytes(body);result=dict(**storm,files=sorted(files,key=lambda x:(x['UTC'],x['key'])),catalog_URL=url,listing_sha256=hashlib.sha256(body).hexdigest(),class_statistics='NOT_READ');rt.save(str(p.relative_to(rt.HERE)),result);return result
def probe(storm,obj):
 p=rt.HERE/'metadata_QC'/(obj['key'].split('/')[-1]+'.json')
 if p.exists():return rt.read(p)['metadata']
 info=dict(storm=storm['ATCF_ID'],allocation=storm['allocation'],key=obj['key'],requests=[],label_datasets_read=[]);size=obj['bytes'];url='https://noaa-nesdis-tcprimed-pds.s3.amazonaws.com/'+obj['key']
 class Remote(io.RawIOBase):
  def __init__(self):self.pos=0;self.cache={}
  def readable(self):return True
  def seekable(self):return True
  def tell(self):return self.pos
  def seek(self,o,w=0):self.pos=o if w==0 else self.pos+o if w==1 else size+o;assert self.pos>=0;return self.pos
  def read(self,n=-1):
   assert n>=0;end=min(self.pos+n,size);out=[]
   while self.pos<end:
    block=self.pos//262144
    if block not in self.cache:
     assert len(self.cache)<32;begin=block*262144;last=min(begin+262144,size)-1;amount=last-begin+1;b,status,head=rt.request(url,amount,{'Range':f'bytes={begin}-{last}','If-Match':obj['ETag'],'Accept-Encoding':'identity'});assert status==206 and len(b)==amount and head['Content-Range']==f'bytes {begin}-{last}/{size}' and head['ETag']==obj['ETag'];self.cache[block]=b;info['requests'].append(dict(start=begin,end=last,bytes=amount,sha256=hashlib.sha256(b).hexdigest()))
    offset=self.pos-block*262144;take=min(end-self.pos,len(self.cache[block])-offset);out.append(self.cache[block][offset:offset+take]);self.pos+=take
   return b''.join(out)
  def readinto(self,b):d=self.read(len(b));b[:len(d)]=d;return len(d)
 remote=Remote()
 with h5py.File(remote,'r') as f:
  def scalar(k):return float(decode(f[k]).ravel()[0])
  dev=f['overpass_storm_metadata/development_level'][...].ravel()[0];dev=dev.decode().strip() if isinstance(dev,bytes) else str(dev).strip();wind=scalar('overpass_storm_metadata/intensity')
  # These are mandatory conjuncts of the unchanged eligibility rule. If either
  # fails, later metadata cannot make the pass eligible; avoid redundant GETs.
  if not (np.isfinite(wind) and 10<=wind<=45 and dev in ['TD','TS']):
   m=dict(wind_kt=wind if np.isfinite(wind) else None,development_level=dev,overpass_epoch=None,center_overpass_latlon=[None,None],radar_availability=None,IR_availability=None,eligible_metadata=False,screening_exit='Frozen intensity/development-level criterion failed; remaining metadata not queried')
   info['metadata']=m;rt.save(str(p.relative_to(rt.HERE)),info);return m
  center=[scalar('overpass_storm_metadata/storm_latitude'),scalar('overpass_storm_metadata/storm_longitude')]
  m=dict(wind_kt=wind if np.isfinite(wind) else None,development_level=dev,overpass_epoch=scalar('overpass_metadata/time'),center_overpass_latlon=center,radar_availability=scalar('radar_radiometer/availability_flag'),IR_availability=scalar('infrared/infrared_availability_flag'))
  m['eligible_metadata']=bool(np.isfinite(wind) and 10<=wind<=45 and dev in ['TD','TS'] and m['radar_availability']==1 and m['IR_availability']==1 and np.all(np.isfinite(center)))
 info['metadata']=m;rt.save(str(p.relative_to(rt.HERE)),info);return m
def main():
 plan=rt.read(rt.HERE/'PLAN.json')
 with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(catalog,plan['candidates']))
 rt.save('CATALOG_INVENTORY.json',dict(status='PUBLIC_INDEX_ONLY',storms=len(rows),GMI_files=sum(len(r['files']) for r in rows),full_GMI_bytes=sum(f['bytes'] for r in rows for f in r['files']),by_allocation={s:dict(storms=sum(r['allocation']==s for r in rows),GMI_files=sum(len(r['files']) for r in rows if r['allocation']==s)) for s in ['additional_development','sealed_external_test']},rain_type_statistics='Not used for selection; external labels remain sealed',catalogs=[dict(storm=r['ATCF_ID'],allocation=r['allocation'],GMI_files=len(r['files']),GMI_bytes=sum(f['bytes'] for f in r['files'])) for r in rows]))
 print('CATALOG_READY',len(rows),sum(len(r['files']) for r in rows),flush=True)
if __name__=='__main__':main()
