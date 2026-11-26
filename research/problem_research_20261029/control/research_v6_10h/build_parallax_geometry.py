"""Feature-only inverse parallax sampling geometry from original HSD projection.

For a target ground point, a cloud at geodetic height h is viewed along the
satellite-to-cloud ray. Extending that ray to the reference ellipsoid yields the
apparent surface location to sample in the uncorrected IR image. This is the
inverse resampling direction, opposite to moving observed clouds toward nadir.
"""
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent;BASE=HERE.parent.parent
sys.path.insert(0,str(BASE/'execution/research_v5_short_temporal'))
from c_grid import inverse,laea
sys.path.insert(0,str(HERE.parent/'research_v5_temporal'))
import train_composition as old

def projection(obj):
 if isinstance(obj,dict):
  if 'projection' in obj:return obj['projection']
  for v in obj.values():
   q=projection(v)
   if q is not None:return q
 elif isinstance(obj,list):
  for v in obj:
   q=projection(v)
   if q is not None:return q

def apparent(lat,lon,h,p):
 a,b,H=p['a'],p['b'],p['H'];lat=np.deg2rad(lat);lon=np.deg2rad(lon);slon=np.deg2rad(p['sub_lon']);e2=1-(b/a)**2
 N=a/np.sqrt(1-e2*np.sin(lat)**2)
 C=np.stack([(N+h)*np.cos(lat)*np.cos(lon),(N+h)*np.cos(lat)*np.sin(lon),(N*(1-e2)+h)*np.sin(lat)],-1)
 S=np.array([H*np.cos(slon),H*np.sin(slon),0.]);D=C-S;scale=np.array([a,a,b]);ss=S/scale;dd=D/scale
 A=(dd*dd).sum(-1);B=2*(dd*ss).sum(-1);CC=(ss*ss).sum()-1;disc=B*B-4*A*CC
 assert np.all(disc>0),'Grid must be on visible Earth'
 tt=(-B-np.sqrt(disc))/(2*A);G=S+tt[...,None]*D
 glon=np.arctan2(G[...,1],G[...,0]);glat=np.arctan2(G[...,2]*a*a,np.hypot(G[...,0],G[...,1])*b*b)
 return np.rad2deg(glat),np.rad2deg(glon)

def main():
 old.core.GATE.check();out=HERE/'parallax_geometry_v1';out.mkdir(exist_ok=True)
 with np.load(HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/time_dev.npz') as z:pids=z['pass_id'].copy()
 yy,xx=np.mgrid[:520,:520];xx=(xx-259.5)*2;yy=(yy-259.5)*2
 fields=[];records=[]
 for pid in pids:
  source=BASE/'execution/research_v5_short_temporal/passes'/f'{pid}.json';d=json.loads(source.read_text(encoding='utf8'));lat0,lon0=d['center_latlon'];p=projection(d);assert p is not None
  lat,lon=inverse(xx,yy,lat0,lon0);alat,alon=apparent(lat,lon,0,p);x0,y0=laea(alat,alon,lat0,lon0)
  zero=float(np.max(np.hypot(x0-xx,y0-yy)));assert zero<1e-6
  def displacement(h):
   a,b=apparent(lat,lon,h,p);x,y=laea(a,b,lat0,lon0);return np.stack([(x-xx)/2,(y-yy)/2])
  d18=displacement(18);field=d18/18;err=float(np.max(np.linalg.norm(displacement(9)-field*9,axis=0)))
  assert err<.1,err
  # Away-from-nadir inverse sampling at 10 km must increase angular distance.
  a,b=apparent(np.array([lat0]),np.array([lon0]),10,p)
  oldcos=np.cos(np.deg2rad(lat0))*np.cos(np.deg2rad(lon0-p['sub_lon']));newcos=np.cos(np.deg2rad(a))*np.cos(np.deg2rad(b-p['sub_lon']))
  assert np.all(newcos<=oldcos+1e-9)
  fields.append(field.astype(np.float32));shift=np.linalg.norm(field*10*2,axis=0)
  records.append(dict(pass_id=str(pid),center_latlon=[lat0,lon0],source_projection=p,zero_height_roundtrip_max_km=zero,midheight_linearization_max_pixels=err,fixed10km_displacement_km_quantiles=np.quantile(shift,[0,.5,.95,1]).tolist()))
 np.savez_compressed(out/'DEV.npz',displacement_pixels_per_km=np.stack(fields),pass_id=pids)
 (out/'RESULT.json').write_text(json.dumps(dict(status='COMPLETE_INPUT_ONLY',passes=len(pids),height_range_km=[0,18],sampling_direction='ground location -> apparent surface location away from satellite nadir',model='Exact geodetic height and ray/ellipsoid intersection; linear sampling field uses exact18km displacement divided by18; midpoint error checked',records=records,radar_labels_read=False),indent=2),encoding='utf8')
 print('PARALLAX_GEOMETRY_COMPLETE',len(pids),'max midpoint approximation pixels',max(q['midheight_linearization_max_pixels'] for q in records),'median 10km offset',np.median([q['fixed10km_displacement_km_quantiles'][1] for q in records]),flush=True)

if __name__=='__main__':main()
