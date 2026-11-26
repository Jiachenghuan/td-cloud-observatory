"""Exact Bv3 spherical LAEA16km grid/64-point integration, no source I/O."""
import numpy as np
R=6371.
axis=np.arange(-32,33,dtype=int)*16
gx,gy=np.meshgrid(axis,axis);flatx,flaty=gx.ravel(),gy.ravel()
off=np.arange(-7,8,2);ox,oy=np.meshgrid(off,off)
queries=np.stack([flatx[:,None]+ox.ravel(),flaty[:,None]+oy.ravel()],axis=-1).reshape(-1,2)
circle=(gx*gx+gy*gy<=500**2).ravel();circle_cells=np.flatnonzero(circle)
circle_queries=queries.reshape(-1,64,2)[circle].reshape(-1,2)
def laea(lat,lon,lat0,lon0):
    lat,lat0=np.deg2rad(lat),np.deg2rad(lat0);dl=np.deg2rad((lon-lon0+180)%360-180)
    den=1+np.sin(lat0)*np.sin(lat)+np.cos(lat0)*np.cos(lat)*np.cos(dl);k=np.sqrt(2/np.maximum(den,1e-15))
    return R*k*np.cos(lat)*np.sin(dl),R*k*(np.cos(lat0)*np.sin(lat)-np.sin(lat0)*np.cos(lat)*np.cos(dl))
def inverse(x,y,lat0,lon0):
    p=np.hypot(x,y);c=2*np.arcsin(np.clip(p/(2*R),0,1));p=np.where(p==0,1e-10,p);lat0=np.deg2rad(lat0)
    lat=np.arcsin(np.cos(c)*np.sin(lat0)+y*np.sin(c)*np.cos(lat0)/p)
    lon=np.deg2rad(lon0)+np.arctan2(x*np.sin(c),p*np.cos(lat0)*np.cos(c)-y*np.sin(lat0)*np.sin(c))
    return np.rad2deg(lat),(np.rad2deg(lon)+180)%360-180
