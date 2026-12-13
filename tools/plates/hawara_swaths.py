"""Obtain small VV and VH chips for Figure 14. Anonymous public Sentinel-1 catalogue.
https://registry.opendata.aws/sentinel-1/ and https://doi.org/10.31275/20253579
Each chip retains acquisition order. No angle, gain or radiometric correction.
"""
# keep the original swath edge and the full product suffix on the comparison.
from pathlib import Path
import numpy as np, hashlib, sys, json, requests, logging
from urllib.parse import urlparse
import pyproj,rasterio as rio
from rasterio import windows as rw
logging.getLogger('rasterio').setLevel(logging.ERROR)
def asset(scene,band):
 u=scene['assets'][band]['href']
 assert u.startswith('s3://sentinel-s1-l1c/GRD/') and '?' not in u
 return u.replace('s3://sentinel-s1-l1c/','https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/')
def catalog(year):
 dest=Path('aws-sentinel-1-grd-'+str(year)+'.json')
 if not dest.is_file():
  params=dict(collections='sentinel-1-grd',bbox='30.8689,29.2441,30.9289,29.3041',
        datetime=f'{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z',limit=300)
  resp=requests.get('https://earth-search.aws.element84.com/v1/search',params=params,timeout=50)
  resp.raise_for_status()
  z=resp.json()
  assert not any(v.get('rel')=='next' for v in z.get('links',[]))
  records=[]
  for scene in z['features']:
   records.append(dict(id=scene['id'],properties={k:scene['properties'][k] for k in ('datetime','sat:relative_orbit','sat:orbit_state')},
              assets={k:{'href':scene['assets'][k]['href'].split('?')[0]} for k in ['vv','vh']}))
  dest.write_text(json.dumps({'features':records}))
 return json.loads(dest.read_text())['features']
from datetime import timedelta
from scipy.interpolate import LinearNDInterpolator
from time import time
point=[30.8989,29.2741]
def sample(s,band,name,radius=280,write=True,*,resolve=asset):
 d=Path(name)
 d.mkdir(exist_ok=True)
 label=s['id']+'_'+band
 out=d/(label+'.npy'); fp=d/(label+'.json')
 if fp.exists() and out.exists():
  b=json.loads(fp.read_text())
  if b['radius']==radius and b['sha256']==hashlib.sha256(out.read_bytes()).hexdigest():return b
 prop=s['properties']
 t=time()
 try:
  u=resolve(s,band)
  if urlparse(u).scheme!='https':raise ValueError('HTTPS required')
  with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='42',GDAL_HTTP_MAX_RETRY='2',GDAL_HTTP_RETRY_DELAY='1',GDAL_CACHEMAX=12000000,GDAL_NUM_THREADS='1',VSI_CACHE=False,GDAL_PAM_ENABLED='NO'):
   with rio.open(u,sharing=False) as ds:
    b=dict(id=s['id'],source=u.split('?')[0],band=band,date=prop['datetime'],track=prop.get('sat:relative_orbit'),flight=prop.get('sat:orbit_state'),tiles=list(ds.block_shapes[0]),width=ds.width,height=ds.height,radius=radius,dtype=ds.dtypes[0])
    if ds.crs:
     crs=ds.crs.to_epsg()
     x,y=pyproj.Transformer.from_crs(4326,crs,always_xy=True).transform(*point)
     row,col=ds.index(x,y)
     b.update(crs=crs,transform=list(ds.transform),originXY=[x,y])
    else:
     gcps,gcrs=ds.gcps
     if not gcps:raise ValueError('No projection')
     g=np.array([[p.x,p.y,p.col,p.row,p.z] for p in gcps])
     center=LinearNDInterpolator(g[:,:2],g[:,2:4])(*point)
     outside=not np.isfinite(center).all()
     if outside:
      dist=((g[:,:2]-np.array(point))**2).sum(axis=1)
      z=g[dist.argsort()[:9]]
      rel=z[:,:2]-np.array(point)
      center=np.linalg.lstsq(np.c_[rel**2,rel[:,0]*rel[:,1],rel,np.ones(len(z))],z[:,2:4],rcond=None)[0][-1]
      if min(center)<-radius or center[0]>ds.width+radius or center[1]>ds.height+radius:raise ValueError('Beyond crop')
     col,row=np.round(center).astype(int).tolist()
     dist=((g[:,:2]-np.array(point))**2).sum(axis=1)
     b.update(gcrs=gcrs.to_epsg(),ngcps=len(g),map_nearest=g[dist.argsort()[:25]].tolist(),center_outside=outside)
    row=int(row);col=int(col); win=rw.Window(col-radius,row-radius,2*radius,2*radius)
    # preserve real swath edges as zero padding only beyond image limits.
    op=np.zeros((radius*2,radius*2),dtype=ds.dtypes[0]);valid_win=win.intersection(rw.Window(0,0,ds.width,ds.height));dy,dx=int(valid_win.row_off-win.row_off),int(valid_win.col_off-win.col_off)
    z=ds.read(1,window=valid_win)
    op[dy:dy+z.shape[0],dx:dx+z.shape[1]]=z
    b.update(row=row,col=col,bounds_on_scene=[row-radius,col-radius,ds.height-row-radius,ds.width-col-radius],coverage=float(((op>0)&np.isfinite(op)).mean()))
  if write:
   np.save(out,op,allow_pickle=False)
   b['sha256']=hashlib.sha256(out.read_bytes()).hexdigest()
   fp.write_text(json.dumps(b,indent=1,allow_nan=False))
  print(label[:32],band,b['track'],b.get('crs',b.get('gcrs')),ds.width,col,row,b['tiles'],round(b['coverage'],3),round(time()-t,2),flush=True)
  return b
 except Exception as ex:
  print('skip',label[:32],band,type(ex).__name__,round(time()-t,2),flush=True)
  return None
def run(q,wd,keys,r=280):
 for s in q:
  for k in keys:sample(s,k,wd,r)

if __name__=='__main__':
 band=sys.argv[1] if len(sys.argv)>1 else 'vv'
 assert band in ['vv','vh']
 q=catalog(2023)+catalog(2024)
 assert len(set(s['id'] for s in q))==len(q)==121
 run(q,'swaths', [band],360)


