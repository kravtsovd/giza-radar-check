"""Check scores independently with GEOS and rasterio. Input is the same set of 10 m public RTC chips."""
# an independent mask and coordinate engine checks ranks near the cut.
import numpy as np
import rasterio as rio
from rasterio.warp import transform
from pathlib import Path
import hashlib,json,sys
import shapely as g
from math import sin,cos,pi
from collections import Counter
H=Path(__file__).resolve().parent
def read(j):
 return json.loads(Path(j).read_text())
def pair(r):
 return tuple(r.get(h) for h in ('track','crs','radius'))+tuple(np.array(r['transform'])[[2,5]]+[10*r['col'],-10*r['row']])
def geometry(r):
 r0,r1=r['row']-r['radius'],r['row']+r['radius']
 c0,c1=r['col']-r['radius'],r['col']+r['radius']
 rows,cols=np.mgrid[r0:r1,c0:c1]
 crs=rio.crs.CRS.from_epsg(r['crs'])
 x,y=rio.transform.xy(rio.Affine(*r['transform'][:6]),rows.flatten(),cols.flatten())
 X,Y=map(np.asarray,transform(crs,rio.crs.CRS.from_epsg(32636),x,y))
 f=read(H/'hawara_masks.json')['features'][:2]
 masks={p['id'].split('_')[-1]:g.Polygon(p['properties']['epsg32636_easting_northing_m_ring']) for p in f}
 offsets=[(0,0)]+[(r*cos(i*pi/8),r*sin(i*pi/8)) for r in (400,800) for i in range(16)]
 bins={}
 for name,a in masks.items():
  b=masks['west' if name=='east' else 'east']
  bx,by=map(int,a.centroid.coords[0])
  bins[name]=[]
  for dx,dy in offsets:
   ix=np.flatnonzero((abs(X-(bx+dx))<700)&(abs(Y-(by+dy))<700))
   xy=g.points(X[ix]-dx,Y[ix]-dy)
   inside=g.covers(a,xy)
   d=g.distance(a,xy)
   band=((d>=50)&(d<=220)&~g.covers(b,xy))
   bins[name].append([ix[inside],ix[band]])
 return bins
def calc(db,p):
 areas=[db[i] for i in p]
 clean=[v[np.isfinite(v)] for v in areas]
 ns=[[len(a),len(b)] for a,b in zip(clean,areas)]
 delta=None if min(n/N for n,N in ns)<.9 else float(np.percentile(clean[0],50)-np.percentile(clean[1],50))
 return ns,delta
def verify(files,folder):
 out={}
 cache={}
 for j in files:
  records=read(j)['records']
  diffs=[];stats=Counter();decisions=Counter()
  for z in records:
   file=Path(folder)/(z['id']+'_'+z['band'])
   m=read(file.with_suffix('.json'))
   f=file.with_suffix('.npy')
   assert m['id']==z['id'] and hashlib.sha256(f.read_bytes()).hexdigest()==z['sha256']
   if pair(m) not in cache:cache[pair(m)]=geometry(m)
   db=np.load(f,allow_pickle=False).astype('d').ravel()
   db[~(db>0)]=np.nan
   db=np.log(db)*(10/np.log(10))
   for site,p in cache[pair(m)].items():
    vals=[calc(db,v) for v in p]
    scores=z[site]
    for (ns,x),w in zip(vals,[scores['target']]+scores['controls'],strict=True):
     assert ns==[w['inside'],w['band']]
     assert (x is None)==(w['contrast_db'] is None)
     if x is not None:diffs.append(abs(x-w['contrast_db']))
     stats['support_pairs']+=1
    q=vals[0][1];good=np.array([v for _,v in vals[1:] if v is not None])
    vote=bool(q>0 and (good<q).mean()>=.9) if q is not None and len(good)>=24 else None
    assert vote is scores['passed']
    decisions[f"{z['track']}_{site}_{z['date'][:4]}_{vote}"]+=1
  assert max(diffs)<1e-10
  out[j]=dict(sha256=hashlib.sha256(Path(j).read_bytes()).hexdigest(),scenes=len(records),max_delta_db=max(diffs),
              defined_deltas=len(diffs),**stats,outcomes=decisions)
  print(j,len(records),stats['support_pairs'],len(diffs),max(diffs),flush=True)
 return out
if __name__=='__main__':
 f=sys.argv[1:] or ['transfer_vv.json','transfer_vh.json']
 out=verify(f,'rtc')
 Path('geos_'+f[0].split('_')[0]+'.json').write_text(json.dumps(out,indent=1)+'\n')
