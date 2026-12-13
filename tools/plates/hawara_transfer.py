"""Score figure 11 of Carlotto (2025). The registered design is in hawara_design.txt.
Source outlines: https://doi.org/10.31275/20253579
Radar: https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc
Derived acquisitions from Copernicus Sentinel data 2023 and 2024.
"""
# outside-coverage cells are a loss of support, never dark radar returns.
import json,sys,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from pyproj import Transformer
H=Path(__file__).resolve().parent
D=Path('.')
def digest(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
masks=H/'hawara_masks.json'
assert digest(masks)=='b9118d30dcede3b275d39e97d4c0f112134bb97c2bd4def5d7482c05a5907344'
data=json.loads(masks.read_text())
RINGS={f['id'][14:]:np.array(f['properties']['epsg32636_easting_northing_m_ring']) for f in data['features'][:2]}
assert set(RINGS)=={'west','east'}
shifts=[(0.,0.)]+[(r*np.cos(k*np.pi/8.),r*np.sin(k*np.pi/8.)) for r in [400.,800.] for k in range(16)]
def dist(x,y,ring):
 inside=np.zeros(x.shape,dtype=bool)
 d2=np.full(x.shape,1e18,dtype=float)
 assert np.allclose(ring[-1],ring[0])
 for (x0,y0),(x1,y1) in zip(ring[:-1],ring[1:]):
  dx=x1-x0;dy=y1-y0
  if dy!=0:inside^=((y0>y)!=(y1>y))&(x<x0+(y-y0)*dx/dy)
  q=np.clip(((x-x0)*dx+(y-y0)*dy)/(dx**2+dy**2),0,1)
  d2=np.minimum(d2,(x-x0-q*dx)**2+(y-y0-q*dy)**2)
 return np.where(inside,-1.,1.)*np.sqrt(d2)
def gridkey(r):
 a,b,c,d,e,f=r['transform'][:6]
 if [a,b,d,e]!=[10.,0.,0.,-10.]:raise ValueError('not 10 m centers')
 return (r['crs'],c+a*r['col'],f+e*r['row'],r['radius'])
def coords(key):
 crs,c,f,radius=key
 i=np.arange(-radius,radius)+.5
 x,y=np.meshgrid(c+i*10,f-i*10)
 if crs!=32636:
  x,y=Transformer.from_crs(crs,32636,always_xy=True).transform(x,y)
 return x,y
def indices(x,y,dx=0.,dy=0.,buf=0.):
 result={}
 for site,ring in RINGS.items():
  other=RINGS['west' if site=='east' else 'east']
  p=np.where(((x>ring[:,0].min()+dx-255)&(x<ring[:,0].max()+dx+255)&(y>ring[:,1].min()+dy-255)&(y<ring[:,1].max()+dy+255)).ravel())[0]
  xx=x.ravel()[p]-dx;yy=y.ravel()[p]-dy
  d=dist(xx,yy,ring)-buf
  result[site]=[p[d<=0.],p[(d>=50.)&(d<=220.)&(dist(xx,yy,other)>buf)]]
 return result
def templates(k,sens=False):
 x,y=coords(k)
 main=[indices(x,y,dx,dy) for dx,dy in shifts]
 out={}
 if sens:
  for r in (5,15,20):
   for a in range(0,360,45):
    q=np.deg2rad(a)
    out['move_%s_%s'%(r,a)]=indices(x,y,r*np.cos(q),r*np.sin(q))
  for b in (-20,20):out['buffer_%d'%b]=indices(x,y,buf=b)
 return main,out
def metric(arr,areas):
 inner,outer=areas
 a=arr[inner];b=arr[outer]
 a=a[np.isfinite(a)];b=b[np.isfinite(b)]
 hit=(10*len(a)>=9*len(inner) and 10*len(b)>=9*len(outer))
 med1=float(np.median(a)) if len(a) else None
 med2=float(np.median(b)) if len(b) else None
 return dict(inside=[len(a),len(inner)],band=[len(b),len(outer)],median_in_db=med1,median_band_db=med2,
             contrast_db=med1-med2 if hit else None)
def scene(r,vals,tmp):
 arr=vals.astype(float).ravel()
 ok=np.isfinite(arr)&(arr>0)
 arr[ok]=10*np.log10(arr[ok]);arr[~ok]=np.nan
 main,sens=tmp
 out={}
 for site in RINGS:
  target=metric(arr,main[0][site])
  shift=[metric(arr,p[site]) for p in main[1:]]
  d=target['contrast_db']
  c=np.array([v['contrast_db'] for v in shift if v['contrast_db'] is not None])
  nb=int(np.sum(c<d)) if d is not None else None
  testable=d is not None and len(c)>=24
  out[site]=dict(target=target,controls=shift,valid=len(c),beaten=nb,eligible=testable,
                 passed=bool(d>0 and nb*10>=9*len(c)) if testable else None)
  if sens:out[site]['sensitivity_db']={tag:metric(arr,v[site])['contrast_db'] for tag,v in sens.items()}
 return {**{k:r[k] for k in ['id','date','flight','track','band','source','sha256']},**out}
def summarize(recs):
 out={}
 for site in ('east','west'):
  pool={}
  ref=next(q[site] for q in recs if q['date'].startswith('2023-07-06'))
  for year in ('2023','2024'):
   for tr in [58,131]:
    sub=[q[site] for q in recs if q['date'].startswith(year) and q['track']==tr]
    valid=[s for s in sub if s['eligible']]
    wins=sum(x['passed'] for x in valid)
    good=[x['target']['contrast_db'] for x in valid]
    seen=[x['target']['contrast_db'] for x in sub if x['target']['contrast_db'] is not None]
    pool[year+'_'+str(tr)]=dict(total=len(sub),observable=len(seen),eligible=len(valid),won=wins,
        controls_histogram=dict(sorted(Counter(x['valid'] for x in sub).items())),
        median_all_observable=float(np.median(seen)) if seen else None,
        median_eligible=float(np.median(good)) if good else None,
        passes=(wins*2>len(valid)) if len(valid)>=8 else None)
  gates=[ref['passed']]+[v['passes'] for k,v in pool.items() if k.startswith('2024')]
  out[site]=dict(reference={k:ref[k] for k in ('target','valid','beaten','eligible','passed')},seasons=pool,
        rule='coverage gap' if None in gates else 'passes' if all(gates) else 'fails',gates=gates)
 return out
def run(band='vv',sens=False):
 cat=json.loads((D/'rtc2y.json').read_text())['features']
 assert len(cat)==102 and len(set(q['properties']['datetime'][:10] for q in cat))==102
 records=[];cache={}
 for q in cat:
  f=D/'rtc'/(q['id']+'_'+band+'.json')
  r=json.loads(f.read_text())
  assert r['source']==q['assets'][band]['href'] and r['band']==band and r['track']==q['properties']['sat:relative_orbit']
  fp=f.with_suffix('.npy')
  assert digest(fp)==r['sha256']
  vals=np.load(fp,allow_pickle=False)
  key=gridkey(r)
  if key not in cache:cache[key]=templates(key,sens)
  assert vals.shape==(key[-1]*2,)*2
  records.append(scene(r,vals,cache[key]))
 summary=summarize(records)
 result=dict(band=band,source_metadata_sha256=digest(D/'rtc2y.json'),polygon_sha256=digest(masks),settings_sha256=digest(H/'hawara_design.txt'),
             shifts_east_north_m=shifts[1:],summary=summary,records=records)
 dest=D/('transfer_'+band+'.json')
 dest.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
 for k,z in summary.items():
  print(band,k,z['rule'],z['gates'],z['reference']['beaten'],z['reference']['valid'],round(z['reference']['target']['contrast_db'],4))
  for label,v in z['seasons'].items():
   print(label,[v[j] for j in ('total','observable','eligible','won')],round(v['median_all_observable'],3) if v['median_all_observable'] is not None else '-')
if __name__=='__main__':run(sys.argv[1],'--sensitivity' in sys.argv)

