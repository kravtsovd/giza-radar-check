"""How nearest-color ties affect Figure 24b and the 26c change point.
Data references and scripts in crop_edges.py. Exact equality uses squared distances to integer palette colors.
"""
# RGB decoding is identical, yet equidistant entries can correspond to different row indices.
import csv,io,hashlib,zipfile,sys
from pathlib import Path
import scipy
import numpy as np
from scipy.spatial import cKDTree
from crop_edges import checked_package, panels, independent_rgb, path, box_result, digest,json,product
def palette(im):
 lut=np.median(im[24][179:1084,2606:2633],axis=1)[::-1].copy()
 lut[:4]=lut[4];lut[-3:]=lut[-4]
 assert np.array_equal(lut,np.rint(lut))
 return lut
def choices(rgb,lut):
 colors,inv=np.unique(rgb.reshape(-1,3),return_inverse=True,axis=0)
 inv=inv.ravel().reshape(rgb.shape[:2])
 q,t=cKDTree(lut).query(colors,workers=1)
 lo=np.zeros(len(t),dtype=int);hi=lo.copy();nt=lo.copy();avg=np.empty(len(t))
 pal=lut.astype('i')
 pc=(pal**2).sum(axis=1,dtype='i')
 for start in range(0,len(t),512):
  sl=slice(start,start+512)
  c=colors[sl].astype('i')
  dist=np.sum(c*c,axis=1,dtype='i')[:,None]+pc-2*(c@pal.T)
  best=dist.min(axis=1)
  assert np.all(np.rint(q[sl]**2).astype('i')==best)
  exact=dist==best[:,None]
  lo[sl]=exact.argmax(axis=1)
  hi[sl]=len(lut)-1-np.argmax(exact[:,::-1],axis=1)
  nt[sl]=exact.sum(axis=1)
  avg[sl]=(exact*np.arange(len(lut))[None,:]).sum(axis=1)/nt[sl]
 return colors,inv,dict(distance=q,t=t,lo=lo,hi=hi,nt=nt,avg=avg)
def evaluate(v,m):
 out=[]
 for x,y,b in product([448,449],[406,407],[511,512]):
  a=box_result(v,m,[x,y,667,b])
  out.append(dict(box=a['box'],vertical=[a['vertical'][k]['lag'] for k in ('global','per_transition')],
     horizontal=[a['horizontal'][k]['lag'] for k in ('global','per_transition')],
     r18_less_r21=a['vertical']['per_transition']['delta_18_minus_21']))
 return out
def rgb256(im):
 return hashlib.sha256(im.tobytes()).hexdigest()
def run(package,journal,dest):
 d=checked_package(package)
 im=panels(journal)
 colors=palette(im)
 n=len(colors)-1
 ids,inv,tbl={},{},{}
 with zipfile.ZipFile(package) as z:
  refs={int(a['fig']):a['sha_rgb'] for a in csv.DictReader(io.StringIO(z.read('fonti.csv').decode())) if a['versione']=='rivista'}
 for k in im:assert rgb256(im[k])==refs[k]
 for k in [24,26]:
  x0,y0,x1,y1=d['ritagli']['campi'][str(k)]
  rgb=im[k][y0:y1,x0:x1]
  ids[k],inv[k],tbl[k]=choices(rgb,colors)
 def pick(k,field):return tbl[k][field][inv[k]]
 called=d['campo24']['v']
 j=np.rint(called*n).astype(int)
 expected,ok=independent_rgb(im,d['ritagli']['campi']['24'],24)
 local=pick(24,'t')
 assert np.array_equal(expected,(local/n).astype('f'))
 assert np.array_equal(ok,d['campo24']['valido'])
 rgb=ids[24][inv[24]]
 assert np.array_equal(np.sqrt(np.sum((rgb-colors[j])**2,axis=2)),pick(24,'distance'))
 distinct_lut=(colors[local]!=colors[j]).any(axis=2)
 changed=local!=j
 ties=pick(24,'nt')>1
 assert not np.any(changed&~ties)
 def stats(region):
  return dict(n=int(region.sum()),tied=int((ties&region).sum()),different=int((changed&region).sum()),
   different_from_repeat_colors=int((changed&~distinct_lut&region).sum()),
   different_from_other_equal_distance=int((distinct_lut&region).sum()),
   max_difference_steps=int(abs(j-local)[region].max()),average_difference_steps=float(abs(j-local)[region].mean()))
 z=np.zeros_like(ok)
 z[406:512,448:667]=True
 evidence={'all':stats(np.ones_like(ok)),'valid':stats(ok),'box':stats(z&ok)}
 # Use a single observed index per RGB value, regardless of location. Exact transfer only to shared colors.
 by=np.full(len(ids[24]),-1)
 by[inv[24]]=j
 assert np.array_equal(by[inv[24]],j)
 def pack(c):return np.sum(c.astype(int)*[65536,256,1],axis=1)
 i24=pack(ids[24]);i26=pack(ids[26])
 assert (np.diff(i24)>0).all()
 hits=np.searchsorted(i24,i26).clip(0,len(i24)-1)
 shared=(i24[hits]==i26)
 i2=inv[26]
 _,mask26=independent_rgb(im,d['ritagli']['campi']['26'],26)
 known=shared[i2]&mask26
 unresolved=(~shared[i2])&mask26&(pick(26,'nt')>1)
 sy=d['registro']['dettagli']['26']['x0_y0_sx_sy'][3]
 info=dict(allowed=int(mask26.sum()),known_from_24=int(known.sum()),unresolved_ties=int(unresolved.sum()))
 variants={}
 for key in ('t','lo','hi','avg'):
  g=(pick(24,key)/n).astype('f')
  a=evaluate(g,ok)
  independent=(pick(26,key)/n).astype('f')
  mapped=(np.where(shared,by[hits],tbl[26][key])[i2]/n).astype('f')
  own=path(independent,mask26,sy)
  transfer=path(mapped,mask26,sy)
  variants[key]=dict(crops=a,native=own,common_map=transfer)
  print(key,[w['vertical'][1] for w in a],[(r['row'],round(r['start'],6)) for r in own['intervals']],[(r['row'],round(r['start'],6)) for r in transfer['intervals']])
 print(evidence,info)
 doc=dict(journal=digest(journal),package=digest(package),verified_figures=sorted(im),
  scipy=scipy.__version__,palette_entries=n+1,palette_unique=len(np.unique(colors,axis=0)),
  explanation='t uses the local spatial tree. lo and hi use the lowest and highest nearest row. avg averages all tied indices. common_map retains the published 24b index for colors present in both panels. The original per-pixel 26c field is not in the package.',
  masks=evidence,coverage_26=info,variants=variants,lab=evaluate(called,ok),code=digest(Path(__file__)))
 dest.write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
