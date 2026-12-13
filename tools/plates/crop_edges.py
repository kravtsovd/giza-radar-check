"""Follow-up to Canini's public comparison of Figure 24b, 13 December 2026.
https://www.accadradinuovo.com/Lab/giza_sar_verifica_en.html#confronto
https://github.com/kravtsovd/giza-radar-check/issues/8#issuecomment-7673024892
"""
# never change the underlying mask after a box has been selected.
from pathlib import Path
from itertools import product
import json,sys,numpy as np
from decompose import parts,corr
from repeat24 import checked_package
from paired import HERE,digest,panels,independent_rgb
from enlargements import readback
BOX={'25':[378,269,595,409],'26':[449,407,667,511],'27':[274,415,781,727]}
def plain(z,k):
 return float(np.sum(z[:-k]*z[k:])/np.sum(z*z))
def box_result(a,m,box):
 x,y,r,b=box
 v=a[y:b,x:r];mask=m[y:b,x:r]
 field={}
 for ax,n in enumerate(('vertical','horizontal')):
  method=readback(v,mask,ax,1.,True)
  t=parts(v if not ax else v.T,mask if not ax else mask.T)
  result={}
  for name,z in (('global',t[0]),('per_transition',t[2])):
   info=method[name]['main']
   # A non-FFT calculation over the entire search window for each crop.
   lo,hi=method[name]['limits'][0]
   a0=np.array([plain(z,k) for k in range(lo,hi+1)])
   assert np.argmin(a0)+lo==info['lag']
   assert max(abs(a0-np.array(method[name]['values'][lo:hi+1])))<1.e-9
   result[name]=dict(**info,delta_18_minus_21=plain(z,18)-plain(z,21))
  field[n]=result
 return dict(box=box,n=int(mask.sum()),**field)
def path(v,mask,sy):
 x,m,h=parts(v,mask)
 lo,hi=round(3/sy),round(75/sy)
 assert [lo,hi]==[16,401]
 # All lags share the same positive divisor. Their numerators are quadratic in the removed fraction f.
 xx=corr(x,x,hi);xm=corr(x,m,hi);mx=corr(m,x,hi);mm=corr(m,m,hi)
 Q=np.stack([xx,-xm-mx,mm],axis=1)/xx[0]
 ids=np.arange(lo,hi+1)
 def score(f):return Q[ids,0]+f*(Q[ids,1]+f*Q[ids,2])
 # Only roots between the active lag and a challenger can change the next winner.
 active=lo+int(score(0.).argmin());left=0.;intervals=[]
 for _ in range(len(ids)*2):
  roots=[1.]
  for v0,v1,v2 in Q[ids]-Q[active]:
   if v2==0.:
    if v1!=0 and left+1.e-10<-v0/v1<1.:roots.append(-v0/v1)
   else:
    d=v1*v1-4*v2*v0
    if d>=0:
     q=-.5*(v1+np.copysign(np.sqrt(d),v1))
     if q:
      roots.extend(w for w in (q/v2,v0/q) if left+1.e-10<w<1.)
  right=min(roots)
  test=(left+right)/2
  assert int(score(test).argmin())+lo==active
  z=x-test*m
  diff=plain(z,active)-score(test)[active-lo]/(Q[0,0]+test*Q[0,1]+test*test*Q[0,2])
  assert abs(diff)<1.e-9
  intervals.append(dict(start=float(left),end=float(right),row=int(active),mapped=float(active*sy),direct_error=abs(float(diff))))
  if right==1:break
  left=right;active=lo+int(score(min(1.,right+1.e-9)).argmin())
 assert intervals[-1]['end']==1.
 for f in np.linspace(0.,1.,1001):
  winners=[p for p in intervals if p['start']-1e-10<=f<=p['end']+1e-10]
  assert int(score(f).argmin())+lo in [p['row'] for p in winners]
 return dict(scale=sy,limits=[lo,hi],intervals=intervals)
def short(s):
 return [s[k][j]['lag'] for k in ('vertical','horizontal') for j in ('global','per_transition')]
def main(package,journal,out):
 d=checked_package(package)
 im=panels(journal)
 field=d['campo24'];v=field['v'];m=field['valido']
 rgb,mask=independent_rgb(im,d['ritagli']['campi']['24'],24)
 assert np.array_equal(m,mask)
 def compare(box):
  x=box_result(v,m,box);y=box_result(rgb,mask,box)
  print(box,short(x),short(y),round(x['vertical']['per_transition']['delta_18_minus_21'],7))
  return dict(lab=x,redigitized=y)
 pairs={}
 for label,target in BOX.items():
  r=d['registro']['dettagli'][label]
  a,b,sx,sy=r['x0_y0_sx_sy']
  w,h=r['estensione']
  bounds=np.array([a,b,a+w,b+h])
  nearest=np.rint(bounds).astype(int).tolist()
  inside=np.r_[np.ceil(bounds[:2]),np.floor(bounds[2:])].astype(int).tolist()
  assert inside==target
  pairs[label]=dict(edges=bounds.tolist(),nearest=compare(nearest),inward=compare(inside))
 mixed=[]
 for x,y,b in product([448,449],[406,407],[511,512]):
  q=compare([x,y,667,b])
  mixed.append(q)
 zoom,ok=independent_rgb(im,d['ritagli']['campi']['26'],26)
 intervals=path(zoom,ok,d['registro']['dettagli']['26']['x0_y0_sx_sy'][3])
 print(intervals)
 doc=dict(journal=digest(journal),package=digest(package),ordering='Most negative normalized lagged sum. Negative difference favors 18 against 21.',
   pairs=pairs,mixed_26=mixed,detail_26=intervals,code=digest(Path(__file__)))
 out.write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
