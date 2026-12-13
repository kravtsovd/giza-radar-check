"""Test an amplitude-independent spatial rank, preserving the original failed spatial gate.
https://github.com/kravtsovd/giza-radar-check/issues/28#issuecomment-7673542660
Usage: python sound_local.py work_dir sound_radar.json sound_local.json
"""
# weighting by a large steady return can suppress the apparent motion in a mixed cell.
import json,sys, numpy as np
from pathlib import Path
import sound_radar as sr
from motion_io import ROOT, CENTERS, DAYS, INJECT_PHASE, data, filehash, unpack, PLAN
from sound import FREQ
def direct(times,y,hz,width):
 i,j=np.unique(np.floor(times/width),return_index=True)
 if times[-1]-times[j[-1]]<width/2:j=j[:-1]
 cut=j[np.argmin(abs(times[j]-times[-1]/2))]
 edges=list(j)+[len(times)]
 weight=0.
 gains=np.zeros((2,y.shape[1],2),complex)
 sides=np.zeros((y.shape[1],2))
 for a,b in zip(edges,edges[1:]):
  f=2*np.pi*hz*times[a:b]
  x=np.column_stack([np.ones(len(f)),np.exp(1j*f),np.exp(-1j*f)])
  c,u,v=np.linalg.lstsq(x,y[a:b],rcond=None)[0]
  weight=weight+(b-a)*np.abs(c)**2
  z=(b-a)*c.conj()[:,None]*np.stack([u,v],axis=1)
  gains[int(a>=cut)]+=np.stack([z[:,0]+z[:,1],1j*(z[:,0]-z[:,1])],axis=1)
  sides+=abs(z)
 theta=gains.sum(axis=0)/weight[:,None]
 split=(gains.imag[0]*gains.imag[1]).sum(axis=1)/np.prod(np.linalg.norm(gains.imag,axis=2),axis=0)
 c=theta[:,0];s=theta[:,1]
 return theta,split,dict(coherent_positive=abs(c-1j*s)/2,coherent_negative=abs(c+1j*s)/2,
        incoherent_abs=sides/weight[:,None])
def inspect(t,y,k,width,raw):
 est,split,design=sr.effects(t,y,k,width)
 a=np.linalg.norm(est.imag,axis=-1)
 local=a[:,0,:]/np.median(a[:,1:,:],axis=1)
 ori={};out=[]
 for r in raw:
  g=r['site'];hz=r['hz']
  idx=PLAN['sites'].index(g);j=FREQ.index(hz)
  p=CENTERS[idx]
  pad=local[j,p+1:p+33]
  def test(z,before):
   wins=np.sum(local[j,z]>pad)
   assert abs(a[j,0,z]-before['phase_rad'])<1e-8
   assert np.max(abs(a[j,1:,z]-before['off_phase_rad']))<1e-8
   gates=[np.linalg.norm(est[j,0,z].real)<a[j,0,z],bool(wins>=31),
          np.max(a[j,1:,z])<a[j,0,z],split[j,0,z]>=.8]
   assert before['gates'][0]==gates[0] and before['gates'][2:]==gates[2:]
   assert (np.sum(a[j,0,p+1:p+33]<a[j,0,z])>=31)==before['gates'][1]
   return dict(local=local[j,z],neighbors=wins,gates=gates,passed=all(gates))
  d=dict(hz=hz,site=g,neighbors=pad,measured=test(p,r['observed']),cases=[])
  signed=np.array([np.sin(INJECT_PHASE),np.cos(INJECT_PHASE)])
  for s in r['controls']:
   level=s['db']
   fixed=test(sr.maps()[(level,0,0)]+idx,s['stationary'])
   for b in s['trials']:
    um=b['um'];o=sr.maps()[(level,um,hz)]+idx
    moved=test(o,b['moving'])
    vec=est[j,0,o].imag
    co=vec.dot(signed)/np.linalg.norm(vec)
    assert abs(co-b['direction_cos'])<1.e-8
    d['cases'].append(dict(db=level,um=um,static=fixed,added=moved,direction=co,
       pass_positive=bool(co>=.8 and moved['passed'] and not fixed['passed'])))
  out.append(d)
 for j,g in [(0,0),(1,5),(4,7)]:
  c=CENTERS[g]
  cols=c+np.array([0,1,15,32])
  val,co,side=direct(t,np.asarray(y[:,cols],complex),FREQ[j],width)
  err=abs(val-est[j,0,cols]).max();dcos=abs(co-split[j,0,cols]).max()
  assert err<1.e-7 and dcos<1.e-7
  ori[PLAN['sites'][g]]=dict(hz=FREQ[j],max_absolute=err,max_split_difference=dcos,
              columns=cols,**side)
 return dict(design=design,records=out,independent_complex_fit=ori)
def collate(days):
 a,b=(d['records'] for d in days)
 assert len(a)==len(b)==40
 scores=[]
 for first,second in zip(a,b):
  assert first['site']==second['site'] and first['hz']==second['hz']
 for f in [None,*FREQ]:
  pairs=[(p,q) for p,q in zip(a,b) if f is None or p['hz']==f]
  v=[t for x in pairs for t in x]
  score=dict(hz=f,n=len(v),singles=[(i,x['site'],x['hz']) for i,y in enumerate([a,b]) for x in y
                    if (f is None or f==x['hz']) and x['measured']['passed']],
       pairs=[(p['site'],p['hz']) for p,q in pairs if p['measured']['passed'] and q['measured']['passed']],controls=[])
  for index,(db,um) in enumerate([(d,u) for d in sr.DB for u in sr.UM]):
   series=[z['cases'][index] for z in v]
   assert all(z['db']==db and z['um']==um for z in series)
   paired=sum(p['cases'][index]['pass_positive'] and q['cases'][index]['pass_positive'] for p,q in pairs)
   stationary=sum(z['static']['passed'] for z in series)
   score['controls'].append(dict(db=db,um=um,false_positive=stationary,passed_gates=np.sum([z['added']['gates'] for z in series],axis=0),single_recovery=sum(z['pass_positive'] for z in series),pairs=paired,condition=bool(paired>=32 and stationary<=2) if f is None and um==100 else None))
  scores.append(score)
 return scores
def run(work,base,out):
 prior=json.loads(base.read_bytes())
 results={};summary={}
 for width in ['2.0','0.25']:
  res=[]
  for ref,day in zip(prior['passes'],DAYS):
   t,y,k,info=data(work,day)
   assert info['series']==ref['source']['series']
   res.append(inspect(t,y,k,float(width),ref['probes'][width]['rows']))
  results[width]=res
  summary[width]=collate(res)
  print(width,json.dumps(summary[width][0],default=unpack))
 out.write_text(json.dumps(dict(source=filehash(base),method=filehash(Path(__file__)),rule=filehash(ROOT/'sound_recheck.txt'),
  summary=summary,results=results),allow_nan=False,separators=(',',':'),default=unpack)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

