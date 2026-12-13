"""Repeat the two short-pass scores with direct complex regressions and the original RF probes.
Sources: sound_umbra.txt, sound_umbra.py, pulse metadata in pulses.json. No frequency fit from a plot.
"""
# compute both time halves and the combined coefficient without the ranker's projections.
from sound_umbra import read_pass,injection,FREQ,OFFSETS,CENTERS,Path,np,unpack,json,filehash,PLAN,INJECT_PHASE
import sys
def direct(t,hz,y):
 total=np.zeros((17,y.shape[1]))
 ph=[]
 for ix in np.array_split(np.arange(len(t)),2):
  r=[]
  for j,h in enumerate(hz+OFFSETS):
   z=np.exp(2j*np.pi*h*t[ix])
   Q=np.column_stack([np.ones(len(z)),z,np.conj(z)])
   c,a,b=np.linalg.lstsq(Q,y[ix],rcond=None)[0]
   total[j]+=len(ix)*abs(c)**2
   r.append(len(ix)*c.conj()[:,None]*np.column_stack([a+b,1j*(a-b)]))
  ph.append(np.array(r))
 est=(ph[0]+ph[1])/total[:,:,None]
 v=np.linalg.norm(est.imag,axis=-1)
 amp=np.linalg.norm(est[0].real,axis=-1)
 d=v[0]/np.median(v[1:],axis=0)
 cs=np.einsum('ij,ij->i',ph[0][0].imag,ph[1][0].imag)/np.prod([np.linalg.norm(q[0].imag,axis=-1) for q in ph],axis=0)
 out=[]
 for j in CENTERS:
  orient=np.dot(est[0,j].imag,np.array([np.sin(INJECT_PHASE),np.cos(INJECT_PHASE)]))/v[0,j]
  wins=int(np.sum(d[j]>d[j+1:j+33]))
  near=int(np.sum(v[0,j]>v[1:,j]))
  ok=(v[0,j]>amp[j]) and (wins>=31) and (near==16) and cs[j]>=.8
  out.append([v[0,j],amp[j],cs[j],orient,d[j],wins,near,float(ok)])
 return np.array(out)
def verify(work,raw,src,out):
 j=json.loads(src.read_bytes());checks=[]
 for idx,day in enumerate(j['passes']):
  t,y,p,_=read_pass(work,raw,idx)
  levels=np.repeat(np.median(abs(y[:,CENTERS]),axis=0),33)
  for f,r in enumerate(day['records']):
   hz=FREQ[f];assert hz==r['hz']
   series=[(y,r['observed'],'measured')]
   for um,db in [(0,0),(100,0),(100,20),(1000,0)]:
    cases=next(x['cases'] for x in r['controls'] if x['spread'] and x['um']==um and x['db']==db)
    gain=injection(t,p,hz,um)[0]*levels[None,:]*10.**(db/20)
    series.append((y+gain,cases,str(um)+'um@'+str(db)+'dB'))
   for signal,rows,key in series:
    est=direct(t,hz,signal)
    ref=np.array([[v[k] for k in ('phase','amp','split','direction','local','spatial','offsets','passed')] for v in rows],float)
    err=abs(est-ref).max()
    assert err<1.e-7 and np.array_equal(est[:,5:],ref[:,5:])
    checks.append([idx,hz,key,float(err),int(sum(est[:,7]))])
   print(idx,hz,max(v[-2] for v in checks),len(checks)*8,flush=True)
 out.write_text(json.dumps(dict(source=filehash(src),n=len(checks)*8,checks=checks),allow_nan=False,default=unpack,indent=1)+'\n')
if __name__=='__main__':verify(*map(Path,sys.argv[1:]))

