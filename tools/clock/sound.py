"""Audible signal on its own clock. The file is available from the authors' public website.
Run python sound.py Sound_1.wav from the output folder. Design and limits in sound_plan.txt.
"""
# repeated digital samples must never be treated as independent measurement time.
from pathlib import Path
import sys,json,hashlib,wave
import numpy as np
SRC='https://www.harmonicsar.com/HarmonicSAR/Sound_1.wav'
HASH='e4f47e7c4d3930d86751c058ebcb5d6e7632c6b697d84989700553917d9d6f25'
H=Path(__file__).resolve().parent
FREQ=[4.32,12.96,13.32,38.88,432.]
def digest(p):
 return hashlib.sha256(p).hexdigest()
def pcm(file):
 assert digest(file.read_bytes())==HASH
 with wave.open(str(file),'rb') as f:
  assert f.getnchannels()==1 and f.getsampwidth()==2
  fs=f.getframerate();n=f.getnframes()
  raw=f.readframes(n)
 assert n==30000 and fs==1189 and len(raw)==2*n
 m=next(k for k in range(1,n+1) if n%k==0 and raw==raw[:2*k]*(n//k))
 x=np.frombuffer(raw,dtype='<i2').astype(float)
 assert m==10000
 pieces=[digest(raw[i:i+2*m]) for i in range(0,2*n,2*m)]
 return fs,x[:m],dict(url=SRC,sha256=HASH,samples=n,sample_rate_hz=fs,shortest_exact_tiling_samples=m,tiling_sha256=pieces,seconds_per_piece=m/fs,total_s=n/fs)
def fit(x,A):
 q=np.linalg.lstsq(A,x,rcond=None)[0]
 y=(A*q).sum(axis=1)
 return q,1.-np.sum((y-x)**2)/np.sum((x-x.mean())**2)
def unit(v):
 return v/max(np.linalg.norm(v),1e-16)
def score(x,fs,f):
 t=np.arange(len(x))/fs
 A=np.stack((np.ones(len(t)),np.cos(2*np.pi*t*f),np.sin(2*np.pi*t*f)),axis=1)
 c,v=fit(x,A);out={'hz':f,'fraction':float(v),'amplitude_counts':float(np.linalg.norm(c[1:]))}
 for n in (2,4):
  ix=np.split(np.arange(len(t)),n)
  pairs=np.array([fit(x[r],A[r])[0] for r in ix])
  ang=np.stack([unit(r[1:]) for r in pairs])
  out[str(n)]=dict(cosines=(ang@ang.T).tolist(),amplitudes_counts=np.linalg.norm(pairs[:,1:],axis=1).tolist(),
     phase_rad=np.arctan2(pairs[:,2],pairs[:,1]).tolist(),direction_resultant=float(np.linalg.norm(ang.mean(0))))
  if n==2:
   out['test_gain_same_training_intercept']=[]
   out['test_gain_against_training_mean']=[]
   for i,p in enumerate(pairs):
    w=ix[1-i];pred=(A[w]*p).sum(axis=1)
    err=np.sum((x[w]-pred)**2)
    out['test_gain_same_training_intercept'].append(float(1-err/np.sum((x[w]-p[0])**2)))
    out['test_gain_against_training_mean'].append(float(1-err/np.sum((x[w]-x[ix[i]].mean())**2)))
   out['split_cos']=float(ang[0]@ang[1])
 return out
def scan(x,fs):
 # integer millihertz frequencies allow exact DFT sums with no bin interpolation.
 n=len(x);length=fs*1000
 trial=np.arange(3820,4821)
 orders=np.arange(1,21)
 K=trial[:,None]*orders
 t=np.arange(n)/fs
 X=x-x.mean()
 V=np.fft.rfft(X,n=length)[K]
 W=np.fft.rfft(np.ones(n),n=length)
 r=W[K];s=W[2*K]
 aa=(n+s.real)/2-r.real**2/n
 bb=(n-s.real)/2-r.imag**2/n
 ab=-s.imag/2+r.real*r.imag/n
 u,v=V.real,-V.imag
 frac=(bb*u*u+aa*v*v-2*ab*u*v)/(aa*bb-ab*ab)/np.dot(X,X)
 maxerr=0.
 for i in (0,251,500,764,1000):
  for j in range(20):
   a=2*np.pi*t*K[i,j]/1000.
   direct=fit(x,np.stack([np.ones(n),np.cos(a),np.sin(a)],axis=1))[1]
   maxerr=max(abs(direct-frac[i,j]),maxerr)
 assert maxerr<1e-12
 p=int(np.flatnonzero(trial==4320)[0])
 def row(indices):
  S=frac[:,indices].sum(axis=1)
  best=int(np.argmax(S));d=S[p]
  return dict(sum_fractions=float(d),rank_descending=int(1+(S>d).sum()),n=len(S),best_mhz=int(trial[best]),best=float(S[best]),median=float(np.median(S)),
    nearest={str(k):float(v) for k,v in zip(trial,S) if abs(k-4320) in (0,1,2,5,10,20,50,100)},
    grid=S.tolist())
 return dict(grid_mhz=[3820,4820,1],h1_h20_at_4320_mhz=frac[p].tolist(),max_abs_error_100_checks=float(maxerr),
      excluding_known_3_9=row(~np.isin(orders,[3,9])),all_20=row(orders>0))
def spectrum(x,fs):
 x=x-x.mean();n=len(x)
 p=2*abs(np.fft.rfft(x))**2;p[[0,-1]]*=.5
 p/=p.sum()
 idx=(-p).argsort()[:32]
 return dict(step_hz=fs/n,top=[{'index':int(k),'hz':float(k*fs/n),'fraction':float(p[k])} for k in idx],
             share_12_14_5=float(p[(np.arange(len(p))*fs/n>=12)&(np.arange(len(p))*fs/n<=14.5)].sum()),
             share_38_40=float(p[(np.arange(len(p))*fs/n>=38)&(np.arange(len(p))*fs/n<=40)].sum()))
if __name__=='__main__':
 fs,x,meta=pcm(Path(sys.argv[1]))
 result=dict(source=meta,plan_sha256=digest((H/'sound_plan.txt').read_bytes()),single_period=spectrum(x,fs),
             probes=[score(x,fs,h) for h in FREQ],harmonics=scan(x,fs))
 Path("sound_audit.json").write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
 print(meta['seconds_per_piece'],meta['tiling_sha256'][0],result['single_period']['top'][:2])
 for z in result['probes']:print(z['hz'],round(z['fraction'],8),round(z['split_cos'],4),round(z['4']['direction_resultant'],5),[round(x,7) for x in z['test_gain_against_training_mean']])
 for nm in ('excluding_known_3_9','all_20'):
  z=result['harmonics'][nm];print(nm,z['sum_fractions'],z['rank_descending'],z['best_mhz'],z['median'])
