"""Exact finite grid of motion and carrier angles in two observed recordings.
https://github.com/kravtsovd/giza-radar-check/issues/28#issuecomment-7674057976
See sound_curve_plan.txt for the locked grid. These are sensitivity controls, not extra data.
"""
# cache the linear three-column fit before evaluating nonlinear gates.
from scipy.special import jv
from scipy.linalg.blas import zgemm
from motion_io import data,DAYS,PLAN,INJECT_PHASE,CENTERS,unpack,filehash,metric,ROOT
from sound_radar import FREQ,OFFSETS,boundaries
from pathlib import Path
import numpy as np
import time,sys,json
UM=np.array([0.,.25,.5,1.,2.,4.,6.,8.,10.,15.,20.,30.,50.,75.,100.])
DB=np.arange(-20.,21.,10.)
ANG=np.arange(8)*np.pi/4.
MO=ANG+INJECT_PHASE
RETURN=(10**(DB[:,None]/20.)*np.exp(1j*ANG[None,:])).ravel()
ORD=np.arange(-5,6,dtype=int)
def design(t,hz):
 w=(hz+OFFSETS[:,None])*(2*np.pi)*t
 X=np.stack([np.ones_like(w),np.cos(w),np.sin(w)],axis=1)
 H=np.linalg.inv(np.einsum('icp,idp->icd',X,X))
 return np.einsum('icd,idp->icp',H,X)
def weights(k):
 # Jacobi-Anger at peak phase below 0.041 radians. Verify against the exact exponential.
 u=(UM[:,None,None]/1000.)*k
 m=jv(ORD[None,None,:],u)*np.exp(1j*MO[None,:,None]*ORD[None,None,:])
 h=np.linspace(0.,2.*np.pi,361)
 e=np.exp(1j*h[:,None]*ORD[None,:])
 y=np.exp(1j*u*np.sin(h[None,None,:]+MO[None,:,None]))
 z=np.einsum('uph,th->upt',m,e)
 err=float(np.max(abs(z-y)))
 assert err<5e-12
 return m.reshape(-1,len(ORD)),err
def templates(t,y,k):
 ids,cut=boundaries(t,2.)
 cols=CENTERS
 lev=np.median(abs(y[:,cols]),axis=0).astype(float)
 for f,hz in enumerate(FREQ):
  samples=[];sources=[]
  for a,b in zip(ids,ids[1:]):
   x=t[a:b]
   H=design(x,hz)
   o=np.exp(2j*np.pi*hz*x[:,None]*ORD[None,:])
   w=np.column_stack([y[a:b][:,cols]/lev[None,:],o])
   a1=zgemm(1.,H.reshape(-1,len(x)),w).reshape(len(OFFSETS),3,-1)
   samples.append(a1[:,:,:len(cols)])
   sources.append(a1[:,:,len(cols):,None])
  yield f,ids,cut,np.array(samples),np.array(sources)
def product(U,V):
 return U.conj()*V
def solve(base,inj,ids,cut):
 # shape (block,offset,regressor,cell) and (block,offset,regressor,harmonic,1 or cell).
 # Expand the product in the unknown complex return amplitude. Integrate over time first.
 a=base[:,:,0,:]
 b=base[:,:,:, :]
 g=inj[:,:,0,:,:]
 h=inj
 wt=np.diff(ids)
 z=[]
 for block in (slice(None,cut),slice(cut,None)):
  w=wt[block]
  p0=np.einsum('b,bfs,bfcs->fcs',w,a[block].conj(),b[block])
  p1=np.einsum('b,bfs,bfcns->fcns',w,a[block].conj(),h[block])
  p2=np.einsum('b,bfns,bfcs->fcns',w,g[block].conj(),b[block])
  p3=np.einsum('b,bfns,bfcms->fcnms',w,g[block].conj(),h[block])
  z.append((p0,p1,p2,p3))
 return z
def shape_terms(z,coeff):
 out=[]
 for p0,p1,p2,p3 in z:
  one=np.einsum('fcns,tn->tfcs',p1,coeff)
  two=np.einsum('fcns,tn->tfcs',p2,coeff.conj())
  three=np.einsum('fcnms,tn,tm->tfcs',p3,coeff.conj(),coeff,optimize=False)
  out.append((p0,one,two,three))
 return out
def gains(q,indices):
 # (level and angle, displacement and motion angle, offset frequency, quadrature, cell)
 u=RETURN[indices,None,None,None,None]
 def half(v):
  p0,p1,p2,p3=v
  return p0+u*p1+u.conj()*p2+abs(u)**2*p3
 x,y=[half(v) for v in q]
 s=x+y
 assert np.max(abs(s[:,:,:,0,:].imag))/np.max(s[:,:,:,0,:].real)<1.e-10 and np.min(s[:,:,:,0,:].real)>0.
 est=s[:,:,:,1:,:]/s[:,:,:,0:1,:].real
 ph=np.linalg.norm(est.imag,axis=3)
 ratio=ph[:,:,0,:]/np.median(ph[:,:,1:,:],axis=2)
 return dict(local=ratio,phase=ph[:,:,0,:],cos=metric(x[:,:,0,1:,:].imag.transpose(0,1,3,2),y[:,:,0,1:,:].imag.transpose(0,1,3,2)),
  direction=metric(est[:,:,0,:,:].imag.transpose(0,1,3,2),np.tile(np.c_[np.sin(MO),np.cos(MO)],(len(UM),1))[None,:,None,:]),
  amp=np.linalg.norm(est[:,:,0,:,:].real,axis=2),band=(ph[:,:,1:,:]<ph[:,:,0:1,:]).all(axis=2))
def monitor(terms,coeff):
 z=shape_terms(terms,coeff)
 return gains(z,np.arange(len(RETURN)))
def reshape(V):
 return V.reshape(len(DB),8,len(UM),8,*V.shape[2:])
def gate(x,adj):
 wins=(x['local'][...,None]>adj).sum(axis=-1)
 flag=[x['phase']>x['amp'],wins>=31,x['band'],x['cos']>=.8]
 ok=np.logical_and.reduce(flag)
 blank=reshape(ok)[:,:,0]
 assert np.all(blank==blank[:,:,[0]])
 hit=reshape(ok & (x['direction']>=.8))&~blank[:,:,None,:,:]
 hit[:,:,0]=False
 return hit,blank[:,:,0,:],dict(flags=flag,wins=wins,ok=ok)
def compare(ref,x,o,hit,blank):
 n=0;errors=[]
 for r,row in enumerate(ref):
  for q in row['cases']:
   db=np.flatnonzero(DB==q['db'])[0];u=np.flatnonzero(UM==q['um'])[0]
   assert blank[db,0,r]==q['static']['passed'] and hit[db,0,u,0,r]==q['pass_positive']
   for ix,side in [(0,'static'),(u,'added')]:
    p=(db*8,ix*8,r)
    assert o['wins'][p]==q[side]['neighbors']
    assert [bool(v[p]) for v in o['flags']]==q[side]['gates']
    errors.append(abs(x['local'][p]-q[side]['local']))
    if ix:errors.append(abs(x['direction'][p]-q['direction']))
    n+=1
 assert max(errors)<1.e-7
 return dict(tests=n,max_error=max(errors))
def summarize(bits,blanks):
 # Two dates by frequency, db, return angle, excursion, motion phase, site.
 u=np.array(bits)
 assert u.shape==(2,len(FREQ),len(DB),8,len(UM),8,len(CENTERS))
 counts=u.sum(axis=(3,5))
 # 64 phase choices per date. Their product is the exact independent enumeration.
 numerator=counts[0]*counts[1]
 same=(u[0]&u[1]).sum(axis=(2,4))
 z=np.array(blanks)
 false=z.mean(axis=(0,1,3,4))
 independent=numerator.mean(axis=(0,3))/4096.
 locked=same.mean(axis=(0,3))/64.
 rc=[]
 for ix,db in enumerate(DB):
  good=np.flatnonzero((np.minimum.accumulate(independent[ix,::-1])[::-1]>=.8)&(false[ix]<.025))
  rc.append(dict(db=db,cut_um=UM[good[0]] if len(good) else None,false_rate=false[ix],independent=independent[ix],
    synchronized=locked[ix],frequency_mean=numerator[:,ix,:,:].mean(axis=2)/4096.,
    frequency_cut=[next((UM[j] for j in range(len(UM)) if np.min(row[j:])>=.8 and false[ix]<.025),None)
                   for row in numerator[:,ix,:,:].mean(axis=2)/4096.]))
 return dict(summary=rc,per_date_recovery_out_of_64=counts,simultaneous_out_of_64=same,static_count_out_of_8=z.sum(axis=3))
def write_curve(results,out,more):
 r=dict(rule_sha256=filehash(ROOT/'sound_curve_plan.txt'),freq_hz=FREQ,excursions_um=UM,level_db=DB,return_phase=ANG,motion_phase=MO,
  dimension_order='date if present / frequency / dB / excursion if present / site',
  convention='The zero row is stationary and cannot count as motion. Fractions enumerate a grid of deterministic additions. They are not survey coverage or population probabilities.',
  sites=PLAN['sites'],**results,**more)
 tmp=out.with_suffix('.part')
 tmp.write_text(json.dumps(r,allow_nan=False,default=unpack,separators=(',',':'))+'\n')
 tmp.replace(out)
 for row in results['summary']:
  print(row['db'],row['cut_um'],round(row['false_rate'],4),np.round(row['independent'],3),flush=True)
def run(work,local,out):
 prior=json.loads(local.read_bytes())
 bits=[];static=[];qa=[];src=[]
 for j,day in enumerate(DAYS):
  t,y,k,info=data(work,day)
  src.append(info)
  coeff,err=weights(k)
  bb=[];fs=[]
  for f,ids,cut,samp,inj in templates(t,y,k):
   hz=FREQ[f]
   rows=[r for r in prior['results']['2.0'][j]['records'] if r['hz']==hz]
   assert [r['site'] for r in rows]==PLAN['sites']
   adj=np.array([r['neighbors'] for r in rows])
   est=monitor(solve(samp,inj,ids,cut),coeff)
   h,b,o=gate(est,adj[None,None,:,:])
   stat=compare(rows,est,o,h,b)
   bb.append(h);fs.append(b)
   qa.append(dict(day=day,hz=hz,series_error=err,**stat))
   print(day,hz,stat,flush=True)
  bits.append(bb);static.append(fs)
 write_curve(summarize(bits,static),out,dict(validation=qa,inputs=src,local_source=filehash(local),model='Single trace point. Neighbors fixed at observed values.'))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

