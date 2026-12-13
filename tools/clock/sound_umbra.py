"""Earlier acquisition check for the acoustic hypotheses.
See sound_umbra.txt, issue 28. Requires two open Umbra CPHD products, the valid pulse
indices in timing.py, pulse metadata from fetch.py, and ../replay on the Python path.
"""
# the -1 sign in these two products is opposite to the later +1 records.
from motion_io import *
from native import C,core,hann,fft,ET
from pull import positions,sample
from timing import vectors
from sound import FREQ
from sound_radar import OFFSETS
from sound_footprint import taper
from scipy.linalg.blas import zgemm
import sys
HASH=['7cf0faf6a83d6b38077fd9fbbfd0f0f257b30e25b20a00d353c05ef403b1225d',
      '1153c9b3aba6b697cd53e311189ef83c6aa4e7fb21d829ae66a46f6593c5eb56']
DB=[0,20];UM=[0,1,100,1000]
def read_pass(work,raw,j):
 name=['umbra-cphd-feb7','umbra-cphd-feb8'][j]
 item,ix,tx,rx,F=vectors(name,work)
 folder=work/name
 xml=ET.parse(folder/'source.xml')
 for e in xml.iter():e.tag=e.tag.split('}')[-1]
 path=raw/Path(item['url']).name
 assert filehash(path)==HASH[j]
 layout=item['layout']
 assert layout['stride']==240 and xml.findtext('Global/SGN')=='-1'
 assert xml.findtext('Data/SignalArrayFormat')=='CF8' and xml.findtext('Global/DomainType')=='FX'
 assert int(xml.findtext('Data/Channel/SignalArrayByteOffset'))==0
 head=dict(r.split(' := ',1) for r in (folder/'header.bin').read_bytes().split(b'\x0c')[0].decode().splitlines() if ' := ' in r)
 ns=int(xml.findtext('Data/Channel/NumSamples'));count=layout['count']
 assert 8*ns*count==int(head['SIGNAL_BLOCK_SIZE'])
 off=int(head['SIGNAL_BLOCK_BYTE_OFFSET'])
 f=float(xml.findtext('Channel/Parameters/FxC'))
 bw=float(xml.findtext('Channel/Parameters/FxBW'))*.6
 p=np.memmap(folder/'pvp.bin',mode='r',dtype='>f8').reshape(-1,30)[ix]
 def prop(k):
  el=xml.find('PVP/'+k)
  assert el.findtext('Format')=='F8'
  return p[:,int(el.findtext('Offset'))]
 f0=prop('SC0');df=prop('SCSS');m=ns//2
 assert np.max(abs(f0+m*df-f))<.00001 and np.min(df)>0
 assert np.all((prop('FX1')<f-bw/2)&(prop('FX2')>f+bw/2))
 h=int(np.ceil(bw*.5/df.min()))
 assert h==int(np.ceil(bw*.5/df.max()))
 xyz=core.ecef(positions().reshape(-1,3))[0]
 def pos(k):return F(k+'Pos','X=F8;Y=F8;Z=F8;')[ix]
 srp=pos('SRP')
 delay=0.
 for k in ('Tx','Rcv'):
  r=pos(k)
  delay=delay+np.linalg.norm(r[:,None]-xyz,axis=2)-np.linalg.norm(r-srp,axis=1)[:,None]
 assert ((delay/C>prop('TOA1')[:,None])&(delay/C<prop('TOA2')[:,None])).all()
 u=delay*(df/C)[:,None]
 assert abs(u).max()<.45
 phase=np.exp((2j*np.pi*f/C)*delay)
 time=(tx+rx)*.5
 t=time-time[0]
 signals=np.memmap(path,dtype='>c8',offset=off,mode='r',shape=(count,ns))
 n=fft.next_fast_len(12*(2*h+1))
 cols=np.arange(-h,h+1)
 out=np.empty((len(ix),264),complex)
 probes=[]
 for lo in range(0,len(ix),36):
  sl=slice(lo,min(len(ix),lo+36))
  z=signals[ix[sl],m-h:m+h+1].astype(np.complex128).conj()
  win=hann((2*df[sl,None]/bw)*cols)
  z*=win/win.sum(axis=1,keepdims=True)
  a=np.zeros((len(z),n),complex)
  a[:,cols]=z
  w=fft.ifft(a,axis=1,norm='forward',overwrite_x=True,workers=1)
  out[sl]=sample(w,u[sl]*n)*phase[sl]
  if lo//36 in (0,len(ix)//72,(len(ix)-1)//36):
   for jx in (0,len(z)-1):
    i=lo+jx
    test=np.arange(0,264,4)
    ref=np.exp((2j*np.pi/C)*delay[i,test,None]*(f0[i]+df[i]*(m+cols[None,:])))
    truth=np.einsum('ij,j->i',ref,z[jx])
    err=np.linalg.norm(out[i,test]-truth)/np.linalg.norm(truth)
    probes.append(dict(index=int(ix[i]),cells=len(test),error=err))
    assert err<1.e-4,err
 assert np.isfinite(out).all()
 info=dict(url=item['url'],sha256=HASH[j],n_pulses=len(ix),invalid=count-len(ix),span_s=np.ptp(t),fc_hz=f,
    bandwidth_hz=bw,rf_spacing_hz=[min(df),max(df)],time_utc=layout['time_origin'],first_s=time[0],last_s=time[-1],
    two_way_relative_path_m=[delay.min(),delay.max()],nfft=n,rf_checks=probes)
 print(name,len(ix),t[-1],'error',max(q['error'] for q in probes),flush=True)
 return t,out,dict(f=f,df=df,bw=bw,h=h,d=delay),info
def injection(t,p,hz,um):
 d=p["d"]
 dx=2.e-6*um*np.sin(2.*np.pi*hz*t+INJECT_PHASE)
 off=d-np.repeat(d[:,CENTERS],33,axis=1)+dx[:,None]
 df=p["df"];N=2*p['h']-1
 q=(df/p['bw'])[:,None]
 w=taper(off*(df/C)[:,None],N,q)/taper(np.zeros_like(q),N,q)
 add=w*np.exp((2j*np.pi*p['f']/C)*off)
 # Check the ideal full-band injected point against a direct Hann-weighted sum.
 ind=np.ix_([0,len(t)//4,len(t)//2,len(t)-1],[0,1,2,9,22,33,55,93,105,116,223,251,263])
 grid=np.arange(-p['h'],p['h']+1)
 f=df[ind[0].ravel(),None]*grid[None,:]
 r=hann(2*f/p['bw'])
 ph=np.exp((2j*np.pi/C)*off[ind][:,:,None]*(f[:,None,:]+p['f']))
 z=np.einsum('bf,bkf->bk',r/r.sum(axis=1,keepdims=True),ph)
 err=float(np.max(abs(add[ind]-z)))
 assert err<2.e-8
 return add,err
def basis(t,hz):
 out=[]
 for idx in np.array_split(np.arange(len(t)),2):
  x=t[idx]
  angle=(2*np.pi)*(hz+OFFSETS[:,None])*x
  M=np.stack([np.ones_like(angle),np.cos(angle),np.sin(angle)],axis=1)
  assert max(np.linalg.cond(M))<5
  gram=np.einsum('fxt,fyt->fxy',M,M)
  H=np.einsum('fxy,fyt->fxt',np.linalg.inv(gram),M)
  assert abs(np.einsum('fxt,fyt->fxy',H,M)-np.eye(3)).max()<1.e-10
  out.append((idx,H))
 return out
def terms(fit,sig):
 v=[]
 for idx,H in fit:
  z=zgemm(1.,H.reshape(-1,len(idx)),sig[idx])
  v.append(z.reshape(len(OFFSETS),3,8,33))
 return np.array(v)
def test(fit,q):
 sizes=np.array([len(u) for u,H in fit])[:,None,None,None]
 carrier=q[:,:,0,:,:]
 powers=np.sum(sizes*abs(carrier)**2,axis=0)
 weights=(sizes*carrier.conj())[:,:,None]*q[:,:,1:3]
 est=np.sum(weights,axis=0)/powers[:,None]
 z=np.moveaxis(est,1,-1)
 phase=np.linalg.norm(z.imag,axis=-1)
 amp=np.linalg.norm(z.real,axis=-1)
 local=phase[0]/np.median(phase[1:],axis=0)
 direction=metric(z[0,:,0].imag,np.array([np.sin(INJECT_PHASE),np.cos(INJECT_PHASE)]))
 split=metric(weights[0,0,:,:,0].imag.T,weights[1,0,:,:,0].imag.T)
 rows=[]
 for u,site in enumerate(PLAN['sites']):
  s=phase[0,u,0];w=np.count_nonzero(local[u,0]>local[u,1:])
  alt=int(np.sum(s>phase[0,u,1:]))
  band=int(np.sum(s>phase[1:,u,0]))
  cond=[s>amp[0,u,0],w>=31,band==16,split[u]>=.8]
  rows.append(dict(site=site,amp=amp[0,u,0],phase=s,local=local[u,0],spatial=w,ordinary=alt,offsets=band,
                   split=split[u],direction=direction[u],criteria=cond,passed=all(cond),unnormalized=bool(cond[0] and alt>=31 and cond[2] and cond[3])))
 return rows
def measure(t,y,p):
 y=y/np.repeat(np.median(abs(y[:,CENTERS]),axis=0),33)[None,:]
 results=[];errors=[]
 for hz in FREQ:
  fit=basis(t,hz)
  observed=terms(fit,y)
  original=test(fit,observed)
  controls=[]
  for um in UM:
   add,err=injection(t,p,hz,um);errors.append(err)
   full=terms(fit,add)
   single=full.copy()
   single[:,:,:,:,1:]=0.
   for spread,w in [(True,full),(False,single)]:
    for db in DB:
     rows=test(fit,observed+(10.**(db/20.))*w)
     if um==0:flags=None
     else:
      stationary=next(r['cases'] for r in controls if r['spread']==spread and r['db']==db and r['um']==0)
      flags=[a['passed'] and a['direction']>=.8 and not b['passed'] for a,b in zip(rows,stationary)]
     controls.append(dict(um=um,db=db,spread=spread,cases=rows,recovered=flags))
  results.append(dict(hz=hz,observed=original,controls=controls))
 return results,max(errors)
def summarize(days):
 base=[]
 pairs=[]
 for j,hz in enumerate(FREQ):
  a,b=(d['records'][j] for d in days)
  assert a["hz"]==b["hz"]==hz
  for x,y in zip(a["observed"],b["observed"]):
   assert x['site']==y['site']
   base.append(dict(hz=hz,site=x['site'],passed=[x["passed"],y["passed"]],ordinary=[x["unnormalized"],y["unnormalized"]]))
  for u,v in zip(a["controls"],b["controls"]):
   assert (u['spread'],u['um'],u['db'])==(v['spread'],v['um'],v['db'])
   for i,(x,y) in enumerate(zip(u["cases"],v["cases"])):
    hit=[u["recovered"][i],v["recovered"][i]] if u['um'] else [x['passed'],y['passed']]
    pairs.append(dict(hz=hz,db=u['db'],um=u['um'],spread=u['spread'],hit=hit))
 out=[]
 for spread in [True,False]:
  for db in DB:
   for um in UM:
    g=[r for r in pairs if r['db']==db and r['um']==um and r['spread']==spread]
    assert len(g)==40
    a=dict(spread=spread,db=db,um=um,single=sum(sum(r['hit']) for r in g),
      pairs=sum(all(r['hit']) for r in g),by_hz=[sum(all(r['hit']) for r in g if r["hz"]==h) for h in FREQ])
    out.append(a)
 return dict(wins=[d for d in base if any(d['passed']) or any(d['ordinary'])],repeat=sum(all(d['passed']) for d in base),controls=out)
def run(work,raw,out):
 days=[]
 for i in (0,1):
  t,z,p,q=read_pass(work,raw,i)
  r,e=measure(t,z,p)
  days.append(dict(records=r,injection_max_error=e,source=q))
 S=summarize(days)
 print('summary',S['repeat'],len(S['wins']),flush=True)
 out.write_text(json.dumps(dict(summary=S,passes=days,sites=positions(),frequencies=FREQ,
    interpretation='0 um counts a false pass. Positive counts require direction and a miss by the corresponding static point. Use one independent center at a time.',
    offsets=OFFSETS,source=filehash(ROOT/'sound_umbra.txt')),default=unpack,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

