"""Directional and spatial sensitivity including the synthesized point response in all 33 cells.
Usage: python sound_spread.py work_dir results.json. See sound_curve_plan.txt and sound_footprint.py.
"""
# the RF envelope depends on motion. Include the first two envelope corrections.
from sound_curve import *
from sound_footprint import A
def motion(k):
 t=(UM[:,None,None]/1000.)*k
 u=UM[:,None,None]/(500000.*A)
 base=jv(ORD,t)
 one=(jv(ORD-1,t)-jv(ORD+1,t))/(2j)
 two=base/2.-(jv(ORD-2,t)+jv(ORD+2,t))/4.
 E=np.exp(1j*MO[None,:,None]*ORD[None,None,:])
 coeff=np.stack([E*base,E*u*one,E*u*u*two],axis=2)
 phi=np.linspace(0.,np.pi*2.,513)
 y=np.sin(phi[None,None,:]+MO[None,:,None])
 off=u*y
 real=np.exp(1j*t*y)
 exact=np.stack([real,off*real,off**2*real],axis=2)
 got=np.einsum('cpdh,th->cpdt',coeff,np.exp(1j*phi[:,None]*ORD[None,:]))
 err=abs(got-exact).max(axis=(0,1,3))
 assert np.max(err/np.array([1e-11,1e-8,1e-6]))<1
 return coeff.reshape(len(MO)*len(UM),3*len(ORD)),err
def direct(x,hz,Y,psf,amp,k,ix):
 # Direct delayed phasor plus observed data. Validate all 17 designs over a subset of the pulse blocks.
 um,mb=divmod(ix,len(MO))
 s=np.sin(2*np.pi*hz*x+MO[mb])
 u=UM[um]/(500000.*A)*s
 h=(psf[:,0,:]+u[:,None]*(psf[:,1,:]+u[:,None]*psf[:,2,:]))*np.exp(1j*k*(UM[um]/1000.)*s[:,None])
 z=Y+amp*h
 D=design(x,hz)
 return np.einsum('rkp,ps->rks',D,z)
def responses(t,y,k,P,coeff,hz):
 ids,cut=boundaries(t,2.)
 L=len(OFFSETS);H=len(ORD)
 levels=np.repeat(np.median(abs(y[:,CENTERS]),axis=0).astype(float),33)
 base=np.empty((len(ids)-1,L,3,264),complex)
 inj=np.empty((len(ids)-1,L,3,264,3*H),complex)
 errors=[]
 for step,(a,b) in enumerate(zip(ids,ids[1:])):
  x=t[a:b]
  Y=y[a:b,:264]/levels
  W=design(x,hz)
  Q=np.exp((2j*np.pi*hz)*ORD[:,None]*x[None,:])
  S=P[a:b]
  base[step]=zgemm(1.,W.reshape(-1,len(x)),Y).reshape(L,3,264)
  # Compress the 11 carrier harmonics and three aperture envelopes before sweeping phase.
  vec=np.asfortranarray(S.reshape(len(x),-1),dtype=np.complex128)
  for offset in range(0,L,4):
   XX=(W[offset:offset+4,:,None,:]*Q).reshape(-1,len(x))
   M=zgemm(1.,XX,vec).reshape(-1,3,H,3,264)
   inj[step,offset:offset+4]=M.transpose(0,1,4,3,2).reshape(-1,3,264,3*H)
  if step in (0,cut,len(ids)-2):
   cols=np.array([0,1,3,34,66,107,132,168,217,233,263])
   for ix,q in [(0,0),(59,23),(118,36)]:
    tar=direct(x,hz,Y[:,cols],S[:,:,cols],RETURN[q],k,ix)
    z=base[step][:,:,cols]+RETURN[q]*np.einsum('iksh,h->iks',inj[step][:,:,cols,:],coeff[ix])
    errors.append(float(np.max(abs(z-tar))))
   assert max(errors)<1.e-7
  if step%5==0:print('block',hz,step,len(ids)-1,round(time.monotonic()-START,1),flush=True)
 return ids,cut,base,inj,errors
def parts(base,inj,ids,cut,coeff):
 # Contract harmonics first. Store each unknown complex carrier only as four polynomial terms.
 dims=inj.shape
 g=zgemm(1.,coeff,inj.reshape(-1,dims[-1]).T).reshape((len(coeff),)+dims[:4])
 v=[]
 for sl in (slice(None,cut),slice(cut,None)):
  w=np.diff(ids)[sl]
  a=base[sl]
  b=g[:,sl]
  p0=np.einsum('i,iks,ikcs->kcs',w,a[:,:,0].conj(),a)
  p1=np.einsum('i,iks,tikcs->tkcs',w,a[:,:,0].conj(),b)
  p2=np.einsum('i,tiks,ikcs->tkcs',w,b[:,:,:,0].conj(),a)
  p3=np.einsum('i,tiks,tikcs->tkcs',w,b[:,:,:,0].conj(),b)
  v.append((p0,p1,p2,p3))
 return v
def evaluate(ids,cut,base,inj,coeff):
 hits=[];stat=[];marks=[]
 for index in CENTERS:
  sl=slice(index,index+33)
  q=parts(base[:,:,:,sl],inj[:,:,:,sl,:],ids,cut,coeff)
  vals={}
  for lo in range(0,len(RETURN),4):
   value=gains(q,np.arange(lo,min(len(RETURN),lo+4)))
   for field,arr in value.items():
    vals.setdefault(field,[]).append(arr if field=='local' else arr[:,:,:1].copy())
  v={field:np.concatenate(arr) for field,arr in vals.items()}
  adj=v['local'][:,:,None,1:]
  v['local']=v['local'][:,:,:1]
  h,b,o=gate(v,adj)
  hits.append(h);stat.append(b)
  marks.append(dict(probe_wins=int(o['wins'][16,-8,0]),probe_cos=float(v['cos'][16,-8,0]),
                    probe_affected=np.round(adj[16,-8,0],6),probe_target=float(v['local'][16,-8,0])))
 return np.concatenate(hits,axis=-1),np.concatenate(stat,axis=-1),marks
def run(work,out):
 cache=work/'spread'
 hits=[];static=[];qa=[];links=[]
 for j,day in enumerate(DAYS):
  t,y,k,info=data(work,day)
  P=cache/(day+'.npy');notes=json.loads((cache/(day+'.json')).read_bytes())
  assert notes['script']==filehash(ROOT/'sound_footprint.py') and notes['source']==info['sha256_complete'] and notes['array']==filehash(P)
  psf=np.load(P,mmap_mode='r',allow_pickle=False)
  links.append(dict(observed=info,controls=notes))
  coeff,err=motion(k)
  print(day,err,flush=True)
  bb=[];ss=[]
  code=[filehash(ROOT/f) for f in ('sound_spread.py','sound_curve.py','sound_curve_plan.txt')]
  for j,hz in enumerate(FREQ):
   path=cache/(day+'-'+str(j)+'.npz')
   if not path.exists():
    ids,cut,samples,inj,errors=responses(t,y,k,psf,coeff,hz)
    h,b,marks=evaluate(ids,cut,samples,inj,coeff)
    del inj
    rec=dict(day=day,hz=hz,harmonic_errors=err,max_projection_difference=max(errors),comparisons=len(errors),probe=marks)
    np.savez_compressed(path,h=h,b=b,qa=json.dumps(rec,default=unpack),input=notes['array'],code=code)
   with np.load(path,allow_pickle=False) as q:
    assert list(q['code'])==code and str(q['input'])==notes['array']
    h,b,rec=q['h'],q['b'],json.loads(str(q['qa']))
   bb.append(h);ss.append(b);qa.append(rec)
   print(day,hz,'max check',rec['max_projection_difference'],'static',b.sum(),'recovery 100 um',h[:,:,-1].mean(axis=(1,2,3)),round(time.monotonic()-START,1),flush=True)
  hits.append(bb);static.append(ss)
 write_curve(summarize(hits,static),out,dict(validation=qa,inputs=links,code=code,model='Single point over each group of 33 cells in turn. Apply the unit response of the instrument grid to measured data before frequency fits.'))
if __name__=='__main__':
 START=time.monotonic()
 run(*map(Path,sys.argv[1:]))

