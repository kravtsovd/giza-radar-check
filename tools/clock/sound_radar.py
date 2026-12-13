"""Look for the five registered components in the two independent Capella passes.
See sound_plan.txt. This is not reconstruction of the author's WAV or a test of unprovided data.
Usage: python sound_radar.py work_dir output_file. See pull.py and motion_io.py for input hashes.
"""
# weak returns can hide a tone. Keep each static addition, moving addition, and raw test separate.
from motion_io import Path, np, PLAN, CENTERS, filehash, unpack, DAYS, data, json, metric, INJECT_PHASE, ROOT
from sound import FREQ
import sys
from scipy.linalg.blas import zgemm
OFFSETS=np.array([0.,.2,-.2,.35,-.35,.50,-.50,.65,-.65,.80,-.80,1.,-1.,1.50,-1.50,2.,-2.])
F=(np.array(FREQ)[:,None]+OFFSETS).ravel()
G=np.arange(264)
DB=(0,20)
UM=(1,100)
def boundaries(t,width):
 ids=np.r_[0,np.where(np.diff(np.floor(t/width))>0)[0]+1,len(t)]
 if t[-1]-t[ids[-2]]<width/2:ids=np.delete(ids,-2)
 assert np.min(np.diff(ids))>100
 cut=int(np.argmin(abs(t[ids[:-1]]-t[-1]/2)))
 assert abs(t[ids[cut]]-t[-1]/2)<=width*.51
 return ids,cut
def maps():
 labels=[(0,0,0)]
 for db in DB:
  labels.append((db,0,0))
  for um in UM:
   for hz in FREQ:labels.append((db,um,hz))
 # The measured site and neighbor estimates are kept at the front.
 return {triplet:len(G)+i*8 for i,triplet in enumerate(labels[1:])}
def insert(y,t,k,levels):
 gen=maps()
 z=np.empty((len(y),len(G)+8*len(gen)),dtype=np.complex128,order='F')
 z[:,:len(G)]=y[:,:len(G)]
 center=z[:,CENTERS]
 for (db,um,hz),start in gen.items():
  phase=k*(um/1000)*np.sin(2*np.pi*t*hz+INJECT_PHASE)
  z[:,start:start+8]=center+levels[None,:]*10.**(db/20)*np.exp(1j*phase)[:,None]
 return z
def block(t,z,validate):
 # A real design shared by complex traces, with a free carrier for every block and frequency.
 w=(2*np.pi*F)[:,None]*t
 X=np.stack([np.ones_like(w),np.cos(w),np.sin(w)],axis=1)
 gram=np.einsum('fki,fli->fkl',X,X,optimize=False)
 cond=np.linalg.cond(gram)
 assert np.max(cond)<1.e4
 inv=np.linalg.inv(gram)
 # Gram inversion per frequency. Contract large pulse axis once per harmonic pair.
 C=np.asfortranarray(X[:,1:,:].reshape(len(F)*2,len(t)),dtype=np.complex128)
 s=zgemm(1.,C,z).reshape(len(F),2,z.shape[1])
 rhs=np.concatenate([np.broadcast_to(z.sum(axis=0),(len(F),1,z.shape[1])),s],axis=1)
 coeff=np.einsum('fkl,flj->fkj',inv,rhs,optimize=False)
 err=[]
 if validate:
  for j in np.arange(0,len(F),len(OFFSETS)):
   for h in (j,j+2,j+len(OFFSETS)-1):
    direct=np.linalg.lstsq(X[h].T,z[:,::19],rcond=None)[0]
    rel=np.linalg.norm(coeff[h,:,::19]-direct)/np.linalg.norm(direct)
    assert rel<5e-9
    err.append(float(rel))
 return coeff[:,0,:],coeff[:,1:,:].transpose(0,2,1),float(cond.max()),err
def effects(t,y,k,width):
 levels=np.median(abs(y[:,CENTERS]),axis=0).astype(float)
 ids,cut=boundaries(t,width)
 ncols=len(G)+len(maps())*8
 mass=np.zeros((2,len(F),ncols))
 ab=np.zeros(mass.shape+(2,),complex)
 conditions=[];cross=[]
 for b,(p,q) in enumerate(zip(ids,ids[1:])):
  x=t[p:q]
  z=insert(y[p:q],x,k,levels)
  A,B,cond,qa=block(x,z,b in (0,cut-1,len(ids)-2))
  h=int(b>=cut)
  mass[h]+=(q-p)*abs(A)**2
  ab[h]+=(q-p)*A.conj()[:,:,None]*B
  conditions.append(cond)
  cross.extend(qa)
  if b%20==0:print(width,b+1,len(ids)-1,flush=True)
 assert np.min(mass)>0
 shape=len(FREQ),len(OFFSETS),ncols
 est=(ab.sum(axis=0)/mass.sum(axis=0)[:,:,None]).reshape(shape+(2,))
 split=metric(ab[0].imag,ab[1].imag).reshape(shape)
 return est,split,dict(block_width=width,blocks=len(ids)-1,start_second_half=t[ids[cut]],last_block_samples=ids[-1]-ids[-2],
  peak_condition=max(conditions),direct_total=len(cross),direct_max_relative=max(cross),levels=levels)
def describe(t,y,k,width):
 est,split,diag=effects(t,y,k,width)
 amp=np.linalg.norm(est.real,axis=-1)
 phase=np.linalg.norm(est.imag,axis=-1)
 angle=np.array([np.sin(INJECT_PHASE),np.cos(INJECT_PHASE)])
 rows=[];mapping=maps()
 for i,hz in enumerate(FREQ):
  for b,(site,center) in enumerate(zip(PLAN['sites'],CENTERS)):
   adj=phase[i,0,center+1:center+33]
   def test(j):
    value=phase[i,0,j]
    wins=int(np.sum(adj<value))
    detune=int(np.sum(phase[i,1:,j]<value))
    cos=split[i,0,j]
    gates=[bool(value>amp[i,0,j]),wins>=31,detune==16,bool(cos>=.8)]
    return dict(phase_pair_rad=est[i,0,j].imag,phase_rad=value,amp=amp[i,0,j],apparent_um=value*1000./k,neighbors=wins,detune=detune,cos=cos,gates=gates,all=all(gates),
         off_phase_rad=phase[i,1:,j])
   row=dict(site=site,hz=hz,observed=test(center),neighbors_phase_rad=adj,controls=[])
   for db in DB:
    j0=mapping[(db,0,0)]+b
    blank=test(j0)
    trials=[]
    for um in UM:
     j=mapping[(db,um,hz)]+b
     moving=test(j)
     d=metric(est[i,0,j].imag,angle)
     delta=est[i,0,j].imag-est[i,0,j0].imag
     trials.append(dict(um=um,moving=moving,direction_cos=d,direction_ok=bool(d>=.8),
        recovered=bool(moving['all'] and d>=.8 and not blank['all']),
        static_subtracted_um=np.linalg.norm(delta)*1000./k,static_subtracted_cos=metric(delta,angle)))
    row['controls'].append(dict(db=db,stationary=blank,trials=trials))
   rows.append(row)
 print('measured wins',[(r['site'],r['hz']) for r in rows if r['observed']['all']],flush=True)
 return dict(design=diag,rows=rows)
def summarize(passes,width):
 a,b=(d['probes'][width]['rows'] for d in passes)
 s={}
 for f in [None]+FREQ:
  pairs=[(v,w) for v,w in zip(a,b) if f is None or v['hz']==f]
  assert all(x['hz']==y['hz'] and x['site']==y['site'] for x,y in pairs)
  tests=[r for q in pairs for r in q]
  s[str(f)]=dict(n=len(tests),measured_gates=np.sum([r['observed']['gates'] for r in tests],axis=0),
    one_pass=sum(r['observed']['all'] for r in tests),both=[(v['site'],v['hz']) for v,w in pairs if v['observed']['all'] and w['observed']['all']],
    added=[])
  for i,db in enumerate(DB):
   for j,um in enumerate(UM):
    def one(r):return r['controls'][i]['trials'][j]
    s[str(f)]['added'].append(dict(db=db,um=um,
     stationary=sum(r['controls'][i]['stationary']['all'] for r in tests),motion=sum(one(r)['moving']['all'] for r in tests),
     direction=sum(one(r)['direction_ok'] for r in tests),joint=sum(one(r)['recovered'] for r in tests),
     both=sum(one(v)['recovered'] and one(w)['recovered'] for v,w in pairs),
     median_static_difference_um=np.median([one(r)['static_subtracted_um'] for r in tests])))
 return s
def main(work,out):
 passes=[];widths=(2.,.25)
 for d in DAYS:
  t,y,k,source=data(work,d)
  print(d,len(t),k,flush=True)
  passes.append(dict(source=source,k_rad_per_mm=k,probes={str(w):describe(t,y,k,w) for w in widths}))
 summary={str(w):summarize(passes,str(w)) for w in widths}
 res=dict(plan_sha256=filehash(ROOT/'sound_plan.txt'),freq=FREQ,off_hz=OFFSETS,
  gates=['phase exceeds amplitude','at least 31 strict spatial wins','all 16 strict detuning wins','split cosine at least 0.8'],
  controls='A joint recovery must pass, have direction cosine at least 0.8, and have a paired static miss. Apparent motion assumes an isolated monostatic point.',
  source_sha256=[filehash(ROOT/f) for f in ['sound_radar.py','sound.py','motion_io.py']],summary=summary,passes=passes)
 tmp=out.with_suffix('.part')
 tmp.write_text(json.dumps(res,default=unpack,allow_nan=False,separators=(',',':'))+'\n')
 tmp.replace(out)
 for w in widths:print(w,json.dumps(summary[str(w)]['None'],default=unpack))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
