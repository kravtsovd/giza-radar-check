"""Add known trajectories to the measured complex envelopes before candidate selection.
See https://github.com/kravtsovd/giza-radar-check/issues/30#issuecomment-7675085626.
All responses defined here are mathematical calibration inputs.
"""
# use the same carrier convention as the measured range transform. The speed search is still blind to point identity.
import numpy as np
from scipy import fft
from pathlib import Path
import time,json
from argparse import ArgumentParser
import rotor as r
import rotor_profiles as rc
import rotor_accel as a
PLAN=Path(__file__).with_name('rotor_dose_plan.txt')
assert r.sha(PLAN)=='ae4a390b6f3d211cfebe608e1936ac8f4269351a6e1a965a6172661807806349'
LEVELS=np.array([-20,-10,0,10])
PRESENCE=['continuous','central_128']
def response(p):
    # A Fourier series of the actual Hann window, interpolated on a dense support.
    w=r.range_weights(p).astype('d')
    dense=2**23
    v=np.zeros(dense,dtype='c16')
    v[:r.HALF+1]=w[r.HALF:]
    v[-r.HALF:]=w[:r.HALF]
    spacing=r.C/(2*dense*r.DF)
    # Interpolate at query points from eight adjacent samples of this fine grid.
    y=fft.ifft(v,norm='forward',overwrite_x=True,workers=1)
    def at(d):
        k=d/spacing
        return sum(y[idx]*weight.astype('d') for idx,weight in r.tap_weights(k))
    x=np.linspace(-16.,16.,83)*rc.STEP_M
    exact=np.sum(w*np.exp(4j*np.pi*r.DF/r.C*np.outer(x,np.arange(-r.HALF,r.HALF+1))),axis=1)
    test=at(x)
    assert abs(test-exact).max()<2.e-7
    period=r.NFFT//rc.STEP
    energy=period*np.sum(w*w)
    on=np.linspace(0.,.99999,401)[:,None]+np.arange(-16,16)
    covered=(abs(at(on*rc.STEP_M))**2).sum(axis=1)
    detail=dict(max_absolute_complex_error=float(abs(test-exact).max()),sample_m=rc.STEP_M,clip_m=rc.STEP_M*16,
        minimum_energy_retained=float(covered.min()/energy),maximum_energy_retained=float(covered.max()/energy))
    assert detail['minimum_energy_retained']>.99999
    return at,detail
def points(tm):
    angle=r.W*np.asarray(tm)[...,None]+.48+2.*np.pi/3.*np.arange(3)
    x=35.*np.cos(angle)
    return x,-35.*r.W*np.sin(angle),-r.W**2*x
def insert(t,at):
    val=points(t)[0]
    frac=val/rc.STEP_M
    k=np.floor(frac).astype(int)[:,:,None]+np.arange(-15,17)[None,None,:]
    x=k*rc.STEP_M-val[:,:,None]
    profile=at(x)*np.exp(-1j*a.K*val[:,:,None])
    profile[abs(x)>16*rc.STEP_M]=0.
    z=np.zeros((a.LENGTH,rc.HEIGHT),dtype='c8')
    assert abs(k).max()*rc.STEP_M<40.
    for j in range(3):
        z[np.arange(len(t))[:,None],rc.N+k[:,j]]+=profile[:,j].astype('c8')
    return z
def matches(x,time):
    target=x[:,:,0]
    ok,inside=a.gates(target)
    pos,v,acc=points(time)
    support=(abs(pos)>=8)&(abs(pos)<=44)&(abs(v)>=4)&(abs(v)<=60)&(abs(acc)>=12)&(abs(acc)<120)
    flag=np.ones(ok.shape+(3,),bool)
    gap=[]
    for j,g,margin in [(0,pos,1.),(4,v,1.),(5,acc,8.)]:
        d=abs(target[...,j,None]-g[:,None,None,None,:])
        flag&=d<=margin
        gap.append(d)
    acc_match=flag&ok[...,None]
    assert acc_match.sum(axis=4).max()<=1
    per_point=acc_match.any(axis=(2,3))
    return dict(accepted=int(ok.sum()),inward=int(inside.sum()),identified=int(per_point.sum()),
        assigned=int(acc_match.sum()),identifications_per_site=per_point.sum(axis=(0,2)).tolist(),
        inside_search_and_eligible=int(support.sum()*8),
        inside_search_and_found=int((per_point&support[:,None,:]).sum()),
        median_abs_errors=[float(np.median(y[acc_match])) for y in gap] if acc_match.any() else [])
def run(folder,batch,proof):
    p,t,info=a.load(folder)
    earlier=json.loads((proof/'rotor_accel_info.json').read_bytes())
    name=batch/'rotor_accel.npy'
    assert r.sha(name)==earlier['sha256']
    data=np.load(name,allow_pickle=False)
    amp=np.sqrt(data[:122,:,0,:,:,2].max(axis=(2,3)))/np.hanning(128).sum()
    ref=np.median(amp,axis=0)
    assert (ref>0).all()
    strengths=ref[None,:]*10.**(LEVELS[:,None]/20.)
    y=rc.strips(batch)
    at,calibration=response(p)
    cache=batch/'rotor_dose.npy'
    file=proof/'rotor_dose_info.json'
    initial=dict(code=r.sha(Path(__file__)),plan=r.sha(PLAN),source=r.sha(proof/'rotor_accel_info.json'),object_hash=earlier['source'],
                 step=r.sha(Path(a.__file__)),response=calibration,ref=ref.tolist(),level_db=LEVELS.tolist(),exposure=PRESENCE)
    cursor=0
    if file.exists() and cache.exists():
        old=json.loads(file.read_bytes())
        assert all(old[k]==v for k,v in initial.items())
        cursor=old['completed']
    z=np.lib.format.open_memmap(cache,mode='r+' if cursor else 'w+',dtype='d',shape=(2,len(LEVELS),)+data.shape)
    began=time.time()
    print('point response',calibration,'reference',ref,flush=True)
    for i in range(cursor,a.SETS):
        x=y[8*i:8*i+8].transpose(1,0,2,3).reshape(8,a.LENGTH,rc.HEIGHT)
        tm=t[i]
        add=insert(tm,at)
        rel=tm[128:896]-tm[511:513].mean()
        basis=a.bank(rel)
        keep=(np.arange(a.LENGTH)>=448)&(np.arange(a.LENGTH)<576)
        for k,level in enumerate(strengths):
            active=x+np.float32(level[:,None,None])*add
            sample=a.select(tm[448:576],active[:,448:576])
            # Injected response has strictly compact support. Selection outside it is unchanged.
            assert np.allclose(sample[:,1:,:,:,:4],data[i,:,1:,:,:,:4],atol=1.e-6)
            first=sample[:,:1]
            for h in range(2):
                if h:active[:,~keep]=x[:,~keep]
                u=a.take(active[:,128:896],rel,first)
                reset=a.optimize(u,basis)
                reset[:,[0,4]]+=first[...,1].reshape(-1,1)
                z[h,k,i]=data[i]
                z[h,k,i,:,0,:,:,:4]=first[:,0,:,:,:4]
                z[h,k,i,:,0,:,:,4:]=reset.reshape(8,2,4,5)
        if (i+1)%16==0 or i in [0,a.SETS-1]:
            z.flush()
            r.save(file,dict(**initial,completed=i+1))
            print(i+1,a.SETS,round(time.time()-began,2),flush=True)
    clock=t[:,511:513].mean(axis=1)
    base=dict(added=False,outcome=a.summarize(data),proximity=matches(data,clock))
    out=dict(source=r.sha(file),picks_sha256=r.sha(cache),reference=base,series=[])
    for h,status in enumerate(PRESENCE):
        for k,level in enumerate(LEVELS):
            cur=z[h,k]
            assert np.array_equal(cur[:,:,1:],data[:,:,1:])
            q=matches(cur,clock)
            now=a.summarize(cur)
            out['series'].append(dict(added=True,presence=status,db=int(level),outcome=now,proximity=q))
            print(status,level,now['counts'][0],q['assigned'],q['inside_search_and_found'],q['inside_search_and_eligible'])
    r.save(proof/'rotor_dose_result.json',out)
if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for k in ['folder','batch','proof']:parser.add_argument(k,type=Path)
    o=parser.parse_args()
    run(o.folder,o.batch,o.proof)

