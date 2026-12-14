"""Locked acceleration diagnostic, after the first motion test in issue 30.
python rotor_accel.py ideal|extract|score incoming batch fitted
Provenance https://github.com/kravtsovd/giza-radar-check/issues/30#issuecomment-7674999561
"""
# the fitted acceleration is from carrier phase. Do not move the center or depend on an assumed rotor speed.
from pathlib import Path
from argparse import ArgumentParser
import time,json
import numpy as np
from scipy.linalg.blas import zgemm
from scipy import fft
import rotor as r
import rotor_profiles as rc

PLAN=Path(__file__).with_name('rotor_accel_plan.txt')
assert r.sha(PLAN)=='1e26c33cb9dfba377634fb12200d0be69378d6bc6e65657e0608bedc8cfed513'
SETS=244
LENGTH=1024
N=768
CENTERS=np.array([0.,-100.,100.])
SHAPE=(8,3,2,4)
ACC=4.*np.arange(-30,31)
SPEED=np.arange(-20,21)*.1
K=4.*np.pi*r.FREF/r.C
COLUMNS='range_m velocity_seed_m_s peak_power range_offset_m velocity_m_s acceleration_m_s2 coherence static_coherence static_velocity_m_s'.split()
def load(folder):
    p,ts,dt,d=r.meta(folder/r.URL.split('/')[-1])
    t=np.array(p[:LENGTH*SETS,34],dtype='d').reshape(SETS,LENGTH)
    return p,t,d

def spectrum(tm,x):
    # All 128 central pulses. Almost uniform samples avoid computing the same Fourier transform twice.
    dt=(tm[-1]-tm[0])/(len(tm)-1)
    freq=np.fft.fftfreq(len(tm),dt)
    w=np.hanning(len(tm))[None,:,None]
    residual=tm-tm[0]-np.arange(len(tm))*dt
    if np.max(abs(residual))<1.e-10:
        z=fft.fft(w*x,axis=1,workers=1)
    else:
        m=np.exp((-2j*np.pi)*np.outer(freq,tm-tm[0]))
        z=np.stack([zgemm(1.,m,y) for y in w*x])
    return abs(z)**2,-freq*r.C/(2*r.FREF)
def select(tm,x):
    power,v=spectrum(tm,x)
    usable=(abs(v)>=4.)&(abs(v)<=60.)
    z=np.where(usable[None,:,None],power,-np.inf)
    top=z.argmax(axis=1)
    best=np.take_along_axis(z,top[:,None,:],axis=1)[:,0,:]
    a=np.empty(SHAPE+(len(COLUMNS),),dtype='d')
    rows=np.arange(SHAPE[0])
    for j,c in enumerate(CENTERS):
        d=rc.OFFSET-c
        for l,sgn in enumerate([-1,1]):
            use=(sgn*d>=8.)&(sgn*d<=44.)
            y=np.where(use[None,:],best,-np.inf)
            for q in range(SHAPE[3]):
                m=y.argmax(axis=1)
                assert np.isfinite(y[rows,m]).all()
                a[:,j,l,q,:4]=np.column_stack([rc.OFFSET[m],v[top[rows,m]],y[rows,m],d[m]])
                y[abs(d[m,None]-d[None,:])<2.]=-np.inf
    return a
def take(x,clock,picks):
    # A time-major envelope follows linear displacement only, before a symmetric scan of unknown radial acceleration.
    rr=picks[...,0].reshape(8,-1)
    v=picks[...,1].reshape(8,-1)
    u=(rr[:,None,:]+clock[None,:,None]*v[:,None,:])/rc.STEP_M+rc.N
    assert u.min()>=4. and u.max()<rc.HEIGHT-4.
    signal=np.zeros_like(u,dtype='c16')
    rows=np.arange(len(clock))[None,:,None]
    for idx,w in r.tap_weights(u):
        signal+=x[np.arange(len(x))[:,None,None],rows,idx]*w.astype('d')
    signal*=np.exp(1j*K*clock[None,:,None]*v[:,None,:])
    return signal.transpose(1,0,2).reshape(len(clock),-1)
def bank(clock):
    assert len(clock)==N
    q=.5*ACC[:,None,None]*clock[None,None,:]**2+SPEED[None,:,None]*clock[None,None,:]
    return np.asarray(np.exp(1j*K*q.reshape(-1,N)),order='F')
def optimize(y,m):
    # Exact complex products for the actual nonuniform times on both sides of a dropped pulse.
    norm=np.sum(abs(y)**2,axis=0)*len(y)
    assert np.isfinite(norm).all() and norm.min()>0
    z=abs(zgemm(1.,m,y))**2/norm[None,:]
    assert np.isfinite(z).all() and z.max()<=1.+1.e-8
    row=z.argmax(axis=0)
    i,j=np.unravel_index(row,(len(ACC),len(SPEED)))
    zero=z.reshape(len(ACC),len(SPEED),-1)[30]
    assert ACC[30]==0.
    return np.column_stack([SPEED[j],ACC[i],z[row,np.arange(len(row))],zero.max(axis=0),SPEED[zero.argmax(axis=0)]])
def solve(tm,x):
    picks=select(tm[448:576],x[:,448:576])
    clock=tm[128:896]-tm[511:513].mean()
    y=take(x[:,128:896],clock,picks)
    z=optimize(y,bank(clock))
    z[:,[0,4]]+=picks[...,1].reshape(-1,1)
    picks[...,4:]=z.reshape(SHAPE+(5,))
    return picks
def gates(picks):
    accel=picks[...,5]
    score=picks[...,6]
    valid=(score>=.45)&(score-picks[...,7]>=.20)&(abs(accel)>=12.)&(abs(accel)<120.)
    inward=valid&(picks[...,3]*accel<0)
    return valid,inward
def summarize(picks):
    valid,inside=gates(picks)
    outside=valid&~inside
    diff=inside.astype('i')-outside.astype('i')
    votes=np.sign(diff.sum(axis=(-2,-1)))
    assert len(votes)==244
    split=votes.reshape(2,122,8,3)
    signs=inside.reshape(2,122,8,3,2,4).sum(axis=(1,5))
    scores=split.sum(axis=1)
    ok=(scores>=6)&(scores==scores.max(axis=2,keepdims=True))&((scores==scores.max(axis=2,keepdims=True)).sum(axis=2,keepdims=True)==1)&(signs.min(axis=3)>0)
    counted=ok.all(axis=0)
    rows=[]
    for i,b in enumerate(r.BASES):
        positions=[]
        for j,c in enumerate(CENTERS):
            event=diff[:,i,j]
            plus=(event==1).reshape(2,122,2,4).sum(axis=(1,3))
            minus=(event==-1).reshape(2,122,2,4).sum(axis=(1,3))
            assert np.array_equal(signs[:,i,j],plus)
            v=split[:,:,i,j]
            positions.append(dict(center=float(c),votes_for=(v==1).sum(axis=1).tolist(),votes_against=(v==-1).sum(axis=1).tolist(),
                inward_by_side=plus.tolist(),outward_by_side=minus.tolist(),scores=scores[:,i,j].tolist(),qualifies=ok[:,i,j].tolist(),passes=bool(counted[i,j])))
        rows.append(dict(name=b['label'],positions=positions,passes=bool(counted[i,0])))
    return dict(candidates=int(valid.size),retained=int(valid.sum()),inward=int(inside.sum()),outward=int(outside.sum()),
                counts=counted.sum(axis=0).tolist(),farm_passed=bool(counted[:,0].sum()>=3),rows=rows)
def static_orbit(p):
    # Fixed points sampled at 250 m in a local horizontal plane. No backscatter or motion measurements are assigned to these positions.
    ref=np.array(p[0,14:17],dtype='d')
    up=ref/np.linalg.norm(ref)
    east=np.cross([0.,0.,1.],up)
    east/=np.linalg.norm(east)
    north=np.cross(up,east)
    grid=np.arange(-2500.,2501.,250.)
    xyz=(ref+grid[:,None,None]*east+grid[None,:,None]*north).reshape(-1,3)
    full=np.concatenate([r.positions(),xyz])
    # Use exact bistatic positions, with a running quadratic fit in RefTime.
    ids=np.arange(0,r.GROUPS*r.BLOCK,256)
    t=np.array(p[ids,34],dtype='d')
    d=r.paths(p[ids],full)*.5
    l=20
    y=d[l:-l]
    a=t[l:-l]-t[:-2*l]
    b=t[2*l:]-t[l:-l]
    left=(y-d[:-2*l])/a[:,None]
    right=(d[2*l:]-y)/b[:,None]
    v=(b[:,None]*left+a[:,None]*right)/(a+b)[:,None]
    accel=2*(right-left)/(a+b)[:,None]
    count=0
    forward=0
    negative=0
    peak=0.
    interval=0.
    quantile=[]
    covered=np.zeros((8,3,xyz.shape[0]),bool)
    for i in range(8):
        def dif(z):
            return z[:,8:]-z[:,i,None]
        dx=dif(y)
        dv=dif(v)
        dd=dif(accel)
        peak=max(peak,float(abs(dd).max()))
        for j,c in enumerate(CENTERS):
            x=dx-c
            dist=np.hypot(x,dv/r.W)
            use=(abs(dv)*2*r.FC/r.C>=200.)&(dist>=6.)&(dist<=45.)
            covered[i,j]=use.any(axis=0)
            omega=((dv*dv-x*dd)/(r.W*np.maximum(dist*dist,1.e-12)))[use]
            count+=len(omega)
            forward+=int((omega>0).sum())
            negative+=int((omega<0).sum())
            if len(omega):
                interval=max(interval,float(abs(dd[use]).max()))
                quantile.extend((omega/r.OMEGA).tolist())
    return dict(probes=len(xyz),spacing_m=250,ref_ecef_m=ref.tolist(),axes='local geocentric east and north tangent',
        center_order_m=CENTERS.tolist(),n_times=len(y),sample_gap_s=[float(min(a.min(),b.min())),float(max(a.max(),b.max()))],
        checks_by_center=covered.sum(axis=2).tolist(),annulus_visits=count,forward=forward,reverse=negative,
        apparent_rpm_q05_median_q95=np.quantile(quantile,[.05,.50,.95]).tolist(),
        fixed_peak_absolute_m_s2=peak,fixed_annulus_peak_absolute_m_s2=interval)
def check_laws(clock):
    # Unit phasors at the measured sampling times. A fixed point, and both signs of nonzero rate change.
    tests=[]
    for i in [0,27,121,122,181,243]:
        t=clock[i,128:896]-clock[i,511:513].mean()
        u=np.array([0.,1.2,-.3,.8,-1.4,.3,.7])
        a=np.array([0.,0.,80.,-48.,-28.,116.,-12.])
        y=np.exp(-1j*K*(np.outer(t,u)+.5*np.outer(t*t,a)))
        res=optimize(y,bank(t))
        assert np.allclose(res[:,:2],np.column_stack([u,a])) and res[:,2].min()>.9999999
        tests.append(dict(set=i,delta_m_s=u.tolist(),a_m_s2=a.tolist(),fits=res.tolist()))
    return tests
def summary_path(proof):
    return proof/'rotor_accel_lock.json'
def lock(folder,batch,proof):
    p,clock,d=load(folder)
    proof.mkdir(exist_ok=True,parents=True)
    h=r.sha(Path(__file__))
    orbit=static_orbit(p)
    a=check_laws(clock)
    note=dict(design=r.sha(PLAN),code=h,metadata=r.sha(Path(r.__file__)),cache=r.sha(Path(rc.__file__)),time_rows=d['n_rows'],
        orbit=orbit,phase_tests=a)
    r.save(summary_path(proof),note)
    print(h,orbit)
def extract(folder,batch,proof):
    _,clock,d=load(folder)
    lockfile=summary_path(proof)
    earlier=json.loads(lockfile.read_bytes())
    assert earlier['code']==r.sha(Path(__file__)) and earlier['cache']==r.sha(Path(rc.__file__))
    src=rc.strips(batch)
    dest=batch/'rotor_accel.npy'
    info=proof/'rotor_accel_info.json'
    step=dict(source=r.sha(batch/'rotor_cache.json'),lock=r.sha(lockfile),columns=COLUMNS,order='set, hub, center (0, -100, +100 m), side (- then +), initial power rank, column',
              shape=[SETS,*SHAPE,len(COLUMNS)])
    start=0
    if info.exists():
        last=json.loads(info.read_bytes())
        for k,v in step.items():assert last[k]==v
        start=last['completed']
        step=last
    z=np.lib.format.open_memmap(dest,mode='r+' if start else 'w+',dtype='d',shape=tuple(step['shape']))
    begin=time.time()
    for i in range(start,SETS):
        strip=src[8*i:8*i+8].transpose(1,0,2,3).reshape(8,LENGTH,rc.HEIGHT)
        z[i]=solve(clock[i],strip)
        assert np.isfinite(z[i]).all()
        if i==0 or (i+1)%16==0 or i==SETS-1:
            z.flush()
            step.update(completed=i+1)
            if i==SETS-1:step.update(sha256=r.sha(dest))
            r.save(info,step)
            print(i+1,SETS,round(time.time()-begin,2),flush=True)
def result(batch,proof):
    path=batch/'rotor_accel.npy'
    info=proof/'rotor_accel_info.json'
    step=json.loads(info.read_bytes())
    assert step['completed']==SETS and step['sha256']==r.sha(path) and step['lock']==r.sha(summary_path(proof))
    assert r.sha(Path(__file__))==json.loads(summary_path(proof).read_bytes())['code']
    x=np.load(path,allow_pickle=False)
    record=summarize(x)
    record.update(setup=r.sha(info))
    r.save(proof/'rotor_accel_result.json',record)
    print({k:v for k,v in record.items() if k!='rows'})
    for row in record['rows']:
        print(row['name'],*[z['scores'] for z in row['positions']],row['passes'])
if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('ideal','extract','score'))
    cli.add_argument('folder',type=Path)
    cli.add_argument('cache',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    if args.phase=='ideal':lock(args.folder,args.cache,args.out)
    if args.phase=='extract':extract(args.folder,args.cache,args.out)
    if args.phase=='score':result(args.cache,args.out)

