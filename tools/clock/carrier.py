"""Decompose transfer into a fixed prediction and an extra refit. See carrier-plan.json."""
from motion_io import ROOT,np,json,filehash,read,unpack,ArgumentParser,Path,CENTERS,data,DAYS,PLAN,metric,bins
from blockfit import F0,C,fit

PLAN_FILE=ROOT/'carrier-plan.json'
CONFIG=read(PLAN_FILE)
K=0

def inputs(work,day):
    # analysis The two narrower bands must come from the same pulses and range model as the original measurement.
    for file,expected in CONFIG['prior'].items():
        assert filehash(ROOT/file)==expected
    t,y,k,ref=data(work,day)
    loc=work/'bands'/day
    manifest=read(loc/'record.json')
    assert manifest['template']==filehash(ROOT/'transfer-phase-plan.json')
    assert manifest['code']==filehash(ROOT/'two_band.py') and manifest['raw_in_separate_bands']
    assert manifest['sample_sha256']==filehash(loc/'bands.npy') and manifest['time']==ref['time'] and manifest['base']==ref['series']
    assert filehash(loc/'run.json')==manifest['run_sha256'] and manifest['date']==day
    narrow=np.load(loc/'bands.npy',mmap_mode='r',allow_pickle=False)
    assert (len(t),264,2)==narrow.shape
    kl,kh=np.asarray(manifest['nominal_hz'])*4*np.pi/(1000*C)
    return t,[(y[:,:264],k),(narrow[:,:,0],kl),(narrow[:,:,1],kh)],dict(primary=ref,bands=manifest['sample_sha256'])

def score(beta,test,amp=False):
    """Use a single fitted c from the stationary model on both sides of the fixed comparison."""
    q=beta.real if amp else 1j*beta.imag
    b=np.column_stack([np.ones(len(q)),q])
    v,g,n,e=test['raw'],test['G'],test['n'],test['energy']
    c=v[:,:,0]/n[:,None]
    base=n[:,None]*abs(c)**2
    null=(e-base).sum(0)
    if not np.all(null>np.finfo(float).eps*e.sum(0)*64):
        raise ArithmeticError('undefined carrier test: no residual energy')
    denom=np.einsum('mi,bij,mj->bm',b.conj(),g,b).real
    if not np.all(denom>0):raise ArithmeticError('empty template')
    scalar=np.einsum('mi,bmi->bm',b.conj(),v)
    # The complex projections generally fit different levels despite having the same number of free parameters.
    fixed=(2*(scalar*c.conj()).real-abs(c)**2*denom-base)
    extra=abs(scalar-c*denom)**2/denom
    free=abs(scalar)**2/denom-base
    assert np.allclose(free,fixed+extra,atol=2.e-11,rtol=1.e-8)
    return np.stack([u.sum(0)/null for u in (fixed,extra,free)],axis=1)

def direct(t,z,beta,start,stop,f=F0,amp=False):
    # Independently form all residuals at the pulse times. This also checks the order of the complex conjugations.
    null=0.
    result=np.zeros((2,2))
    idx=bins(t,.25)
    for j in range(start,stop):
        a,b=idx[j:j+2]
        y=z[a:b].astype(np.complex128)
        c=y.mean()
        null+=np.linalg.norm(y-c)**2
        theta=2*np.pi*f*t[a:b]
        q=beta.real if amp else beta.imag
        d=np.cos(theta)*q[0]+np.sin(theta)*q[1]
        if amp:templates=[1+d,1+d]
        else:templates=[1+1j*d,np.exp(1j*d)]
        for k,T in enumerate(templates):
            fit_c=np.vdot(T,y)/np.vdot(T,T)
            result[k,0]+=np.linalg.norm(y-c*T)**2
            result[k,1]+=np.linalg.norm(y-fit_c*T)**2
    if not null>0:raise ArithmeticError('no held energy')
    return 1-result/null

def centered(train):
    n=train['n'][:,None]
    base=train['raw'][:,:,0]/n
    vec=train['G'][:,0,1:]
    z=train['raw'][:,:,1:]-base[:,:,None]*vec[:,None,:]
    gram=train['G'][:,1:,1:]-np.einsum('bi,bj->bij',vec,vec)/n[:,:,None]
    normal=np.einsum('bij,bm->mij',gram,abs(base)**2)
    right=np.einsum('bm,bmi->mi',base.conj(),z)
    return np.einsum('mij,mj->mi',np.linalg.inv(normal),right)

def paths(dataset):
    full,lo,hi=dataset
    return [(full[1],full[2],1.),(full[2],full[1],1.),(lo[0],hi[0],hi[3]/lo[3]),(hi[0],lo[0],lo[3]/hi[3])]

def predict(dataset,direct_est=False,amp=False):
    pairs=paths(dataset)
    f=lambda z:centered(z) if direct_est else z['beta']
    scores=np.stack([score(f(src)*ratio,tar,amp) for src,tar,ratio in pairs],axis=1)
    lo,hi=dataset[1:]
    a,b=[(f(d[0]).real if amp else f(d[0]).imag)/d[3] for d in (lo,hi)]
    cosine=metric(a,b)
    x,y=np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
    ratio_ok=(x>0)&(y>0)&(x>=y/2)&(x<=y*2)
    bands=(cosine>=.8)&ratio_ok
    masks={}
    for name,col in [('fixed',0),('free',2)]:
        dur=(scores[:,:2,col]>0).all(1)
        radio=(scores[:,2:,col]>0).all(1)&bands
        masks[name]=dict(time=dur,radio=radio,both=dur&radio)
    return scores,masks

def summarize(scores,masks):
    def count(ix):
        return {label:{k:int(a[ix].sum()) for k,a in m.items()} for label,m in masks.items()}
    return dict(centers=count(CENTERS),sites=count(slice(None)),at_centers=scores[CENTERS],
                positive_indices={k:np.flatnonzero(m['both']) for k,m in masks.items()})

def one(work,day):
    t,parts,ref=inputs(work,day)
    dataset=[]
    for z,k in parts:
        s,_=fit(t,z,k)
        dataset.append([*s,k])
    prev=read(ROOT/'reciprocal.json')['dates'][day]
    results={}
    for name,alternative,amp in [('phase',False,False),('amplitude',False,True),('centered_regression',True,False)]:
        scores,masks=predict(dataset,alternative,amp)
        out=summarize(scores,masks)
        if name=='phase':
            check=prev['groups']['King']
            assert out['sites']['free']['both']==prev['counts']['positions']['both']
            delta=[]
            for a,i in zip(PLAN['sites'],CENTERS):
                model=prev['groups'][a]
                orig=np.column_stack([np.asarray([model['wide']['time_gain']]+model['neighbors_time']),
                                      np.asarray([model['rf']['band_gains']]+model['neighbors_band'])])
                delta.append(float(np.max(abs(scores[i:i+33,:,2]-orig))))
            assert max(delta)<1.e-9
            out['max_gain_change_from_prior']=max(delta)
        if not amp:
            exact=[]
            for j,(train,test,fac) in enumerate(paths(dataset)):
                cut=len(dataset[0][1]['n'])
                last=len(dataset[0][0]['n'])
                interval=[(cut,last),(0,cut),(0,last),(0,last)][j]
                z=parts[[0,0,2,1][j]][0][:,0]
                beta=(centered(train) if alternative else train['beta'])[0]*fac
                measured=direct(t,z,beta,*interval)
                assert np.max(abs(measured[0]-scores[0,j,[0,2]]))<1e-9
                exact.append(measured[1])
            out['king_unit_phasor_fixed_free']=exact
        results[name]=out
    off=[]
    for df in PLAN['off_hz']:
        s,_=fit(t,parts[0][0][:,:1],parts[0][1],f=F0+df)
        row={'offset':df}
        for amp in (False,True):
            a=np.array([score(s[i]['beta'],s[3-i],amp)[0] for i in (1,2)])
            row['amplitude' if amp else 'phase']=a
        off.append(row)
    return dict(source=ref,transfer=results,detunes=off)

def main():
    a=ArgumentParser()
    a.add_argument('--work',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    arg=a.parse_args()
    dates={day:one(arg.work,day) for day in DAYS}
    data=dict(source=CONFIG['sources'][0],plan=filehash(PLAN_FILE),code=filehash(Path(__file__)),
        labels=PLAN['sites'],directions=['early to late','late to early','lower to upper','upper to lower'],
        gains=['fixed block mean','additional gain fitting block level','free level total'],
        scope='Different sites and bands share data. The phase scores use a first-order expansion except for the stated unit phasor calculation. The fixed level still uses the held mean. This is not a forecast of raw amplitude from another pass.',
        dates=dates)
    arg.out.write_text(json.dumps(data,default=unpack,allow_nan=False,indent=1)+'\n')
    print(filehash(arg.out))
if __name__=='__main__':main()

