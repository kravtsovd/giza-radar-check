"""Held-out test for a point with a fixed complex carrier. No power division by each site's carrier.
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7667120366
"""
from motion_io import (np, ROOT, PLAN, filehash, ArgumentParser, Path, metric, CENTERS, DAYS,
                       INJECT_PHASE, json, data, bins, read, unpack)
from scipy.linalg.blas import zgemm

SPEC=ROOT/'constant-plan.json'
assert filehash(SPEC)=='d4f0ca171391dbec56180c42e9480f5f8c3e9d0b7df950044907a891ce802b36'
F=np.array(read(SPEC)['hz'])
OFF=np.r_[0,PLAN['off_hz']]
BASE=F[:,None]+OFF
TESTS=['phase','fixed','amplitude','rotating']
N=264


def parts(t,z,k,ix):
    # superposition is exact before the fit. Three unit sidebands per line and their cross moments rebuild each control without re-reading the entire scene.
    p=ix[-1]-ix[0]
    n=N+len(F)*3
    h=np.zeros((len(F),len(OFF),2,n),complex)
    g=np.zeros((len(F),len(OFF),2,2))
    w=np.zeros(n,complex)
    m=np.zeros((len(F),len(OFF),2))
    energy=np.zeros(n)
    product=np.zeros((len(CENTERS),len(F)*3),complex)
    for a,b in zip(ix,ix[1:]):
        u=2*np.pi*t[a:b,None,None]*BASE
        x=np.stack((np.cos(u),np.sin(u)),axis=3)
        theta=u[:,:,0]+INJECT_PHASE
        los=k*.1*np.sin(theta)
        tests=np.stack([np.exp(1j*los),1.+los,1.+k*.1*np.exp(1j*theta)],axis=2)
        signal=np.empty((b-a,n),complex,order='F')
        signal[:,:N]=z[a:b,:N]
        signal[:,N:]=tests.reshape(b-a,-1)
        m+=x.sum(axis=0)
        w+=signal.sum(axis=0)
        signal-=signal.mean(axis=0)
        x-=x.mean(axis=0)
        g+=np.einsum('pfdi,pfdj->fdij',x,x)
        y=np.asfortranarray(x.reshape(b-a,-1).T,dtype=np.complex128)
        h+=zgemm(1.,y,signal).reshape(h.shape)
        energy+=np.einsum('ij,ij->j',signal,signal.conj()).real
        product+=zgemm(1.,np.asfortranarray(signal[:,CENTERS].conj().T),np.asfortranarray(signal[:,N:]))
    return dict(r=h,e=energy,prod=product,g=g,avg=w/p,m=m/p)


def sample(d,i,test=None,v=None):
    r=d['r'][i]
    avg=d['avg']
    energy=d['e']
    if test is None:
        r=r[:,:,:N]
        avg=avg[:N]
        energy=energy[:N]
    else:
        avg=avg[CENTERS].copy()
        energy=energy[CENTERS].copy()
        y=r[:,:,CENTERS].copy()
        if test=='fixed':
            avg+=v
        else:
            j=i*3+['phase','amplitude','rotating'].index(test)
            avg+=v*d['avg'][N+j]
            y+=v*r[:,:,N+j,None]
            energy+=abs(v)**2*d['e'][N+j]+2*(v*d['prod'][:,j]).real
        r=y
    assert np.min(energy)>0
    g=d['g'][i]
    coef=np.linalg.solve(g,r)
    level=avg[None,:]-np.einsum('fi,fij->fj',d['m'][i],coef)
    assert min(abs(level).ravel())>0
    carrier=level/abs(level)
    pair=carrier[:,None,:].conj()*coef
    return dict(g=g,r=r,energy=energy,carrier=carrier,level=level,pair=pair)


def predict(train,hold):
    def gain(b):
        y=train['carrier'][:,None,:]*b
        delta=np.einsum('fij,fij->fj',y.conj(),2*hold['r']-np.einsum('fij,fjk->fik',hold['g'],y)).real
        return delta/hold['energy']
    return gain(1j*train['pair'].imag),gain(train['pair'].real)


def score(ab,i,test=None,v=None):
    a,b=[sample(d,i,test,v) for d in ab]
    p,q=predict(a,b)
    r,s=predict(b,a)
    rank=np.minimum(p,r)
    direction=metric(a['pair'][0].imag.T,b['pair'][0].imag.T)
    return dict(phase=np.stack((p[0],r[0])),amplitude=np.stack((q[0],s[0])),cos=direction,rank=rank,
                pair=(a['pair'][0].imag/abs(a['level'][0])+b['pair'][0].imag/abs(b['level'][0]))*.5)


def gates(z,j,base,site):
    f=z['phase'][:,j]
    a=z['amplitude'][:,j]
    value=z['rank'][0,j]
    ring=base['rank'][0,site+1:site+33]
    off=z['rank'][1:,j]
    assert len(ring)==32 and len(off)==16
    count=int(np.count_nonzero(ring<value))
    split=z['cos'][j]
    detune=int(np.count_nonzero(off<value))
    passed=bool(np.all(f>0) and np.all(f>4*a) and split>=.8 and count>=31 and detune==16)
    return dict(phase_gain=f,amplitude_gain=a,worst=value,cosine=split,detune=detune,nearby=count,
                passes=passed)


def reference(t,z,ix,half,i,j,level,kind,k):
    # Check the assembled sufficient statistics against a direct blocked regression on the original samples and the actual added point.
    start=ix[0]
    time=t[start:ix[-1]]
    col=z[start:ix[-1],CENTERS[j]].astype(complex)
    u=2*np.pi*time*F[i]+INJECT_PHASE
    if kind=='fixed':col+=level
    if kind=='phase':col+=level*np.exp(1j*k*.1*np.sin(u))
    if kind=='amplitude':col+=level*(1+k*.1*np.sin(u))
    if kind=='rotating':col+=level*(1+k*.1*np.exp(1j*u))
    theta=2*np.pi*time*BASE[i,half]
    x=np.c_[np.cos(theta),np.sin(theta)]
    center_x=x.mean(axis=0)
    center_z=col.mean()
    for lo,hi in zip(ix-start,ix[1:]-start):
        x[lo:hi]-=np.mean(x[lo:hi],axis=0)
        col[lo:hi]-=np.mean(col[lo:hi])
    fit=np.linalg.lstsq(x,col,rcond=None)[0]
    ring=center_z-np.dot(center_x,fit)
    return ring,fit,np.vdot(col,col).real,x,col


def exact(t,z,k,breaks,ab,levels):
    errors=[]
    for i,j,index in ((0,1,0),(2,0,16),(7,7,1)):
        v=levels*(2j if i else -1.)
        for kind in [None,*TESTS]:
            site=j if kind else CENTERS[j]
            pa,pb=[sample(d,i,kind,v) for d in ab]
            x,y=[reference(t,z,ix,index,i,j,v[j],kind,k) for ix in breaks]
            for p,s in [(pa,x),(pb,y)]:
                coef=p['carrier'][index,site]*p['pair'][index,:,site]
                errors.extend([abs(p['level'][index,site]-s[0])/abs(s[0]),
                         np.linalg.norm(coef-s[1])/np.linalg.norm(s[1]),abs(p['energy'][site]/s[2]-1)])
            c=x[0]/abs(x[0])
            p=x[1]*c.conjugate()
            for gain,slope in zip(predict(pa,pb),(c*1j*p.imag,c*p.real)):
                err=1.-np.linalg.norm(y[4]-np.einsum('ij,j->i',y[3],slope))**2/y[2]
                errors.append(abs(err-gain[index,site]))
    assert max(errors)<1e-7,max(errors)
    return dict(checks=len(errors),max_error=max(errors))


def run(work,day):
    t,z,k,src=data(work,day)
    levels=np.median(abs(z[:,CENTERS]),axis=0).astype(float)
    ix=bins(t,.25)
    cut=np.argmin(abs(t[ix[:-1]]-t[-1]*.5))
    breaks=[ix[:cut+1],ix[cut:]]
    assert breaks[0][-1]==breaks[1][0]
    ab=[parts(t,z,k,index) for index in breaks]
    qa=exact(t,z,k,breaks,ab,levels)
    print(day,qa,flush=True)
    axis=np.array([np.sin(INJECT_PHASE),np.cos(INJECT_PHASE)])
    rows=[]
    probes=[]
    for i,hz in enumerate(F):
        base=score(ab,i)
        for b,(site,name) in enumerate(zip(CENTERS,PLAN['sites'])):
            hit=gates(base,site,base,site)
            rows.append(dict(hz=hz,site=name,**hit,neighbors=base['rank'][0,site+1:site+33],
                        detuning=base['rank'][1:,site]))
        for db in (0,20):
            for angle in (0,90,180):
                v=levels*10**(db/20)*np.exp(1j*np.deg2rad(angle))
                for test in TESTS:
                    zfit=score(ab,i,test,v)
                    for j,(site,name) in enumerate(zip(CENTERS,PLAN['sites'])):
                        obs=gates(zfit,j,base,site)
                        pair=zfit['pair'][:,j]
                        mm=np.linalg.norm(pair)/k
                        direction=metric(pair,axis)
                        observed=dict(hz=hz,site=name,point=test,db=db,angle=angle,**obs,
                                  apparent_mm=mm,phase_direction=direction)
                        if test=='phase':
                            observed['recovered']=bool(abs(mm/.1-1)<=.25 and direction>=.8)
                        probes.append(observed)
    return dict(input=src,qa=qa,split_index=int(ix[cut]),time_s=t[ix[cut]],observed=rows,controls=probes)


def main(work,out):
    days={d:run(work,d) for d in DAYS}
    trials=[x for daily in days.values() for x in daily['controls']]
    calls=[[(x['site'],int(x['hz'])) for x in day['observed'] if x['passes']] for day in days.values()]
    results={}
    for db in [0,20]:
        t=[x for x in trials if x['db']==db]
        ok={k:sum(x['passes'] for x in t if x['point']==k) for k in TESTS}
        n=len(t)//4
        assert n==384 and len(t)==4*n
        results[db]=dict(n_per_kind=n,passing=ok,amplitude_and_direction=sum(x['recovered'] for x in t if x['point']=='phase'),
                     adequate=bool(ok['phase']>=.9*n and max(ok[k] for k in TESTS[1:])<=.05*n))
    shared=sorted(set(calls[0])&set(calls[1]))
    print(calls,shared,results)
    record=dict(source=filehash(SPEC),days=days,observed_calls=calls,both=shared,summary=results,
             apparent='For phase controls, average the two fitted quadrature pairs, each divided by the modulus of the fitted carrier in its half. The angle is relative to its carrier. Peak is the norm divided by 4 pi f_c/c. Physical interpretation requires a stable isolated carrier.')
    out.write_text(json.dumps(record,indent=1,allow_nan=False,default=unpack)+'\n')
    print(filehash(out))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    main(args.work,args.out)

