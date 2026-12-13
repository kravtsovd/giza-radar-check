"""A specific adversarial signal for the finite pulse classifier, and a free two-delay construction.
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7669724179
The controls do not represent an observed scattering process. The two delays are static in
the aligned coordinate, with separate complex coefficients held fixed during each pulse.
"""
from finite_score import (load_bank,transfer,judge,sources,CENTERS,ORD,L,S,N,NC,M,
   K,F,ALL,OFF,INJECT_PHASE,FRACTIONS,PLAN,DAYS,DEG,Z,C,
   carrier_design,ctrl,nodes,turn,monotonic,ArgumentParser,Path,read,np,ROOT,save,
   filehash,CubicSpline,dgemm,MODES,KINDS)
from alias_blocks import sinc_hann,PLANFILE
from finite import BETA

LABELS=('moving','two_delays')


def response(p,scale):
    # Opposite unit steps in range. The phase at the transmit center is absorbed by the complex amplitudes.
    b=p.width/(scale*p.slope)
    w=sinc_hann(b[:,None]*F)[0]
    relative=(p.rf[None,:]/scale[:,None]-p.fc)/p.slope
    return w[:,None,:]*np.exp(Z*relative[:,:,None]*F)


def direct(p):
    slots=np.linspace(0,len(p.t)-1,65).round().astype(int)
    b=p.scale[slots]
    r=response(p,b)
    pk=0.
    for j in range(2):
        wave=np.exp((Z/p.slope)*(p.f-p.fc)[:,None]*F)
        h=p.window(b,j)
        h/=h.sum(axis=1)[:,None]
        z=np.einsum('ij,jk->ik',h,wave)
        pk=max(pk,abs(z-r[:,j]).max())
    assert pk<1.e-9,pk
    return pk


def signals(p,t,scale,tables):
    # the rival is fixed analytically, with neither a fit to observations nor use of any finite-pulse coefficient.
    phase=np.exp((Z*F[None,:,None])*t[:,None,:]+1j*INJECT_PHASE)
    u=response(p,scale)
    a=.5*BETA*p.fc*np.exp((-1j*np.pi/p.slope)*F**2)
    w=u[:,:,:,None]*phase[:,None,:,:]
    rival=1+a[None,None,:,None]*(w-w.conj())
    truth=np.stack([ctrl(v,t,p.fc).reshape(len(t),L,4,NC)[:,:,0,:] for v in tables],axis=1)
    combined=np.stack([truth,rival],axis=-1)
    # Invert the mixing matrix per pulse. This second algebraic check may use the true complex control as a target.
    lower=u[:,0]
    upper=u[:,1]
    det=lower*upper.conj()-lower.conj()*upper
    assert np.min(abs(det))>.3
    den=det[:,:,None]
    first=truth[:,0]-1.
    second=truth[:,1]-1.
    A=(first*upper.conj()[:,:,None]-second*lower.conj()[:,:,None])/den
    B=(second*lower[:,:,None]-first*upper[:,:,None])/den
    paired=1+u[:,:,:,None]*A[:,None]+u.conj()[:,:,:,None]*B[:,None]
    err=abs(paired-truth).max(axis=(0,1,3))
    cond=np.sqrt((1+abs(np.cos(np.angle(upper/lower))))/(1-abs(np.cos(np.angle(upper/lower)))))
    mm=np.maximum(abs(A),abs(B)).max(axis=(0,2))
    se=abs(truth-rival)**2
    en=abs(truth-1)**2
    assert np.max(err)<1.e-13
    return combined, np.stack([se.sum(axis=(0,1,3)),en.sum(axis=(0,1,3))]), np.stack([cond.max(axis=0),mm,err])


def newbank(p,table,window,series,bank):
    ups=[]
    fn=0.
    count=0
    for half,edges in enumerate(window):
        size=len(edges)-1
        spl=[CubicSpline(p.grid,arr,axis=0,extrapolate=False) for arr in table]
        accum={}
        for lane in (0,1):
            accum[lane]=dict(cross=np.zeros((M,NC,3,2,2,2),complex),avg=np.zeros((L,NC,2),complex),
               power=np.zeros((L,NC,2)),prod=np.zeros((L,NC,2),complex))
        scores=np.zeros((2,L))
        peaks=np.zeros((3,L))
        start=monotonic()
        for k,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            n=hi-lo
            t=p.t[lo:hi]
            delta=p.clock(slice(lo,hi))[:,CENTERS]
            moment=t[:,None]+delta
            scale=p.scale[lo:hi]
            y=[s(scale) for s in spl]
            additions,se,hires=signals(p,moment,scale,y)
            scores+=se
            peaks=np.maximum(peaks,hires)
            idx,poly=nodes(t)
            # Each added column has just one associated site and carrier frequency. Only its own offset family is required.
            osc=np.exp((Z*t[:,None])*ALL)
            U=np.empty((n,M,DEG+1,2))
            U[:,:,:,0]=osc.real[:,:,None]*poly[:,None,:]
            U[:,:,:,1]=osc.imag[:,:,None]*poly[:,None,:]
            U=U.reshape(n,L,S*2*(DEG+1))
            U-=U.mean(axis=0)
            for lane in (0,1):
                a=accum[lane]
                z=series[lane][lo:hi,CENTERS].astype(complex)
                z-=z.mean(axis=0)
                v=additions[:,lane]
                a['avg']+=v.sum(axis=0)
                v-=v.mean(axis=0)
                a['power']+=np.einsum('nfjk,nfjk->fjk',v,v.conj()).real
                a['prod']+=np.einsum('nj,nfjk->fjk',z.conj(),v)
                transfer=np.empty((L,U.shape[-1],NC,2),complex)
                for f in range(L):
                    yy=np.ascontiguousarray(v[:,f]).view(float).reshape(n,-1)
                    prod=dgemm(1.,U[:,f].T,yy)
                    transfer[f]=prod.copy(order='C').view(complex).reshape(-1,NC,2)
                H=transfer.reshape(M,2*(DEG+1),NC,2)
                m=carrier_design(y[lane][idx],delta[idx],p.fc)
                for j,x in enumerate((m,turn(m))):
                    aa=x.reshape(M,NC,3,2,-1)
                    a['cross'][...,j,:]+=np.einsum('fjabp,fpjk->fjabk',aa.conj(),H)
            if k%30==0:print(p.day,half,k+1,size,round(monotonic()-start,1),flush=True)
        ups.append((scores,peaks))
        for lane in (0,1):
            a=accum[lane]
            d=bank[lane,half]
            a['avg']/=(edges[-1]-edges[0])
            pairs=[(a['cross'],d['controls'])]
            for k,nm in [('avg','mean'), ('power','energy'),('prod','mutual')]:
                base=d[nm][-4*NC*L:].reshape(L,4,NC).transpose(0,2,1)
                pairs.append((a[k],base))
            for left,right in pairs:
                err=abs(left[...,0]-right[...,0]).max()/max(1.,abs(right[...,0]).max())
                assert err<1.e-10,err
                fn=max(err,fn)
                count+=left[...,0].size
                # Place the registered two-delay rival in the second slot, originally occupied by the frozen control.
                right[...,1]=left[...,1]
    err=np.sum([s for s,q in ups],axis=0)
    v=np.maximum.reduce([q for s,q in ups])
    return dict(max_relative_moment_error=fn,moments_checked=count,
               rival_rms_relative=np.sqrt(err[0]/err[1]),maximum_condition=v[0],
               maximum_coefficient=v[1],exact_maximum_error=v[2])

def compare(day,bank,levels,ref):
    look={(r['site'],r['hz'],r['fraction'],r['phase_deg']):r for r in ref['controls'] if r['input']=='signed'}
    entries=[]
    for i,hz in enumerate(F):
        base=transfer(bank,i)
        for factor in FRACTIONS:
            for phase in (0,90,180):
                added=levels*factor*np.exp(1j*np.deg2rad(phase))
                first=transfer(bank,i,KINDS[0],added)
                alternative=transfer(bank,i,KINDS[1],added)
                for j,(site,name) in enumerate(zip(CENTERS,PLAN['sites'])):
                    check=look[name,hz,factor,phase]
                    positive=judge(first,j,base,site)
                    assert positive==check['call'] and abs(first['means'][0,0,0,j]-check['positive_gain'])<1.e-12
                    label=judge(alternative,j,base,site)
                    entries.append(dict(site=name,hz=hz,fraction=factor,phase_deg=phase,
                        moving=positive,two_delays=label,moving_gains=first['each'][:,0,0,j],
                        pair_gains=alternative['each'][:,0,0,j]))
    assert len(entries)==len(look)==576
    return entries


def rates(rows,level,hz=None):
    pool=[r for r in rows if r['fraction']==level and (hz is None or r['hz']==hz)]
    n=len(pool)
    assert n==(384 if hz is None else 48)
    cnt={k:{m:sum(u[k]==m for u in pool) for m in MODES+['none']} for k in LABELS}
    return dict(n=n,counts=cnt,below_error_limit=cnt['two_delays']['signed']<=.05*n,
         identical=sum(r['moving']==r['two_delays'] for r in pool))


def run(args):
    base=args.work/'finite_score.json'
    signed=read(base)
    assert signed['program']==filehash(ROOT/'finite_score.py')
    report=dict(plan=filehash(PLANFILE),code=filehash(Path(__file__)),source=filehash(base),dates={},
        frequency=F,amplitude_fraction=FRACTIONS,shape='Site, line, fraction and initial carrier angle. The test law and previous labels are unchanged. Two-delay labels refer to the fixed analytic construction only.')
    allrows=[]
    for day in DAYS:
        p,source,z,fields,windows,levels=sources(args,day)
        proof,bank=load_bank(args,p,0)
        assert signed['records'][day]['receipt']==proof
        check=direct(p)
        info=newbank(p,fields[:,0],windows,z,bank)
        items=compare(day,bank,levels,signed['records'][day]['flat'])
        report['dates'][day]=dict(records=items,grid_check=check,diagnostics=info,
                one_way_offset_m=C*F/(2*p.slope),component_magnitude=.5*BETA*p.fc)
        allrows.extend(items)
    report['summary']=[rates(allrows,f) for f in FRACTIONS]
    report['by_hz']={str(hz):[rates(allrows,f,hz) for f in FRACTIONS] for hz in F}
    print(report['summary'])
    save(args.work/'fixed_delays.json',report)


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['work','raw','root']:parser.add_argument('--'+key,type=Path,required=True)
    run(parser.parse_args())

