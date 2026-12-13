"""Stationary two-scatterer predictions on untouched aperture halves.
https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7666266677
The null is a constant prediction for each observed complex value.
"""
from bridge_pair import (np,Path,argparse,read,dump,sha,pairs,PAIR,BANDS,TIMES,NGAPS,source,
                         window,frequency_axes)
from bridge_polar import DURATION
from bridge_frequency import activation
from bridge_primary import harmonic


def separate(u,g):
    den=1-abs(g)**2
    assert den.min()>1.e-4
    a=(u[:,0]-g*u[:,1])/den
    b=(u[:,1]-np.conj(g)*u[:,0])/den
    return np.stack([a,b],axis=1)


def combine(v,g):
    return np.stack([v[:,0]+g*v[:,1],v[:,1]+np.conj(g)*v[:,0]],axis=1)


def improve(u,g,t):
    # remove adjacent training windows that overlap a held aperture.
    est=separate(u,g)
    assert abs(combine(est,g)-u).max()<1.e-9*abs(u).max()
    group=(t>=t[len(t)//2])
    result=[]
    for j in [False,True]:
        test=group==j
        train=np.min(abs(t[test,None]-t[None,:]),axis=0)>=DURATION-1.e-10
        assert not np.any(test&train)
        constant=np.mean(u[...,train],axis=-1,keepdims=True)
        point=np.mean(est[...,train],axis=-1,keepdims=True)
        pred=combine(point,g[...,test])
        actual=u[...,test]
        pred_err=np.sum(abs(actual-pred)**2,axis=(1,3))
        mean_err=np.sum(abs(actual-constant)**2,axis=(1,3))
        result.append((pred_err,mean_err))
    a,b=np.sum(np.array(result),axis=0)
    ratio=1.-a/b
    pooled=1-a.sum(axis=0)/b.sum(axis=0)
    wins=int(np.sum(pooled[0]>pooled[1:]))
    med=np.median(ratio,axis=0)
    return dict(pooled=pooled[0],row_median=med[0],improved_rows=int((ratio[:,0]>0).sum()),
         held=[dict(test=int(np.sum(group==j)),train=int(np.sum(np.min(abs(t[group==j,None]-t[None,:]),axis=0)>=DURATION-1.e-10)),
         gain=1-r[0][:,0].sum()/r[1][:,0].sum()) for j,r in zip([False,True],result)],
         wins=wins,translated=pooled[1:],row_scores=ratio[:,0],
         passes=bool(wins>=31 and pooled[0]>.1 and med[0]>0))


def evaluate(u,h,s):
    gap=s[:,1,:33,1]-s[:,0,:33,1]
    assert (gap>0).all() and gap.max()<=NGAPS
    g=h.T[gap+NGAPS]
    a=u[:,:,:33]
    out={}
    for key,step in [('fast',1),('coarse',2)]:
        v=a[...,::step]
        w=g[...,::step]
        forward=improve(v,w,TIMES[::step])
        reflected=improve(v,np.conj(w),TIMES[::step])
        out[key]=dict(actual=forward,reflected=reflected)
    out['gap_px']=gap[:,0]
    out['min_determinant']=1-abs(g).max()**2
    return out


def known(d,h):
    # AC response to a point with imposed radial velocity. The static neighbor has no velocity of its own.
    z,info=source(d)
    kr,ka,valid=frequency_axes(info,z.shape)
    f=1.771
    w=2*np.pi*f
    t0=TIMES.mean()
    length=21*info['Grid/Col/SS']
    k0=info['Grid/Row/KCtr']
    time=np.linspace(0,info['Timeline/CollectDuration'],50001)
    theta=np.polynomial.polynomial.polyval(time,info['pfa'])
    g=h[:,NGAPS+21][None,None,:]
    a=np.array([1.,.6j])[None,:,None,None]
    stationary=combine(a,g)
    assert np.max(abs(separate(stationary,g)-a))<1.e-10
    observations=[]
    for tj in TIMES:
        index,mask,meta=window(info,kr,ka,valid,tj)
        r,c=np.where(mask)
        ky=ka[index[c]]
        t=np.interp(np.arctan2(ky,kr[r]),theta[::-1],time[::-1])
        ramp=np.exp(-2j*np.pi*ky*length)
        assert abs(np.mean(ramp)-g[0,0,len(observations)])<1.e-10
        pt=np.exp(-2j*np.pi*kr[r]*.001*np.sin(w*(t-t0))/w)
        observations.append([(pt+.6j*ramp).mean(),(.6j+pt*np.conj(ramp)).mean()])
    mixed=np.array(observations).T[None,:,None,:]
    def summary(q):
        v,t=activation(q,TIMES,k0)['phase']
        v=v[0,:,0]
        return dict(apparent_rms=np.std(v,axis=-1),
                    fraction_tone=harmonic(v,t,[f])[:,0],
                    corr_first=np.corrcoef(v[0],np.cos(w*(t-t0)))[0,1] if v[0].std()>1.e-8 else None)
    return dict(first_velocity_peak_mm_s=1.,other_velocity=0.,gap_px=21,first_hz=f,
           static=summary(stationary),stationary_separated=summary(separate(stationary,g)),
           vibrating=summary(mixed),vibrating_separated=summary(separate(mixed,g)))


def run(d):
    rec,s,u,h=pairs(d)
    out=dict(protocol=sha(PAIR.read_bytes()),basis=sha((d/'bridge_split.json').read_bytes()),results={})
    for i,name in enumerate(BANDS):
        g=evaluate(u[i],h[i],s)
        out['results'][name]=g
        for key in ('fast','coarse'):
            a=g[key]['actual']
            print(name,key,a['pooled'],a['row_median'],a['improved_rows'],a['wins'],a['passes'],
                'mirror',g[key]['reflected']['pooled'],flush=True)
    out['injection']=known(d,h[0])
    print(out['injection'])
    dump(d/'bridge_mixing.json',out)
    print('receipt',sha((d/'bridge_mixing.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    run(q.folder)

