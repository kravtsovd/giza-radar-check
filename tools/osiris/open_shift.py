"""Open azimuth registration on 128 x 128 reference samples.

Plan https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7664815872
The reference support stays fixed. The moving field comes from the actual
band, including samples outside that support. Each trial fits its own complex
scale. No physical motion or range velocity is assumed.
"""
from pathlib import Path
from hashlib import sha256
import json, time, argparse
import numpy as np
from scipy.optimize import minimize_scalar
import sweep, x50, focus
import injection_field as signal
from injection import BANKS, DEPTH, CENTERS, N, P, SAMPLE, pick

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7664815872'
PAIR=np.array([-1.,-.1,0.,.1,1.])
OFF=np.arange(-4,5)
X=np.linspace(-3,3,61)
# after removing the common phase the squared inner product and energy span at most 849 Hz. Interpolate them separately.
IV=np.linalg.inv(np.polynomial.polynomial.polyvander(OFF/4.,8))
COARSE=np.einsum('ij,kj->ik',IV.T,np.polynomial.polynomial.polyvander(X/4.,8),optimize=False)
assert np.max(abs(COARSE[:,::10]-np.eye(9)[:,1:-1]))<1e-10
MODES=['centered','native']
HERE=Path(__file__).parent

def sha(p):return sha256(p.read_bytes()).hexdigest()

def write(path,obj):
    tmp=path.with_suffix('.writing')
    assert not path.exists()
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(path)
    print('saved',path.name,sha(path),flush=True)


def mat(a,b):
    with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
        c=a@b
    assert np.isfinite(c).all()
    return c


class Band:
    def __init__(self,info,idx,j,spec):
        self.p=info['prf']
        r,c=info['pts'][idx]
        self.f=info['first'][j]+np.arange(len(spec))
        assert len(spec)==signal.W+N-1
        self.row=r+np.arange(-68,68)
        self.D=np.exp(np.outer(self.f,self.row)*(2j*np.pi/self.p))/self.p
        self.spec=spec[:,c-info['lo']-64:c-info['lo']+64]
        assert self.spec.shape==(len(spec),128)
        self.pos=0
        self.value=self.direct(0)
    def direct(self,i,d=0.,extended=True):
        sl=slice(i,i+signal.W)
        if extended and d==0:return mat(self.D[sl].T,self.spec[sl])
        f=self.f[sl]
        row=self.row if extended else self.row[4:-4]
        return mat(np.exp(2j*np.pi*np.outer((row+d)/self.p,f)),self.spec[sl])/self.p
    def block(self,i,n):
        assert i==self.pos and 0<=i<i+n<=N
        k=min(n,N-1-i)
        a=slice(i,i+k)
        b=slice(i+signal.W,i+k+signal.W)
        batch=np.empty((k+1,136,128),complex)
        batch[0]=self.value
        batch[1:]=self.D[b,:,None]*self.spec[b,None,:]
        batch[1:]-=self.D[a,:,None]*self.spec[a,None,:]
        np.cumsum(batch,axis=0,out=batch)
        self.pos=i+k
        self.value=batch[-1].copy()
        return batch[:n]


def references(a,gap,p):
    base=a[:,4:-4]
    ramp=np.exp(2j*np.pi*gap*np.arange(-64,64)/p)
    return np.stack([base*ramp[None,:,None],base],axis=1)


def nodes(a,b):
    # a [batch,mode,128,128] stays fixed. b contains support plus four real samples at each end.
    aa=a.conj()
    na=np.einsum('brij,brij->br',aa,a,optimize=False).real
    nb=np.empty((len(a),9))
    num=np.empty((len(a),a.shape[1],9))
    for j in range(9):
        view=b[:,j:j+128]
        nb[:,j]=np.einsum('bij,bij->b',view,view.conj(),optimize=False).real
        num[:,:,j]=abs(np.einsum('brij,bij->br',aa,view,optimize=False))**2
    assert (na>0).all() and (nb>0).all()
    scale=nb[:,4,None]
    return num/(na[:,:,None]*scale[:,None,:]),nb/scale


def values(c,x):
    p=c[:,8].copy()
    for k in range(7,-1,-1):
        p*=x
        p+=c[:,k]
    return p


def maxima(num,den):
    # The fixed grid locates the strongest lobe. Compare both endpoints even when the largest grid value is at an edge.
    m=num.shape[1]
    u=num.reshape(-1,9)
    v=np.repeat(den,m,axis=0)
    a=mat(u,IV.T)
    b=mat(v,IV.T)
    profile=mat(u,COARSE)/mat(v,COARSE)
    sel=np.argmax(profile,axis=1)
    flat=np.ptp(profile,axis=1)<=1e-12
    l=X[np.maximum(0,sel-1)]/4
    h=X[np.minimum(len(X)-1,sel+1)]/4
    def score(z):return values(a,z)/values(b,z)
    # Bounded search, evaluated in parallel for each center.
    for _ in range(36):
        x=(2*l+h)/3
        y=(l+2*h)/3
        right=score(y)>score(x)
        l=np.where(right,x,l)
        h=np.where(right,h,y)
    z=(h+l)/2
    score0=score(z)
    for e in (0,-1):
        outer=profile[:,e]>=score0-1e-15
        z=np.where(outer,X[e]/4,z)
        score0=np.where(outer,profile[:,e],score0)
    peak=4*z
    bad=(abs(peak)>=3-1e-6)|flat
    q=np.where(flat,0.,np.round(peak,4))
    assert np.isfinite(profile).all() and np.max(score0)<1+1e-8 and np.min(score0)>-1.e-10
    return np.stack([q,bad.astype(float),score0,profile[:,30],np.ptp(profile,axis=1)],-1).reshape(len(num),m,5)


def full_check(ref,b,i,est,h=0.):
    # Independent untruncated synthesis from frequencies and actual row positions, on a half-pixel grid and at a fitted peak.
    checks=[]
    for y,row in zip(ref,est):
        n=np.vdot(y,y).real
        def exact(d):
            z=b.direct(i,d-h,extended=False)
            return float(abs(np.vdot(y,z))**2/(n*np.vdot(z,z).real))
        grid=np.linspace(-3.,3.,13)
        v=np.array([exact(d) for d in grid])
        k=np.argmax(v)
        lo,hi=grid[max(0,k-1)],grid[min(len(v)-1,k+1)]
        result=minimize_scalar(lambda x:-exact(x),bounds=(lo,hi),method='bounded',options={'xatol':1e-7})
        assert result.success
        val,x=max([(v[k],grid[k]),(-result.fun,result.x)])
        checks.append([float(abs(row[0]-x)),float(abs(val-row[2])),abs(exact(row[0])-row[2]),float(abs(v[6]-row[3]))])
    worst=np.max(checks,axis=0)
    assert worst[0]<.0001 and max(worst[1:])<1e-8,(i,worst)
    return worst.tolist()


def track(info,fields,idx,gap):
    a,b=[Band(info,idx,k,x) for k,x in enumerate(fields)]
    output=np.empty((N,2,5))
    qc=[]
    for i in range(0,N,20):
        n=min(N-i,20)
        ref=references(a.block(i,n),gap,info['prf'])
        moving=b.block(i,n)
        out=maxima(*nodes(ref,moving))
        output[i:i+n]=out
        for j in (0,850,1700):
            if i<=j<i+n:
                base=references(a.direct(j)[None],gap,info['prf'])[0]
                assert signal.rel(base-ref[j-i],base)<1.e-8
                qc.append(full_check(base,b,j,out[j-i]))
    assert len(qc)==3
    return output,np.max(qc,axis=0).tolist()


def transport(info,fields,idx,gap):
    a,b=[Band(info,idx,k,x) for k,x in enumerate(fields)]
    out=[]
    qc=[]
    for j in SAMPLE:
        A=a.direct(j)
        B=b.direct(j)
        views=references(A[None],gap,info['prf'])[0]
        ref=np.r_[views,B[None,4:-4]]
        inputs=np.stack([b.direct(j,-h) for h in PAIR])
        y=maxima(*nodes(np.broadcast_to(ref,(len(inputs),*ref.shape)),inputs))
        if j in (0,850,1700):
            for h,rows in zip(PAIR,y):
                qc.append(full_check(ref,b,j,rows,h))
        out.append(y)
    t=np.stack(out)
    stats={}
    for m,name in enumerate(MODES+['self']):
        values=t[:,:,m,0]
        bad=t[:,:,m,1]>0
        stats[name]=r={}
        for k in (0,1):
            h=float(-PAIR[k])
            subset=[k,2,4-k]
            clipped=bad[:,subset].any(1)
            shift=values[:,subset]-values[:,2,None]
            gain=(shift[:,2]-shift[:,0])/(2*h)
            error=np.abs(shift-PAIR[subset]).max(1)
            ok=(gain>=.8-1e-10)&(gain<=1.2+1e-10)&(error<=.2*h+1e-10)&~clipped
            r[str(h)]=dict(count=int(ok.sum()),pass28=bool(ok.sum()>=28),clipped=int(clipped.sum()),
                        valid=int((~clipped).sum()),absolute_median_px=float(np.median(abs(values[:,2]))))
    assert all(v['count']==35 for v in stats['self'].values())
    return dict(cases=stats,raw=t.tolist(),direct=np.max(qc,axis=0).tolist())


def stationary(info,bank,gap):
    # An ideal point at the exact chosen pixel, without the background, uses a common range profile.
    p=info['prf']
    rr=np.arange(-68,68)
    base=np.arange(signal.W)-(signal.W-1)/2
    out=[]
    for j in (-850,0,850):
        def point(c):
            az=np.exp(2j*np.pi*np.outer(rr,base+j+c)/p).sum(axis=1)
            wave=np.sinc(np.arange(-64,64)*bank.point_band)
            return az[:,None]*wave
        a=references(point(-gap/2)[None],gap,p)
        b=point(gap/2)[None]
        y=maxima(*nodes(a,b))[0]
        out.append(y.tolist())
    err=np.max(abs(np.array(out)[:,0,0]))
    assert err<=.0001
    return out


def window_fit(dy,bad,info,idx,label):
    y=dy.astype(complex)*float(info['spacing'][0])
    p=info['delta']*(2*np.pi)*CENTERS/info['s'][idx]
    score,r=focus.fits(y,DEPTH[:,None]*p,P)
    winners,hits=pick(score,r,label)
    clean=~np.lib.stride_tricks.sliding_window_view(bad,P).any(1)
    assert len(clean)==402
    recovered=hits[0]
    pos=score.max(0)>0
    best=np.where(pos,DEPTH[score.argmax(0)],-1)
    out={'clipped_centers':int(bad.sum()),'clean_starts':int(clean.sum()),'all':winners['positive'],
         'clean_hits':int((recovered&clean).sum()),'clean_bits':np.packbits(recovered&clean).tobytes().hex(),
         'clean_pass':bool((recovered&clean).sum()>=322),'mode_trace':best.tolist(),
         'changes_px':dy.round(4).tolist(),'bad_bits':np.packbits(bad).tobytes().hex()}
    return out


def injected(info,fields,bank,idx,gap):
    pairs={}
    qc=[]
    ref,qa=track(info,fields,idx,gap)
    qc.append(qa)
    def project(kind,model,beta):
        add=bank.spectrum(kind,13.25,beta,0.,model,10)
        changed=bank.apply(add,kind)
        value,test=track(info,changed,idx,gap)
        qc.append(test)
        return value
    for kind in ('patch','point'):
        base=ref if kind=='patch' else project('point','motion',0.)
        mod=project(kind,'motion',.2)
        stationary_copy=project(kind,'series',.2)
        pairs[kind]=alts={}
        for j,mode in enumerate(MODES):
            def analyze(after):
                dy=after[:,j,0]-base[:,j,0]
                bad=(after[:,j,1]>0)|(base[:,j,1]>0)
                return window_fit(dy,bad,info,idx,13.25)
            first=analyze(mod)
            second=analyze(stationary_copy)
            alts[mode]=dict(injected=first,series=second,
                absolute_offset_px=signal.stats(abs(base[:,j,0])),boundary_count=int(base[:,j,1].sum()),
                max_shift_difference=float(abs(mod[:,j,0]-stationary_copy[:,j,0]).max()),
                changed_estimates=int((mod[:,j,0]!=stationary_copy[:,j,0]).sum()),
                different_hits=(int(first['all']['bits'],16)^int(second['all']['bits'],16)).bit_count(),
                different_clean_hits=(int(first['clean_bits'],16)^int(second['clean_bits'],16)).bit_count())
    return dict(rows=pairs,direct=np.max(qc,axis=0).tolist(),baseline=ref.tolist())


def run(args):
    # cases were specified before this estimator ran. Reusing the old spectra holds the measurement fixed.
    watch=time.monotonic()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    sc=x50.scene(args.iceye,True)
    try:
        for case in args.cases:
            idxs=[139,111] if case=='raw' else [139]
            offset={'c1':-2100,'c2':-1300}.get(case,0)
            pts=x50.locations(sc,offset)
            local,lo,meta=sweep.field(sc,case,pts)
            for idx in idxs:
                for tag,gap in BANKS.items():
                    dst=out/f'{case}{idx}_{tag}.json'
                    stamp=sha(Path(__file__))
                    if dst.exists():
                        assert json.loads(dst.read_bytes())['code']==stamp
                        print('cached',dst.name,flush=True)
                        continue
                    info,fields,unused,base=signal.grid_info(sc,case,args.fine,gap)
                    model=signal.Addition(info,base,fields,local,lo,idx)
                    zero=stationary(info,model,gap)
                    check=transport(info,fields,idx,gap)
                    print('transport',case,idx,tag,[[s['count'] for s in mode.values()] for mode in check['cases'].values()],
                          'direct',check['direct'],int(time.monotonic()-watch),flush=True)
                    changes=injected(info,fields,model,idx,gap)
                    print('recover',case,idx,tag,[[s['injected']['all']['recovered'],s['injected']['clean_hits']] for group in changes['rows'].values() for s in group.values()],
                          'direct',changes['direct'],int(time.monotonic()-watch),flush=True)
                    record=dict(registration=PLAN,code=stamp,source=base['baseline_sha256'],case=case,index=idx,bank=tag,gap_Hz=gap,
                        point=zero,translation=check,recovery=changes)
                    assert sha(Path(__file__))==stamp
                    write(dst,record)
            del local
    finally:
        sc.f.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['iceye','fine','out']:
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--cases',nargs='+',choices=['raw','noise','c1','c2'],default=['c1','c2','noise','raw'])
    args=p.parse_args()
    run(args)

