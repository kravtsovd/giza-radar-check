"""Explore motion baselines for the primary placements, separately from the original verdict.

See https://github.com/kravtsovd/giza-radar-check/issues/32#issuecomment-7682532044
and printed_plan.json. Pass --work for local tracks or omit it to score saved tables.
"""
from pathlib import Path
import argparse, time
import printed_score as p
from printed_score import np, N, W, M, DATES, CENTERS, write, LOCK

METRICS=('unclipped','origin','center','trend')
WINDOWS=(W,N)
DIAGNOSIS='Keep the original observed tracks. Remove the same background from y and the two regressors. Maximize over starts for each mark independently.'
T=np.arange(N)-(N-1)/2
roll=p.focus.rolling
assert (p.GAPS[0],p.WAVELENGTHS[0],p.MAPPING[0],p.SURFACE[0])==(88.57,.24,'wire','outer')


def direct(y,phi,w,start):
    sl=slice(start,start+w)
    v=y[sl]
    x=np.column_stack([np.cos(phi[sl]),np.sin(phi[sl])])
    a=np.column_stack([np.ones(w),T[sl]/w])
    def err(b):
        return np.sum(abs(v-np.einsum("ij,j->i",b,np.linalg.lstsq(b,v,rcond=None)[0]))**2)
    r=err(x)
    centered=err(a[:,:1])
    return np.array([1-(2*w-1)/(2*w-5)*r/centered,
               1-r/np.sum(abs(v)**2),1-err(np.c_[a[:,:1],x])/centered,
               1-err(np.c_[a,x])/err(a)])


def gain(aa,ab,bb,ay,by):
    det=aa*bb-ab**2
    assert np.min(det)>0 and (det>1e-10*aa*bb).all()
    return (bb*abs(ay)**2+aa*abs(by)**2-2*ab*(ay*by.conj()).real)/det


def evaluate(y,phase,w):
    # residualize the design as well as y for every start.
    a,b=np.cos(phase),np.sin(phase)
    aa,ab,bb,ay,by=[roll(x,w) for x in (a*a,a*b,b*b,a*y,b*y)]
    total=roll(abs(y)**2,w)
    g0=gain(aa,ab,bb,ay,by)
    sa,sb,sy=[roll(x,w) for x in (a,b,y)]
    ss=total-abs(sy)**2/w
    assert ss.min()>0
    out=[1-(2*w-1)/(2*w-5)*(total-g0)/ss,g0/total]
    def subtract(ra,rb,ry,n):
        nonlocal aa,ab,bb,ay,by
        aa-=ra*ra/n
        ab-=ra*rb/n
        bb-=rb*rb/n
        ay-=ra*ry/n
        by-=rb*ry/n
    subtract(sa,sb,sy,w)
    out.append(gain(aa,ab,bb,ay,by)/ss)
    local=T[:N-w+1]+(w-1)/2
    ta,tb,ty=[roll(T*x,w)-local*u for x,u in ((a,sa),(b,sb),(y,sy))]
    n=w*(w*w-1)/12
    subtract(ta,tb,ty,n)
    ss-=abs(ty)**2/n
    assert ss.min()>0
    out.append(gain(aa,ab,bb,ay,by)/ss)
    return np.stack(out)


def build(work,file):
    out=np.zeros((3,2,2,4,264,33))
    err=0.
    ncheck=0
    t0=time.monotonic()
    for j,date in enumerate(DATES):
        y,k,h,dt,_,_=p.read(work,date,p.GAPS[0])
        assert y.shape==(3,2,33,8,N)
        for i,(v,scale) in enumerate(zip(y[0,0].reshape(-1,N),k[0,0].ravel())):
            for l,z in enumerate(CENTERS):
                levels=z+h[0,0,i%8]+8*np.arange(-M,M+1)
                phi=(levels/scale)[:,None]*(2*np.pi*dt*T/.24)
                for d,w in enumerate(WINDOWS):
                    scores=evaluate(v,phi,w)
                    out[j,l,d,:,i]=scores.max(-1)
                    if i<8 or i%41==0 or i==263:
                        for r,s in ((0,0),(M,(N-w)//2),(32,N-w),(M,scores[3,M].argmax())):
                            err=max(err,abs(direct(v,phi[r],w,s)-scores[:,r,s]).max())
                            ncheck+=1
            if i%100==0:print(date,i,round(time.monotonic()-t0,2),flush=True)
    assert err<1e-7
    p.find.save(file,plan=LOCK,source=p.digest(),direct_error=err,direct_windows=ncheck,
                table=out.reshape(*out.shape[:4],33,8,33))


def analyze(file,primary):
    with np.load(file,allow_pickle=False) as v:
        table=v['table']
        assert str(v['plan'])==LOCK
        source=str(v['source'])
        err=float(v['direct_error'])
        n=int(v['direct_windows'])
    assert table.shape==(3,2,2,4,33,8,33)
    assert np.isfinite(table).all() and table[:,:,:,1:].min()>-1e-9 and table.max()<=1+1e-9
    with np.load(primary,allow_pickle=False) as f:
        assert str(f['plan'])==LOCK and str(f['key'])==source
        old=f['cube'][:,0,0,0,:,0,0]
    original=table[:,:,0,0].clip(min=0)
    np.testing.assert_allclose(old,original,rtol=0,atol=1e-8)
    records=[]
    for l,z in enumerate(CENTERS):
        for d,w in enumerate(WINDOWS):
            for m,name in enumerate(METRICS):
                t=table[:,l,d,m]
                counts,passes=p.all_layouts(t)
                ranks=(counts[:,:,:2]<=1).all(-1)
                mean=t[:,0].mean(axis=1)
                a=dict(depth_m=z,width=w,metric=name,counts=counts[:,0],
                       passed=bool(passes[:,0].all()),both_axes=bool(ranks[:,0].all()),
                       per_date=passes.sum(1),both_axes_per_date=ranks.sum(1),
                       all_dates=np.where(passes.all(0))[0],both_axes_all_dates=np.where(ranks.all(0))[0],
                       by_layout=counts.transpose(1,0,2),target_mean=mean[:,M],
                       best_grid_m=z+8*(mean.argmax(1)-M),target_marks=t[:,0,:,M],
                       below_or_at_zero=(t<=0).mean(axis=(1,2,3)))
                records.append(a)
    return dict(plan=LOCK,printed_code=source,
        source='https://github.com/kravtsovd/giza-radar-check/issues/32#issuecomment-7682532044',
        diagnostics=DIAGNOSIS,dates=DATES,records=records,
        counts_order=['rival layouts >= target','rival depths >= target','marks above own control median'],
        table_axes=['date','depth','width','metric','placement','mark','grid index'],
        levels_m=CENTERS,width=WINDOWS,metric=METRICS,primary_zero_count=(old==0).sum(),
        primary_entries=old.size,clipped_error=abs(old-original).max(),direct_error=err,direct_windows=n,
        n_passed=sum(a['passed'] for a in records),n_both_axes=sum(a['both_axes'] for a in records),
        all_layouts_passed=sum(len(a['all_dates']) for a in records),
        all_layouts_both_axes=sum(len(a['both_axes_all_dates']) for a in records))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('work','primary','tables','out'):
        ap.add_argument('--'+name,type=Path,required=name!='work')
    args=ap.parse_args()
    if args.work:build(args.work,args.tables)
    result=analyze(args.tables,args.primary)
    write(args.out,result)
    for a in result['records']:print(a['depth_m'],a['width'],a['metric'],a['counts'].tolist())
    print({k:v for k,v in result.items() if k.startswith(('n_','direct_','clipped_','all_layouts'))})

