"""Why are the bottom forecasts sparse? Diagnostic defined in gate_plan.json.
Rerun using the unmodified measurement archives and released prediction code.
"""
import argparse
import time
from pathlib import Path
import json
import functools
import numpy as np
from scipy import ndimage as nd
import predict as p
from evaluate import digest,locked,numbers
from verify_forecast import audit
from open_field import FIRST_FORECAST

H=1300
N=p.N
Z=p.Z
TOL=2.e-6
THRESH=(0.,.1,.3)
POSITIONS=(1,3,5,10)
def rolling(a):
    a=np.cumsum(a,axis=-1)
    d=a[...,H-1:].copy()
    d[...,1:]-=a[...,:-H]
    return d

def real_pair(a,s,c,c2,s2,cs,det):
    yc=rolling(a*c)
    ys=rolling(a*s)
    u=(s2*yc-cs*ys)/det
    v=(c2*ys-cs*yc)/det
    energy=rolling(a*a)
    full=energy-rolling(a)**2/H
    resid=energy-u*yc-v*ys
    return u,v,full,resid

def prepare(y,phase):
    c,s=np.cos(phase),np.sin(phase)
    c2,s2,cs=rolling(c*c),rolling(s*s),rolling(c*s)
    det=c2*s2-cs**2
    if np.any(4*det<=1.e-9*H**2):raise ValueError('Collinear sine and cosine')
    f=functools.partial(real_pair,s=s,c=c,c2=c2,s2=s2,cs=cs,det=det)
    u,v,t,r=f(y.real)
    i,j,b,d=f(y.imag)
    return t,r,b,d,u*u+v*v,i*i+j*j,abs(u*j-v*i)

def rescale(params,k):
    t,r,b,d,A,B,D=params
    loss=np.maximum(0.,r+(k*k)*d)
    denom=t+(k*k)*b
    adj=1.-(2*H-1)/(2*H-5)*np.divide(loss,denom,out=np.full_like(loss,2.),where=denom>0)
    return adj,A+(k*k)*B,D*k

def ratio(norm,area):
    # Use det/major^2, avoiding a division by the small eigenvalue.
    largest=(norm+np.sqrt(np.maximum(0.,norm**2-4*area**2)))*.5
    return np.divide(area,largest,out=np.zeros_like(area),where=largest>0.)

def retained(r,n,d,g):
    return (r>0)&((1.+g*g)*d>g*n) if g else (r>0)

def examples():
    phi=2.*np.pi*np.arange(N)*8./H
    out={}
    for q in [0.,.2,.5,1.]:
        y=np.cos(phi)+1j*q*np.sin(phi)
        score,n,d=rescale(prepare(y,phi[None,:]),1.)
        test=ratio(n,d)
        assert np.max(abs(test-q))<1.e-6
        out[str(q)]=dict(maximum=score.max(),estimated_axis_ratio=np.median(test),
                        eligible_windows=int(np.sum(retained(score,n,d,.3))))
    return out

def qa(params,phase,y,k):
    r,n,det=rescale(params,k)
    e=ratio(n,det)
    error=0.
    for j,t in [(0,0),(21,103),(92,208),(199,N-H)]:
        pair=p.focus.direct(y.real+1j*y.imag*k,phase[j],H,t)
        error=max(error,abs(pair[0]-r[j,t]),abs(pair[1]-e[j,t]))
    return error

def trace_set(y,scale,dt,ks):
    T=np.arange(N)-(N-1)/2
    tag=lambda n,g,f:n+'_g'+str(int(10*g))+'_p'+str(f)
    maximum=np.zeros((len(ks),len(THRESH),15,len(Z)),np.float32)
    common=np.zeros((15,len(Z),N-H+1),np.float32)
    err=0.
    for i,signal in enumerate(y):
        phi=(Z[:,None]/(scale[i]*p.LAM))*T[None,:]*(2*np.pi*dt)
        params=prepare(signal,phi)
        for j,k in enumerate(ks.values()):
            score,n,d=rescale(params,k)
            if i==7:err=max(err,qa(params,phi,signal,k))
            for l,g in enumerate(THRESH):
                if j and g!=.3:continue
                best=retained(score,n,d,g)
                maximum[j,l,i]=np.max(score,axis=1,where=best,initial=0.)
                if not j and g==.3:common[i]=np.where(best,score,0.)
        if i==7:
            v=rescale(prepare(signal*np.exp(37.j*np.pi/180),phi),1.)
            r=rescale(params,1.)
            err=max(err,np.max(abs(v[0]-r[0])),np.max(abs(ratio(*v[1:])-ratio(*r[1:]))))
    if err>TOL:raise ValueError(('direct or rotation',err))
    maps={}
    for j,name in enumerate(ks):
        for l,g in enumerate(THRESH):
            if j and g!=.3:continue
            for f in POSITIONS:
                if j and f not in [1,5]:continue
                maps[tag(name,g,f)]=p.focus.support(maximum[j,l],f)
    valid=nd.binary_opening(common>0,structure=np.ones((5,1,1),bool))
    maps['native_g3_commonP5']=np.max(common,axis=2,where=valid,initial=0)
    assert np.all(maps['native_g3_commonP5']<=maps['native_g3_p5'])
    return maps,err

def summarize(traces):
    return dict(total_cells=traces.size,all_pos=int((traces>0).sum()),
           center_positive_cells=int((traces[:,5:10]>0).sum()),
           centers_with_any=int((traces[:,5:10].max(axis=(1,2))>0).sum()),
           hits_per_depth=(traces[:,5:10]>0).sum((0,1)),maximum=float(traces.max()))

def scene(work,date,ratios,limit=None):
    from collections import defaultdict
    with np.load(work/(date+'.npz'),allow_pickle=False) as input:
        spacing=input['spacing']
        dt=float(input['dt'])
        scale=input['scale']
        raw=input['raw']
        assert str(input['digest'])==p.identity()
    weight=spacing[1]/spacing[0]
    ks={'native':1.,'pixel':1./weight}
    for d,v in ratios.items():
        if d!=date:ks[d]=v/weight
    mat=defaultdict(list)
    err=[]
    stats=[]
    start=time.monotonic()
    for i,x in enumerate(raw[:limit]):
        y=p.focus.correct(dict(raw=x,spacing=spacing))
        rms=lambda v:np.sqrt(np.mean(v*v,axis=1))
        stats.extend(rms(y.imag)/rms(y.real))
        z,worst=trace_set(y,scale[i,:15],dt,ks)
        err.append(worst)
        for key,b in z.items():mat[key].append(b)
        if (i+1)%5==0:print('gates',date,i+1,round(time.monotonic()-start,2),flush=True)
    out={k:summarize(np.stack(v)) for k,v in mat.items()}
    cur={name:np.array([p.central(a) for a in rows]) for name,rows in mat.items()}
    original={'primary':'native_g3_p5','open':'native_g0_p1','P10':'native_g3_p10'}
    changes={}
    with np.load(work/(date+'_profiles.npz'),allow_pickle=False) as first:
        for r,k in original.items():
            v=first[r][:limit]
            changes[r]=np.max(abs(cur[k]-v))
            assert changes[r]<TOL,(r,changes[r])
            assert [p.guess(a) for a in cur[k]]==[p.guess(a) for a in v],(date,r,'different peak')
    quality=dict(spacing_ratio=weight,multiplier=ks,direct_error=max(err),
                  metric_RMS_range_over_azimuth=np.percentile(stats,[10,50,90]),
                  pixel_RMS_range_over_azimuth=np.percentile(stats,[10,50,90])/weight,
                  profile_max_difference=changes,stages=out)
    return quality,cur

def run(d):
    plan=locked(p.HERE,'gate_plan.sha256')
    if locked(d,'forecast.sha256')!=FIRST_FORECAST:raise ValueError('Use original archive')
    records=json.loads((d/'score.json').read_text())['records']
    y=np.array([r['measured_m'] for r in records])
    g=np.array([r['building_group'] for r in records])
    def ratio(date):
        with np.load(d/(date+'.npz'),allow_pickle=False) as a:
            x,t=a['spacing']
        return t/x
    ratios={date:ratio(date) for date in p.DATES}
    quality={}
    data={}
    for date in p.DATES:
        quality[date],cur=scene(d,date,ratios)
        for gate in (1,5):
            cur[date+'_g3_p'+str(gate)]=cur['native_g3_p'+str(gate)]
        data[date]=cur
    keys=sorted(data[p.DATES[0]])
    totals={}
    fc=json.loads((d/'forecast.json').read_text())['records']
    for k in keys:
        raw=np.median([p.normalize(data[date][k]) for date in p.DATES],axis=0)
        vals=[p.guess(row) for row in raw]
        for key,method in [('native_g0_p1','open'),('native_g3_p5','primary'),('native_g3_p10','P10')]:
            if k==key:assert vals==[r['predicted_m'][method] for r in fc]
        metrics,_,valid=numbers(vals,y,g)
        count=[int((data[date][k].max(axis=1)>0).sum()) for date in p.DATES]
        totals[k]=dict(issued_by_date=count,metrics=metrics,forecast_m=vals)
        print(k,count,int(valid.sum()),metrics['hits']['3'],round(metrics['mae_m'],3))
    out=dict(plan=plan,forecast=FIRST_FORECAST,source_score=digest(d/'score.json'),script=digest(Path(__file__)),
             dates=p.DATES,unit_tests=examples(),by_date=quality,combined=totals)
    text=json.dumps(out,indent=1,allow_nan=False,default=lambda a:a.tolist())+'\n'
    (d/'gates.json').write_text(text)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--targets',type=Path,required=True)
    args=cli.parse_args()
    audit(args.work,args.targets)
    run(args.work)
