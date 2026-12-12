"""Make all bottom-depth forecasts before opening any answer file.

Prediction code takes only the anonymous inputs and offset measurements.
The fixed rule is in protocol.json. Run this step before evaluate.py.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import time
import hashlib
import json
from locate import HERE,np,focus,DATES,Z,N,LOCK,EXTRA,check,write,digest,inputs,stencil,surface
from measure_blind import hashes,identity

LAM=.0807481657
CASES=('primary','P10','open','no_flanks','layer','permuted_time','injected','disk_mean','disk_max')
TUNE=np.array([5.25,12.25,19.25,28.25])

def normalize(a):
    mx=np.max(a,axis=-1,keepdims=True)
    return np.divide(a,mx,out=np.zeros_like(a,dtype=float),where=mx>0)

def profile(trace):
    # The boundary window is shorter and is normalized by the actual number of samples.
    y=np.asarray(trace,float)
    h=np.ones(13)
    return np.convolve(y,h,'same')/np.convolve(np.ones_like(y),h,'same')

def fit(y,s,dt,boundary=0.,positions=(5,),qa=False):
    maps,checks=focus.focus(y,s*.0807,dt,w=1300,z=Z,boundary=boundary,ratios=(.3,),
                     positions=positions,check=qa,lambda_m=LAM)
    return maps,max(checks,default=0.)

def central(m):
    return profile(m[5:10].astype(float).mean(0))

def compute_one(raw,scale,spacing,dt,row,perm,inj,phi):
    if raw.shape!=(35,N,5):raise ValueError('Expected one complete 35-position stencil')
    y=focus.correct(dict(raw=raw,spacing=spacing))
    s=scale[:15]
    keep='b0.3_p5'
    base,err=fit(y,s,dt,positions=(5,10),qa=True)
    views=dict(primary=central(base[keep]),P10=central(base['b0.3_p10']),open=central(base['open']))
    m,_=fit(y,s,dt,boundary=2.)
    views['layer']=central(m[keep])
    m,_=fit(y[:,perm],s,dt)
    views['permuted_time']=central(m[keep])
    t=(np.arange(N)-(N-1)/2)*dt
    amp=3*np.sqrt(np.mean(abs(y)**2,axis=1))
    wave=amp[:,None]*np.exp(1j*(2*np.pi*inj*t[None,:]/(s[:,None]*LAM)+phi))
    m,_=fit(y+wave,s,dt)
    views['injected']=central(m[keep])
    # No-flank P5 needs the first 15 positions only. A run must not cross into a flank row.
    all_pts=raw[:,:,0]*spacing[0]+1j*raw[:,:,1]*spacing[1]
    m,e=fit(all_pts,scale,dt,positions=(),qa=True)
    gate=m['b0.3']
    views['no_flanks']=central(focus.support(gate[:15],5))
    inside=np.linalg.norm(stencil(),axis=1)<=row['horizontal_uncertainty_m']
    views['disk_mean']=profile(gate[inside].astype(float).mean(0))
    views['disk_max']=profile(gate[inside].astype(float).max(0))
    assert all(np.isfinite(a).all() and (a>=0).all() for a in views.values())
    return views,max(err,e)

def code_hash():
    return hashlib.sha256((identity()+digest(HERE/'predict.py')+digest(Path(focus.__file__))).encode()).hexdigest()

def scene_profiles(d,date,rows):
    dest=d/f'{date}_profiles.npz'
    ids=[v['id'] for v in rows]
    key=code_hash()
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f:
            assert str(f['key'])==key and np.array_equal(f['ids'],ids)
            return {case:f[case] for case in CASES},float(f['err'])
    src=d/(date+'.npz')
    with np.load(src,allow_pickle=False) as x:
        assert str(x['date'])==date and np.array_equal(x['ids'],ids) and str(x['digest'])==identity()
        raw=x['raw']
        dt,sc,sp=float(x['dt']),x['scale'],x['spacing']
    perm=np.random.default_rng(710442+int(date)).permutation(N)
    phi=np.random.default_rng(771021).uniform(0,2*np.pi,len(rows))
    profiles={case:np.zeros((len(rows),len(Z))) for case in CASES}
    errs=[]
    t0=time.monotonic()
    for i,row in enumerate(rows):
        m,err=compute_one(raw[i],sc[i],sp,dt,row,perm,TUNE[i%len(TUNE)],phi[i])
        for case in CASES:profiles[case][i]=m[case]
        errs.append(err)
        if (i+1)%3==0:print('fit',date,i+1,len(rows),round(time.monotonic()-t0,1),flush=True)
    tmp=dest.with_suffix('.pending.npz')
    np.savez_compressed(tmp,key=key,ids=ids,**profiles,err=max(errs))
    tmp.replace(dest)
    return profiles,max(errs)

def guess(z):
    if z.max()<=0:return None
    hits=np.flatnonzero(z==z.max())
    return float(Z[hits[(len(hits)-1)//2]])

def combine(scenes,rows):
    groups=np.array([v['building_group'] for v in rows])
    stack={k:normalize(np.stack([scenes[d][k] for d in DATES])) for k in CASES}
    shared=np.zeros_like(stack['primary'])
    for i,g in enumerate(groups):
        others=groups!=g
        if others.any():
            shared[:,i]=stack['primary'][:,i]-np.median(stack['primary'][:,others],axis=1)
    curves={k:np.median(x,axis=0) for k,x in stack.items()}
    curves['without_shared_profile']=np.maximum(0,np.median(shared,axis=0))
    curves.update({d:stack['primary'][i] for i,d in enumerate(DATES)})
    return curves

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--targets',required=True,type=Path)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--partial',action='store_true',help='Only compute the available profiles. Never emit partial forecasts.')
    args=p.parse_args()
    d=args.work
    check(args.targets,hashes()['targets.json'])
    rows=inputs(args.targets)
    records,errs={},{}
    for date in DATES:
        if args.partial and not (d/(date+'.npz')).exists():continue
        records[date],errs[date]=scene_profiles(d,date,rows)
    if args.partial:return
    curves=combine(records,rows)
    out=[]
    for i,row in enumerate(rows):
        guesses={key:guess(z[i]) for key,z in curves.items()}
        out.append(dict(id=row['id'],predicted_m=guesses,injected_m=TUNE[i%len(TUNE)]))
    forecasts=dict(protocol_sha256=LOCK,sensitivity_sha256=EXTRA,field_sha256=hashes(),
              code_sha256=code_hash(),dates=DATES,max_least_squares_error=errs,
              grid_m=[.25,50.,.25],rule='primary',records=out)
    dest=d/'forecast.json'
    if dest.exists():
        assert json.loads(dest.read_text())==forecasts,'Forecast changed. Preserve the original.'
    else:write(dest,forecasts)
    h=digest(dest)
    seal=d/'forecast.sha256'
    if seal.exists():assert seal.read_text().split()[0]==h
    else:seal.write_text(h+'  forecast.json\n')
    np.savez_compressed(d/'profiles.npz',z=Z,**curves)
    print('forecast',h,'missing',sum(r['predicted_m']['primary'] is None for r in out),
          'injection hits',sum(abs((r['predicted_m']['injected'] or -100)-r['injected_m'])<=3 for r in out))
if __name__=='__main__':main()
