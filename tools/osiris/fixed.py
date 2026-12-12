"""A stationary-field test using the X50 line geometry, without a radar acquisition.

See fixed_plan.json. Every look is a spectral projection of the same fixed
complex field. Nothing is translated between looks. Only the filter changes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import sweep
import focus
from layers import inverse

HERE=Path(__file__).resolve().parent
W=1300
B=850
D=np.round(np.arange(.1,50.001,.05),2)
K=np.arange(-850,851)
LAMBDA=.0807481657
source=lambda name:json.loads((HERE/name).read_text())
plan=source('fixed_plan.json')
geometry=source('fixed_geometry.json')
rng=np.arange(plan['interval'][0],plan['interval'][1]+1)
index=np.r_[rng,149:169].astype(int)

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def build(m,n,gap):
    pts=np.array(geometry['pts'])
    p=pts[plan['anchor']]
    back=np.rint(pts[-20:].reshape(2,10,2).mean(0)).astype(int)
    points=[(a,r,1.) for a,r in back]
    for dr in np.arange(-(n//2),n//2+1)*15:
        points.append((p[0],p[1]+dr,1.))
        if m:points.append((p[0]+m,p[1]+dr+3,.5*np.exp(.25j*np.pi)))
    first=-850.-(B-1)/2+np.array([-gap,gap])/2
    fs=geometry['prf']
    lo,hi=pts[:,1].min()-64,pts[:,1].max()+64
    cols=np.arange(lo,hi)
    rows=np.unique([p[0] for p in points])
    field=np.zeros((len(rows),len(cols)),complex)
    for a,r,coeff in points:
        field[np.searchsorted(rows,a)]+=coeff*np.exp(-.125*(cols-r)**2)
    out=[]
    for start in first:
        freq=start+np.arange(B+len(K)-1)
        op=np.exp((-2j*np.pi/fs)*np.outer(freq,rows))
        with np.errstate(all='ignore'):
            X=op@field
        assert np.isfinite(X).all()
        out.append(X)
    return dict(pts=pts[index],lo=lo,prf=fs,spacing=np.array(geometry['spacing']),first=first),out

def longest(valid):
    # Maximize the consecutive count separately for every depth and start.
    count=np.zeros(valid.shape[1:],np.int16)
    best=0
    for row in valid:
        count=np.where(row,count+1,0)
        best=max(best,int(count.max()))
    return best

def best_interval(a,p):
    # The bottleneck is the smallest score at any of the required positions.
    best=None
    for i in range(len(a)-p+1):
        z=a[i:i+p].min(axis=0)
        j=np.unravel_index(z.argmax(),z.shape)
        v=float(z[j])
        if v<=0 or (best and best['weakest_R2']>=v):continue
        best=dict(P=[int(rng[i]),int(rng[i+p-1])],weakest_R2=v,
                  depth_index=int(j[0]),display_m=float(D[j[0]]))
        if len(j)>1:
            best['common_start']=int(j[1])
            best['per_position_R2']=a[i:i+p,j[0],j[1]].tolist()
    return best

def summarize(scores,near):
    ans={}
    for name,v in [('common_window',scores),('any_start_per_position',scores.max(axis=-1))]:
        def details(x):
            return dict(consecutive_any=longest(x>0),consecutive_over_point1=longest(x>.1))
        ans[name]=dict(**details(v),p5=best_interval(v,5),p10=best_interval(v,10))
        if near is not None:ans[name]['near_prediction']=details(v[:,near])
    return ans

def score(raw,spacing,m):
    refs=focus.reference(raw)
    y=focus.correct(dict(raw=raw,spacing=spacing))
    theta=K*2*np.pi*geometry['true_dt']*.0807/LAMBDA
    s=np.array(geometry['s'])[rng]
    expected=float(inverse(abs(m)*s[len(s)//2]*LAMBDA/.0807/geometry['true_dt']/geometry['prf']))
    idx=int(np.argmin(abs(D-expected))) if m else None
    scores=np.zeros((len(rng),len(D),len(K)-W+1))
    peaks=[]
    for i,signal in enumerate(y):
        phi=np.outer(focus.equivalent(D,2.)/s[i],theta)
        R,r=focus.fits(signal,phi,W)
        assert np.isfinite(R).all() and np.isfinite(r).all()
        scores[i]=np.where((r>.3)&(R>0),R,0.)
        j,k=np.unravel_index(np.argmax(scores[i]),R.shape)
        best=None
        if scores[i,j,k]>0:
            compare=focus.direct(signal,phi[j],W,k)
            np.testing.assert_allclose([R[j,k],r[j,k]],compare,rtol=1.e-7,atol=1.e-8)
            best=[float(D[j]),int(k),float(R[j,k]),float(r[j,k])]
        peaks.append(best)
    # Reconcile the reduction with the production code, including erosion at edges.
    a,_=focus.focus(y,s,geometry['true_dt'],z=D,boundary=2.,ratios=(.3,),positions=(5,10),lambda_m=LAMBDA)
    np.testing.assert_allclose(scores.max(2),a['b0.3'],rtol=1.e-5,atol=1.e-7)
    tests=summarize(scores,idx)
    for width in (5,10):
        assert bool(tests['any_start_per_position']['p'+str(width)])==bool(a['b0.3_p'+str(width)].any())
    coh=raw[:-20,:,2]
    return dict(predicted_m=expected if m else None,nearest_D_m=float(D[idx]) if m else None,
                coherence_median_by_position=np.median(coh,axis=1).tolist(),
                positions_median_coherence_over_point9=int((np.median(coh,axis=1)>.9).sum()),
                median_reference_norm_px=float(np.median(np.linalg.norm(refs,axis=1))),
                median_rms_m=float(np.median(np.sqrt(np.mean(abs(y)**2,axis=1)))),
                position_peaks_depth_start_adjR2_ratio=peaks,**tests)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--first-only',action='store_true')
    args=p.parse_args()
    for row in (HERE/'fixed_plan.sha256').read_text().splitlines():
        h,f=row.split()
        if digest(HERE/f)!=h:raise ValueError(f)
    args.work.mkdir(parents=True,exist_ok=True)
    inputs=['fixed_plan.json','fixed_geometry.json','fixed.py','layers.py','sweep.py','focus.py','x50.py','tracking.py']
    hashes={f:digest(HERE/f) for f in inputs}
    output=dict(source=hashes,positions=rng.tolist(),rows=[])
    for n in [5,1]:
        for gap in plan['look_gaps_Hz']:
            for m in [187,0,300]:
                name=f'fixed_{n}_{gap}_{m}'
                if args.first_only and output['rows']:return
                filename=args.work/(name+'.npz')
                if filename.exists():
                    with np.load(filename,allow_pickle=False) as archive:
                        assert json.loads(str(archive['source']))==hashes and str(archive['name'])==name
                        raw=archive['raw']
                        qa=json.loads(str(archive['qa']))
                else:
                    info,spectra=build(m,n,gap)
                    raw,qa=sweep.trace(info,spectra,gap,B)
                    assert qa['grid_disagreements']==0 and np.isfinite(raw).all()
                    tmp=filename.with_suffix('.partial.npz')
                    np.savez_compressed(tmp,raw=raw,qa=json.dumps(qa),source=json.dumps(hashes),name=name)
                    tmp.replace(filename)
                record=dict(spacing_px=m,points_per_row=n,gap_Hz=gap,qa=qa,
                            track_sha256=hashlib.sha256(raw.astype('<f8').tobytes()).hexdigest(),
                            **score(raw,np.array(geometry['spacing']),m))
                output['rows'].append(record)
                print(name,record['predicted_m'],record['common_window']['p10'],record['any_start_per_position']['p10'],flush=True)
                tmp=args.work/'fixed.tmp'
                tmp.write_text(json.dumps(output,indent=1,allow_nan=False)+'\n')
                tmp.replace(args.work/('first_fixed.json' if args.first_only else 'fixed.json'))

if __name__=='__main__':
    main()
