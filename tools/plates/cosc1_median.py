"""Controlled vertical profile. Can the descending train be separated from an upward reflection?
Archive https://doi.org/10.5880/GFZ.4.2.2020.010
Method https://tubaf.qucosa.de/api/qucosa%3A23371/attachment/ATT-0/#page=158
Thresholds and wavelet control https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7704287444
Hold all direct picks fixed. This is a targeted reanalysis of previously measured receiver intervals.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.ndimage import median_filter
import cosc1 as c

HERE=Path(__file__).resolve().parent
PLAN="https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7704287444"
TIMES=np.arange(720,851)
SLOPES=np.arange(-30,31)/20
TARGETS=[748,798]
INTERVALS=[(950,1374),(1376,1800),(1802,2050)]
EDGE=15

def interp(raw,at):
    a=np.floor(at).astype(int)
    w=at-a
    assert a.shape[0]==len(raw) and a.min()>=0 and a.max()+1<raw.shape[1]
    return (1-w)*np.take_along_axis(raw,a,axis=1)+w*np.take_along_axis(raw,a+1,axis=1)


def trial(depth,picks,raw):
    # work in direct-aligned time, so the two directions cross at the same center in raw time.
    n=len(depth)
    mid=slice(EDGE,-EDGE)
    p=picks[mid]
    mu=float(np.mean(p))
    assert np.all(np.diff(depth)>0) and np.all(np.diff(p)>=0)
    rms=np.sqrt(np.mean(interp(raw,TIMES[None,:]-picks[:,None])**2,axis=1))
    assert np.all(rms>0.)
    times=np.arange(TIMES[0]-7,TIMES[-1]+8)
    lags=np.arange(-int(np.floor(picks.min())),1001)
    aligned=interp(raw,lags[None,:]+picks[:,None])
    assert np.isfinite(aligned).all()

    def decompose(y):
        median=median_filter(y,size=(31,1),mode='nearest')[mid]
        # Verify edge exclusion and enforce exact separation, before any scan.
        for j in [0,(n-30)//2,n-31]:
            assert np.array_equal(median[j],np.median(y[j:j+31],axis=0))
        return median,y[mid]-median

    removed,residual=decompose(aligned)
    assert np.allclose(removed+residual,aligned[mid])
    outputs={}

    def trace(field,slope):
        at=times[None,:]-mu-slope*(p-mu)[:,None]-p[:,None]-lags[0]
        return (interp(field,at)/rms[mid,None]).mean(axis=0)

    def series(field,slope):
        sig=trace(field,slope)
        score=np.convolve(sig**2,np.full(15,1/15),'valid')
        assert len(score)==len(TIMES)
        assert np.allclose(score,[np.mean(sig[j:j+15]**2) for j in range(len(TIMES))])
        return score

    down,flat,up=[SLOPES.tolist().index(i) for i in (-1,0,1)]
    def read(a,j):
        i=int(np.argmax(a[:,j]))
        return dict(t_ms=int(TIMES[j]),best_slope=float(SLOPES[i]),
                    up=float(a[up,j]),flat=float(a[flat,j]),down=float(a[down,j]),
                    direction=bool(.75<=SLOPES[i]<=1.25 and a[up,j]>max(a[flat,j],a[down,j])))

    for label,field in [('input',aligned[mid]),('removed',removed),('residual',residual)]:
        grid=np.vstack([series(field,s) for s in SLOPES])
        i,j=np.unravel_index(np.argmax(grid),grid.shape)
        best=read(grid,int(np.argmax(grid[up])))
        outputs[label]=dict(total_peak=read(grid,j),best_up=best,down_max=read(grid,int(np.argmax(grid[down]))),
                         targets=[read(grid,t-TIMES[0]) for t in TARGETS],
                         up_profile=grid[up].tolist(),reverse_profile=grid[down].tolist(),
                         rms=float(np.sqrt(np.mean((field/rms[mid,None])**2))),grid=grid.tolist())
    for slope in [-1,0,1]:
        assert np.allclose(trace(aligned[mid],slope),trace(removed,slope)+trace(residual,slope))

    # Measure response to a known extra arrival on the real data. The median is nonlinear.
    def add(t,slope):
        tc=t-mu-slope*(picks-mu)
        dt=np.arange(raw.shape[1])[None,:]-tc[:,None]
        wave=(np.pi*.075*dt)**2
        wave=2*rms[:,None]*(1-2*wave)*np.exp(-wave)
        delta=interp(wave,lags[None,:]+picks[:,None])
        after=decompose(aligned+delta)[1]-residual
        ix=slice(t-TIMES[0],t-TIMES[0]+15)
        before=trace(delta[mid],slope)[ix]
        got=trace(after,slope)[ix]
        amplitude=float(np.linalg.norm(got)/np.linalg.norm(before))
        return dict(retained=amplitude,peak_ratio=float(abs(got).max()/abs(before).max()),
                    signed_projection=float(got@before/(before@before)),added=before.tolist(),returned=got.tolist())

    controls=[]
    for t in TARGETS:
        u,d=add(t,1),add(t,-1)
        controls.append(dict(t_ms=t,up=u,down=d,valid=u["retained"]>=.5 and d["retained"]<=.25))
    r=outputs["residual"]["best_up"]
    label={str(d['t_ms']):("inconclusive" if not d["valid"] else
          "pass" if abs(r['t_ms']-d['t_ms'])<=10 and r['direction'] else "fail") for d in controls}
    return dict(n=n,used=n-30,first=float(depth[EDGE]),last=float(depth[-1-EDGE]),mean_reference_ms=mu,
                scores=outputs,controls=controls,decision=label)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('out',type=Path)
    a=cli.parse_args()
    z,raw,_,_=c.read(a.archive)
    y,p,_=c.first(z,raw)
    frozen=json.loads((HERE/'cosc1_first.json').read_bytes())['first']
    assert frozen['curve_ms']==p.tolist() and frozen['depth_m']==z.tolist()
    cases={}
    for label,(lo,hi) in zip('ABC',INTERVALS,strict=True):
        use=(z>=lo)&(z<=hi)
        cases[label]=r=trial(z[use],p[use],y[use])
        print(label,r['n'],r['used'],r['decision'])
        for field,item in r['scores'].items():
            w=item['best_up']
            print(field,item['total_peak']['t_ms'],item['total_peak']['best_slope'],
                  w['t_ms'],w['best_slope'],*[round(w[key],4)for key in ('up','flat','down')])
        for d in r['controls']:
            print(label,d['t_ms'],*[round(d[k]['retained'],5)for k in ('up','down')])
    status={str(t):[r["decision"][str(t)]for r in cases.values()]for t in TARGETS}
    result=dict(plan=PLAN,source=c.URL,archive_sha256=c.ARCHIVE,
        method_sha256=c.sha(Path(__file__).read_bytes()),direct_code_sha256=c.sha(Path(c.__file__).read_bytes()),
        depths_m=INTERVALS,target_ms=TARGETS,slope=SLOPES.tolist(),times=TIMES.tolist(),
        convention='T - mean(p) - s*(p - mean(p)), +1 upward, -1 downward. Block mean after edge removal. Common input RMS.',
        control='Ricker at 75 Hz. Ratio of 15 ms waveform norms, not power. The medians are recalculated after addition.',
        blocks=cases,status=status,confirmed={k:all(q=='pass' for q in v) for k,v in status.items()})
    a.out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')

if __name__=='__main__':
    main()
