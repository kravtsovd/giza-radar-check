"""Fit a descriptive finite interval to the Bologna vertical line.
https://github.com/kravtsovd/giza-radar-check/issues/39#issuecomment-7689669901
"""
import argparse,hashlib,json
from pathlib import Path
import line_demo as demo
import numpy as np
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/39#issuecomment-7689669901'

def three(x):
    n=len(x)
    m=15
    i,j=np.triu_indices(n+1,m)
    ok=(i>=m)&(j<=n-m)
    i=i[ok];j=j[ok]
    u=np.r_[0.,np.cumsum(x)]
    a=u[i]/i
    b=(u[j]-u[i])/(j-i)
    c=(u[n]-u[j])/(n-j)
    mask=(b>0)&(b>np.maximum(a,c))
    # all eligible ordered pairs, no penalty or after-the-fact constraint on the row span.
    cost=np.sum(x*x)-(a*a*i+b*b*(j-i)+c*c*(n-j))
    z=np.argmin(np.where(mask,cost,np.inf))
    close=mask&(cost<=1.01*cost[z])
    assert close[z]
    p,q=i[z],j[z]
    actual=[np.mean(x[:p]),np.mean(x[p:q]),np.mean(x[q:])]
    error=np.sum((x-np.repeat(actual,[p,q-p,n-q]))**2)
    np.testing.assert_allclose(error,cost[z],atol=1e-12,rtol=1e-11)
    rates=[]
    for length in sorted(set(j[close]-i[close])):
        depth=float(length*1600/259)
        rates.append(dict(screen_rows=int(length),ordinate_units=depth,implied_m_per_pixel=[400/depth,500/depth]))
    best=next(r for r in rates if r['screen_rows']==q-p)
    return dict(eligible=int(mask.sum()),best_sse=float(error),baseline_sse=float(np.sum((x-x.mean())**2)),
        means=[float(v)for v in actual],best_boundaries_y=[int(p)+201,int(q)+201],
        best_boundaries_ordinate=[float(demo.tick(int(v)+201))for v in (p,q)],best=best,
        close_boundaries_y=np.stack([i[close]+201,j[close]+201],axis=1).tolist(),close_spans=rates)

def spread(bounds):
    return [max(a for a,b in bounds),min(b for a,b in bounds)]
def run(a):
    results=[]
    primary=json.loads(a.first.read_bytes())
    assert hashlib.sha256(a.first.read_bytes()).hexdigest()=='dd98d41096db20914684e0fe042a3745d82ed771b39639af6fe03b27c4809e12'
    for f in primary['frames']:
        img,h=demo.frame(a.recording,f['seconds'])
        assert h==f['rgb24_sha256']
        _,q,r=demo.calibrate(img)
        for key,v in (('units_of_colorbar',q),('red_minus_blue',r)):
            def sm(x):
                return v[:,x-145-1:x-145+2].mean(1)
            for offset in [8,5,12]:
                x=(sm(426-offset)+sm(426+offset))*.5-sm(426)
                if offset==8:
                    np.testing.assert_allclose(x,f[key]['locked_at_rows'],atol=1e-11,rtol=0)
                results.append(dict(seconds=f['seconds'],channel=key,offset=offset,**three(x)))
    return dict(plan=PLAN,source=demo.PLAN,warning='Metres require the unproven assumption that the entire fitted stripe covers precisely the quoted depth.',
            common_best_m_per_pixel=spread([r['best']['implied_m_per_pixel']for r in results]),
            common_all_close_m_per_pixel=spread([s['implied_m_per_pixel']for r in results for s in r['close_spans']]),fits=results)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',type=Path)
    p.add_argument('--first',type=Path,default=Path(__file__).with_name('line_demo.json'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    j=run(a)
    for r in j['fits']:
        print(r['seconds'],r['channel'][:3],r['offset'],r['best_boundaries_y'],r['best']['screen_rows'],[v['screen_rows']for v in r['close_spans']])
    s=(json.dumps(j,indent=2,allow_nan=False)+'\n').encode()
    if a.verify:
        assert a.out.read_bytes()==s
    else:a.out.write_bytes(s)
    print(j['common_best_m_per_pixel'],j['common_all_close_m_per_pixel'],hashlib.sha256(s).hexdigest())

