"""Best possible reassignment and calibration after the second depth trial.

Follow-up: https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663743623
Fixed numerical estimates. Moving a radar chip and recomputing is outside the bound.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from check_survey import SIGNED,METHODS,verify,read,digest


def matching(x,y):
    # uncrossing two ordered pairs cannot raise total absolute cost. Any retained subsets are allowed.
    n=len(x)
    costs=abs(np.sort(x)[:,None]-np.sort(y)[None,:])
    grid=np.zeros((n+1,n+1))
    result={}
    for keep in range(1,n+1):
        new=np.full_like(grid,np.inf)
        new[1:,1:]=np.minimum.accumulate(np.minimum.accumulate(grid[:-1,:-1]+costs,axis=0),axis=1)
        grid=new
        # Cross-check with an unordered assignment. A dummy row must be assigned to a real column and vice versa.
        m=n-keep
        matrix=np.zeros((n+m,n+m))
        matrix[:n,:n]=abs(x[:,None]-y)
        matrix[n:,n:]=np.inf
        a,b=linear_sum_assignment(matrix)
        total=matrix[a,b].sum()
        verify(np.sum((a<n)&(b<n))==keep and abs(total-new[-1,-1])<1.e-8,keep)
        result[keep]=float(total/keep)
    verify(abs(result[n]-np.mean(abs(np.sort(x)-np.sort(y))))<1.e-10,'order')
    return result


def generous_ceiling(y,keep,largest):
    # For every retained label the benchmark is a median over at least keep-largest labels.
    z=np.sort(y)
    count=keep-largest
    lower,upper=np.median(z[:count]),np.median(z[-count:])
    upper_losses=np.maximum(abs(y-lower),abs(y-upper))
    return dict(median_min=float(lower),median_max=float(upper),
                benchmark_upper=float(np.mean(np.sort(upper_losses)[-keep:])))


def affine(x,y):
    # Piecewise linear L1 cost. Test the nonnegative-slope boundary and every vertex of the line arrangement.
    def evaluate(slopes,offsets):
        vals=np.broadcast_arrays(np.atleast_1d(slopes),np.atleast_1d(offsets))
        s,t=vals
        err=abs(s[:,None]*x+t[:,None]-y)
        best=int(np.argmin(err.sum(1)))
        return dict(scale=float(s[best]),offset=float(t[best]),mae=float(err[best].mean()),
                    hits=int((err[best]<=3.+1.e-12).sum()),candidates=int(len(s)))
    j,k=np.nonzero(x[:,None]>x[None,:])
    slope=(y[j]-y[k])/(x[j]-x[k])
    offset=y[j]-slope*x[j]
    ok=slope>=0
    both=evaluate(np.r_[slope[ok],np.zeros(len(y))],np.r_[offset[ok],y])
    origin=evaluate(np.r_[0,y/x],0.)
    shift=evaluate(1.,y-x)
    verify(both['mae']<=min(origin['mae'],shift['mae'])+1.e-10,'fit')
    return dict(scale_only=origin,offset_only=shift,scale_and_offset=both)


def monotone(x,y):
    # Globally ordered predictions with arbitrary nondecreasing recalibration. Tied values keep the same label.
    levels=np.unique(y)
    last=np.zeros(len(levels))
    for index in sorted(set(x)):
        cost=abs(y[x==index,None]-levels).sum(0)
        last=cost+np.minimum.accumulate(last)
    return float(last.min()/len(y))


def analyze(method):
    path=SIGNED/method/'score.json'
    report=read(path)
    rows=report['rows']
    n=len(rows)
    y=np.array([r['measured_m'] for r in rows])
    x=np.array([r['estimates_m']['center'] for r in rows])
    counts=Counter(t['group'] for t in rows)
    verify(n==80 and np.min(x)>0 and len(counts)==53 and max(counts.values())==5,'population')
    verify(abs(np.mean(abs(x-y))-report['center']['mae_m'])<1.e-11,'baseline estimates')
    least=matching(x,y)
    out=[]
    for keep in range(n,5,-1):
        item=generous_ceiling(y,keep,max(counts.values()))
        limit=.80*item['benchmark_upper']
        gap=least[keep]-limit
        out.append(dict(retain=keep,omitted_per_side=n-keep,min_mae=least[keep],**item,
                        twenty_percent_cut_upper=limit,impossible_if_unchanged=bool(gap>1.e-10),
                        survey_error_radius_m=max(0.,float(gap/2.6))))
    check=out[0]
    verify(check['benchmark_upper']>=report['baseline']['mae_m'],'benchmark bound')
    fits=affine(x,y)
    fitted=monotone(x,y)
    verify(fitted<=fits['scale_and_offset']['mae']+1.e-10,'monotonic calibration')
    ceiling=0
    for item in out:
        if not item['impossible_if_unchanged']:break
        ceiling=item['omitted_per_side']
    return dict(signed_score=digest(path),known_labels=[float(y.min()),float(y.max())],
                estimates_outside_range_by_over_3=int(np.sum((x<y.min()-3.)|(x>y.max()+3.))),
                frozen_target_m=.80*report['baseline']['mae_m'],paired_fit=fits,free_nondecreasing_mae=fitted,
                sorted_fit=affine(np.sort(x),np.sort(y)),guaranteed_omissions=ceiling,assignment=out)


def run():
    result={name:analyze(name) for name in METHODS}
    return dict(source='https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663743623',results=result,
         interpretation=['The first row uses all estimates. Each following row drops one more number independently on each side and finds the best one-to-one assignment.',
           'Under absolute error, crossing assignments can be uncrossed at no extra cost. Dynamic programming matches the cheapest ordered subsets. A general linear assignment gives the same values.',
           'The benchmark median after holding out a group must lie between the medians of the smallest and largest possible remaining sets. The largest group has five entries. The average of the largest possible individual errors is a conservative upper limit.',
           'If every retained depth changes by at most e metres, forecast loss falls by at most e and the median benchmark rises by at most 2e. To rule out a 20 percent benefit, the original gap must exceed 2.6 times e. The radius is strict. A zero radius gives no guarantee.',
           'All calibrations are fitted after release to minimize mean absolute error. The free nondecreasing curve is allowed to pool adjacent ranks. The sorted fit combines arbitrary reassignment and recalibration, outside the fixed-scale bound.',
           'These checks do not cover remeasuring the images or any change in the spectral peak selected. No probability or survey accuracy is inferred.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=run()
    for name,r in result['results'].items():
        print(name,r['assignment'][0],r['guaranteed_omissions'],r['free_nondecreasing_mae'],r['paired_fit'])
    if args.out:
        with args.out.open('x') as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
        print(digest(args.out))

