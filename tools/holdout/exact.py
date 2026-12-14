"""Independent exact calculation for https://github.com/kravtsovd/giza-radar-check/issues/25

Pass the main and supplemental directories with a forecast and a score in each.
No imports from the predictor or its judge. The registered comparison used a
random sample. The full finite count and the sensitivity checks are additional.
"""
import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median
import numpy as np
from scipy.stats import spearmanr

SITES=('center','north','south')


def close(x,y):
    if abs(x-y)>1.e-10 or not math.isfinite(x+y):
        raise ValueError((x,y))


def centimeters(x):
    r=round(100*x)
    close(r/100,x)
    return r


def tally(p,q):
    return sum(abs(u-v) for u,v in zip(p,q,strict=True))


def counts(blocks,unit):
    # subtract a constant row and column from the cost matrix for a sparse exact permanent.
    n=len(blocks)
    size=len(blocks[0])
    a=[[centimeters(r['estimates_m']['center']) for r in g] for g in blocks]
    b=[[centimeters(r['measured_m']) for r in g] for g in blocks]
    base=[[Counter(tally(x,p)*(unit//size) for p in itertools.permutations(y)) for y in b] for x in a]
    reference=sum(min(base[i][i]) for i in range(n))
    parts=[min(min(t) for t in v) for v in base]
    cols=[min(min(base[i][j])-parts[i] for i in range(n)) for j in range(n)]
    constant=sum(parts)+sum(cols)
    assert constant<=reference
    tables={0:Counter({0:1})}
    # Subsets identify which source buildings have already been assigned, even if their depths coincide.
    for i in range(n):
        more=defaultdict(Counter)
        for mask,h in tables.items():
            for j in range(n):
                if mask>>j&1:
                    continue
                k=more[mask|1<<j]
                for loss,w in base[i][j].items():
                    extra=loss-parts[i]-cols[j]
                    assert extra>=0
                    for value,m in h.items():
                        k[value+extra]+=m*w
        tables=more
    result=Counter({v+constant:c for v,c in tables[(1<<n)-1].items()})
    assert sum(result.values())==math.factorial(n)*math.factorial(size)**n
    return result


def multiply(a,b,width):
    # Pack coefficients with enough whole bytes to avoid carries across powers, even for the full joint count.
    def pack(h):
        raw=bytearray(width*(max(h)-min(h)+1))
        for i,c in h.items():
            offset=width*(i-min(h))
            raw[offset:offset+width]=c.to_bytes(width,'little')
        return int.from_bytes(raw,'little')
    product=pack(a)*pack(b)
    off=min(a)+min(b)
    raw=product.to_bytes(width*(max(a)+max(b)-off+1),'little')
    out=Counter({off+i//width:int.from_bytes(raw[i:i+width],'little') for i in range(0,len(raw),width)})
    out=+out
    assert sum(out.values())==sum(a.values())*sum(b.values())
    assert min(out)==off and max(out)==max(a)+max(b)
    return out


def rank(rows):
    units=defaultdict(list)
    for row in rows:
        units[(row['area'],row['group'])].append(row)
    by=defaultdict(list)
    for (s,_),g in units.items():
        by[(s,len(g))].append(g)
    unit=math.lcm(*(len(g) for g in units.values()))
    denominator=100*unit*len(units)
    observed=sum(unit//len(g)*sum(abs(centimeters(r['measured_m'])-
             centimeters(r['estimates_m']['center'])) for r in g) for g in units.values())
    tab={k:counts(v,unit) for k,v in by.items()}
    n=math.prod(sum(v.values()) for v in tab.values())
    hist=Counter({0:1})
    for v in sorted(tab.values(),key=len):
        hist=multiply(hist,v,(n.bit_length()+7)//8)
    assert sum(hist.values())==n and observed in hist
    better=sum(v for loss,v in hist.items() if loss<observed)
    tied=hist[observed]
    mu=sum(k*v for k,v in hist.items())/n
    sd=(sum((k-mu)**2*v for k,v in hist.items())/n)**.5
    return dict(n=len(rows),buildings=len(units),weighted_loss_m=observed/denominator,
                distinct_losses=len(hist),best_m=min(hist)/denominator,worst_m=max(hist)/denominator,
                mean_m=mu/denominator,sd_m=sd/denominator,
                all_indexed=str(n),strictly_better=str(better),tied=str(tied),
                fraction_equal_or_better=(better+tied)/n,
                strata=[dict(pool=k[0],size=k[1],groups=len(by[k]),indexed=str(sum(v.values())),
                             losses=len(v),min_m=min(v)/len(by[k])/unit/100,max_m=max(v)/len(by[k])/unit/100)
                        for k,v in sorted(tab.items())])

def check(rows,record,forecast):
    observed=rank(rows)
    close(record['restricted']['observed_m'],observed['weighted_loss_m'])
    close(float(observed['all_indexed'])/float(record['restricted']['possible_permutations']),1.)
    g=[r['group'] for r in rows]
    y=np.array([r['measured_m'] for r in rows])
    groups=set(g)
    by=Counter(g)
    w=np.array([1/(len(groups)*by[s]) for s in g])
    x=np.array([[r['estimates_m'][name] for r in rows] for name in SITES])
    dist=abs(x-y)
    d0=dist[0]
    base=np.array([median(v for h,v in zip(g,y) if h!=s) for s in g])
    comp=abs(base-y)
    plus=(dist[1]+dist[2])/2
    def stats(d):
        return dict(mae_m=float(d.mean()),per_group_m=float(d@w),within_3m=int(sum(d<=3.)))
    for values,k in zip([*dist,comp],[*SITES,'baseline']):
        r=stats(values)
        close(r['mae_m'],record[k]['mae_m'])
        close(r['per_group_m'],record[k]['group_balanced_mae_m'])
        assert r['within_3m']==record[k]['hits']['3']
    close(float(plus@w),record['shifted_mean_balanced_mae_m'])
    rho=float(spearmanr(y,x[0]).statistic)
    close(rho,record['center']['spearman'])
    f={r['id']:r for r in forecast['distributions']}
    grid=forecast['grid_m']
    for name in (*SITES,'prior'):
        total=0.
        for i,r in enumerate(rows):
            distribution=f[r['id']]['models'][name]['mass']
            # CRPS as a sum over adjacent intervals, with explicit tails for readings outside the grid.
            score=max(grid[0]-y[i],y[i]-grid[-1],0.)
            p=0.
            for j,(a,b) in enumerate(zip(grid,grid[1:])):
                p+=distribution[j]
                t=min(b,max(a,y[i]))
                score+=(t-a)*p**2+(b-t)*(1-p)**2
            close(score,r['distributions'][name]['crps_m'])
            total+=score*w[i]
        close(total,record['curves']['scores'][name]['crps_m'])
    def compare(difference):
        return dict(center_wins=int((difference< -1.e-10).sum()),ties=int((abs(difference)<=1.e-10).sum()),
                    center_loses=int((difference>1.e-10).sum()))
    # Cumulate ordered errors: even allowing an oracle to set k of the predictions exactly right.
    want=comp.sum()*.8
    need=next(i for i in range(len(y)+1) if sum(sorted(d0,reverse=True)[i:])<=want+1.e-10)
    u=(y>=min(grid))&(y<=max(grid))
    def subset(q):
        h=np.array(g)[q]
        t=y[q]
        if len(set(h))<2:
            return dict(n=len(t))
        z=np.array([median(t[h!=a]) for a in h])
        return dict(n=len(t),groups=len(set(h)),mae_m=float(d0[q].mean()),median_mae_m=float(abs(t-z).mean()),
                    hits=int((d0[q]<=3.).sum()),median_hits=int((abs(t-z)<=3.).sum()))
    held=[]
    for h in sorted(groups):
        q=np.array(g)!=h
        sn=subset(q)
        held.append(sn)
    return dict(exact=observed,mae=stats(d0),baseline=stats(comp),prior_depth_7_5m=stats(abs(y-7.5)),
        shifts=stats(plus),rank_correlation=rho,
        range_m=[min(y),max(y)],median_depth_m=median(y),outside=int((~u).sum()),inside=subset(u),
        center_vs_eval_median=compare(d0-comp),center_vs_shifts=compare(d0-plus),
        location_oracle=stats(dist.min(0)),lower_grid_hits=int(((x[0]==grid[0])&(d0<=3.)).sum()),
        lower_grid_n=int((x[0]==grid[0]).sum()),minimum_perfect_repairs_for_mae=need,
        leave_one_building_out_min_mae_m=min(h['mae_m'] for h in held),
        leave_one_building_out_max_comparator_mae_m=max(h['median_mae_m'] for h in held),
        min_sum_truth_change_with_benchmark_fixed_m=max(0.,float(d0.sum()-want)),
        min_error_given_measured_range_m=float(np.maximum(x[0]-max(y),np.maximum(min(y)-x[0],0.)).mean()),
        deeper_than_3m=subset(y>3.),deeper_than_5m=subset(y>5.))


def run(a,b):
    r={}
    for d,k in [(a,'AB'),(b,'S')]:
        results=json.loads((d/'score.json').read_text())
        forecast=json.loads((d/'forecast.json').read_text())
        rows=results['rows']
        r[k]=check(rows,results['combined'],forecast)
        if k=='AB':
            for pool,q in results['pools'].items():
                r[pool]=check([row for row in rows if row['area']==pool],q,forecast)
    return dict(source='https://github.com/kravtsovd/giza-radar-check/issues/25',results=r,
                notes=['Post-reveal finite count over indexed assignments with repeats, using centimeter arithmetic.',
                       'Loss is an equal average across buildings. Rank is descriptive. Independence is not assumed.',
                       'The earlier-label prior uses its fixed median of 7.50 m. The other median uses the evaluation cohort.',
                       'The location oracle takes the best of actual and both displaced forecasts after seeing each truth.',
                       'The repair count alters forecasts only. It keeps the measured values and evaluation benchmark intact.',
                       'The range bound replaces each truth by the most favorable value in the observed range.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['main','supplement','output']:
        p.add_argument(n,type=Path)
    a=p.parse_args()
    output=run(a.main,a.supplement)
    a.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')

