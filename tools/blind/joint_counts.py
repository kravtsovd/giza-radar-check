"""All assignments for the first blind survey, using only the first data.
Reference: postcheck_plan.json and ../validation/protocol.json. The exact joint
count is an additional numerical check of the empirical minimum-rank adjustment.
"""
from collections import Counter
from math import prod
from itertools import islice
from pathlib import Path
import argparse
import numpy as np
import json
from evaluate import digest, require, load
from postcheck import assignments, combine, judge


def grouped_costs(units, y, x, weight):
    # each row is a joint score under the same relabeling across variants.
    row=np.concatenate(units)
    it=assignments(units)
    out=[]
    while block:=list(islice(it,4096)):
        idx=np.asarray(block).reshape(len(block),-1)
        sums=(abs(y[idx][:,None,:]-x[None,:,row])*weight[row]).sum(2)
        out.append(sums)
    return np.vstack(out)


def design(work,key):
    A=load(key)['answers']
    rec=load(work/'forecast.json')['records']
    require(digest(work/'forecast.json')=='939b37d4f0f86a4eb088eef92f2820a6f4845d5c417da40147c70a763d9fe088','Wrong original forecasts')
    require(digest(key)=='478900d0189bf5c70e6a6bdf4e4414ca89aef17d23f746646f8f14ff863dc8c9','Wrong original key')
    require([a['id'] for a in rec]==sorted(A),'Different IDs')
    y=np.rint([A[k]['depth_m']*100 for k in sorted(A)]).astype(int)
    g=np.array([A[k]['structure_group'] for k in sorted(A)])
    area=np.array([A[k]['series'] for k in sorted(A)])
    variants=sorted(set(rec[0]['predicted_m'])-{'injected'})
    x=np.array([[int(round((r['predicted_m'][k] or 25)*100)) for r in rec] for k in variants])
    weights=np.array([4//sum(k==g) for k in g])
    require(np.all(weights>0) and sum(weights)==88,'Different weights')
    cost=(abs(y-x)*weights).sum(1)
    return variants,cost,[grouped_costs(v,y,x,weights) for v in judge.strata(g,area).values()]


def distribution(parts):
    hist=Counter({0:1})
    for p in sorted(parts,key=lambda x:len(set(x))):
        h=Counter(p.tolist())
        if len(h)*len(hist)<250000:
            hist=combine(hist,h)
        else:
            i=np.array(sorted(hist))
            a=np.array([hist[t] for t in i.tolist()],dtype=np.int64)
            low=min(h)+min(hist)
            out=np.zeros(1+max(h)+max(hist)-low,np.int64)
            for j,k in h.items():
                out[i+j-low]+=a*k
            hist=Counter({int(k)+low:int(out[k]) for k in np.flatnonzero(out)})
    return hist


def bounds(work,key):
    names,observed,parts=design(work,key)
    n=prod(map(len,parts))
    require(n==16855282483200,'Wrong population')
    totals=[]
    for i,name in enumerate(names):
        h=distribution([p[:,i] for p in parts])
        assert sum(h.values())==n
        lower=sum(v for k,v in h.items() if k<=observed[i])
        totals.append((h,lower))
    cutoff=min(v for h,v in totals)
    require(totals[names.index('open')][1]==cutoff,'Open is not the most extreme observed rank')
    eligible=[]
    bound=[]
    margins={}
    for i,(h,count) in enumerate(totals):
        c=0
        t=None
        for k in sorted(h):
            if c+h[k]>cutoff:break
            t=k
            c+=h[k]
        margins[names[i]]=dict(observed=int(observed[i]),observed_tail=count,observed_fraction=count/n,
                            best_possible_tail=h[min(h)],cost_threshold=t,passing=c,threshold_fraction=c/n)
        if c:
            eligible.append(i)
            bound.append(t)
    distributions=[]
    for p in parts:
        a,j=np.unique(p[:,eligible],axis=0,return_counts=True)
        distributions.append(np.column_stack((a,j)))
    return dict(total=n,cutoff=cutoff,selected=[names[i] for i in eligible],bounds=bound,marginals=margins),distributions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',required=True,type=Path)
    parser.add_argument('--key',required=True,type=Path)
    a=parser.parse_args()
    plan,blocks=bounds(a.work,a.key)
    (a.work/'exact_bounds.json').write_text(json.dumps(plan,indent=1)+'\n')
    with (a.work/'counts_input.txt').open('w') as f:
        print(len(blocks),len(plan['selected']),file=f)
        print(*plan['bounds'],file=f)
        for group in blocks:
            print(len(group),file=f)
            np.savetxt(f,group,fmt='%i')
    print(plan['selected'],plan['bounds'],[len(g) for g in blocks])
    for g in blocks:
        print(g[:,:-1].min(0),g[:,:-1].max(0),g[:,-1].sum())


if __name__=='__main__':
    main()
