"""Exact lower envelope of lag scores as the centering strength changes."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib, json, math
from itertools import combinations
import numpy as np
from repeat24 import checked_package, HERE, digest

def boundaries(values):
    # at fixed centering strength every lag has the same positive sum of squares.
    h,m,l,r=(np.asarray(values[k]) for k in ('HH','MM','HM','MH'))
    coeff=np.column_stack((m,-2*m-l-r,h+m+l+r))
    roots={0.,1.}
    for i,j in combinations(range(2,len(m)),2):
        a,b,c=(float(v) for v in (coeff[i]-coeff[j]))
        if abs(a)<1e-17:
            rr=[] if abs(b)<1e-17 else [-c/b]
        elif b*b>=4*a*c:
            d=math.sqrt(max(0,b*b-4*a*c))
            t=-.5*(b+math.copysign(d,b))
            rr=[t/a,c/t] if t!=0 else [0]
        else:
            rr=[]
        roots.update(f for f in rr if 0<f<1)
    roots=sorted(roots)
    intervals=[]
    for a,b in zip(roots,roots[1:]):
        f=(a+b)/2
        y=coeff@np.array([f*f,f,1.])
        assert y[0]>0
        lag=int(y[2:].argmin())+2
        if intervals and intervals[-1]['lag']==lag:
            intervals[-1]['to']=b
        else:
            intervals.append({'from':a,'to':b,'lag':lag})
    for left,right in zip(intervals,intervals[1:]):
        f=left['to']
        y=coeff@np.array([f*f,f,1.])
        assert abs(y[left['lag']]-y[right['lag']])<1e-11
        assert abs(y[left['lag']]-min(y[2:]))<1e-11
    return intervals

def direct(field,axis,intervals,vals):
    a=field['v'].astype(float)
    ok=field['valido']
    if axis=='x':
        a,ok=a.T,ok.T
    g=np.zeros_like(a[:-1])
    valid=ok[1:]&ok[:-1]
    d=a[1:]-a[:-1]
    mean=float(d[valid].mean())
    for u,t in enumerate(valid):
        if t.any():g[u,t]=d[u,t].mean()-mean
    x=np.where(valid,d-mean,0)
    def score(u,v,k):
        return float((u[:-k]*v[k:]).sum()/(x*x).sum())
    result=[]
    for k in [18,19,22,52]:
        if k>=len(vals['HH']):continue
        for label,u,v in [('MM',g,g),('HH',x-g,x-g)]:
            assert abs(score(u,v,k)-vals[label][k])<1e-10
        assert abs(score(g,x-g,k)+score(x-g,g,k)-vals['HM'][k]-vals['MH'][k])<1e-10
    for row in intervals:
        f=(row['from']+row['to'])/2
        u=x-f*g
        s=np.array([score(u,u,k) for k in range(2,len(vals['HH']))])
        order=s.argsort()
        assert int(order[0])+2==row['lag']
        result.append(dict(at=f,direct_lag=int(order[0])+2,runner_up=int(order[1])+2,gap=float(s[order[1]]-s[order[0]])))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    field=checked_package(a.package)['campo24']
    source=HERE/'decompose.json'
    recorded=json.loads(source.read_text())
    doc=dict(code=digest(Path(__file__)),input=digest(source),status='Additional calculation after the 0.05 grid. Shared minima at the inner boundaries. Fractions refer to the line mean removed.')
    for ax in ['y','x']:
        v=recorded[ax]['contributions_including_zero']
        span=boundaries(v)
        doc[ax]=dict(regions=span,checks=direct(field,ax,span,v))
        print(ax,span)
    a.out.write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')

