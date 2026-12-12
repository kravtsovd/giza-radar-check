"""Secondary checks specified in diagnostics_plan.json. No score can change the sealed decision."""
from pathlib import Path
import argparse
from itertools import combinations
import json
import numpy as np
from evaluate import locked, load, digest, group_rows, median_other, DATES, HERE

def fit(x,y):
    # Minimum L1 affine fit lies on a breakpoint in slope after profiling out the median.
    ix=np.argsort(y/x,kind='stable')
    loc=np.searchsorted(np.cumsum(x[ix]),x.sum()/2.)
    ratio=(y/x)[ix[loc]]
    i,j=np.triu_indices(len(x),1)
    k=x[i]!=x[j]
    slopes=(y[i[k]]-y[j[k]])/(x[i[k]]-x[j[k]])
    slopes=np.unique(np.r_[0.,slopes[slopes>=0]])
    r=y[None,:]-slopes[:,None]*x
    intercept=np.median(r,axis=1)
    cost=np.sum(abs(r-intercept[:,None]),axis=1)
    best=sorted(np.where(cost<=cost.min()+1.e-10)[0],key=lambda i:(abs(slopes[i]-1.),abs(intercept[i]),slopes[i]))[0]
    return dict(offset=(1.,np.median(y-x)),scale=(ratio,0.),
        affine=(slopes[best],intercept[best]))

def monotone_bound(x,y,ok,radius=3.):
    # Dynamic program over distinct predictions. One identical prediction must
    # give the same answer at every site. A maximum can always sit on an endpoint.
    unique=np.unique(x[ok])
    if not len(unique):return 0
    lo=y[ok]-radius
    hi=y[ok]+radius
    grid=np.unique(np.r_[lo,hi])
    score=np.zeros(len(grid),int)
    for t in unique:
        hits=(abs(y[ok&(x==t),None]-grid[None,:])<=radius+1.e-10).sum(0)
        score=np.maximum.accumulate(score)+hits
    return int(score.max())

def calibrate(x,y,g,ok):
    def summary(yhat,valid=ok):
        err=abs(y-yhat)
        return dict(mae=err.mean(),building_balanced=np.mean([err[u].mean() for u in group_rows(g)]),
                    hits=int((valid & (err<=3.+1.e-10)).sum()),predictions=yhat)
    cal={k:np.zeros((len(x),2)) for k in ['offset','scale','affine']}
    for i,b in enumerate(g):
        a=g!=b
        f=fit(x[a],y[a])
        for key,values in cal.items():values[i]=f[key]
    r={'others':summary(median_other(y,g),np.ones_like(ok)), 'unchanged':summary(x)}
    for k,v in cal.items():
        r[k]=dict(**summary(v[:,0]*x+v[:,1]),slope=v[:,0],offset=v[:,1])
    a,b=fit(x,y)['affine']
    r['optimistic_affine']=dict(**summary(a*x+b),slope=a,offset=b)
    r['monotone_oracle_hits']=monotone_bound(x,y,ok)
    return r

def norm_rows(a):
    n=np.linalg.norm(a,axis=1,keepdims=True)
    return np.divide(a,n,out=np.zeros_like(a,dtype=float),where=n>0)

def midrank(score,controls):
    a=np.asarray(controls)
    return float((np.sum(a<score)+.5*np.sum(a==score))/len(a))

def compare_profiles(mat,groups,drop):
    scores=[]
    for i in range(len(mat)):
        idx=np.arange(len(mat))!=i
        if drop:idx&=groups!=groups[i]
        at=mat[i,i]
        along=midrank(at,mat[i,idx])
        across=midrank(at,mat[idx,i])
        scores.append([along,across,(along+across)*.5])
    return dict(scores=scores,median=np.median(scores,axis=0),mean=np.mean(scores,axis=0))

def profiles(data,y,g):
    z=data['z']
    ok=(y>=z[0]) & (y<=z[-1])
    vals=y[ok]
    grp=g[ok]
    out=dict(in_grid=np.flatnonzero(ok),out_of_grid=np.flatnonzero(~ok))
    if len(np.unique(grp))<2:return out
    for mode in ['primary',*DATES]:
        a=data[mode][ok]
        ix=np.argmin(abs(vals[:,None]-z),axis=1)
        q=a[:,ix]
        m=np.stack([a[:,abs(z-v)<=3.].max(1) for v in vals],axis=1)
        out[mode]={}
        for s,t in [('at_depth',q),('within_3',m)]:
            out[mode][s]=dict(all_others=compare_profiles(t,grp,False),different_building=compare_profiles(t,grp,True),
                               zero_count=int((np.diag(t)==0).sum()))
    return out

def cross_dates(data,pred,g):
    ix=np.arange(len(g))
    same=ix[:,None]==ix
    separate=g[:,None]!=g
    inside=(~same)&(~separate)
    rows={}
    for a,b in combinations(DATES,2):
        q=np.einsum('ik,jk->ij',norm_rows(data[a]),norm_rows(data[b]),optimize=False)
        assert np.isfinite(q).all() and abs(q).max()<=1.+1.e-12
        depth=lambda date:np.array([s['predicted_m'][date] if s['predicted_m'][date] is not None else np.nan for s in pred])
        delta=abs(depth(a)[:,None]-depth(b)[None,:])
        rows[a+'_'+b]={}
        for flag,mask in [('matched',same),('other_building',separate),('same_building',inside)]:
            err=delta[mask & np.isfinite(delta)]
            rows[a+'_'+b][flag]=dict(n=int(mask.sum()),both_detect=int(len(err)),median_depth_delta=np.median(err) if len(err) else None,
                within_3=int((err<=3.).sum()),median_cosine=np.median(q[mask]) if mask.any() else None,
                mean_cosine=np.mean(q[mask]) if mask.any() else None)
        rows[a+'_'+b]['target_midranks']=[midrank(q[i,i],q[i,separate[i]]) for i in ix]
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work',type=Path,required=True)
    d=ap.parse_args().work
    plan=locked(HERE,'diagnostics_plan.sha256')
    score=load(d/'score.json')
    original=locked(d,'forecast.sha256')
    if score['provenance']['forecast']!=original:raise ValueError('Not the forecast scored.')
    rec=score['records']
    preds=load(d/'forecast.json')['records']
    if [r['id'] for r in rec]!=[r['id'] for r in preds]:raise ValueError('Site order.')
    y=np.array([r['measured_m'] for r in rec])
    ok=np.array([r['predicted_m'] is not None for r in rec])
    x=np.array([r['predicted_m'] if good else 25. for r,good in zip(rec,ok)])
    g=np.array([r['building_group'] for r in rec])
    cal=calibrate(x,y,g,ok)
    np.testing.assert_allclose(cal['unchanged']['mae'],score['models']['primary']['mae_m'])
    np.testing.assert_allclose(cal['others']['mae'],score['baseline']['mae_m'])
    assert cal['unchanged']['hits']==score['models']['primary']['hits']['3']
    with np.load(d/'profiles.npz',allow_pickle=False) as data:
        traces=profiles(data,y,g)
        stability=cross_dates(data,preds,g)
    result=dict(plan=plan,score=digest(d/'score.json'),forecast=original,calibration=cal,profiles=traces,stability=stability,
        site_order=[r['id'] for r in rec],
        limits='Post-forecast checks only. Curves at the known answers are not bottom forecasts. Shared radar footprints can induce agreement. Cosine is set to zero for a zero vector. No result here changes the primary test.')
    (d/'diagnostics.json').write_text(json.dumps(result,indent=1,default=lambda a:a.tolist(),allow_nan=False)+'\n')
    print('Mean absolute error, then hits within 3 m')
    for name,r in cal.items():
        if isinstance(r,dict):print(name,round(r['mae'],3),r['hits'])
        else:print(name,r)
    for name in ['primary',*DATES]:
        if name not in traces:continue
        for h,c in traces[name].items():print(name,h,c['different_building']['median'])
if __name__=='__main__':main()
