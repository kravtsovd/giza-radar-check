"""Split Figure 24b gradient correlations into line means and local variation."""
from __future__ import annotations
from pathlib import Path
import argparse, json
import numpy as np
from scipy import fft
from repeat24 import checked_package, digest, HERE

def parts(v,mask):
    # center only on observed transitions. A blank guide must not become a jump in the gradient.
    valid=mask[:-1]&mask[1:]
    delta=np.diff(np.asarray(v,float),axis=0)
    x=(delta-delta[valid].mean())*valid
    m=x.sum(axis=1,keepdims=True)/valid.sum(axis=1,keepdims=True).clip(min=1)*valid
    h=x-m
    return x,m,h

def corr(a,b,n):
    count=fft.next_fast_len(len(a)+n+1)
    def transform(v):
        return fft.rfft(v,axis=0,n=count,workers=1)
    ft=transform(a)
    prod=abs(ft)**2 if a is b else ft*(transform(b).conj())
    return fft.irfft(prod.sum(axis=1),n=count,workers=1)[:n+1]

def dip(curve):
    order=(np.argsort(curve[2:])+2)[:4]
    return dict(lag=int(order[0]),value=float(curve[order[0]]),first_four=order.tolist())

def remove(v,mask,n):
    out=[]
    for axis in [0,1]:
        for ix in np.array_split(np.arange(mask.shape[axis]),12):
            sub=mask.copy()
            if axis==0:sub[ix,:]=False
            else:sub[:,ix]=False
            x,m,h=parts(v,sub)
            r=dict(axis='along' if axis==0 else 'across',first=int(ix[0]),last=int(ix[-1]))
            for label,a in [('global',x),('per_transition',h)]:
                y=corr(a,a,n)
                r[label]=dip(y/y[0])
            out.append(r)
    return out

def compare(v,mask,orientation):
    n=90 if orientation=='x' else 40
    if orientation=='x':v,mask=v.T,mask.T
    x,m,h=parts(v,mask)
    total=corr(x,x,n)
    norm=total[0]
    c={k:corr(a,b,n)/norm for k,a,b in [('HH',h,h),('MM',m,m),('HM',h,m),('MH',m,h)]}
    full=total/norm
    err=float(np.max(abs(full-sum(c.values()))))
    assert err<1e-10
    assert max(abs(c[key][0]) for key in ('HM','MH'))<1e-10
    steps=[]
    for i in range(21):
        t=i/20
        val=c['HH']+(1-t)**2*c['MM']+(1-t)*(c['HM']+c['MH'])
        # Independently recheck the limiting cases and midpoint in the image domain.
        if i in (0,10,20):
            a=x-t*m
            for k in (0,18,22,n):
                raw=np.sum(a[k:]*a[:len(a)-k])/norm
                assert abs(raw-val[k])<1e-10
        steps.append(dict(fraction_removed=t,**dip(val/val[0])))
    a=22 if orientation=='y' else 52
    b=18 if orientation=='y' else steps[0]['first_four'][1]
    assert a==steps[0]['lag'] and (18 if orientation=='y' else 52)==steps[-1]['lag']
    contrast={k:float(u[b]-u[a]) for k,u in {**c,'total':full}.items()}
    mm_exceeds=abs(contrast['MM'])>abs(contrast['HM']+contrast['MH'])
    omit=remove(v,mask,n)
    hits={k:sum(e[k]['lag']==d['lag'] for e in omit) for k,d in [('global',steps[0]),('per_transition',steps[-1])]}
    return dict(global_dip=steps[0],within_line_dip=steps[-1],HH_MM_only=dip(c['HH']+c['MM']),
        fraction_energy_in_means=float(c['MM'][0]),maximum_error=err,preferred=a,alternative=b,
        alternative_minus_preferred=contrast,means_larger_than_cross=mm_exceeds,
        means_sufficient=(contrast['HH']+contrast['MM']>0 and mm_exceeds) if orientation=='y' else None,
        contributions_including_zero={k:r.tolist() for k,r in c.items()},partial_removal=steps,
        strip_deletions=omit,strip_retention=hits)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    pth=HERE/'decompose_plan.json'
    assert digest(pth)=='765d8bfa6289c464880a1771fed3abcd8df6ea9ff376eb785ee1958bbd2bbe98'
    f=checked_package(args.package)['campo24']
    out=dict(plan=digest(pth),code=digest(Path(__file__)),file_manifest=digest(HERE/'package24.json'),source='campo24.npz')
    for ax in ['y','x']:
        r=out[ax]=compare(f['v'],f['valido'],ax)
        print(ax,r['means_sufficient'],r['fraction_energy_in_means'],r['alternative_minus_preferred'],r['strip_retention'])
        print([e['lag'] for e in r['partial_removal']])
    args.out.write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')

if __name__=='__main__':
    main()

