"""Independent direct read of the fixed-order examples and the 24b horizontal certificate.
Only requires NumPy and DATA.npz from palette_platform.py. No SciPy or FFT.
Usage: python palette_direct.py DATA.npz
"""
# Use different code for the integer tie and autocorrelation tests.
from pathlib import Path
import sys,json,hashlib
import numpy as np


def brute(cols,pal,sequences):
    vals=(np.arange(len(pal))/904).astype('f').astype(float)
    presets=[np.arange(len(pal)),np.arange(len(pal))[::-1],*sequences]
    p=np.array(presets)
    assert (np.sort(p,axis=1)==np.arange(905)).all()
    ranks=np.argsort(p,axis=1)
    index=np.zeros((len(presets),len(cols)),dtype=np.int32)
    cost=np.empty(len(cols))
    for i in range(0,len(cols),256):
        sl=slice(i,i+256)
        d=np.zeros((len(cols[sl]),len(pal)),dtype='i')
        for c in range(3):
            d+=(cols[sl,c].astype('i')[:,None]-pal[:,c].astype('i'))**2
        low=d.min(axis=1)
        cost[sl]=np.sqrt(low)
        ii,jj=np.where(d==low[:,None])
        for t,rank in enumerate(ranks):
            w=np.full(len(low),1000)
            np.minimum.at(w,ii,rank[jj])
            index[t,sl]=p[t,w]
            assert np.array_equal(low,d[np.arange(len(low)),index[t,sl]])
    return vals[index],cost


def center(v,m,local):
    if local:
        mean=(v*m).sum(axis=1)/np.maximum(1,m.sum(axis=1))
        return (v-mean[:,None])*m
    return (v-np.mean(v[m]))*m


def read(x,m,lo,hi,local):
    z=center(np.diff(x,axis=0),m[:-1]&m[1:],local)
    c=[np.einsum('ij,ij->',z[:-k],z[k:]) for k in range(lo,hi+1)]
    return lo+int(np.argmin(c)),float(min(c)/np.sum(z*z))


def bounds(l,u,key,mask,local):
    keep=mask[:,1:]&mask[:,:-1]
    t=np.diff((l[key]+u[key])/2,axis=1)
    y=center(t.T,keep.T,local).T
    den=np.sum(y*y)
    rad=(u-l)*.5
    d=(rad[key[:,:-1]]+rad[key[:,1:]])*keep*(key[:,1:]!=key[:,:-1])
    scale=np.sum(d*d)
    p=d.sum(axis=0,keepdims=True)/np.maximum(1,keep.sum(axis=0,keepdims=True)) if local else d[keep].mean()
    upper=(d+p)*keep
    def num(x,k):
        return float(np.einsum('ij,ij->',x[:,k:],x[:,:-k]))
    def grad(k):
        a=np.zeros(y.shape)
        a[:,:-k]+=y[:,k:]
        a[:,k:]+=y[:,:-k]
        z=center(a.T,keep.T,local).T
        b=np.pad(z,[(0,0),(1,0)])-np.pad(z,[(0,0),(0,1)])
        return np.bincount(key.ravel(),weights=b.ravel(),minlength=len(l))
    ans={}
    pivot=grad(52)
    for k in range(2,91):
        if k==52:continue
        cost=np.sum(np.abs(grad(k)-pivot)*rad)
        margin=num(y,k)-num(y,52)-cost-min(2*scale,num(upper,k)+num(upper,52))
        ans[k]=float(margin/den)
    return ans


def verify(input_file,record):
    seq=record['cases']
    examples=['24_V_global','26_V_global','26_V_local']
    report={}
    with np.load(input_file,allow_pickle=False) as box:
        for k in ['24','26']:
            cols,ix,ref,mask,dist=[box[name+k] for name in ['col','inv','ref','use','d']]
            pal=box['pad' if k=='24' else 'raw']
            values,ds=brute(cols,pal,[seq[n]['order'] for n in examples])
            assert np.array_equal(ds[ix].astype('f'),dist)
            lo,hi=(2,40) if k=='24' else (16,401)
            r=report[k]=dict(saved=[read(ref.astype(float),mask,lo,hi,mode) for mode in [False,True]],orders={})
            for n,assigned in zip(examples,values[2:]):
                q=[read(assigned[ix],mask,lo,hi,mode) for mode in [False,True]]
                assert [u[0] for u in q]==seq[n]['full_lags'][k][:2]
                r['orders'][n]=q
            if k=='24':
                for mode in [False,True]:
                    tag='per_transition' if mode else 'global'
                    b=bounds(values[0],values[1],ix,mask,mode)
                    err=max(abs(q['lower']-b[q['k']]) for q in record['horizontal'][tag]['comparisons'])
                    assert err<1.e-9
                    remain=sorted([k for k,v in b.items() if v<=1.e-7]+[52])
                    assert remain==record['horizontal'][tag]['remaining']
                    r[tag]=dict(lags=remain,repeats=len(b),max_error=err,weakest_exclusion=min(t for t in b.values() if t>1.e-7))
    print(json.dumps(report,indent=1,allow_nan=False))


if __name__=='__main__':
    verify(sys.argv[1],json.loads(Path(__file__).with_name('palette_priority.json').read_text()))

