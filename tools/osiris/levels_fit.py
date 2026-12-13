"""Recompute Test P maps by centered harmonic regression. See levels_plan.json.

Two demeaned sine and cosine columns suffice. A shift in the time origin rotates
these columns. It leaves the predicted series and the ellipse axis ratio unchanged.
"""
import json,time,argparse
from pathlib import Path
import numpy as np
import levels_trace as base
from levels_trace import K,DIV,DAYS,CASES,LINES,sha,save,store,digest_array

NF=800
GATE=.10
STEP=.03
WIN=K-DIV+1


def slide(v):
    s=np.cumsum(v,axis=-1)
    out=s[...,DIV-1:].copy()
    out[...,1:]-=s[...,:-DIV]
    return out


def fit(q,limit=NF):
    # algebraic elimination of the intercept avoids solving the same three-column system for every patch.
    a=q.reshape(-1,K,2).transpose(0,2,1).astype(np.float64)
    assert a.shape[-2:]==(2,K)
    sums=slide(a)
    sst=(slide(a*a)-sums*sums/DIV).sum(axis=1)
    inv=np.divide(1.,sst,out=np.zeros_like(sst),where=sst>0)
    grid=np.arange(K)*2.*np.pi/DIV
    maps=np.zeros((len(a),limit),np.float32)
    worst=1.
    correction=(2*DIV-1)/(2*DIV-6)
    for j in range(limit):
        t=((j+1)*STEP)*grid
        c=np.cos(t)
        s=np.sin(t)
        mc=slide(c)/DIV
        ms=slide(s)/DIV
        cc=slide(c*c)-DIV*mc*mc
        ss=slide(s*s)-DIV*ms*ms
        cs=slide(c*s)-DIV*mc*ms
        delta=cc*ss-cs**2
        assert delta.min()>0.
        M=np.column_stack([np.ones(DIV),c[:DIV],s[:DIV]])
        worst=max(worst,float(np.linalg.cond(M.T@M)))
        if worst>1.e9:raise ValueError('Truncated inverse needed')
        u=slide(a*c)-sums*mc
        v=slide(a*s)-sums*ms
        h=u*(ss/delta)-v*(cs/delta)
        k=v*(cc/delta)-u*(cs/delta)
        gain=((u*h+v*k).sum(axis=1))*inv
        score=1.-(1.-gain)*correction
        trace=(h*h+k*k).sum(axis=1)
        det=np.abs(h[:,0]*k[:,1]-h[:,1]*k[:,0])
        # s2/s1 > gate iff s1*s2/(s1^2+s2^2) > gate/(1+gate^2).
        score[det<=trace*(GATE/(1.+GATE*GATE))]=0.
        maps[:,j]=np.maximum(0.,score.max(axis=1))
    assert np.isfinite(maps).all() and maps.max()<=1.000001
    return maps.reshape(*q.shape[:2],limit),worst


def check_single(a,cycles):
    windows=np.lib.stride_tricks.sliding_window_view(a.astype(float),DIV,axis=0).transpose(0,2,1)
    theta=2*np.pi*np.arange(DIV)*cycles/DIV
    X=np.column_stack((np.ones(DIV),np.cos(theta),np.sin(theta)))
    rhs=windows.transpose(1,0,2).reshape(DIV,-1)
    coef=np.linalg.lstsq(X,rhs,rcond=None)[0].reshape(3,WIN,2).transpose(1,0,2)
    pred=X@coef
    num=np.sum((pred-windows)**2,axis=(1,2))
    den=np.sum((windows-windows.mean(axis=1,keepdims=True))**2,axis=(1,2))
    vals=np.linalg.svd(coef[:,1:,:],compute_uv=False)
    gated=np.where((vals[:,1]>.10*vals[:,0])&(den>0),
                   1.-num/np.maximum(den,1.e-100)*(2*DIV-1)/(2*DIV-6),0.)
    return float(max(gated.max(),0.))


def run(args):
    base.checked_plan()
    for day in args.days:
        for label in args.conditions:
            path=args.work/(day+'_'+label+'.npz')
            if args.available and not path.exists():continue
            data=json.loads(path.with_suffix('.json').read_text())
            assert data['output']==sha(path) and data['script']==sha(Path(base.__file__))
            out=args.work/(path.stem+'_maps.npz')
            if not args.pilot and out.is_file() and out.with_suffix('.json').is_file():
                m=json.loads(out.with_suffix('.json').read_text())
                assert m['file']==sha(out) and m['source']==sha(path) and m['script']==sha(Path(__file__))
                continue
            with np.load(path,allow_pickle=False) as f:
                q=f['q']
            assert q.shape==(5,LINES,K,2) and digest_array(q)==data['q']
            t=time.monotonic()
            maps,cond=fit(q,24 if args.pilot else NF)
            errors=[]
            for side in (0,2,4):
                for i in (0,60,120,148):
                    for j in sorted(set([0,1,10,21,maps.shape[-1]-1,int(maps[side,i].argmax())]+
                                        ([] if args.pilot else [79,175,263,400,659]))):
                        x=check_single(q[side,i],(j+1)*STEP)
                        errors.append(abs(x-float(maps[side,i,j])))
            assert max(errors)<1.e-6,(day,label,max(errors))
            print(day,label,maps.shape,round(time.monotonic()-t,1),max(errors),cond,flush=True)
            if args.pilot:
                continue
            save(out,score=maps)
            store(out.with_suffix('.json'),dict(rule=base.RULE,script=sha(Path(__file__)),source=sha(path),
                    file=sha(out),scores=digest_array(maps),comparisons=len(errors),max_check_error=max(errors),
                    maximum_condition=cond))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--days',nargs='+',choices=DAYS,default=DAYS)
    p.add_argument('--conditions',nargs='+',choices=CASES,default=CASES)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--available',action='store_true')
    run(p.parse_args())

