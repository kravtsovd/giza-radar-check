"""Empirical smoothing of the blue curve in Vesuvius Figure 21c.

https://github.com/kravtsovd/giza-radar-check/issues/15
Sources and axis calibration are in vesuvius_digitize.py and vesuvius_error.py.
The window length was selected after inspection. No assigned probability.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from vesuvius_error import read,profile,fits,IN

OUT=Path(__file__).with_name('vesuvius_smooth.json')


def polynomial(x,n,degree=3):
    # explicitly reproduce a local least squares polynomial even when the center is near a boundary.
    assert n%2==1
    axis=np.arange(len(x))
    left=np.clip(axis-n//2,0,len(x)-n)
    basis=np.vander(np.linspace(-1.,1.,n),degree+1)
    coeff=np.linalg.pinv(basis)
    samples=x[left[:,None]+np.arange(n)]
    weights=np.einsum('ij,jk->ik',basis[axis-left],coeff)
    return np.einsum('ij,ij->i',weights,samples)


def ink(x,q):
    a,b=q['low'],q['high']
    return int(((x>=a)&(x<=b)).sum())


def compute():
    raw=read()
    results={}
    for threshold in raw['levels']:
        u,v=[profile(raw,'21c',s,threshold) for s in ('blue','orange')]
        a,b=u['x'],v['x']
        assert len(a)==543 and np.isfinite(a+b).all()
        info=[]
        for n in range(201,312,2):
            pred=polynomial(a,n)
            info.append(dict(length=n,**fits(pred,b),in_ink=ink(pred,v)))
        chosen=polynomial(a,259)
        check=savgol_filter(a,259,3,mode='interp')
        assert np.max(abs(chosen-check))<1.e-8
        loss=chosen-b
        scale=raw['axes']['21c'][5]
        results[str(threshold)]=dict(fixed=next(x for x in info if x['length']==259),
            best=min(info,key=lambda t:t['rmse']),sweep=info,
            max_abs=float(abs(loss).max()),pixel_rmse=float(np.sqrt(np.mean(loss**2))*scale),
            within_one_row=int((abs(loss)*scale<=1.).sum()),
            blue_rms=float(np.sqrt((a*a).mean())),orange_rms=float(np.sqrt((b*b).mean())),
            fraction_power_removed=float(1.-(chosen@chosen)/(a@a)),
            edge_rmse=float(np.sqrt((loss[np.r_[:129,-129:0]]**2).mean())),
            center_rmse=float(np.sqrt((loss[129:-129]**2).mean())),
            coefficient_crosscheck=float(np.max(abs(chosen-check))),line=chosen.tolist())
    return dict(figure=raw['source'],input_sha256=hashlib.sha256(IN.read_bytes()).hexdigest(),
        registration='https://github.com/kravtsovd/giza-radar-check/issues/15',
        protocol='A cubic fit with a 259-column window was selected by inspecting 21c. Center when possible. Fit the first and last windows through the ends. No shift, scale or fitted offset between series.',
        duration_s=258/542,limitation='Plot columns are not sensor samples. An equivalent smoother is not identification of the original software or of any exact physical filter.',
        results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    obj=compute()
    if a.check:assert obj==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:f.write(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    for level,t in obj['results'].items():
        print(level,t['fixed'],t['pixel_rmse'],t['best']['length'],t['fraction_power_removed'])
    print(hashlib.sha256(OUT.read_bytes()).hexdigest())
