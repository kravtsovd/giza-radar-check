"""Read the two unmarked companion panels from ARF. See levels_plan.json.
Exploratory follow-up: compare a whole depth curve, with no further vertical fit.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.stats import spearmanr
from scipy.signal import detrend

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'osiris'))
import rings
from levels import corr

def rank(z,place):
    a=np.asarray(z)
    v=a[place]
    return dict(value=v,as_good_elsewhere=int(np.sum(a>=v-1.e-10)-1),other=len(a)-1,
                median=float(np.median(a)),best=a.max(),best_index=int(np.argmax(a)))

def stripes(pixels,q,marks,sigma):
    # Nominal metres are plotted, not surveyed. One P step is about a metre.
    profile=np.asarray(q['main']['profile']['curve'])
    z=np.arange(40.,100.,.5)
    ref=profile[80:-1]
    assert len(z)==len(ref)
    sm=nd.gaussian_filter1d(pixels,sigma/np.mean(np.diff(rings.D)),axis=1)
    full=np.asarray([np.interp(z,rings.D,p) for p in sm])
    ix=np.arange(137)
    start=int(np.rint(np.mean([m['p'] for m in marks[:3]])))-6
    window=np.array([full[k:k+13].mean(axis=0) for k in ix])
    out={}
    for name,func in [('raw',corr),('linear_trend_removed',lambda a,b:corr(detrend(a),detrend(b))),
            ('rank',lambda a,b:spearmanr(a,b).statistic)]:
        rows=[func(ref,x) if np.ptp(x)>1.e-9 else 0. for x in window]
        other={}
        for key,k in [('labels',start),('ground',131)]:
            shifts=np.array([func(np.roll(ref,i),window[k]) for i in range(len(ref))])
            other[key]=dict(range_P=[k,k+12],columns=rank(rows,k),cyclic=rank(shifts,0),curve=window[k])
        out[name]=other
    return out

def markers(pixels,q,rr):
    machine=q['main']['score']['assigned']
    out=[]
    for i,r in enumerate(rr):
        # Compare raw picture strength in a fixed 13-sample strip to alternatives.
        z=r['z']
        indexes=np.arange(137)
        k=max(0,min(136,int(np.rint(r['p']))-6))
        items={}
        for kind,center in [('ring',z),('master',machine[i-3] if i>=3 else None)]:
            if center is None:continue
            ok=abs(rings.D-center)<=r['rz']
            strength=pixels[:,ok].mean(axis=1)
            value=np.array([strength[j:j+13].mean() for j in indexes])
            items[kind]=dict(center=center,annotated=rank(value,k),projected=rank(value,131))
        out.append(dict(ring=i+1,strip=[k,k+12],score=items))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--photos',type=Path,required=True)
    q=p.parse_args()
    data=json.loads((HERE/'levels_results.json').read_text())['comparison']
    inputs=[]
    for spec in rings.PLAN['urls'][:3]:
        src=q.photos/spec['link'].split('/')[-1]
        rings.check(src,spec['sha256'])
        inputs.append(np.array(Image.open(src).convert('RGB')))
    marks=rings.get_rings(inputs[0])
    report={}
    for tag,img in zip(['P1','P8'],inputs[1:]):
        p=rings.screen(rings.raster(img),12)
        out=dict(shapes={str(w):stripes(p,data,marks,w) for w in [.3,.65,1.5]},markers=markers(p,data,marks))
        report[tag]=out
        for k,v in out['shapes']['0.65'].items():
            print(tag,k,[(key,round(z['columns']['value'],3),z['columns']['as_good_elsewhere'],z['cyclic']['as_good_elsewhere']) for key,z in v.items()])
        for zone in ['annotated','projected']:
            print(tag,zone,[(v['score']['ring'][zone]['as_good_elsewhere'],round(v['score']['ring'][zone]['value'],4)) for v in out['markers']])
    (HERE/'levels_profiles_results.json').write_text(json.dumps(report,indent=1,default=lambda a:a.tolist(),allow_nan=False)+'\n')
if __name__=='__main__':main()
