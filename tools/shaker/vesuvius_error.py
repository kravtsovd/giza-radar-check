"""Check the error curves in Figure 21 from displayed coordinates.

https://github.com/kravtsovd/giza-radar-check/issues/15
No fitting of the scale of one trace to another. The plots were inspected first.
"""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
from scipy.signal import butter,sosfiltfilt

D=Path(__file__).resolve().parent
IN=D/'vesuvius_profiles.json'
OUT=D/'vesuvius_error.json'


def read():
    assert hashlib.sha256(IN.read_bytes()).hexdigest()=='f6ad3c75a0323b935d87b3b93508b47e0a0a047565cda6ecedd4474fd860eb52'
    return json.loads(IN.read_text())


def profile(raw,label,color,level=32):
    q=raw['cases'][str(level)][label][color]['columns']
    x0,x1,y0,y1,zero,scale,t0,step,*leg=raw['axes'][label]
    has=np.array([t is not None for t in q])
    rows=np.array([t if t is not None else [np.nan]*3 for t in q])
    low,med,hi=((zero-rows[:,::-1])/scale).T
    width=(rows[:,2]-rows[:,0])/(y1-y0)
    edge=(rows[:,0]<=y0+2)|(rows[:,2]>=y1-2)
    times=(np.arange(x0,x1+1)-t0)/step
    return dict(t=times,x=med,low=low,high=hi,width=width,edge=edge,has=has)


def summary(q):
    w=q['width'][q['has']]
    missing=np.flatnonzero(~q['has'])
    longest=max([len(a) for a in np.split(missing,np.flatnonzero(np.diff(missing)>1)+1)] or [0])
    return dict(n=int(len(q['x'])),coverage=float(q['has'].mean()),occupied=int(q['has'].sum()),
        max_missing_run=longest,span_percentiles=np.percentile(w,[10,50,90]).tolist(),edge=int(q['edge'].sum()),
        usable=bool(q['has'].mean()>=.8 and np.median(w)<=.2))


def fits(x,y):
    d=x-y
    return dict(r=float(np.corrcoef(x,y)[0,1]),median_abs=float(np.median(abs(d))),mae=float(abs(d).mean()),
          rmse=float(np.sqrt(np.mean(d*d))),p90_abs=float(np.percentile(abs(d),90)),within_half=int((abs(d)<=.50).sum()))


def compare(a,b,c,d,limit):
    mask=a['has']&b['has']&c['has']&d['has']
    if limit:
        for w in [a,b,c,d]:mask &= (~w['edge'])&(w['width']<=limit)
    if mask.sum()<8:return dict(n=int(mask.sum()))
    x,y,err,sm=[obj['x'][mask] for obj in (a,b,c,d)]
    wait=np.flatnonzero(mask)
    delta=x-y
    absdiff=abs(x)-abs(y)
    opposite=(x*y<0)
    robust=((a['low'][mask]>0)&(b['high'][mask]<0))|((a['high'][mask]<0)&(b['low'][mask]>0))
    choices=dict(subtract=delta,reverse=-delta,subtract_magnitudes=absdiff,reverse_magnitudes=-absdiff,
                 magnitude_of_difference=abs(delta),squared_difference=delta*delta,difference_of_squares=x*x-y*y)
    def contrast(z):
        return {k:fits(t,z) for k,t in choices.items()}
    loss=delta**2-absdiff**2
    np.testing.assert_allclose(loss,4*np.maximum(-x*y,0),atol=1e-10)
    i=int(loss.argmax())
    return dict(n=int(mask.sum()),input_r=float(np.corrcoef(x,y)[0,1]),different_sign=int(opposite.sum()),
            opposite_even_at_ink_limits=int(robust.sum()),sum_squared_discrepancy=float((delta**2).sum()),
            lost_sse_fraction=float(loss.sum()/(delta**2).sum()),
            signed_rms=float(np.sqrt(np.mean(delta**2))),unsigned_rms=float(np.sqrt(np.mean(absdiff**2))),
            blue=contrast(err),orange=contrast(sm),
            largest_loss=dict(column=int(wait[i]),time=a['t'][wait[i]],ground=x[i],radar=y[i],blue=err[i],orange=sm[i]))


def examples(a,b,c,d):
    ans=[]
    for t in [.010,.0461,.2,.275,.4022,.475,.6,.75,.91,.93]:
        j=int(np.argmin(abs(a['t']-t)))
        row={'t':float(a['t'][j]),'j':j}
        for k,x in [('a',a),('b',b),('blue',c),('orange',d)]:
            row[k]=[float(x[m][j]) for m in ('low','x','high')] if x['has'][j] else None
        if row['a'] and row['b']:
            row['difference_bounds']=[row['a'][0]-row['b'][2],row['a'][2]-row['b'][0]]
        ans.append(row)
    return ans


def candidate_filters(e,f):
    # These filters were examined only to find a broad resemblance. End effects and the actual filter are unknown.
    assert e['has'].all() and f['has'].all()
    scores=[]
    for o in [1,2,4]:
        for cutoff in [1,2,3,4,5,6,8,10,15,20,30]:
            v=sosfiltfilt(butter(o,cutoff,fs=542,output='sos'),e['x'])
            scores.append(dict(order=o,cutoff=cutoff,**fits(v,f['x'])))
    return sorted(scores,key=lambda t:t['rmse'])


def compute():
    raw=read()
    results={}
    for level in raw['levels']:
        P={k:[profile(raw,k,c,level) for c in ('blue','orange')] for k in ['21a','21b','21c','23']}
        e,f=P['21c']
        item=dict(coverage={k:[summary(x) for x in tup] for k,tup in P.items()})
        for key in ['21a','21b']:
            item[key]={}
            a,b=P[key]
            for label,width in [('thin',.03),('broad',.06),('all',None)]:
                item[key][label]=compare(a,b,e,f,width)
            item[key]['samples']=examples(a,b,e,f)
        results[str(level)]=item
        if level==32:filters=candidate_filters(e,f)
    return dict(plan=raw['plan'],pdf=raw['source'],profile_sha256=hashlib.sha256(IN.read_bytes()).hexdigest(),
        tests=results,illustrative_smoothing=filters,
        reading=['Compare a and b from the same panel against blue and orange in 21c, at the same horizontal position.',
                 'Blue in 21c is marked unfiltered and orange filtered. The first two panels label blue as in situ and orange as radar.',
                 'Use the median colored row. Thin and broad allow 3 percent and 6 percent height spans for each line and omit clipping. All uses each occupied common column.',
                 'Subtract magnitudes means abs(a) minus abs(b). Magnitude of difference means abs(a minus b). The RMS fields compare signed subtraction with subtraction of magnitudes.',
                 'Sums of squares are over plotted columns, not independent sensor samples. Sign loss is descriptive.',
                 'For samples the three values give the minimum, median and maximum visible line values. A missing color gives null.',
                 'The extra low pass check uses a two-direction Butterworth filter. It does not identify the original processing.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    result=compute()
    if a.check:assert json.loads(OUT.read_text())==result
    else:
        with OUT.open('x') as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    for k,row in result['tests'].items():
        for q in ['thin','broad','all']:
            x=row['21b'][q]
            print(k,q,x['n'],x['different_sign'],x['opposite_even_at_ink_limits'],*[round(v,5) for v in [x['lost_sse_fraction'],x['blue']['subtract_magnitudes']['r'],x['blue']['subtract']['r'],x['orange']['subtract']['r']]])
    print(hashlib.sha256(OUT.read_bytes()).hexdigest())
