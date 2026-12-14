"""Locate the loss of linear tones in the project detector, downstream of tracking.
https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7685076939
Never loads survey answers. Run on the same tracked arrays as polarization.py.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from polarization import DAYS,DEST,digest,peaks,count

# change the direction alone before changing phase. Rotating the sum provides an independent check.
SCENARIOS={'az3':(3.,'az',0),'rg3':(3.,'rg',0),'az03':(.30,'az',0),'rg03':(.30,'rg',0),
           'r_cos':(3.,'r_cos',0),'a_sin':(3.,'a_sin',0),'rotated':(3.,'az',1),'az_pure':(3.,'pure',0)}
GATES=('open','b0.3','b0.3_p5')

def day_analysis(path,n,day):
    import core,sites,predict
    src=path/(day+'.npz')
    assert digest(src)==src.with_suffix('.sha256').read_text().split()[0]
    with np.load(src,allow_pickle=False) as f:
        assert str(f['signature'])==json.loads((path/day/'audit.json').read_text())['signature']
        raw,sc,spacing,dt,ids=f['raw'][0],f['scale'][0],f['spacing'],float(f['dt']),f['ids'].tolist()
    assert raw.shape==(n,35,1701,5)
    time=(np.arange(sites.N)-(sites.N-1)/2)*dt
    phi=np.random.default_rng(771021).uniform(0,2*np.pi,n)
    out=np.zeros((len(SCENARIOS),len(GATES),n,200))
    ms=lambda q:np.sqrt(np.mean(abs(q)**2,axis=1))[:,None]
    background=[]
    at=np.empty((len(SCENARIOS),n,5))
    for i,r in enumerate(raw):
        y=predict.focus.correct(dict(raw=r,spacing=spacing))
        s=sc[i,:15]
        init=ms(y)
        background.append([float(np.median(ms(q)/init)) for q in (y.real,y.imag)])
        angle=2*np.pi*DEST[i%4]*time[None,:]/(s[:,None]*predict.LAM)+phi[i]
        circle=np.exp(1j*angle)
        stim={'az':circle.real,'rg':1j*circle.imag,'r_cos':1j*circle.real,'a_sin':circle.imag,'pure':circle.real}
        j0=int(DEST[i%4]*4-1)
        for j,(gain,key,turn) in enumerate(SCENARIOS.values()):
            add=gain*init*stim[key]/ms(stim[key])
            z=add if key=='pure' else y+add
            if turn:z*=1j
            m,_=predict.fit(z,s,dt)
            stats=[]
            for ii in [5,6,7,8,9]:
                scores,ratio=predict.focus.fits(z[ii],angle[ii:ii+1],1300)
                stats.append([float(scores.max()),float(ratio.ravel()[scores.argmax()]),float(ratio.max())])
                if i==0 and ii==7:
                    test=predict.focus.direct(z[ii],angle[ii],1300,0)
                    np.testing.assert_allclose(test,[scores[0,0],ratio[0,0]],atol=1e-7)
            at[j,i]=[*np.median(stats,axis=0),*[float(m[g][5:10,j0].max()) for g in GATES[1:]]]
            for k,g in enumerate(GATES):
                out[j,k,i]=predict.central(m[g])
        if i%10==0:print(day,n,i+1,flush=True)
    assert np.isfinite(out).all() and np.isfinite(at).all()
    diff=float(abs(out[0]-out[6]).max())
    assert diff<1.e-5 and not out[7,1:].any()
    return out,at,dict(ids=ids,n=n,date=day,tracked_sha256=digest(src),max_rotated_error=diff,
        median_fractional_rms_after_correction_azimuth_range=np.median(background,axis=0).tolist())

def summarize(x,a,reference):
    v=x.max(axis=-1,keepdims=True)
    normal=np.divide(x,v,out=np.zeros_like(x),where=v>0)
    comb=np.median(normal,axis=0)
    cases={}
    n=a.shape[2]
    truth=np.array([DEST[i%4] for i in range(n)])
    for j,k in enumerate(SCENARIOS):
        r={}
        for b,gate in enumerate(GATES):
            y=comb[j,b]
            p=peaks(y)
            if j<4 and b!=1:
                polar=reference[{'az3':12,'rg3':16,'az03':10,'rg03':14}[k]]
                assert polar['rms']==SCENARIOS[k][0] and polar['shape']==('along' if k.startswith('az') else 'range')
                assert p==polar['gated' if b else 'open']['estimates_m']
            if k=='rotated':assert p==cases['az3'][gate]['peak_m']
            if k=='az_pure' and b==0:assert count(p)==n
            err=np.array([float(u)-t for u,t in zip(p,truth) if u is not None])
            tmask=abs(np.arange(1,201)[None,:]*.25-truth[:,None])<=3
            r[gate]=dict(hits=count(p),no_peak=p.count(None),peak_m=p,
                quantiles_error_m=np.percentile(err,[0,10,25,50,75,90,100]).tolist() if len(err) else [],
                below=int((err < -3).sum()),above=int((err>3).sum()),
                nonzero_near=int(((y*tmask).max(1)>0).sum()),
                median_unscaled_best_by_date=np.median(x[:,j,b].max(-1),axis=1).tolist())
        r['at_target']=dict(median_best_score=float(np.median(a[:,j,:,0])),
            median_best_axis_ratio=float(np.median(a[:,j,:,1])),median_highest_axis_ratio=float(np.median(a[:,j,:,2])),
            shape_available_by_day=(a[:,j,:,3]>0).sum(1).tolist(),support_available_by_day=(a[:,j,:,4]>0).sum(1).tolist())
        cases[k]=r
    return cases

def run(path,n,cache,reference):
    yy=[];aa=[];records=[]
    for day in DAYS:
        dest=cache/('line_'+str(n)+'_'+day+'.npz')
        if not dest.exists():
            x,a,receipt=day_analysis(path,n,day)
            with dest.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f,x=x,a=a,receipt=json.dumps(receipt),code=digest(Path(__file__)))
            dest.with_suffix('.part').replace(dest)
        with np.load(dest,allow_pickle=False) as f:
            assert str(f['code'])==digest(Path(__file__))
            receipt=json.loads(str(f['receipt']))
            assert receipt['tracked_sha256']==digest(path/(day+'.npz')) and receipt['date']==day and receipt['n']==n
            records.append(receipt)
            yy.append(f['x']);aa.append(f['a'])
    assert records[0]['ids']==records[1]['ids']==records[2]['ids']
    return dict(inputs=records,cases=summarize(np.stack(yy),np.stack(aa),reference))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['second','third','cache','reference','out']:p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    ref=json.loads(args.reference.read_text())
    report=dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7685076939',
        scenarios=SCENARIOS,targets_cycle_m=DEST,ref_sha256=digest(args.reference),
        notes=['az = cosine on component 1. rg = sine on component 2. a_sin and r_cos exchange quadratures.',
            'The rotated condition multiplies the entire az3 signal by i. The pure case excludes measured background.',
            'Each table uses the original 3 m tolerance, smoothing, per-date peak normalization and median of three.',
            'The unsmoothed at-target fit statistics first take medians over the five central positions. Availability counts any central position with a positive score at the injected grid cell.'],
        second=run(args.second,80,args.cache,ref['second']['tests']),third=run(args.third,55,args.cache,ref['third']['tests']))
    args.out.write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    for key in SCENARIOS:print(key,[[report[pop]['cases'][key][g]['hits'] for g in GATES] for pop in ['second','third']])

