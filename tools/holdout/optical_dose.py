"""Optical follow-up using the same artificial wave in both estimators.
https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7684675075
Run after the pick2025 measurement stage. This reads no survey depths.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

# keep the measurement side untouched. Only change amplitude after the two-component offset estimate.
DAYS=('20240916','20241004','20250602')
DOSES=('0','0.01','0.03','0.1','0.3','1','3','shuffle')
GOALS=np.array([5.25,12.25,19.25,28.25])[np.arange(25)%4]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read_one(d,day):
    import core,sites,predict
    src=d/(day+'.npz')
    saved=d/(day+'_profiles.npz')
    for file in (src,saved):
        assert digest(file)==file.with_suffix('.sha256').read_text().split()[0]
    with np.load(src,allow_pickle=False) as f:
        assert str(f['signature'])==json.loads((d/day/'audit.json').read_text())['signature']
        raw,sc,spacing,dt,ids=f['raw'][0],f['scale'][0],f['spacing'],float(f['dt']),f['ids'].tolist()
    assert raw.shape==(25,35,1701,5)
    with np.load(saved,allow_pickle=False) as f:
        known={k:f['center_'+k] for k in ('open','primary','injected','permuted_time')}
    phi=np.random.default_rng(771021).uniform(0,2*np.pi,len(raw))
    perm=np.random.default_rng(710442+int(day)).permutation(sites.N)
    axis=(np.arange(sites.N)-(sites.N-1)/2)*dt
    curves=np.empty((len(DOSES),2,len(ids),len(predict.Z)))
    amp=[]
    for i,r in enumerate(raw):
        y=predict.focus.correct(dict(raw=r,spacing=spacing))
        s=sc[i,:15]
        scale=np.sqrt(np.mean(abs(y)**2,axis=1))
        wave=scale[:,None]*np.exp(1j*(2*np.pi*GOALS[i]*axis[None,:]/(s[:,None]*predict.LAM)+phi[i]))
        amp.append(scale.tolist())
        for j,dose in enumerate(DOSES):
            z=y[:,perm] if dose=='shuffle' else (y if dose=='0' else y+float(dose)*wave)
            fit,_=predict.fit(z,s,dt)
            for m,k in enumerate(['open','b0.3_p5']):
                curves[j,m,i]=predict.central(fit[k])
        for a,b,key in [(0,0,'open'),(0,1,'primary'),(6,1,'injected'),(7,1,'permuted_time')]:
            np.testing.assert_allclose(curves[a,b,i],known[key][i],rtol=1e-7,atol=1e-9)
        if i%4==0:print(day,i+1,'of',len(ids),flush=True)
    assert np.isfinite(curves).all() and (curves>=0).all()
    return curves,dict(day=day,ids=ids,profiles_sha256=digest(saved),measurement_sha256=digest(src),
                       rms_median_by_site_m=np.median(amp,axis=1).tolist(),zero_max_difference=float(abs(curves[0,0]-known['open']).max()),
                       original_control_max_difference=float(abs(curves[6,1]-known['injected']).max()))


def results(x):
    ix=[np.flatnonzero(a==a.max()) if a.max()>0 else [] for a in x]
    h=[float((1+v[(len(v)-1)//2])*.25) if len(v)>0 else None for v in ix]
    return dict(estimate_m=h,missing=h.count(None),hits=sum(int(p is not None and abs(p-t)<=3) for p,t in zip(h,GOALS)),
               error_m=float(np.mean([abs((p if p is not None else 25)-t) for p,t in zip(h,GOALS)])))


def run(d):
    traces,proof=zip(*(read_one(d,day) for day in DAYS))
    assert proof[0]['ids']==proof[1]['ids']==proof[2]['ids']
    a=np.stack(traces)
    power=a.max(axis=-1,keepdims=True)
    a=np.divide(a,power,out=np.zeros_like(a),where=power>0)
    out={}
    for j,dose in enumerate(DOSES):
        out[dose]={}
        for m,method in enumerate(['open','gated']):
            block=a[:,j,m]
            out[dose][method]=dict(median=results(np.median(block,axis=0)),
                              by_date={day:results(b) for day,b in zip(DAYS,block)})
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7684675075',checks=proof,
        measurement='Primary 2025 optical picks, 25 central locations only. 15 positions after flank correction, 1701 offsets per position.',
        addition='A complex sinusoid of radius dose times each track RMS after tracking and flank correction. Original seed, phase and assigned index. The same normalized profile and aggregation as in the trial.',
        shuffle='A common time permutation at each acquisition, with no artificial motion. Compared against the assigned indices only.',
        limits='Four repeated ideal labels, common fitting family. No actual opening depths enter this sensitivity calculation. These results concern the estimator, not the existence of vibration or underground reflectors.',
        targets_m=GOALS.tolist(),doses=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    evidence=run(args.work/'pick2025')
    args.out.write_text(json.dumps(evidence,indent=1,allow_nan=False)+'\n')
    for k,v in evidence['doses'].items():
        print(k,*[s['median']['hits'] for s in v.values()])
