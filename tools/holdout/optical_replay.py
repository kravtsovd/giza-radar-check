"""Recompute 225 labelled and synthetic peak pairs and the weaker-signal test.
See https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7677656102
and https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7684504353.
Inputs are derived profiles. The raw imagery is not needed for this stage.
"""
from pathlib import Path
import argparse,hashlib,json
from itertools import product
import numpy as np

# maintain the original roster order so two shuffles correspond to the same assignment.
HERE=Path(__file__).resolve().parent
DAYS=['20240916','20241004','20250602']
MODES=['pick2025','pick2024','matched']
SITES=['center','north','south']
DEPTH=np.arange(1,201)*.25
DRAWS=19999
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(d):
    protocol=HERE/'optical_plan.json'
    proposal=read(protocol)
    index=read(d/'optical_peaks.json')
    assert sha(protocol)==index['plan']=='a966ce4da2f0ffc82952553cb744e02b2fda6b2b81bfc81abeb3b98a3a9e9e33'
    sites=[x['id'] for x in proposal['selections']]
    landmarks={x['id']:x for x in read(d/'optical_ledger.json')}
    assert len(landmarks)==193 and len(set(sites))==25
    rows=[landmarks[i] for i in sites]
    assert all(x['grade']=='repeatable_exposed_aperture_candidate' for x in rows)
    data={}
    records=[]
    for mode,day in product(MODES[:2],DAYS):
        f=d/mode/(day+'_profiles.npz')
        assert sha(f)==f.with_suffix('.sha256').read_text().split()[0]
        meta=read(f.parent/'positions.json')
        assert [i['id'] for i in meta['roster']]==sites
        assert [[i['lat'],i['lon']] for i in meta['roster']]==[[i[mode]['lat'],i[mode]['lon']] for i in proposal['selections']]
        audit=read(f.parent/day/'audit.json')
        assert audit==index['measurements'][mode][day] and audit['files_verified']
        assert audit['grid_disagreements']==0 and audit['measurements']==2625
        records.append(dict(mode=mode,day=day,n=audit['measurements'],unique=audit['unique_pixels'],sha256=sha(f)))
        with np.load(f,allow_pickle=False) as z:
            for name in ('open','injected','permuted_time','primary'):
                for site in SITES:
                    a=z[site+'_'+name]
                    assert a.shape==(25,200) and np.isfinite(a).all() and (a>=0).all()
                    data[mode,day,name,site]=np.array([b/max(b) if max(b)>0 else b for b in a])
    return index['forecasts'],data,records,rows


def views(data,mode,name,site):
    return np.stack([data['pick'+day[:4] if mode=='matched' else mode,day,name,site] for day in DAYS])


def peak(a):
    best=a.max()
    if best==0:return None
    winners=list(DEPTH[a==best])
    return float(winners[(len(winners)-1)//2])


def assignments(groups):
    rg=np.random.default_rng(131225)
    p=np.empty((DRAWS,len(groups)),dtype=int)
    for g in sorted(set(groups)):
        ii=np.flatnonzero(np.asarray(groups)==g)
        p[:,ii]=rg.permuted(np.broadcast_to(ii,(DRAWS,len(ii))),axis=1)
    return p


def series(data,mode,name,y,order):
    a,b,c=[views(data,mode,name,site) for site in SITES]
    signal=np.median(a,axis=0)-.5*(np.median(b,axis=0)+np.median(c,axis=0))
    mask=np.abs(y[:,None]-DEPTH[None,:])<=1.5+1e-12
    assert mask.any(axis=1).all()
    w=mask/mask.sum(axis=1,keepdims=True)
    # Independent direct means avoid backend-dependent matrix multiplication warnings.
    table=np.asarray([[v[m].mean() for m in mask] for v in signal])
    assert np.isfinite(table).all() and abs(table).max()<=1+1e-12
    np.testing.assert_allclose(table,np.einsum('it,jt->ij',signal,w,optimize=False),atol=1.e-14,rtol=0)
    z=np.diag(table)
    days=np.sum((a-.5*(b+c))*w[None,:,:],axis=2)
    null=table[np.arange(len(y)),order].mean(axis=1)
    n=int(np.count_nonzero(null>=z.mean()-1e-12))
    without=(z.sum()-z)/(len(z)-1)
    return dict(means_by_date=dict(zip(DAYS,days.mean(axis=1))),mean=z.mean(),positive=int(np.sum(z>0)),
        leave_one_out=[min(without),max(without)],tail_count=n,draws=DRAWS,fraction=(n+1)/(DRAWS+1),
        shuffled_mean=float(np.mean(null)),observed_minus_null=z.mean()-null.mean(),
        null_025_50_975=np.quantile(null,[.025,.5,.975]).tolist(),
        scores=z.tolist(),matched_samples=mask.sum(axis=1).tolist(),
        passes=bool(n+1<=.05*(DRAWS+1) and z.mean()>0) if name=='open' else None)


def audit(d):
    forecasts,data,records,rows=collect(d)
    y=np.array([r['measured_m'] for r in rows])
    g=[r['field'] for r in rows]
    order=assignments(g)
    targets=[5.25,12.25,19.25,28.25]
    compare=read(d/'optical_read.json')
    output={}
    count=0
    for mode in MODES:
        checks={}
        for site in SITES:
            answer=forecasts[mode][site]
            v,h=[[peak(x) for x in np.median(views(data,mode,name,site),axis=0)] for name in ('open','injected')]
            assert all(r['id']==m['id'] and v[i]==m['open_m'] and h[i]==m['injected_peak']
                    and targets[i%4]==m['injected_target'] for i,(r,m) in enumerate(zip(rows,answer,strict=True)))
            pred=np.asarray([j if j is not None else 25 for j in v])
            loss=abs(pred-y)
            hit=sum(int(p is not None and abs(p-t)<=3.0000000001) for p,t in zip(v,y))
            injected=sum(p is not None and abs(p-targets[k%4])<=3 for k,p in enumerate(h))
            rate=int((np.mean(abs(pred-y[order]),axis=1)<=loss.mean()+1e-12).sum())
            check=compare['readings'][mode][site]
            assert rate==check['permutation']['better_or_equal']
            assert injected==check['injection_checks'] and hit==check['hits'] and abs(loss.mean()-check['mae_m'])<1e-10
            checks[site]=dict(hits=hit,injected=injected,mae_m=loss.mean(),missing=v.count(None))
            count+=len(v)
        output[mode]=dict(checks=checks,**{k:series(data,mode,k,y,order) for k in ['open','permuted_time','primary']})
    assert count==225
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7684504353',
        method='Mean of opening minus two decoys in a 3 m wide window centred on the survey. Median after normalization. Shuffles within source.',
        timing='Secondary analysis specified after survey release and before completion of the last batch. The primary gated curves are an extra exploratory diagnostic.',
        limits='The injected result is at three times trace RMS through the gated primary estimator, after tracking. The opening prediction uses the open curve. This is a software check only.',
        pairs_verified=count,profiles=records,roster=[r['id'] for r in rows],
        groups={k:g.count(k) for k in sorted(set(g))},results=output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=HERE.parents[1]/'data/evidence/holdout')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=audit(args.work)
    if args.out:args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,v in result['results'].items():
        print(k,v['open']['mean'],v['open']['fraction'],v['open']['positive'],v['open']['passes'])
