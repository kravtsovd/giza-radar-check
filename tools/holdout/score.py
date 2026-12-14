"""Score only after timestamping the full forecast and both original key hashes.
https://github.com/kravtsovd/giza-radar-check/issues/25
"""
from pathlib import Path
import argparse
import json
import numpy as np
import core as c
from core import SITES,GRID,require,digest,load,e,judge

DISTRIBUTIONS=('prior',*SITES)


def crps(mass,y):
    # second derivation via the integral of the squared CDF error, including out-of-grid truth.
    p=np.asarray(mass,dtype=float)
    require(p.shape==GRID.shape and abs(p.sum()-1.)<1.e-12 and p.min()>0,'Bad probability')
    direct=float(np.sum(p*abs(GRID-y))-.5*np.sum(p[:,None]*p*abs(GRID[:,None]-GRID)))
    z=np.unique(np.r_[GRID,y])
    x=(z[1:]+z[:-1])*.5
    reference=np.r_[0.,p.cumsum()][np.searchsorted(GRID,x,side='right')]
    error=np.sum(np.diff(z)*(reference-(x>=y))**2)
    require(abs(error-direct)<1.e-10 and direct>=0.,'CRPS failed independent check')
    return direct


def checked_input(work,fields,training,expected):
    h=work/'forecast.json'
    require(expected==digest(h)==c.locked(work,'forecast.sha256'),'Forecast receipt not matched')
    forecasts=load(h)
    require(forecasts['code']==c.code() and forecasts['implementation']==judge.METHOD,'Wrong implementation')
    require(forecasts['dates']==list(e.DATES) and GRID.tolist()==forecasts['grid_m'],'Grid or dates changed')
    rows=c.read_fields(forecasts['register'],fields)
    require(rows==forecasts['ordered_targets'],'Unexpected roster')
    n=len(rows)
    loc=work/'locations.json'
    require(forecasts['locations_sha256']==digest(loc) and load(loc)['ordered_targets']==rows,'Locations changed')
    audit={}
    for d in e.DATES:
        path=work/d/'audit.json'
        require(digest(path)==forecasts['measurement_audits'][d],'Changed measurement audit')
        m=load(path)
        require(m['date']==d and m['n']==n and m['files_verified'] is True and m['measurements']==105*n and
                m['grid_checks']>0 and m['grid_disagreements']==0,'Incomplete tracking')
        audit[d]=m['center_overlaps']
    require(set(forecasts['records'])==set(SITES),'Incomplete geographic controls')
    ids=[r['id'] for r in rows]
    prior=c.train(training)
    require([r['id'] for r in forecasts['distributions']]==ids,'Incomplete profiles')
    for s in SITES:
        records=forecasts['records'][s]
        require([r['id'] for r in records]==ids,'Roster or order changed')
        for i,r in enumerate(records):
            require(r['injected_m']==(5.25,12.25,19.25,28.25)[i%4],'Injected depths changed')
            require(all(v is None or (.25<=v<=50. and int(4*v)==4*v) for v in r['predicted_m'].values()),'Off grid')
            u=np.array(forecasts['distributions'][i]['open_curves'][s])
            k=np.flatnonzero(u==u.max())
            peak=float(GRID[k[(len(k)-1)//2]]) if u.max()>0. else None
            require(r['predicted_m']['open']==peak,'Forecast and curve differ')
    for f in forecasts['distributions']:
        check=c.reweight(prior,f['open_curves'])
        require(set(check)==set(f['models']),'Missing probabilities')
        for m,v in check.items():
            np.testing.assert_allclose(v['mass'],f['models'][m]['mass'],atol=1.e-13,rtol=0.)
            require(v['median_m']==f['models'][m]['median_m'],'Median changed')
    return rows,forecasts,audit


def reveal(fields,rows,register):
    for pool,folder in zip(c.LETTERS,fields):
        require(digest(folder/'key.json')==register[pool]['key.json'],'Changed source key')
    out={}
    for pool,folder in zip(c.LETTERS,fields):
        key=load(folder/'key.json')
        answers=key['answers']
        require(set(answers)=={r['id'][1:] for r in rows if r['id'][0]==pool},'Different survey enrollment')
        for r in rows:
            if r['id'][0]!=pool:
                continue
            line=answers[r['id'][1:]]
            require(pool+line['structure_group']==r['building_group'],'Different building')
            val=float(line['depth_m'])
            require(0.<val<float('inf'),'Invalid shaft depth')
            out[r['id']]=val
    return out


def individual(rows,forecasts,labels):
    entries=[]
    for i,row in enumerate(rows):
        name=row['id']
        y=labels[name]
        curves=forecasts['distributions'][i]
        dist={}
        for k in DISTRIBUTIONS:
            v=curves['models'][k]
            dist[k]=dict(crps_m=crps(v['mass'],y),median_m=v['median_m'],median_ae_m=abs(v['median_m']-y))
        positions={s:forecasts['records'][s][i] for s in SITES}
        entries.append(dict(id=name,area=name[0],group=row['building_group'],measured_m=y,
            center=positions['center']['predicted_m'],injected_m=positions['center']['injected_m'],
            estimates_m={s:positions[s]['predicted_m']['open'] for s in SITES},distributions=dist))
    return sorted(entries,key=lambda r:r['id'])


def curves(entries,weights):
    summary={}
    for k in DISTRIBUTIONS:
        summary[k]={t:float(np.sum(weights*[r['distributions'][k][t] for r in entries]))
                    for t in ['crps_m','median_ae_m']}
    summary['shifted']={t:.5*(summary['north'][t]+summary['south'][t]) for t in summary['center']}
    a=summary['center']['crps_m']
    wins=all(a<summary[other]['crps_m'] for other in ['prior','shifted'])
    return dict(scores=summary,beats_both=bool(wins))

def summary(entries):
    n=len(entries)
    g=np.array([r['group'] for r in entries])
    area=np.array([r['area'] for r in entries])
    y=np.array([r['measured_m'] for r in entries])
    w=judge.equal_weights(g)
    outputs={s:e.numbers([r['estimates_m'][s] for r in entries],y,g) for s in SITES}
    center,x,_=outputs['center']
    ref=judge.reference(x,y,g,area)
    require(abs(center['group_balanced_mae_m']-ref['observed_m'])<judge.TOL,'Wrong reference')
    errors=np.mean([abs(outputs[k][1]-y) for k in ('north','south')],axis=0)
    control=float(errors@w)
    turns=[r['injected_m'] for r in entries]
    planted=e.numbers([r['center']['injected'] for r in entries],np.array(turns),g)[0]
    other={k:e.numbers([r['center'][k] for r in entries],y,g)[0]
           for k in entries[0]['center'] if k!='injected'}
    require(center==other['open'],'Open predictions changed')
    median=e.median_other(y,g) if len(set(g))>1 else None
    baseline=None
    if median is not None:
        baseline=e.numbers(median,y,g)[0]
        baseline.pop('at_grid_end')
        baseline.pop('fitted_offset_diagnostic')
    verdict=judge.rule(n,len(set(g)),center,control,baseline['mae_m'] if baseline else 0.,
                       ref,planted['hits']['3'],True)
    return dict(n=n,buildings=len(set(g)),decision=verdict,restricted=ref,baseline=baseline,
                shifted_mean_balanced_mae_m=control,software_check=planted,other_variants=other,
                out_of_grid=int(((y<GRID[0])|(y>GRID[-1])).sum()),curves=curves(entries,w),
                **{s:v[0] for s,v in outputs.items()})


def report(entries):
    require(entries and list(sorted(set(r['id'] for r in entries)))==[r['id'] for r in entries],'Unsorted')
    total=summary(entries)
    pools={}
    for k in sorted(set(r['area'] for r in entries)):
        rows=[r for r in entries if r['area']==k]
        pools[k]=summary(rows) if len(rows)!=len(entries) else total
    applicable=[p['curves']['beats_both'] for p in pools.values() if p['n']>=10]
    second=total['curves']['beats_both'] and all(applicable)
    return dict(combined=total,pools=pools,curve_comparison_pass=bool(second),rows=entries,
                limits=['Pool-only statistics never substitute for the joint decision.',
                        'The median baseline leaves out each full building within the evaluated sample.',
                        'Overlapping pixels and nearby targets limit the interpretation of restricted rankings.'])


def main(args):
    d=args.work
    rows,forecasts,audit=checked_input(d,args.fields,args.training,args.expected)
    labels=reveal(args.fields,rows,forecasts['register'])
    result=report(individual(rows,forecasts,labels))
    output=dict(forecast_sha256=args.expected,code=c.code(),field=forecasts['register'],overlap=audit,**result)
    p=d/'score.json'
    payload=json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if p.exists():
        require(p.read_text()==payload,'Cannot replace an existing score')
    else:
        with p.open('x') as f:
            f.write(payload)
    print(digest(p),result['combined']['decision'],result['curve_comparison_pass'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expected',required=True,help='The externally timestamped SHA256 of forecast.json')
    p.add_argument('--work',type=Path,required=True)
    for k in ('fields','training'):
        p.add_argument('--'+k,nargs=2,type=Path,required=True)
    main(p.parse_args())

