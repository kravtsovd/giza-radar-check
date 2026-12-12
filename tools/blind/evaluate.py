"""Score sealed bottom predictions without changing the sample or the scale.

The input 'references' is a transcription of the sealed survey key. It has
a 'sha256' set to the original key hash and 'records' with 'id' and
'depth_m'. Keep the adapter and provenance separate from this decision.
See protocol.json and location_sensitivity.json. No image is read here.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
DATES = ('20240916','20241004','20250602')
NREP = 9999

def load(p):
    return json.loads(p.read_text())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(ok, hint):
    if not ok:
        raise ValueError(hint)

def locked(folder, file):
    sha, name = (folder / file).read_text().split()
    require(digest(folder / name) == sha, 'Changed file: ' + name)
    return sha

def rho(a,b):
    x,y = rankdata(a),rankdata(b)
    if np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])

def group_rows(groups):
    return [np.flatnonzero(groups==k) for k in sorted(set(groups))]

def median_other(truth,groups):
    require(len(set(groups))>1,'A holdout building needs at least one other building.')
    return np.array([np.median(truth[groups!=k]) for k in groups])

def concordance(pred,truth,groups):
    rows = []
    for ids in group_rows(groups):
        i,j = np.triu_indices(len(ids),1)
        d = truth[ids[i]]-truth[ids[j]]
        corr = np.sign(d*(pred[ids[i]]-pred[ids[j]]))
        rows.extend(corr[d!=0].tolist())
    n,m = rows.count(1), rows.count(0)
    return dict(unequal_depth_pairs=len(rows), right=n, predicted_tie=m, wrong=len(rows)-n-m,
                proportion_half_tie=(n+0.5*m)/len(rows) if rows else None)

def numbers(raw,truth,groups):
    try:
        x=np.array([25. if v is None else float(v) for v in raw])
    except Exception as e:
        raise ValueError('Invalid forecast') from e
    valid=np.array([v is not None for v in raw])
    require(x.shape==truth.shape==groups.shape and np.isfinite(x).all(), 'Bad dimensions or missing value.')
    error=x-truth
    ae=abs(error)
    hits={str(k):int(np.count_nonzero(valid & (ae<=k))) for k in [1,3,5]}
    bias=float(np.median(truth-x))
    report=dict(n=len(raw),forecasts=int(valid.sum()),coverage=float(valid.mean()),
                hits=hits,mae_m=float(ae.mean()),median_ae_m=float(np.median(ae)),
                bias_forecast_minus_depth_m=float(error.mean()),
                group_balanced_mae_m=float(np.mean([ae[r].mean() for r in group_rows(groups)])),
                spearman=rho(x,truth),within_building=concordance(x,truth,groups),
                at_grid_end=int(np.sum(valid & ((x==.25)|(x==50)))),
                fitted_offset_diagnostic=dict(add_m=bias,mae_m=float(np.mean(abs(error+bias))),
                    note='Fit after reveal. Abstentions receive 25 m before this diagnostic.'))
    return report,x,valid

def shuffles(truth,groups,n=NREP):
    pool = np.random.default_rng(907262)
    block = np.random.default_rng(907263)
    rows = group_rows(groups)
    a = np.zeros((n,len(truth)),dtype=float)
    b = np.empty_like(a)
    for i in range(n):
        a[i] = pool.permutation(truth)
        for r in rows:
            b[i,r] = block.permutation(truth[r])
    return a,b

def rank_against(x,truth,permuted):
    original = abs(x-truth).mean()
    other = np.mean(abs(x-permuted),axis=1)
    # Include numerical ties. Reordering 30 machine floats can change the last bit.
    tol=1.e-12
    better=int(np.count_nonzero(other < original-tol))
    tied=int(np.count_nonzero(abs(other-original)<=tol))
    return dict(n=len(other),strictly_better=better,tied=tied,
                fraction_add_one=(1+better+tied)/(1+len(other)),
                null_mae_mean_m=float(other.mean()),
                null_mae_quantiles_m=np.percentile(other,[2.5,50,97.5]).tolist())

def outcome(n,ng,obs,base,inj,all_products):
    ready=dict(all_three_products=bool(all_products),software_control_80_pct=inj*5>=n*4)
    fields=dict(at_least_eight=n>=8,at_least_three_buildings=ng>=3)
    performance=dict(at_least_half_within_3m=obs['hits']['3']*2>=n,
                     at_least_20_pct_lower_mae=bool(base>0 and obs['mae_m']<=.8*base+1.e-12),
                     pooled_below_5_pct=obs['pooled']['fraction_add_one']<.05)
    if not all(ready.values()):
        status='inconclusive'
    elif not all(fields.values()):
        status='exploratory'
    elif all(performance.values()):
        status='pass'
    else:
        status='fail'
    return dict(status=status,required_controls=ready,eligibility=fields,criteria=performance)

def compare(rows,forecast,reference):
    ids = [item['id'] for item in rows]
    groups = np.array([item['building_group'] for item in rows])
    require(ids==sorted(set(ids)),'IDs must be unique and sorted.')
    recs = forecast['records']
    require(ids==[r['id'] for r in recs], 'Target or forecast list changed.')
    require(len(ids)==len(reference)==len(set(r['id'] for r in reference)), 'Duplicate or missing labels.')
    labels = {r['id']:float(r['depth_m']) for r in reference}
    require(set(labels)==set(ids),'Different field and forecast IDs.')
    truth=np.array([labels[k] for k in ids])
    require(np.all(np.isfinite(truth)&(truth>=0)), 'Numeric measured depth required for each site.')
    base=median_other(truth,groups)
    baseline=numbers(base,truth,groups)[0]
    baseline.pop('at_grid_end')
    baseline.pop('fitted_offset_diagnostic')
    all_products=sorted(forecast['dates'])==list(DATES)
    control=np.array([r['injected_m'] for r in recs])
    injected=numbers([r['predicted_m']['injected'] for r in recs],control,groups)[0]
    pooled,within=shuffles(truth,groups)
    estimates={}
    primary_rows=[]
    keys=sorted(recs[0]['predicted_m'])
    require(all(sorted(r['predicted_m'])==keys for r in recs),'Incomplete predictions.')
    for key in keys:
        if key=='injected':
            continue
        raw=[r['predicted_m'][key] for r in recs]
        metrics,x,valid=numbers(raw,truth,groups)
        require(np.all((x>=.25)&(x<=50)&(np.rint(4*x)==4*x)), 'Off-grid forecast.')
        metrics.update(pooled=rank_against(x,truth,pooled),
                       within=rank_against(x,truth,within),
                       proportional_gain=1-metrics['mae_m']/baseline['mae_m'] if baseline['mae_m']>0 else None)
        estimates[key]=metrics
        if key=='primary':
            for i,k in enumerate(ids):
                primary_rows.append(dict(id=k,building_group=str(groups[i]),
                                  measured_m=float(truth[i]),predicted_m=raw[i],
                                  scored_error_m=float(x[i]-truth[i]),baseline_m=float(base[i]),
                                  hit_3m=bool(valid[i] and abs(x[i]-truth[i])<=3)))
    decision=outcome(len(ids),len(set(groups)),estimates['primary'],baseline['mae_m'],
                     injected['hits']['3'],all_products)
    return dict(decision=decision,eligible=len(ids),buildings=len(set(groups)),
                n_outside_grid=int(((truth<.25)|(truth>50)).sum()),positive_control=injected,
                baseline=baseline,models=estimates,records=primary_rows,
                caveats=['Bottom depth relative to the rock mouth is compared with nominal depth below an estimated surface.',
                         'The software control begins after tracking. It does not test physical response.',
                         'The independent unit is not necessarily a shaft or building. Adjacent locations share radar data.',
                         'Permutation ranks are descriptive. They do not assume exchangeable sites.',
                         'Only the primary forecast decides the test. Fitted offsets and other rules are diagnostics.'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--targets',required=True,type=Path)
    p.add_argument('--references',required=True,type=Path)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--key',type=Path,help='Optionally check the private original field key, without reinterpreting it.')
    args=p.parse_args()
    d=args.work
    fsha=locked(d,'forecast.sha256')
    forecast=load(d/'forecast.json')
    fields={name:h for h,name in (line.split() for line in (HERE/'field.sha256').read_text().splitlines())}
    require(forecast['field_sha256']==fields and forecast['rule']=='primary','Study or field key mismatch.')
    require(forecast['protocol_sha256']==locked(HERE,'protocol.sha256'),'Incorrect protocol.')
    require(forecast['sensitivity_sha256']==locked(HERE,'location_sensitivity.sha256'),'Incorrect addendum.')
    require(digest(args.targets)==fields['targets.json'],'Changed target coordinates.')
    require(digest(Path(__file__))==locked(HERE,'evaluate.sha256'),'Changed evaluator.')
    if args.key is not None:
        require(digest(args.key)==fields['key.json'],'Wrong source key. Stop.')
    reference=load(args.references)
    require(reference['sha256']==fields['key.json'],'Reference transcription lacks original digest.')
    rows=sorted(load(args.targets)['targets'],key=lambda r:r['id'])
    result=compare(rows,forecast,reference['records'])
    result['provenance']=dict(forecast=fsha,field_key=fields['key.json'],targets=fields['targets.json'],
                              references=digest(args.references),protocol=forecast['protocol_sha256'],
                              evaluator=digest(Path(__file__)))
    dest=d/'score.json'
    doc=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    require(not dest.exists() or dest.read_text()==doc,'Existing result differs. Preserve it.')
    if not dest.exists():
        dest.write_text(doc)
    print(result['decision'])
    print('score',digest(dest))

if __name__=='__main__':
    main()

