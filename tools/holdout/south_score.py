"""Read the full prediction seal before checking the fourth field.
https://github.com/kravtsovd/giza-radar-check/issues/35
"""
from pathlib import Path
import argparse
import json
import numpy as np
import south_measure as m
from south_measure import c,s,require,load,digest,forecast
import score as v
import cohort_contrast as contrast

# the check before revealing reconstructs every estimator from the derived matrices.
def verify(a):
    w=a.work
    path=w/'forecast.json'
    require(a.expected==digest(path)==c.locked(w,'forecast.sha256'),'Wrong forecast')
    f=load(path)
    rows=m.anonymous(a.targets,f['register'])
    n=len(rows)
    ids=[u['id'] for u in rows]
    require(f['ordered_targets']==rows and f['code']==m.code(),'Wrong inventory or computational record')
    require(f['public_plan']==m.PAPER and f['implementation']==s.PREDICTOR,'Wrong parent method')
    require(f['locations_sha256']==digest(w/'locations.json') and load(w/'locations.json')['ordered_targets']==rows,'Changed locations')
    require(f['dates']==list(s.DATES) and f['grid_m']==s.Z.tolist(),'Changed axes')
    report={};samples={};checks=[]
    for d in s.DATES:
        p=w/d/'audit.json'
        require(digest(p)==f['measurement_audits'][d],'Changed measurement')
        h=load(p)
        require(h['date']==d and h['n']==n and h['files_verified'] is True and h['measurements']==105*n and
             h['grid_checks']>0 and h['grid_disagreements']==0,'Incomplete measurement')
        report[d]=h['center_overlaps']
        src=w/(d+'_profiles.npz')
        require(digest(src)==f['profile_files'][d]==c.locked(w,d+'_profiles.sha256'),'Profile mismatch')
        with np.load(src,allow_pickle=False) as g:
            samples[d]={k:{j:g[k+'_'+j] for j in s.predict.CASES} for k in s.SITES}
        control=w/d/'open_control.json'
        require(digest(control)==f['open_control']['files'][d],'Changed control')
        test=load(control)
        require(test['date']==d and test['ids']==ids,'Changed control order')
        checks.append(s.predict.normalize(np.asarray(test['profiles'])))
    opened=[s.predict.guess(z) for z in np.median(np.stack(checks),axis=0)]
    require(opened==f['open_control']['peak_m'],'Open control differs')
    rebuilt=forecast.freeze(rows,samples,c.train(a.training))
    for k in s.SITES:
        require(rebuilt['records'][k]==f['records'][k],'Peak differs at '+k)
    for x,y in zip(rebuilt['distributions'],f['distributions'],strict=True):
        require(x['id']==y['id'],'Order changed')
        for k in s.SITES:np.testing.assert_allclose(x['open_curves'][k],y['open_curves'][k],atol=1.e-12,rtol=0.)
        for k in v.DISTRIBUTIONS:
            np.testing.assert_allclose(x['models'][k]['mass'],y['models'][k]['mass'],atol=1.e-12,rtol=0.)
            require(x['models'][k]['median_m']==y['models'][k]['median_m'],'Median differs')
    return f,rows,report,opened

def own_labels(groups):
    if not groups:return dict(scored=False,reason='No building has two distinct in-grid depths')
    result=contrast.randomization(groups)
    rng=np.random.Generator(np.random.PCG64(841225))
    merged=np.zeros(99999)
    for g in groups:
        a,n=g['matrix'],g['n']
        cols=rng.permuted(np.broadcast_to(np.arange(n),(len(merged),n)),axis=1)
        merged+=a[np.arange(n),cols].mean(1)-a.mean()
    z=merged/len(groups)
    u=result['observed']
    require(int((z>=u-1e-12).sum())==result['draws_equal_or_higher'],'Shuffle discrepancy')
    return dict(scored=True,summary=contrast.descriptive(groups),positive=result,
        negative_fraction=(1+int((z<=u+1e-12).sum()))/100000,
        two_sided=(1+int((abs(z)>=abs(u)-1e-12).sum()))/100000)

def score(a):
    f,rows,report,opened=verify(a)
    require(a.key is not None and digest(a.key)==f['register']['key.json'],'Wrong field key')
    answers=load(a.key)['answers']
    require(set(answers)=={r['id'][1:] for r in rows},'Different enrollment')
    labels={}
    for r in rows:
        k=r['id'];b=answers[k[1:]]
        require('J'+b['structure_group']==r['building_group'],'Different building')
        y=float(b['depth_m'])
        require(0.<y<float('inf'),'Invalid label')
        labels[k]=y
    entries=v.individual(rows,f,labels)
    out=v.summary(entries)
    targets=s.predict.TUNE[np.arange(len(rows))%4]
    check=v.e.numbers(opened,targets,np.array([r['building_group'] for r in rows]))[0]
    quality=check['hits']['3']*5>=4*len(rows)
    if not quality:
        out['decision'].update(association='inconclusive',useful_metres='inconclusive')
    out['decision']['quality']['open_control']=bool(quality)
    data,receipts=contrast.profile_cube(a.work,len(rows))
    records={r['id']:r for r in entries}
    ordered=[records[r['id']] for r in rows]
    xy=np.array([[r['lat'],r['lon']] for r in rows])
    groups,census=contrast.matrices('south',ordered,data[0],xy)
    return dict(plan=m.PAPER,forecast_sha256=a.expected,receipt=f['register'],acquisition_overlap=report,
        additional_control=check,field=out,own_vs_reassigned=own_labels(groups),eligibility=census,profile_hashes=receipts,
        rows=entries,limits=['Numerical gates alone apply here. Field eligibility and independence require a separate audit.',
        'A small field remains exploratory. No secondary measure replaces the primary. The same products were seen in earlier work.'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['work','targets']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--training',nargs=2,type=Path,required=True)
    p.add_argument('--expected',required=True)
    p.add_argument('--key',type=Path)
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    if a.verify_only:
        f,rows,_,_=verify(a)
        print('Forecast verified',a.expected,len(rows),len(set(r['building_group'] for r in rows)))
    else:print(json.dumps(score(a),default=s.locate.g.encode,ensure_ascii=False,indent=2,allow_nan=False))

