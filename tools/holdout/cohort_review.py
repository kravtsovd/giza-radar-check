"""Stress test the within-building contrast against the published field audits.
https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7685134424
Call with the public data/evidence directory. This is post-reveal.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,json
import numpy as np
import cohort_contrast as m

# one randomized order per building, shared by every variant, restricting each order after exclusions.
SCENARIOS=['original','field_and_literal','include_section_midpoints','exclude_endpoint_and_incomplete_group','exclude_their_buildings','correct_literal']
DRAWS=99999
SEED=841225
def summarize(sets,raw):
    obs={};sh={};scale={}
    draws={}
    rng=np.random.Generator(np.random.PCG64(SEED))
    for group,ids in sorted(raw.items()):
        n=len(ids)
        draws[group]=rng.permuted(np.broadcast_to(np.arange(n),(DRAWS,n)),axis=1)
    result={}
    for label,groups in sets.items():
        groups=sorted(groups,key=lambda g:g['key'])
        description=m.descriptive(groups)
        signed=[];var=0.;a0=np.zeros(DRAWS)
        for g in groups:
            a,n=g['matrix'],g['n']
            k=g['key']
            ids=raw[k]
            ix=[ids.index(i) for i in g['members']]
            assert len(ix)==n and ix==sorted(ix)
            remap=np.full(len(ids),-1)
            remap[ix]=np.arange(n)
            sel=remap[draws[k]]
            perm=sel[sel>=0].reshape(DRAWS,n) if n<len(ids) else sel
            a0+=a[np.arange(n),perm].mean(1)-a.mean()
            centered=a-a.mean(0)-a.mean(1)[:,None]+a.mean()
            var+=float((centered**2).sum())/(n*n*(n-1))
            signed.append(float(m.crossover(a)))
        observed=float(np.mean(signed))
        m.allclose(observed,description['mean_log_support_interaction'])
        obs[label]=observed
        sh[label]=a0/len(groups)
        scale[label]=np.sqrt(var)/len(groups)
        r=sh[label]
        def fraction(v):return (int(v.sum())+1)/(DRAWS+1)
        influence=(sum(signed)-np.asarray(signed))/(len(signed)-1)
        result[label]=dict(summary=description,sd_null=scale[label],z_descriptive=observed/scale[label],
            positive_tail=fraction(r>=observed-1e-12),negative_tail=fraction(r<=observed+1e-12),
            two_sided=fraction(abs(r)>=abs(observed)-1e-12),
            one_building_removed_range=[float(influence.min()),float(influence.max())])
    largest=np.max([abs(sh[k]/scale[k]) for k in sets],axis=0)
    for k in sets:
        result[k]['across_family']=fraction(largest>=abs(obs[k]/scale[k])-1e-12)
    return result

def run(base):
    args=SimpleNamespace(base=base,validation_key=base/'validation/key.json',fisher_key=base/'holdout/A/key.json',
        central_key=base/'holdout/B/key.json',supplement_key=base/'holdout/A/supplement_key.json')
    key=m.read(args.validation_key)['answers']
    review=m.read(base/'holdout/main/review.json')
    roster=m.read(base/'holdout/cohort_contrast.json')
    raw={}
    def panels(cohort,records,p,xy,edits=None,exclude=()):
        edits=edits or {}
        usable=[i for i,r in enumerate(records) if r['id'] not in exclude]
        rr=[{**records[i],'measured_m':edits.get(records[i]['id'],records[i]['measured_m'])} for i in usable]
        groups,_=m.matrices(cohort,rr,p[:,:,usable],xy[usable])
        for g in groups:
            k=g['key']
            raw[k]=[r['id'] for r in records if (cohort,r['area'],r['group'])==k]
            g['members']=[r['id'] for r in rr if (cohort,r['area'],r['group'])==k and m.GRID[0]<=r['measured_m']<=m.GRID[-1]]
        return groups
    v,original,xy,_=m.load_cohort('validation',args)
    h,p,q,_=m.load_cohort('holdout',args)
    sub,s,y,_=m.load_cohort('supplement',args)
    cols=['G 6034','G 6031']
    drop={i for i,r in key.items() if r['structure_group_name'] in cols}
    assert len(drop)==5
    cube,physical=m.profile_cube(base/'validation/finer',80)
    f=m.read(base/'validation/finer/forecast.json')
    assert m.verified(base/'validation/finer','forecast.sha256','forecast.json')==m.sha(base/'validation/finer/forecast.json')
    for name in m.SITES:assert [u['id'] for u in f['records'][name]]==[u['id'] for u in v]
    rated=m.read(base/'validation/finer/score.json')
    for a,b in zip(v,rated['rows']):
        assert all(a[z]==b[z] for z in ['id','group','area','measured_m'])
    m.check_forecast(cube,f,rated,rated['rows'])
    second={}
    for label,c in [('original',original),('finer',cube[0])]:
        second[label]=panels('validation',v,c,xy)
        second[label+'_omit']=panels('validation',v,c,xy,exclude=drop)
    def variant(label,cohort,rows,curves,points):
        run=review['scenarios'][label]
        edits={}
        for i in run['modified']:
            edits[i]=review['rows'][i]['rock_candidate' if cohort=='supplement' else 'alternative']
            assert edits[i]>0
        return panels(cohort,rows,curves,points,edits,run['dropped'])
    third={k:variant(k,'holdout',h,p,q) for k in SCENARIOS}
    for name,group in [('validation',second['original']),('holdout',third['original'])]:
        m.allclose(m.descriptive(group)['mean_log_support_interaction'],roster['cohorts'][name]['mean_log_support_interaction'])
    pooled={a+' + '+b:ga+gb for a,ga in second.items() for b,gb in third.items()}
    single={**{'second '+a:g for a,g in second.items()},**{'third '+b:g for b,g in third.items()}}
    exploratory={k:variant(k,'supplement',sub,s,y) for k in ['supplement','supplement_derived_rock']}
    family=summarize({**pooled,**single},raw)
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7685134424',
        source=['holdout/main/review.json','holdout/cohort_contrast.json','validation/key.json','validation/original','validation/finer','holdout/main','holdout/supplement'],
        methods=['The four field variants and the literal-only intermediate edit are included. The original roster and the two resolution choices are crossed with both omission choices.',
        'The 34 paired or single contrasts share random within-building assignments. For an excluded shaft the order is restricted to remaining labels. All building weights stay equal.',
        'Two-sided comparisons use the absolute difference from zero. The family check uses the maximum absolute score divided by its own exact shuffle SD across these 34 choices.',
        'The supplement uses different heights, is separate and has two variants. These are reference fractions after reveal. Spatial dependence and survey errors can compromise label exchange.'],
        omitted_buildings=cols,omitted_ids=sorted(drop),draws=DRAWS,seed=SEED,finer_profile_inputs=physical,main=family,other_datum=summarize(exploratory,raw))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    print(json.dumps(run(p.parse_args().base),indent=1,allow_nan=False))

