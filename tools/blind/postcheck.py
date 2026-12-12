"""Retrospective diagnostics on the original 30 shafts only.
Inputs and provenance: postcheck_plan.json, trial 1 field and excavation audit,
trial 1 sealed predictions, and the size-preserving shuffle in ../validation/judge.py.
"""
from __future__ import annotations
from collections import Counter
from itertools import permutations, product, islice
from math import factorial, prod, lcm
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from evaluate import load, locked, digest, require, numbers, group_rows, median_other, HERE
import diagnostics
sys.path.insert(0, str(HERE.parent / 'validation'))
import judge

def assignments(units):
    for k in permutations(range(len(units))):
        yield from product(*(permutations(units[i]) for i in k))


def marginal(units, obs, estimate, factor):
    # centimeters and LCM weights turn floating ties into exact integer counts.
    row = np.concatenate(units)
    expected = factorial(len(units))*factorial(len(units[0]))**len(units)
    require(expected <= 1000000, 'This enumerator is only for the first inventory')
    hist = Counter()
    it = assignments(units)
    while block := list(islice(it, 8192)):
        inds = np.array(block).reshape(len(block), -1)
        cost = (abs(obs[inds]-estimate[row])*factor[row]).sum(1)
        values, count = np.unique(cost,return_counts=True)
        hist.update(dict(zip(values.tolist(),count.tolist())))
    require(sum(hist.values()) == expected, 'Missing assignments')
    return hist


def combine(a, b):
    out = Counter()
    for i, x in a.items():
        for j, y in b.items():
            out[i+j] += x*y
    return out


def exact(obs, estimate, group, area):
    y = np.rint(obs*100).astype(int)
    x = np.rint(estimate*100).astype(int)
    np.testing.assert_allclose(y/100, obs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(x/100, estimate, rtol=0, atol=1e-12)
    sizes = np.array([sum(group==g) for g in group])
    factor = int(lcm(*[int(i) for i in sizes])) // sizes
    strata = judge.strata(group, area)
    seen = int(np.sum(abs(y-x)*factor))
    parts = []
    for (a, s), units in strata.items():
        hist = marginal(units, y, x, factor)
        parts.append((a, s, hist))
    joint = Counter({0:1})
    for _, _, hist in sorted(parts,key=lambda t:len(t[2])):
        joint = combine(joint, hist)
    count = sum(joint.values())
    require(count==prod(sum(q[2].values()) for q in parts), 'Incomplete convolution')
    better = sum(v for k,v in joint.items() if k<seen)
    ties = joint[seen]
    denom = 100*factor.sum()
    mean = sum(k*v for k,v in joint.items())/count/denom
    return dict(loss_m=float(seen/denom),mean_m=float(mean),better=better,tied=ties,
                fraction=(better+ties)/count,total=count,distinct_losses=len(joint),
                parts=[dict(area=a, size=s, total=sum(h.values()), distinct=len(h)) for a,s,h in parts])


def within(y, x, g):
    blocks = group_rows(g)
    own = np.concatenate(blocks)
    ix = np.empty((prod(factorial(len(b)) for b in blocks),len(g)),int)
    ix[:,own] = np.array(list(tuple(t for v in a for t in v)
                       for a in product(*(permutations(b) for b in blocks))))
    np.testing.assert_array_equal(ix[0],np.arange(len(y)))
    cy = np.rint(y*100).astype(int)
    cost = abs(cy[ix]-np.rint(x*100).astype(int)).sum(1)
    sy = rankdata(y)
    sx = rankdata(x)
    cov = ((sy[ix]-sy.mean())*(sx-sx.mean())).sum(1)
    corr_denom = float(np.linalg.norm(sx-sx.mean())*np.linalg.norm(sy-sy.mean()))
    i,j=np.triu_indices(len(y),1)
    same=g[i]==g[j]
    d=np.sign(y[ix[:,i[same]]]-y[ix[:,j[same]]])
    order = (d*np.sign(x[i[same]]-x[j[same]])).sum(1)
    def rank(value, direction):
        lower=int(np.sum((value-value[0])*direction>0))
        tie=int(np.sum(value==value[0]))
        return dict(better=lower, tied=tie, fraction=(lower+tie)/len(ix))
    return dict(total=len(ix),loss=rank(cost,-1),ordering=rank(order,1),
        spearman=rank(cov,1),observed_rho=float(cov[0]/corr_denom) if corr_denom else None)


def family(estimates,y,g,area):
    index = np.vstack([np.arange(len(y)),judge.permutations(g,area)])
    w = judge.equal_weights(g)
    cy=np.rint(y*100).astype('int64')
    unit=np.rint(w*len(set(g))*4).astype(int)
    np.testing.assert_allclose(unit/unit.sum(),w,atol=1e-13,rtol=0)
    ranks={}
    for name, x in estimates.items():
        cost = (abs(cy[index]-np.rint(x*100).astype(int))*unit).sum(1)
        ranks[name]=rankdata(cost, method='max')/len(index)
    minimum=np.min(np.stack(list(ranks.values())),axis=0)
    return dict(variants=len(ranks),draws=len(index)-1,
        empirical={k:dict(marginal=float(a[0]),adjusted=float((minimum<=a[0]).mean()))
                   for k,a in ranks.items()},
        test='Minimum of inclusive one-sided permutation tail fractions using common restricted draws. The first row is the observed assignment. All ties count. The family covers only the prelisted 12 real-label scores.')


def references(vectors, y, g, present):
    x,y,g = [np.asarray(a)[present] for a in (vectors, y, g)]
    effect = numbers(x,y,g)[0]
    base = numbers(median_other(y,g),y,g)[0]
    return dict(n=len(y),open_or_gated=dict(hits=effect['hits']['3'],mae=effect['mae_m'],
                  spearman=effect['spearman']),baseline=dict(hits=base['hits']['3'],mae=base['mae_m']))


def run(data, key, field_audit):
    require(digest(data/'forecast.json') == '939b37d4f0f86a4eb088eef92f2820a6f4845d5c417da40147c70a763d9fe088',
            'Original forecasts required')
    require(digest(key) == '478900d0189bf5c70e6a6bdf4e4414ca89aef17d23f746646f8f14ff863dc8c9',
            'Wrong labels')
    answers = load(key)['answers']
    recs=load(data/'forecast.json')['records']
    audit=load(field_audit)['records']
    ids=[r['id'] for r in recs]
    require(ids==sorted(audit)==sorted(answers),'Incomplete field audit')
    y=np.array([answers[i]['depth_m'] for i in ids])
    g=np.array([answers[i]['structure_group'] for i in ids])
    area=np.array([answers[i]['series'] for i in ids])
    require(all(audit[i]['key_depth_m']==answers[i]['depth_m'] for i in ids),'Source transcription change')
    variants={k:[r['predicted_m'][k] for r in recs] for k in recs[0]['predicted_m'] if k!='injected'}
    filled={k:numbers(raw,y,g)[1] for k,raw in variants.items()}
    x=filled['open']
    result=dict(plan=locked(HERE,'postcheck_plan.sha256'),code=digest(Path(__file__)),field_audit=digest(field_audit),
                exact=exact(y,x,g,area),within_building=within(y,x,g),
                multiplicity=family(filled,y,g,area),reference_sensitivity={})
    lining=np.array([audit[i]['historical_surface']['lining_top_to_floor_m'] for i in ids],float)
    inside=np.array([not audit[i]['horizontal']['outside_control_hull'] for i in ids])
    fig=y.copy()
    fig[ids.index('T806')]=audit['T806']['competing_rock_depth_m']
    require(fig[ids.index('T806')]==8.2,'Wrong figure reading')
    good=np.isfinite(lining)
    for which in ('primary','open'):
        v=variants[which]
        result['reference_sensitivity'][which]={name:references(v,obs,g,mask) for name,obs,mask in (
            ('original',y,y>0),('original_29',y,good),('with_lining',lining,good),('alternative_measure',fig,y>0),
            ('inside_registration_hull',y,inside),('outside_registration_hull',y,~inside))}
    per=[]
    for label in sorted(set(g)):
        keep=g!=label
        yp=y[keep]
        xp=x[keep]
        obs=numbers(xp,yp,g[keep])[0]
        per.append(dict(removed=label,spearman=obs['spearman'],mae=obs['mae_m'],
                    expected_gain=float(abs(xp[:,None]-yp).mean()-obs['mae_m'])))
    result['remove_each_building']=per
    result['series']={k:references(variants['open'],y,g,area==k) for k in sorted(set(area))}
    cal=diagnostics.calibrate(x,y,g,np.ones(len(x),bool))
    result['calibration']={k:{h:float(v[h]) for h in ['mae','building_balanced','hits']} if isinstance(v,dict)
                          else v for k,v in cal.items()}
    cost=abs(x[:,None]-y)
    center=cost.mean(1)-abs(x-y)
    at=y.max()
    result['above_maximum']=dict(largest_label_m=float(at),largest_estimate_m=float(x.max()),
        count=int(sum(x>at)),contribution_to_pooled_gain_m=float(center[x>at].sum()/len(x)),
        other_contribution_m=float(center[x<=at].sum()/len(x)),null_average_m=float(cost.mean()),
        pooled_gain_m=float(center.mean()),cost_delta_after_clamping_m=float(np.max(abs(
        (cost-abs(x-y)[:,None])-(abs(np.minimum(x,at)[:,None]-y)-abs(np.minimum(x,at)-y)[:,None])))))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('work','key','audit'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    output=run(a.work,a.key,a.audit)
    (a.work/'postcheck.json').write_text(json.dumps(output, indent=2,allow_nan=False)+'\n')
    for k in ('exact','within_building','multiplicity','reference_sensitivity','above_maximum'):
        print(k,output[k])

