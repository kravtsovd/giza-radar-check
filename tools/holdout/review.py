"""Position checks and sensitivity after the original scoring of trial three.
Sources and field-to-scan links are in the two input audit tables.
https://github.com/kravtsovd/giza-radar-check/issues/25
"""
import argparse
from pathlib import Path
from itertools import combinations
from statistics import median
import json
import re
import numpy as np
from pyproj import Geod
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
import exact

G=Geod(ellps='WGS84')


def read(p):
    return json.loads(p.read_bytes())


def run(a):
    sets=[('1',a.first,''),('2',a.second,''),('A',a.A,''),('B',a.B,''),('S',a.A,'supplement_')]
    plan={}
    for s,path,prefix in sets:
        loc=read(path/(prefix+'targets.json'))['targets']
        keys=read(path/(prefix+'key.json'))['answers']
        plan[s]={}
        for r in loc:
            v=keys[r['id']]
            assert r['building_group']==v['structure_group']
            name=v['object'] if s!='B' else v['tomb_catalog_id']+' '+v['object']
            building=v['structure_group_name'] if s in ['1','2','B'] else 'G '+v['historical_building']
            plan[s][s+r['id']]=dict(shaft=name,building=building,pool=s,
                lat=r['lat'],lon=r['lon'],radius=r['horizontal_uncertainty_m'],
                measured_m=v['depth_m'],page=v['source']['url'])
        assert len(plan[s])==len(keys)
    assert [len(x) for x in plan.values()]==[30,80,15,40,28]
    overlap={}
    for s,t in combinations(plan,2):
        left,right=[list(plan[k].values()) for k in (s,t)]
        same=lambda field:sorted({u[field] for u in left}&{v[field] for v in right})
        pairs=[(G.inv(u['lon'],u['lat'],v['lon'],v['lat'])[2],u['shaft'],v['shaft'],u['radius']+v['radius'])
               for u in left for v in right]
        closest=min(pairs)
        overlap[s+t]=dict(pairs=len(pairs),closest_m=closest[0],closest=closest[1:3],
                           shared_names=same('shaft'),shared_buildings=same('building'),
                           touching=sum(d<=rad for d,_,_,rad in pairs))
        assert not same('shaft')
    AB=read(a.main/'score.json')['rows']
    S=read(a.supplement/'score.json')['rows']
    by={**plan['A'],**plan['B'],**plan['S']}
    assert set(by)=={r['id'] for r in AB+S}
    for row in AB+S:
        m=by[row['id']]
        assert row['measured_m']==m['measured_m']
        m.update(estimate_m=row['estimates_m']['center'],group=row['group'])
    Fisher=read(a.fisher)
    Hassan=read(a.hassan)
    for r in Fisher['records']:
        m=by[r['set']+r['id']]
        assert m['measured_m']==r['key_depth_m'] and r['shaft']==m['shaft']
        m.update(review=r['status'],alternative=r['audit_depth_m'],links=r.get('field_scans',[]))
        if r['set']=='S':
            rock=r['above_rock']
            m.update(rock_candidate=rock.get('derived_rock_only_m'),rock_status=rock['status'])
    for k,r in Hassan['rows'].items():
        m=by['B'+k]
        assert m['measured_m']==r['frozen_depth_m'] and m['shaft'].endswith(r['object'])
        m.update(review=r['vertical_status'],alternative=r['reviewed_literal_prose_m'],
                 links=[r['page_sources']['section_url'],r['page_sources']['detail_plan_url']])
        if m['review']=='endpoint_conflict':
            m['section']=r['section_xy_only_reviewer_reading_m']
            m['alternative']=median(m['section'])
    assert all('review' in m for m in by.values())
    changed={i for i,r in by.items() if r['review'] in ['physical_datum_correction','transcription_correction']}
    unsure={i for i,r in by.items() if 'section' in r}
    concern={i for i,r in by.items() if r['review'] in ['physical_datum_correction','endpoint_conflict']}
    missing={i for i,r in by.items() if r['building']=='G 8746'}
    assert (len(changed),len(unsure),len(concern),len(missing))==(6,4,9,1)
    disputed={by[i]['group'] for i in concern|missing}
    concerns=concern|missing
    def scenario(label,drop=(),sub=(),q=AB,alt='alternative',exact_rank=False):
        subset=[dict(r,measured_m=by[r['id']][alt] if r['id'] in sub else r['measured_m']) for r in q if r['id'] not in drop]
        res=assess(subset,by,exact_rank)
        res.update(dropped=sorted(drop),modified=sorted(sub))
        return label,res
    no={r['id'] for r in AB if r['group'] in disputed}
    runs=dict([scenario('original',exact_rank=True),scenario('correct_literal',sub={i for i in changed if by[i]['pool']=='B'}),
        scenario('field_and_literal',sub=changed,exact_rank=True),
        scenario('include_section_midpoints',sub=changed|unsure),
        scenario('exclude_endpoint_and_incomplete_group',drop=concerns,sub=changed-concerns,exact_rank=True),
        scenario('exclude_their_buildings',drop=no,sub=changed-no,exact_rank=True),
        scenario('supplement',q=S)])
    for s in ('A','B'):
        q=[r for r in AB if r['id'].startswith(s)]
        drop=no&{r['id'] for r in q}
        if len(q)-len(drop)>3:
            label,z=scenario('exclude_their_buildings_'+s,drop=drop,sub=changed&{r['id'] for r in q}-drop,q=q)
            runs[label]=z
    ok={r['id'] for r in S if by[r['id']]['rock_candidate'] is not None and by[r['id']]['rock_candidate']>0}
    if len(ok)>4:
        label,z=scenario('supplement_derived_rock',q=S,drop={r['id'] for r in S}-ok,sub=ok,alt='rock_candidate')
        runs[label]=z
    # do not add a mouth to the original read. Give the new positions perfect hits for upper bounds.
    bounds=[]
    for new in [[],[3.85],[5.,3.85]]:
        retained=[r for r in AB if not (new and by[r['id']]['building']=='G 8402')]
        assert len(retained)==(53 if new else 55)
        for err in [0.,.25,.5,1.,2.,3.,4.,5.]:
            bounds.append(dict(unpredicted_depths_m=new,uniform_extra_allowance_m=err,
                          **bracket(retained,by,new,err)))
    return dict(sources=['https://github.com/kravtsovd/giza-radar-check/issues/25',
          'https://giza.fas.harvard.edu/pubdocs/189/full/','https://giza.fas.harvard.edu/pubdocs/238/full/'],
          notes=['Post-reveal checks only. One frozen read remains on file.',
          'A and B use physical shaft depth into rock. S uses historical upper apertures. Do not add their scores.',
          'Midpoints on four B sections are diagnostics. They do not supersede written values.',
          'All geographic tests condition on published coordinates, without new radar extraction.',
          'Same or overlapping radius does not identify the same shaft. Multiple shafts share a building.',
          'The absolute bound admits independent label changes, a different median for every building and perfect new hits.'],
          crosscheck=overlap,scenarios=runs,interval_sensitivity=bounds,rows=by)

def bracket(rows,by,added,err):
    l,h,g=[],[],[]
    for r in rows:
        m=by[r['id']]
        group=r['group']
        cand=[m['measured_m'],m['alternative'],*m.get('section',[])]
        l.append(min(cand))
        h.append(max(cand))
        g.append(group)
    same=next(r['group'] for r in rows if by[r['id']]['building']=='G 8746')
    g=np.array(g+[same]*len(added))
    low=np.maximum(0,np.array(l+added)-err)
    high=np.array(h+added)+err
    n=len(g)
    x=np.array([r['estimates_m']['center'] for r in rows])
    miss=np.maximum(0,np.maximum(low[:len(x)]-x,x-high[:len(x)]))
    # The sample median is coordinatewise monotone. Extreme endpoints bound every admissible median.
    reflo=np.array([np.median(low[g!=k]) for k in g])
    refhi=np.array([np.median(high[g!=k]) for k in g])
    worst=np.maximum(high-reflo,refhi-low)
    # A joint bound uses the same truth for both losses. Every candidate's cost is piecewise linear.
    best=[]
    for j in range(n):
        a,b,c,d=low[j],high[j],reflo[j],refhi[j]
        options=[a,b]+([x[j]] if j<len(x) and a<=x[j]<=b else [])
        best.append(min((abs(t-x[j]) if j<len(x) else 0.)-.8*max(abs(t-c),abs(t-d)) for t in options))
    gap=float(np.mean(best))
    assert gap>=miss.sum()/n-.8*np.mean(worst)-1.e-10
    return dict(n=n,max_hits=int(sum(miss<=3.+1.e-12))+len(added),radar_lower_mae_m=float(miss.sum()/n),
                benchmark_upper_mae_m=float(worst.mean()),scale_shortfall_lower_m=gap,
                rules_out_scale=bool(gap>1.e-10))


def assess(rows,by,exact_rank):
    y=np.array([r['measured_m'] for r in rows])
    x=np.array([r['estimates_m']['center'] for r in rows])
    e=np.array([r['estimates_m']['north'] for r in rows])
    w=np.array([r['estimates_m']['south'] for r in rows])
    u=np.array([by[r['id']]['radius'] for r in rows])
    a=np.array([by[r['id']]['lon'] for r in rows])
    b=np.array([by[r['id']]['lat'] for r in rows])
    n=len(y)
    t=np.tile(a,n)
    h=np.tile(b,n)
    sep=G.inv(t,h,np.repeat(a,n),np.repeat(b,n))[2].reshape(n,n)
    d=sep.copy()
    np.fill_diagonal(d,np.inf)
    g=np.array([r['group'] for r in rows])
    weights=np.array([1/np.sum(g==k) for k in g])/len(set(g))
    ref=np.array([np.median(y[g!=k]) for k in g])
    diff=abs(x[:,None]-y)
    upper=(u[:,None]+u[None,:])
    def stats(p):
        q=abs(y-p)
        return dict(n=n,within_3m=int(sum(q<=3.)),mae_m=float(q.mean()),weighted_mae_m=float(q@weights),
                    spearman=float(spearmanr(y,p).statistic))
    def assign(r):
        cost=np.where(sep<=r,diff,np.inf)
        a,b=linear_sum_assignment(cost)
        c,f=linear_sum_assignment(np.where(np.isinf(cost),np.inf,(cost>3.).astype(float)))
        return dict(min_mae_m=float(cost[a,b].mean()),max_hits=int(sum(cost[c,f]<=3.)),
                    n_moved_for_min_error=int(sum(a!=b)))
    # Recompute a simple spatial neighbor baseline after unsealing. Depth labels in other groups on this site may be used here only.
    near={}
    for radius in [0,8,16,32]:
        guess=[]
        for j in range(n):
            others=sorted(set(g[(g!=g[j])]),key=lambda k:float(d[j,g==k].min()))
            chosen=[k for k in others if d[j,g==k].min()>radius][:5]
            if len(chosen)<5:break
            guess.append(np.median([np.median(y[g==k]) for k in chosen]))
        if len(guess)==n:
            p=np.array(guess)
            near[str(radius)]=stats(p) if np.ptp(p)>0 else dict(n=n,mae_m=float(abs(y-p).mean()))
    details=dict(buildings=len(set(g)),forecast=stats(x),evaluation=stats(ref),
        shifted_weighted_mae_m=float(.5*(abs(e-y)+abs(w-y))@weights),
        nearest_m=float(d.min()),inside_own_radius=int(sum(d.min(1)<=u)),overlapping=int(((d<=upper).any(1)).sum()),
        reassignment=dict(any=assign(np.inf),overlap=assign(upper),same_building=assign(np.where(g[:,None]==g,np.inf,0.))),
        median_of_five_other_building_medians_beyond_m=near)
    if exact_rank:
        details['exact']=exact.rank(rows)
    return details


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    for k in ['main','supplement','first','second','A','B','fisher','hassan','output']:
        q.add_argument(k,type=Path)
    args=q.parse_args()
    u=run(args)
    args.output.write_text(json.dumps(u,indent=2,allow_nan=False)+'\n')

