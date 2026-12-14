"""Two fixed position estimates with full knowledge of the answers.
https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7692765911
This upper bound on hindsight performance is not a prediction.
"""
import json,hashlib,statistics,argparse
from decimal import Decimal
from pathlib import Path
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[2]/'data/evidence/holdout'
SOURCE='https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7692765911'
FIRST='6f85ab2c92da83f2a9237a472402b27f878282711147f296c338feb09adb1ae2'
SECOND='edf59f0eb163e0d3792ded289c5537413a9291b85516f427a0bf50a98478f49c'
def cm(v):
    x=Decimal(str(v))*100
    assert x==int(x) and x>=0
    return int(x)

def load(folder,expected):
    b=(folder/'score.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==expected
    a=json.loads(b)
    return {r['id'][1:]:r for r in a['rows']}

def run(a):
    x=load(a.first,FIRST)
    y=load(a.second,SECOND)
    z=json.loads(a.field.read_bytes())['answers']
    assert set(x)==set(y)==set(z) and len(z)==23
    gaps=defaultdict(dict)
    records=[]
    for i,u in z.items():
        assert x[i]['group']==y[i]['group']=='J'+u['structure_group']
        assert x[i]['measured_m']==y[i]['measured_m']==u['depth_m']
        h=cm(u['depth_m'])
        w=cm(u['field_report']['allowance_m'])
        assert h>w
        v=[cm(q[i]['estimates_m'][site]) for site in ('center','north','south') for q in (x,y)]
        e=[abs(m-h) for m in v]
        gaps[u['structure_group']][i]=(e,w)
        records.append(dict(shaft=u['object'],group=u['structure_group'],survey_cm=h,vertical_allowance_cm=w,
                         estimates_cm=v,absolute_error_cm=e,change_cm=abs(v[0]-v[1]),hits=[m<=300 for m in e]))
    assert len(gaps)==16
    def oracle(count,grouped,relaxed):
        # a building may select different winners for the two objectives. A shaft may always choose its closest admissible truth.
        units=[list(g.values())for g in gaps.values()] if grouped else [[item]for g in gaps.values()for item in g.values()]
        hit=error=both=0
        for rows in units:
            risks=[[max(0,e[j]-(w if relaxed else 0))for e,w in rows]for j in range(count)]
            cost=[sum(d) for d in risks]
            hits=[sum(c<=300 for c in d) for d in risks]
            hit+=max(hits)
            error+=min(cost)
            both+=any(c==min(cost) and h==max(hits)for c,h in zip(cost,hits))
        return dict(max_hits=hit,min_mae_m=error/(len(records)*100),sum_error_cm=error,units=len(units),
                     same_choice_can_meet_both_on_units=both)
    hit=Counter(tuple(r['hits'][:2])for r in records)
    assert sum(hit.values())==23
    basis=['blind','wall','north_blind','north_wall','south_blind','south_wall']
    stable=dict(both=hit[True,True],neither=hit[False,False],first_only=hit[True,False],second_only=hit[False,True],
        equal_predictions=sum(r['change_cm']==0 for r in records),median_absolute_change_m=statistics.median(r['change_cm'] for r in records)/100,
        max_absolute_change_m=max(r['change_cm'] for r in records)/100,within_1m=sum(r['change_cm']<=100 for r in records),
        more_than_3m=sum(r['change_cm']>300 for r in records))
    tests={str(count)+'_'+unit:{'fixed':oracle(count,unit=='building',False),'allowances':oracle(count,unit=='building',True)}
           for count in (2,6)for unit in ('shaft','building')}
    assert tests['2_shaft']['fixed']['max_hits']==23-stable['neither']
    for row in tests.values():
        assert row['fixed']['max_hits']<=row['allowances']['max_hits'] and row['fixed']['min_mae_m']>=row['allowances']['min_mae_m']
    print(stable)
    for k,v in tests.items():print(k,[(x['max_hits'],x['min_mae_m'],x['same_choice_can_meet_both_on_units'])for x in v.values()])
    return dict(plan=SOURCE,score_sha256=[FIRST,SECOND],orders=basis,stability=stable,hindsight=tests,records=records,
        limits='No validation data left. The six-way exercise includes locations deliberately displaced from the target. It does not locate any shaft. Neither choice explores arbitrary coordinates.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first',type=Path,default=ROOT/'south')
    p.add_argument('--second',type=Path,default=ROOT/'wall')
    p.add_argument('--field',type=Path,default=ROOT/'J/sealed/key.json')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a),indent=2,allow_nan=False)+'\n')
