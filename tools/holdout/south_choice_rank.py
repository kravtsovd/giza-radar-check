"""Grant the same choice of position after every reassignment.
https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7692801479
Count measurements with their multiplicity, including repeated values.
"""
from pathlib import Path
import json,math,argparse,hashlib
from collections import Counter,defaultdict
from itertools import permutations
from functools import lru_cache
from exact_rank import combine

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7692801479'
INPUT='e5ec7145066b8c1e026f89dff931e2102b0173914ff84133e0df6dd6118d7f1c'
TOTAL=83607552000

def costs(group,answers,indices,shared):
    losses=[[abs(y-x['estimates_cm'][k]) for k in indices] for x,y in zip(group,answers,strict=True)]
    if shared:
        opt_e=min(sum(z) for z in zip(*losses))
        opt_miss=min(sum(a>300 for a in z) for z in zip(*losses))
    else:
        best=[min(row) for row in losses]
        opt_e=sum(best)
        opt_miss=sum(a>300 for a in best)
    return opt_e,opt_miss

def permanent(matrix):
    # each bit says which complete source vectors are already assigned, irrespective of internal permutations.
    state={0:Counter({0:1})}
    for row in matrix:
        new=defaultdict(Counter)
        for used,h in state.items():
            for pos,counts in enumerate(row):
                bit=1<<pos
                if used&bit:continue
                hist=new[used|bit]
                for v,n in counts.items():
                    for value,m in h.items():
                        hist[value+v]+=m*n
        state=new
    return state[(1<<len(matrix))-1]

def checks(mat,h,total):
    n=len(mat)
    assert sum(h.values())==total
    # Compare the full first moment with the mean of locally possible pairings.
    multiplicity=sum(mat[0][0].values())
    assert all(sum(x.values())==multiplicity for r in mat for x in r)
    moment=sum(k*v for k,v in h.items())
    trial=sum(k*v for r in mat for x in r for k,v in x.items())
    assert n*multiplicity*moment==total*trial
    # A direct enumeration in each of the small strata, including every within-building order.
    if n<7:
        direct=Counter()
        for perm in permutations(range(n)):
            a=Counter({0:1})
            for i,j in enumerate(perm):
                t=Counter()
                for k,v in a.items():
                    for x,y in mat[i][j].items():t[x+k]+=y*v
                a=t
            direct.update(a)
        assert direct==h

def run(doc):
    b=defaultdict(list)
    for r in doc['records']:b[r['group']].append(r)
    groups=defaultdict(list)
    for v in b.values():groups[len(v)].append(v)
    assert len(b)==16 and sum(k*len(g) for k,g in groups.items())==23
    @lru_cache(None)
    def histogram(size,indices,shared):
        q=groups[size]
        total=math.factorial(len(q))*math.factorial(size)**len(q)
        M=[[[costs(receiver,ys,indices,shared)for ys in permutations(x['survey_cm']for x in src)]for src in q]for receiver in q]
        out=[]
        for metric in (0,1):
            a=[[Counter(x[metric]for x in cell)for cell in row]for row in M]
            h=permanent(a)
            checks(a,h,total)
            out.append(h)
        return out
    answer={}
    for title,indices in [('2',(0,1)),('6',tuple(range(6))),('north',(2,3)),('south',(4,5))]:
        for shared in (False,True):
            key=title+('_building'if shared else'_shaft')
            records=[costs(group,[x['survey_cm'] for x in group],indices,shared)for group in b.values()]
            result={}
            for metric,label in enumerate(('mae_m','hits')):
                h=[histogram(k,indices,shared and k>1)[metric] for k in groups]
                observed=sum(x[metric] for x in records)
                better,tied=combine(h,observed)
                total=math.prod(sum(d.values())for d in h)
                assert total==TOTAL and tied>0
                avg=sum(sum(k*v for k,v in d.items())/sum(d.values())for d in h)
                scale=lambda q:23-q if metric else q/2300
                result[label]=dict(value=scale(observed),mean_all=scale(avg),better=better,tied=tied,all=total,
                                   at_least_fraction=(better+tied)/total)
                if key in doc['hindsight']:
                    field='max_hits' if metric else 'min_mae_m'
                    assert scale(observed)==doc['hindsight'][key]['fixed'][field]
            answer[key]=result
            print(key,*[tuple(round(r[l],5)for l in ('value','mean_all','at_least_fraction'))for r in result.values()],flush=True)
    return dict(plan=PLAN,input_sha256=INPUT,units='MAE is unweighted per shaft in metres. Hits count absolute errors up to 3 m. Each rule is applied after every reassignment. Neither is a blind measure.',
                strata={size:len(v)for size,v in groups.items()},summaries=answer)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('table',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    raw=a.table.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==INPUT
    a.output.write_text(json.dumps(run(json.loads(raw)),indent=2,allow_nan=False)+'\n')
