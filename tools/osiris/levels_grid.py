"""Re-score the same Test P maps with three definitions of depth tolerance.

Record the exact set of successful configurations, so repeat successes can be
audited without treating nearby pixels or choices as independent. See issue 26.
"""
from pathlib import Path
import argparse,json,itertools
import numpy as np
from scipy.ndimage import uniform_filter
import levels_trace as t
import levels_fit as f
from levels_trace import DAYS,CASES,sha,digest_array

WINDOW=('outward','literal','nearest')
DEPTHS=[[10.,22.,33.],[10.,24.,33.]]
SCALES=np.exp(np.linspace(np.log(.5),np.log(2.),21))
MODES=list(itertools.product(range(5),range(21),(1,3,5)))
Z=.5*np.arange(1,101)
POINTS=np.arange(10,139)


def windows(depths,rule):
    # express the membership rules in tenths to remove floating boundary ambiguity.
    units=np.rint(np.asarray(depths)*10).astype(int)
    np.testing.assert_allclose(units/10,depths,atol=1.e-9,rtol=0.)
    lo,hi=units-30,units+30
    if rule=='literal':
        first,last=(lo+4)//5,hi//5
    elif rule=='outward':
        first,last=lo//5,(hi+4)//5
    elif rule=='nearest':
        first,last=(units+2)//5-6,(units+2)//5+6
    else:
        raise KeyError(rule)
    result=(np.maximum(first-1,0),np.minimum(last,len(Z)))
    if rule=='outward':
        np.testing.assert_array_equal(result[0],np.floor((np.asarray(depths)-3.)/.5).astype(int)-1)
        np.testing.assert_array_equal(result[1],np.ceil((np.asarray(depths)+3.)/.5).astype(int))
    if rule=='literal':
        for i,z in enumerate(np.atleast_2d(depths)):
            for j,d in enumerate(z):
                assert np.flatnonzero(abs(Z-d)<=3.).tolist()==list(range(result[0][i,j],result[1][i,j]))
    return result


def support(s):
    # A positive element is retained if some contiguous group of eight positives contains it.
    good=np.lib.stride_tricks.sliding_window_view(s>0,8,axis=0).all(-1)
    keep=np.zeros_like(s,dtype=bool)
    for k in range(8):
        keep[k:k+len(good)]|=good
    return np.where(keep,s,0.)


def boxes(grid,p,low,high):
    cols=np.maximum(p[:,None]-10,0)
    end=np.minimum(p[:,None]+11,t.LINES)
    return (grid[end,high]-grid[cols,high]-grid[end,low]+grid[cols,low])>0


def grid_results(maps,locations,recipes):
    q=np.zeros((len(recipes),len(locations),len(MODES)),dtype=np.uint8)
    fill=[]
    checks=0
    for k,(j,index,blur) in enumerate(MODES):
        if blur==1:
            select=np.rint(SCALES[index]*Z*12./50./f.STEP).astype(int)-1
            clean=support(maps[j][:,np.clip(select,0,f.NF-1)])
        score=clean if blur==1 else uniform_filter(clean,size=blur,mode='constant')
        region=score[:,8:]
        positive=region[region>0.]
        if not positive.size:
            fill.append(0.)
            continue
        threshold=np.percentile(positive,75)
        binary=score>=threshold
        fill.append(float(binary[:,8:].mean()))
        integral=np.pad(binary.astype(np.int32).cumsum(0).cumsum(1),((1,0),(1,0)))
        for h,(first,last) in enumerate(recipes):
            valid=boxes(integral,locations,first,last)
            q[h,:,k]=valid.sum(axis=1)
            if k%31==0:
                for a in (0,2,8,53,198,len(locations)-1):
                    p=locations[a]
                    direct=[binary[max(p-10,0):p+11,start:stop].any() for start,stop in zip(first[a],last[a])]
                    np.testing.assert_array_equal(valid[a],direct)
                    checks+=3
    assert np.all(q[0]>=q[1]) and np.all(q[0]>=q[2]) and np.all(q[2]>=q[1])
    return q,dict(busyness=float(np.mean(fill)),direct_boxes=checks)


def raw(folder,name,plan):
    path=folder/name
    assert sha(path)==plan['sha256'][name],name
    return json.loads(path.read_text())


def layout(prior):
    positions=[120,120,60]
    depths=DEPTHS+[DEPTHS[0]]
    for r in prior:
        positions.append(r['position'])
        depths.append(r['depths_m'])
    positions.extend(POINTS.tolist()*2)
    depths.extend([d for d in DEPTHS for p in POINTS])
    boxes=[windows(depths,k) for k in WINDOW]
    counts={}
    for r,(a,b) in zip(WINDOW,boxes):
        lo=a[3:203]
        hi=b[3:203]
        counts[r]=dict(total_rows=int((hi-lo).sum()),overlapping=int(np.any(hi[:,:-1]>lo[:,1:],axis=1).sum()))
    return np.array(positions),boxes,counts


def family(s,which):
    return s[3:203][which]


def ratio(n,vc):
    return float((1+(vc>=n).sum())/(len(vc)+1))


def evaluate(hit,ok):
    a={k:np.count_nonzero(v==3,axis=-1) for k,v in hit.items()}
    groups={'N1':family(a['osiris'],ok),'N2':a['desert'][3:203],'N3':a['noise'][3:203]}
    details={}
    for tag,seq in a.items():
        details[tag]=[]
        for shift in (0,len(POINTS)):
            first=203+shift
            vec=seq[first:first+len(POINTS)]
            compare=120 if tag=='osiris' else 60 if tag=='planted' else None
            keep=np.ones(len(POINTS),dtype=bool) if compare is None else abs(POINTS-compare)>15
            value=int(vec[POINTS==compare][0]) if compare is not None else None
            assert len(vec)==len(POINTS)
            if tag=='osiris':assert value==seq[int(shift>0)]
            if tag=='planted' and not shift:assert value==seq[2]
            sub=vec[keep]
            details[tag].append(dict(reference=value,positions=POINTS[keep].tolist(),
                counts=sub.tolist(),any_pass=int(np.count_nonzero(sub)),
                first_rank=ratio(value,sub) if value is not None else None))
    pair=[]
    for ix in (0,1):
        value=int(a['osiris'][ix])
        ranks={m:ratio(value,groups[m]) for m in ('N1','N2')}
        pair.append(dict(count=value,tail=ranks,all_hits=np.bincount(hit['osiris'][ix],minlength=4).tolist()))
    n=int(a['planted'][2])
    tail=ratio(n,groups['N2'])
    r=pair[0]['tail']
    verdict='inconclusive' if tail>.05 else ('stands out' if max(r.values())<=.05 else
                                           'not distinguished' if min(r.values())>.20 else 'mixed')
    panels={k:dict(n=len(v),counts=v.tolist(),any_pass=int((v>0).sum()),median=float(np.median(v)),
                   max=int(v.max())) for k,v in groups.items()}
    return dict(real=pair,planted=dict(count=n,tail=tail),background=panels,
                original_decision=verdict,matched=details)

def public_check(baseline,orig,qa):
    def verify(x,y):return dict(published=x,recovered=y,exact=x==y)
    a=baseline['real']
    p=baseline['planted']
    counts=dict(main=verify(round(315*orig['F_real']),a[0]['count']),
        alternative=verify(round(315*orig['F_real_alt_10_24_33']),a[1]['count']),
        planted=verify(round(315*orig['control']['F']),p['count']))
    tail=dict(planted=verify(orig['control']['p_N2'],p['tail']))
    for k in ['N1','N2','N3']:
        g=baseline['background'][k]
        counts[k]=verify(round(g['n']*orig['share_fakes_T1'][k]),g['any_pass'])
        if k!='N3':
            tail[k]=verify(orig['p_'+k],a[0]['tail'][k])
            tail[k+'_alt']=verify(orig['p_'+k+'_alt'],a[1]['tail'][k])
    return dict(counts=counts,ranks=tail,area={k:verify(orig['busyness'][k],qa[k]['busyness']) for k in CASES},
               all_counts=all(v['exact'] for v in counts.values()),all_ranks=all(v['exact'] for v in tail.values()))


def scene(day,work,reference,plan,layout,keep):
    p,r,_=layout
    hits={}
    qa={}
    for label in CASES:
        file=work/(day+'_'+label+'_maps.npz')
        data=json.loads(file.with_suffix('.json').read_text())
        assert data['file']==sha(file) and data['script']==sha(Path(f.__file__))
        meta=json.loads((work/(day+'_'+label+'.json')).read_text())
        assert data['source']==meta['output'] and meta['script']==sha(Path(t.__file__))
        with np.load(file,allow_pickle=False) as pack:
            v=pack['score']
        assert data['scores']==digest_array(v)
        hit,receipt=grid_results(v,p,r)
        hits[label]=hit
        qa[label]=dict(maps=data,tracking=meta,**receipt)
    results={rule:evaluate({k:a[i] for k,a in hits.items()},keep) for i,rule in enumerate(WINDOW)}
    public=raw(reference,'test_p_'+day+'.json',plan)
    check=public_check(results['outward'],public,qa)
    print(day,check['all_counts'],check['all_ranks'],flush=True)
    print('area differences',{k:round(v['recovered']-v['published'],9) for k,v in check['area'].items()})
    for k,r in results.items():
        print(k,[v['count'] for v in r['real']],r['planted']['count'],
              [(s,v['any_pass']) for s,v in r['background'].items()],
              {s:[v['any_pass'] for v in a] for s,a in r['matched'].items()})
    return dict(receipts=qa,replication=check,models=results),hits


def repeated(both,fakes,keep):
    report={}
    ids=np.array([v['id'] for v in fakes])
    for group,label in zip(['N1','N2','N3'],['osiris','desert','noise']):
        valid=keep if group=='N1' else np.ones(len(ids),bool)
        masks=[a[label][:,3:203][:,valid]==3 for a in both]
        success=[v.any(axis=2) for v in masks]
        pairs=success[0]&success[1]
        equal=masks[0]&masks[1]
        entry={}
        for idx,key in enumerate(WINDOW):
            chosen=np.flatnonzero(pairs[idx])
            result=[]
            for j in chosen:
                cfg=[np.flatnonzero(a[idx,j]).tolist() for a in masks]
                result.append(dict(id=int(ids[valid][j]),settings=cfg,
                                common=np.flatnonzero(equal[idx,j]).tolist()))
            entry[key]=dict(any_in_both=len(chosen),same_setting_both=int(equal[idx].any(1).sum()),records=result)
        report[group]=entry
    return report


def main(args):
    plan=t.checked_plan()
    fakes=raw(args.reference,'test_p_fake_targets.json',plan)['fake_targets']
    assert len(fakes)==200
    positions,definitions,row_counts=layout(fakes)
    keep=abs(positions[3:203]-120)>15
    assert keep.sum()==156 and len(MODES)==315
    print(row_counts)
    out=dict(plan=t.RULE,script=sha(Path(__file__)),definitions=row_counts,scenes={},
             settings=[dict(offset_m=(a-2)*2,scale=float(SCALES[b]),blur=c) for a,b,c in MODES])
    hits=[]
    for d in args.days:
        out['scenes'][d],v=scene(d,args.work,args.reference,plan,(positions,definitions,row_counts),keep)
        hits.append(v)
    if tuple(args.days)==DAYS:
        out['repeat']=repeated(hits,fakes,keep)
        for k,v in out['repeat'].items():
            print(k,[(a,b['any_in_both'],b['same_setting_both']) for a,b in v.items()])
        t.store(args.work/'levels_summary.json',out)
        print(sha(args.work/'levels_summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--days',nargs='+',choices=DAYS,default=DAYS)
    p.add_argument('--reference',type=Path,required=True,help='Original runs directory')
    main(p.parse_args())

