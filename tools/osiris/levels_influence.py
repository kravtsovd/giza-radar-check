"""Diagnose spatial leakage in the Test P positive control. Issue 26.
See levels_influence_plan.json for prior knowledge and registered comparisons.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.ndimage import convolve,maximum_filter,uniform_filter
import levels_trace as t
import levels_fit as f
import levels_grid as g

PLANSHA='3b8ddc15d7a3f7d7645f5089d6fe203b213ab5bfa606e5074b49c87e66643c72'
FILTERS=('running','zeroed','direct')
PAIR=('D_D','P_D','D_P','P_P')


def coverage(d,day):
    # count the exact pixels shared with the planted 64 by 64 tile before any model.
    labels=['desert','planted']
    raw={}
    points=[]
    for k in labels:
        path=d/(day+'_'+k+'.npz')
        assert t.sha(path)==json.loads(path.with_suffix('.json').read_text())['output']
        with np.load(path,allow_pickle=False) as a:
            raw[k]=a['q']
            points.append(a['xy'])
    assert np.array_equal(*points)
    xy=points[0]
    _,_,idx,pixels=t.sample_index(xy)
    center=np.rint(xy[2,60]).astype(int)
    dist=pixels[idx].reshape(7,5,t.LINES,2)-center
    shared=np.all(np.abs(dist)<np.array([48,44]),axis=3)
    delta=abs(raw['desert']-raw['planted'])
    changed=np.any(delta>0.,axis=(2,3))
    assert not (changed&~shared.any(0)).any()
    zone=dict(center=shared[0],flank_only=~shared[0]&shared[1:].any(0),
              touched=shared.any(0),changed=changed)
    rows={}
    for k,v in zone.items():
        rows[k]=dict(n=int(v.sum()),lines=[np.flatnonzero(mask).tolist() for mask in v])
    typed={}
    for band in (0,10,17,19):
        # Any possible interaction with a central or flanking patch, on any of the five lines.
        near=maximum_filter(zone['touched'].any(axis=0),2*band+1,mode='constant')
        typed[str(band)]=g.POINTS[~near[g.POINTS]].tolist()
    return dict(overlap=rows,unexposed_at_radius=typed,maximum_change_m=delta.max((2,3)).tolist()),changed


def backgrounds(work,day,prior):
    result={}
    for label in t.CASES:
        path=work/(day+'_'+label+'_maps.npz')
        assert t.sha(path)==prior['receipts'][label]['maps']['file']
        with np.load(path,allow_pickle=False) as a:
            result[label]=a['score']
    return result


def images(frame,s):
    if s==1:
        return {k:frame for k in FILTERS},np.zeros_like(frame,dtype=bool)
    a=uniform_filter(frame,size=s,mode='constant')
    empty=maximum_filter(frame,size=s,mode='constant')==0.
    zeroed=np.where(empty,0.,a)
    finite=convolve(frame.astype(np.float64),np.full((s,s),1./s**2),mode='constant').astype(np.float32)
    assert np.array_equal(empty,finite==0.) and finite.min()>=0.
    return dict(running=a,zeroed=zeroed,direct=finite),empty


def threshold(image):
    x=image[:,8:]
    positive=x[x>0.]
    return float(np.percentile(positive,75)) if positive.size else None


def scene_counts(field,cutoff,p,rules):
    if cutoff is None:
        return np.zeros((len(rules),len(p)),dtype=np.uint8)
    a=np.pad(field>=cutoff,((1,0),(1,0)))
    grid=np.cumsum(np.cumsum(a,axis=0),axis=1)
    return np.array([g.boxes(grid,p,a,b).sum(axis=1) for a,b in rules],np.uint8)


def intervention(pair,far):
    # P_D is the planted map at the untreated threshold. D_P swaps the two roles.
    inside=np.arange(10,139)
    yes=pair==3
    numbers=yes.sum(axis=-1)
    far_mask=np.isin(inside,far)
    by_target={}
    for i,depths in enumerate(g.DEPTHS):
        start=203+i*len(inside)
        extent=slice(start,start+len(inside))
        a,b,c,d=numbers[:,extent]
        ma=d.max()
        distant=[int(x[far_mask].sum()) for x in (a,b,c,d)]
        idx=60-10
        terms=np.array([a,b-a,c-a,d-b-c+a])
        assert np.array_equal(terms.sum(0),d)
        even=inside[(abs(inside-60)>15)&(d>=d[idx])]
        by_target[str(depths[1])]=dict(targets=inside.tolist(),order=list(PAIR),
              at_center=numbers[:,start+idx].tolist(),at_least_as_good_off_center=even.tolist(),
              highest=int(ma),maximizers=inside[d==ma].tolist(),all_counts=numbers[:,extent].tolist(),
              terms=['untreated','map_change','threshold_change','interaction'],decomposition=terms.tolist(),
              far=dict(n=len(far),configurations=distant,
                       any_pass=[int(np.count_nonzero(x[far_mask])) for x in (a,b,c,d)],
                       maxima=[int(x[far_mask].max()) if len(far) else None for x in (a,b,c,d)]))
    return by_target

def run(d,day,layout,old,keep):
    overlap,changed=coverage(d,day)
    pixels,windows,_=layout
    arrays=backgrounds(d,day,old)
    result={kind:{label:np.zeros((3,len(pixels),315),np.uint8) for label in t.CASES} for kind in FILTERS}
    pair={kind:np.zeros((4,len(pixels),315),np.uint8) for kind in FILTERS}
    audit={}
    thresholds={kind:{label:[] for label in t.CASES} for kind in FILTERS}
    for j,(l,i,s) in enumerate(g.MODES):
        if s==1:
            idx=np.clip(np.rint(g.SCALES[i]*g.Z*12./50./f.STEP).astype(int)-1,0,f.NF-1)
            clean={tag:g.support(val[l][:,idx]) for tag,val in arrays.items()}
        block={}
        for tag,original in clean.items():
            show,empty=images(original,s)
            block[tag]=show
            rec=audit.setdefault(tag,{}).setdefault(s,dict(empty=0,positive_empty=0,negative_empty=0,
                 max_empty=0.,positive_empty_inside=0,nonempty_gap=0.,threshold_changes=0,negative=0,nonzero_added=0))
            neg=show['running']<0.
            plus=(show['running']>0.)&empty
            rec['empty']+=int(empty.sum())
            rec['positive_empty']+=int(plus.sum())
            rec['positive_empty_inside']+=int(plus[:,8:].sum())
            rec['negative_empty']+=int((neg&empty).sum())
            rec['negative']+=int(neg.sum())
            rec['max_empty']=max(rec['max_empty'],float(np.max(np.abs(show['running'][empty]),initial=0.)))
            rec['nonempty_gap']=max(rec['nonempty_gap'],float(np.max(np.abs(show['zeroed']-show['direct']))))
            rec['nonzero_added']+=int(np.count_nonzero((show['zeroed']==0.)&(show['direct']>0.)))
            for kind,v in show.items():
                value=threshold(v)
                thresholds[kind][tag].append(value)
                result[kind][tag][:,:,j]=scene_counts(v,value,pixels,windows)
            rec['threshold_changes']+=int(thresholds['running'][tag][-1]!=thresholds['zeroed'][tag][-1])
        influence=maximum_filter(changed[l],size=2*(7+s//2)+1,mode='constant')
        assert np.array_equal(block['desert']['direct'][~influence],block['planted']['direct'][~influence])
        for kind,pairwise in pair.items():
            ref=thresholds[kind]
            pairwise[0,:,j]=result[kind]['desert'][1,:,j]
            pairwise[3,:,j]=result[kind]['planted'][1,:,j]
            pairwise[1,:,j]=scene_counts(block['planted'][kind],ref['desert'][-1],pixels,windows[1:2])[0]
            pairwise[2,:,j]=scene_counts(block['desert'][kind],ref['planted'][-1],pixels,windows[1:2])[0]
    report={}
    far=overlap['unexposed_at_radius']['19']
    for k in FILTERS:
        changes={m:int(np.sum((result[k][m]==3)!=(result['running'][m]==3))) for m in t.CASES}
        values={}
        for i,label in enumerate(g.WINDOW):
            r=g.evaluate({tag:arr[i] for tag,arr in result[k].items()},keep)
            if k=='running':assert r==old['models'][label],(day,label)
            compact=dict(real=r['real'],planted=r['planted'],rule=r['original_decision'],
                any_pass={s:a['any_pass'] for s,a in r['background'].items()})
            values[label]=compact
        breakdown=intervention(pair[k],far)
        if k=='direct':
            for line in breakdown.values():
                a,b,c,e=line['far']['configurations']
                assert a==b and c==e
        report[k]=dict(rules=values,any_cell_status_changes=changes,implant=breakdown,
            medians={z:float(np.median([q for q in h if q is not None])) for z,h in thresholds[k].items()})
        print(day,k,values['literal']['any_pass'],values['literal']['planted'],breakdown['22.0']['far'],
              breakdown['22.0']['highest'],breakdown['22.0']['maximizers'][:8])
    return dict(geometry=overlap,kinematic_crosschecks=audit,results=report,thresholds=thresholds)


def main(args):
    plan=t.checked_plan()
    assert t.sha(t.HERE/'levels_influence_plan.json')==PLANSHA
    p=args.work/'levels_summary.json'
    first=json.loads(p.read_text())
    assert first['script']==t.sha(Path(g.__file__))
    setup=g.layout(g.raw(args.reference,'test_p_fake_targets.json',plan)['fake_targets'])
    keep=abs(setup[0][3:203]-120)>15
    out=dict(basis=t.sha(p),plan=PLANSHA,script=t.sha(Path(__file__)),dates={})
    for day in t.DAYS:
        out['dates'][day]=run(args.work,day,setup,first['scenes'][day],keep)
    file=args.work/'levels_influence.json'
    t.store(file,out)
    print(t.sha(file))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    main(p.parse_args())

