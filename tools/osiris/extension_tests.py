"""Location stability on the two sides of the X50 traverse and in alternate references.

Protocol https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7662179624
Run extend_line.py first for --part extension. Reference omissions need only the
original two precision archives. Neither program needs archaeological key files.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
import focus
import x50
from precision_map import DEPTH, field, record
from extend_line import original, POSITIONS, EXTRA
from common_window import span
from translated_windows import runs

DATES = (-402, 0, 402)
MEASURES = ('both','run_any','run_13d25','same_label','same_peak')


def scale(sc,n):
    # the old -0.5 slice puts the selected time at the exact center. Extend the same straight 3D interpolation.
    g=x50
    p=sc.properties
    t0=(g.seconds(p['start_datetime'])+g.seconds(p['end_datetime']))/2
    states=p['iceye:orbit_states']
    times=[g.seconds(st['time'])-t0 for st in states]
    def center(col):
        return np.array([np.interp(0.,times,v) for v in np.array([st[col] for st in states]).T])
    line=g.line(g.xyz(g.LINE[:,:3]),np.arange(n),g.G['line_m'])
    los=center('position')-line
    up=g.unit(g.xyz(g.ORIGIN+np.array([0.,0.,1.]))-g.xyz(g.ORIGIN))
    u=g.unit(los)
    vel=center('velocity')
    vperp=np.linalg.norm(vel-(u@vel)[:,None]*u,axis=1)
    values=.0807*np.linalg.norm(los,axis=1)*np.sqrt(1.-(u@up)**2)/(2*vperp)
    base=g.scale(sc,slice_hz=-.5)
    np.testing.assert_allclose(values[:149],base,rtol=1.e-12,atol=0.)
    values[:149]=base
    return values


def alternative(d,mode):
    raw=d['raw']
    if mode in ('median','mean','none'):
        return focus.correct(d,mode)
    a=raw[-20:,:,:2].reshape(2,10,raw.shape[1],2).transpose(0,2,1,3)
    if mode.startswith('omit'):
        index=int(mode[4:])
        assert 0<=index<10
        x=focus.geometric_median(np.delete(a,index,axis=2)).mean(axis=0)
    else:
        x=focus.geometric_median(a[('first','second').index(mode)])
    return focus.correct(d,fixed=x)


def filtered(y,scales,step,shift):
    assert y.shape==(len(scales),1701)
    raw=np.empty((len(scales),98,402),np.float32)
    t=(np.arange(-850.,851.)+shift)*(2*np.pi*step*.0807/.0807)
    for i,trace in enumerate(y):
        score,ratio=focus.fits(trace,np.outer(DEPTH/scales[i],t),1300)
        raw[i]=np.where((score>0.)&(ratio>.30),score,0)
    # Open the positional support independently at each depth and each start.
    cnt=ndimage.binary_opening(raw>0,structure=np.ones((10,1,1),bool))
    return raw*cnt


def count(g,f,shift):
    assert g.shape==f.shape and g.shape[0] in (149,250)
    vals=[np.ascontiguousarray(x.transpose(2,0,1)) for x in (g,f)]
    eligible=(g>0).any(axis=1)&(f>0).any(axis=1)
    run=runs(g,f)
    rows=[]
    for k in range(len(g)-47):
        both=np.zeros(402,bool)
        equal=both.copy()
        peak=both.copy()
        # Both fields need a nonzero cell in their own peak band. Their positions need not match.
        possible=np.flatnonzero((g[k+34:k+45]>0).any(axis=(0,1)) & (f[k+34:k+45]>0).any(axis=(0,1)))
        for j in possible:
            v=field(vals[0][j],k)
            if v['passes']:
                u=field(vals[1][j],k)
                if u['passes']:
                    both[j]=True
                    equal[j]=v['depth_m']==u['depth_m']
                    peak[j]=equal[j] and v['position']==u['position']
        active=run[k+27:k+39].any(axis=0)
        # With 21 sites, a 10-site run can begin at twelve places.
        assert not (active.any(axis=0)&~eligible[k+27:k+48].any(axis=0)).any()
        masks=(both, both&active.any(axis=0), both&active[24], equal, peak)
        row=dict(start=k,**{t:int(v.sum()) for t,v in zip(MEASURES,masks)})
        if k==101:
            row['intervals']={t:span((np.flatnonzero(v)+shift).tolist()) for t,v in zip(MEASURES,masks)}
        rows.append(row)
    return rows


def summarize(rows):
    original=rows[101]
    result={'at_original':original}
    passed=True
    for side,index in [('earlier',range(81)),('later',range(122,len(rows)))]:
        if not len(index):
            continue
        part={}
        for t in MEASURES:
            best=max(rows[i][t] for i in index)
            part[t]=dict(best=best,starts=span([i for i in index if rows[i][t]==best]))
            if t in ('both','run_13d25'):
                passed=passed and original[t]>best
        result[side]=part
    result['strict_win']=passed
    result['columns']=['start']+list(MEASURES)
    result['values']=[[r[k] for k in result['columns']] for r in rows]
    return result


def compare(rows,prior):
    diff=[]
    assert len(prior)==len(rows)==102
    for x,y in zip(rows,prior):
        for k in MEASURES:
            if x[k]!=y[k]:
                diff.append([x['start'],k,x[k],y[k]])
    return diff


def check_entry(rows,prior):
    assert not compare(rows,prior)
    assert rows[101]['intervals']==prior[101]['intervals']


def check_centers(banks,extra):
    # an index is a pair only if both separations have the same center and sampling interval.
    starts={}
    for k,b in banks.items():
        a,c=map(float,b['first'])
        assert abs(c-a-{'G':2.,'F':88.57}[k])<1.e-10
        start=(a+c)/2.+424.5
        assert abs(start+850.+extra)<1.e-10
        assert b['raw'].shape[1]==1701+2*extra
        starts[k]=start
    np.testing.assert_array_equal(banks['G']['spacing'],banks['F']['spacing'])
    assert banks['G']['prf']==banks['F']['prf'] and banks['G']['delta']==banks['F']['delta']
    return starts


def check_overlap(a,k,data,doc):
    source,old=original(a,k)
    assert source==doc['original']
    assert abs(data['delta']-old['delta'])<1.e-15 and data['prf']==old['prf']
    np.testing.assert_array_equal(data['spacing'],old['spacing'])
    np.testing.assert_allclose(data['first']+EXTRA,old['first'],rtol=0.,atol=1.e-10)
    ix=np.r_[0:149,POSITIONS:POSITIONS+20]
    new=data['raw'][ix,EXTRA:-EXTRA]
    np.testing.assert_array_equal(data['pts'][ix],old['pts'])
    diff=abs(new-old['raw'])
    assert (diff>1.e-8).sum(axis=(0,1)).tolist()==doc['match']['changed_1e8_by_column']
    cells=np.argwhere(diff>1.e-8)
    assert len(cells)<500, 'check for a different grid'
    rows=[[int(i),int(j),int(v),float(new[i,j,v]),float(old['raw'][i,j,v])] for i,j,v in cells]
    return dict(columns='position in original file, pair index, column, extended, original',
                changed=rows,within_one_step=bool(diff.max()<=.000100001))


def report(a):
    src=a.fine/'translated_windows.json'
    x50.check(src,'42497206cca1302142bc0a18cdbc8efb5cb17373ac8fe92b56d152015546d526')
    prior=json.loads(src.read_bytes())['cases']['raw']
    ext=a.part=='extension'
    sc=x50.scene(a.iceye)
    try:
        s=scale(sc,POSITIONS if ext else 149)
    finally:
        sc.f.close()
    results={}
    final=dict(script=record(Path(__file__)),prior=record(src),part=a.part,inputs={},
               explanation='Each count is out of 402 overlapping starts. The 13.25 column also requires ten points in common. The direction numbers follow the signs in x50.locations. The fitted labels assume the original scale.',
               metrics=list(MEASURES),runs=results)
    banks={}
    if ext:
        qa=a.work/'extension_measurements.json'
        docs=json.loads(qa.read_bytes())
        final['measurements']=record(qa)
        final['overlap_audit']={}
        for k in ('G','F'):
            item=a.work/('extended_'+k+'.npz')
            x50.check(item,docs[k]['archive'])
            final['inputs'][k]=record(item)
            with np.load(item,allow_pickle=False) as d:
                banks[k]={w:d[w] for w in ('raw','spacing','delta','first','prf','pts')}
            final['overlap_audit'][k]=check_overlap(a,k,banks[k],docs[k])
        modes=('median',)
    else:
        for k in ('G','F'):
            final['inputs'][k],banks[k]=original(a,k)
        modes=['median',*['omit'+str(i) for i in range(10)],'first','second','mean','none']
    final['first_center_Hz']=check_centers(banks,EXTRA if ext else 0)
    for mode in modes:
        y=[alternative(banks[k],mode) for k in ('G','F')]
        for shift in (DATES if ext else [0]):
            lo=shift+EXTRA if ext else 0
            maps=[filtered(v[:,lo:lo+1701],s,float(banks['G']['delta']),shift) for v in y]
            if ext and not shift:
                clipped=[filtered(v[:149,lo:lo+1701],s[:149],float(banks['G']['delta']),shift) for v in y]
                before=count(*clipped,shift)
                final['recalculation_before_unclipping']=compare(before,prior)
                final['recalculation_target']=before[101]
                final['map_disagreements_after_unclipping']=[int(np.count_nonzero(v[:149]!=q)) for v,q in zip(maps,clipped)]
                del clipped
            entries=count(*maps,shift)
            if not ext and mode=='median':
                check_entry(entries,prior)
            row=summarize(entries)
            name=str(shift) if ext else mode
            results[name]=row
            print(name,'both',entries[101]['both'],'shared',entries[101]['run_13d25'],
                  [tuple(row[side][k]['best'] for k in ('both','run_13d25')) for side in ('earlier','later') if side in row],row['strict_win'],flush=True)
            del maps
    if ext:
        final['common_check']=(not final['recalculation_before_unclipping'] and
                               final['recalculation_target']['intervals']==prior[101]['intervals'] and
                               all(v['within_one_step'] for v in final['overlap_audit'].values()))
        final['location']=results['0']['strict_win'] if final['common_check'] else None
        final['persists']=all(r['strict_win'] for r in results.values()) if final['common_check'] else None
        # Repeat the analysis with every shared reading replaced by its first measurement.
        ix=np.r_[0:149,POSITIONS:POSITIONS+20]
        for k in banks:
            banks[k]['raw'][ix,EXTRA:-EXTRA]=original(a,k)[1]['raw']
        check={}
        for shift in DATES:
            lo=shift+EXTRA
            maps=[filtered(alternative(b,'median')[:,lo:lo+1701],s,float(b['delta']),shift) for b in banks.values()]
            again=summarize(count(*maps,shift))
            ref=results[str(shift)]
            check[str(shift)]=dict(first_target=again['at_original'],first_strict=again['strict_win'],
                                    changed_placements=int(sum(x!=y for x,y in zip(ref['values'],again['values']))))
            del maps
        final['original_overlap_sensitivity']=check
        final['decision_changes_at']= [v for v,c in check.items() if c['first_strict']!=results[v]['strict_win']]
    else:
        final['omission_wins']=sum(r['strict_win'] for k,r in results.items() if k.startswith('omit'))
        final['robust_to_omissions']=final['omission_wins']>=8
    return final


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ('iceye','fine','work'):
        p.add_argument('--'+opt,type=Path,required=True)
    p.add_argument('--part',choices=('extension','reference'),required=True)
    a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    out=a.work/(a.part+'_results.json')
    result=report(a)
    with out.open('x') as f:
        f.write(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    print(record(out))
