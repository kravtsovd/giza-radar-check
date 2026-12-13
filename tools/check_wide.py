"""Reconstruct the wider azimuth experiment and compare its interior shifts with the original three-pixel estimates.

Plan https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665071026
The open experiment and online register fix the cases, spacings and thresholds.
"""
import argparse,json
from pathlib import Path
import numpy as np
from check_open import CASES,BANDS,N,HERE,rebuild,load,digest,check,unpack

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665071026'

def compare(root,code):
    # compare per series. An average could conceal a failed interior check in one of the ten pairs.
    check(rebuild(root,code/'open_shift.py')==load(HERE.parent/'data/open_totals.json'),'narrow data')
    stats=rebuild(root,code/'open_span.py','wide',PLAN)
    comparisons={}
    all_differences=np.zeros((2,6),dtype=int)
    for name in CASES:
        for gap in BANDS:
            key=name+'_'+gap
            nd,wd=[load(root/group/(key+'.json')) for group in ('open','wide')]
            check(wd['shared']==nd['code'],'common code')
            a,b=[d['recovery'] for d in (nd,wd)]
            diffs=comparisons[key]={}
            for i,mode in enumerate(('centered','native')):
                xy=[np.array(rec['baseline'])[:,i,:] for rec in (a,b)]
                x,y=xy
                check(x.shape==y.shape==(N,5),'shape')
                inside=x[:,1]==0
                old=int(inside.sum())
                check(old>0,'some interior')
                gap_px=abs(y[inside,0]-x[inside,0])
                good=int((gap_px<=.0001+1.e-10).sum())
                direct=float(min(y[:,2]-x[:,2]))
                check(direct>=-1e-9,'wider maximum')
                rec=diffs[mode]=dict(old_interior=old,agree=good,fraction=good/old,pass99=bool(good>=.99*old),
                    largest_difference=float(gap_px.max()),wide_interior=int((y[:,1]==0).sum()),min_score_delta=direct)
                for kind in ('point','patch'):
                    arm=rec[kind]={}
                    oldrow,newrow=[info['rows'][kind][mode] for info in (a,b)]
                    def changes(v,w):
                        count=int((np.array(v['mode_trace'])!=np.array(w['mode_trace'])).sum())
                        hit=int((unpack(v['all']['bits'],402)!=unpack(w['all']['bits'],402)).sum())
                        kept=int((unpack(v['clean_bits'],402)!=unpack(w['clean_bits'],402)).sum())
                        flags=int((unpack(v['bad_bits'],N)!=unpack(w['bad_bits'],N)).sum())
                        delta=np.abs(np.array(v['changes_px'])-w['changes_px'])
                        return [count,hit,kept,flags,int((delta>1e-9).sum()),int((delta>.0001+1e-10).sum())]
                    for j,case in enumerate(('injected','series')):
                        arm[case]=changes(oldrow[case],newrow[case])
                        all_differences[j]+=arm[case]
                    arm['static']=changes(newrow['injected'],newrow['series'])
    stats.update(comparison=comparisons,columns=['label','hit','clean_hit','bad_sample','different_sample','over_step_sample'],
                 wide_minus_original=all_differences.tolist(),static_difference=np.sum(
                    [row[k]['static'] for table in comparisons.values() for row in table.values() for k in ('point','patch')],axis=0).tolist())
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    if args.lab:
        class Local:
            def __truediv__(self,n):return args.lab/(n+'_work')
        doc=compare(Local(),args.lab/'release/tools/osiris')
    else:
        doc=compare(HERE.parent/'data/evidence/osiris',HERE/'osiris')
    dest=HERE.parent/'data/wide_totals.json'
    if args.write:
        with dest.open('x') as f:json.dump(doc,f,allow_nan=False,indent=1);f.write('\n')
    check(doc==load(dest),'saved summary')
    print(doc['traces'],doc['windows'],doc['changes'],doc['direct'],doc['wide_minus_original'],doc['static_difference'],digest(dest))
