"""Compare two sets of coordinates and reassemble refined forecasts without labels.

Sources are the public double-method trial in precision_plan.json and the
two locations files. Match the exact original heights, offsets and dates.
Recheck the final forecast entries from the three one-date score arrays.
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import audit_sites as first
import judge_precision as second
import refine
import sites
from sites import DATES, SITES, fixed_json, require, load, digest, check, fingerprint


def inputs(a):
    # compare translated coordinates in a fixed order before comparing any scores.
    rows,_,_,_,_,xyz,meta=first.layout(SimpleNamespace(**{**vars(a),'work':a.original}))
    ref=load(a.original/'locations.json')
    data=load(a.work/'locations.json')
    mode=refine.code_id()
    require(data.pop('refinement')==refine.ADDENDUM and data.pop('code')==mode, 'Secondary method changed')
    require(ref.pop('code')==first.WRAPPER and ref==data, 'Different locations')
    q=xyz[:105*len(rows)]
    stamps={d:fingerprint(mode,digest(a.targets),d,meta['positions']) for d in DATES}
    for d in DATES:
        p=a.work/d/'fourier.json'
        if p.exists():
            book=load(p)
            require(book['batch']==stamps[d], 'Spectrum signature')
            other=a.original/d/'fourier.json'
            if other.exists():
                for k,h in book['files'].items():
                    if k.endswith('.npy'):require(load(other)['files'][k]==h,'Different complex input')
    return rows,q,stamps


def maximum(mode,series):
    # Lower median of the tied heights, with abstentions only at zero.
    peak=series.max()
    require(peak>=0 and np.isfinite(series).all(), 'Invalid score')
    if peak<=0:return None
    hits=[j+1 for j,x in enumerate(series) if x==peak]
    return float(hits[(len(hits)-1)//2])/4.


def reassemble(a,rows,q,stamps):
    h,check_rows,doc=second.receipt(a.work,a.targets)
    require(check_rows==rows,'Identifiers')
    profiles={}
    for date in DATES:
        with sites.scene(a.root,date,verify=False) as scene:
            se=sites.locate.mapping(scene,q)
            pts=se['pts']
            ctr=sites.site_pair_counts(pts,len(rows))
            profiles[date]=first.review_look(a.work,date,stamps[date],pts,rows,ctr)
    count=0
    groups=np.array([r['building_group'] for r in rows])
    for site in SITES:
        cubes={k:np.stack([profiles[d][site][k] for d in DATES]) for k in first.CASES}
        combined={k:np.sort(v,axis=0)[1] for k,v in cubes.items()}
        for i,d in enumerate(DATES):combined[d]=cubes['primary'][i]
        base=cubes['primary']
        detrended=np.empty_like(base)
        for idx,g in enumerate(groups):
            pool=np.sort(base[:,groups!=g],axis=1)
            L=pool.shape[1]
            detrended[:,idx]=base[:,idx]-(pool[:,(L-1)//2]+pool[:,L//2])*.5
        combined['without_shared_profile']=np.maximum(0.,np.sort(detrended,axis=0)[1])
        for i,(t,r) in enumerate(zip(rows,doc['records'][site],strict=True)):
            require(t['id']==r['id'] and r['injected_m']==[5.25,12.25,19.25,28.25][i%4], 'Target order or intervention')
            estimates={k:maximum(k,v[i]) for k,v in combined.items()}
            require(estimates==r['predicted_m'], 'Forecast does not match profiles')
            count+=len(estimates)
    require(count==80*3*13,'Wrong forecast count')
    return dict(forecast=h,checked=count,precision_px=refine.FINE)


def main():
    p=sites.locate.parser()
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--trial-one-targets',type=Path,required=True)
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    rows,q,stamps=inputs(args)
    out=dict(centers=len(rows)*3,stencils=len(q),signatures=stamps,method=refine.code_id(),
             checker=digest(Path(__file__)),original_checker=digest(Path(first.__file__)))
    if args.full:out['validation']=reassemble(args,rows,q,stamps)
    fixed_json(args.work/('forecast_audit.json' if args.full else 'roster_audit.json'),out)
    print('Same positions',out['centers'],out['stencils'],out.get('validation',''))


if __name__=='__main__':
    main()
