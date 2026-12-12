"""Conditional comparisons for the fixed King's Chamber test. Use the archived tracks only."""
# preserve the covariance reference and reselect the setting separately for every pseudo-target.
from transfer import HERE, np, GRID, argparse, Path, old, sys, save
import hashlib
from scipy.optimize import brentq
from collections import Counter

LOCK=('adjacent','along',.48,'whitened')
CATS=('King','Queen','Subterranean')
def load(replay):
    for name in ('height_plan.sha256','transfer_lock.sha256'):
        for row in (HERE/name).read_text().splitlines():
            h,p=row.split()
            old.verify(HERE/p,h)
    m=old.frozen_manifest()
    for f,h in m['evidence_sha256'].items():old.verify(replay/f,h)
    for day,r in m['dates'].items():old.verify(replay/(day+'.npz'),r['npz_sha256'])
    sys.path.insert(0,str(replay.resolve()))
    import score as lib
    assert tuple(lib.TARGETS)==CATS and len(list(lib.recipes()))==36
    return lib, [lib.Acquisition(day,replay) for day in lib.DATES]

def win(a):
    return np.sum(a[...,None]>a[...,None,:],axis=-1,dtype='int16')

def surface(lib,acq,rec,sl,grid):
    mode,geo,lam,weight=rec
    b=acq.banks[mode]
    whiten=weight=='whitened'
    y=b.yw if whiten else b.y
    out=[]
    for i in range(sl.start,sl.stop):
        h=lib.center(np.exp(1j*b.geometry[geo][:,i,None]*grid/lam))
        if whiten:h=lib.whiten(h,b.chol)
        out.append(lib.statistic(h,y[:,i,None]))
    return np.stack(out,axis=1)

def train(w,s):
    result=[]
    for j in range(s.shape[2]):
        others=np.delete(s,j,2)
        med=np.median(others,axis=-1)
        mad=np.median(abs(others-med[:,:,None]),axis=-1)
        margin=(s[:,:,j]-med)/np.maximum(mad,1e-15)
        ranks=w[:,:,j]
        margin[ranks!=ranks.max(0)]=-np.inf
        result.append(np.argmax(margin,axis=0))
    return np.stack(result,axis=1)

def count(lib,data,layout):
    base=33*CATS.index(layout)
    sl=slice(base,base+33)
    recs=list(lib.recipes())
    locked=recs.index(LOCK)
    outcomes=[]
    ties=[]
    before=[]
    ix=np.where(GRID==43)[0].item()
    for day,acq in zip(lib.DATES,data):
        print(layout,day,flush=True)
        s=np.stack([surface(lib,acq,r,sl,GRID) for r in recs])
        wins=win(s)
        power=win(acq.power[sl])
        rms=np.stack([win(acq.banks[r[0]].rms[sl]) for r in recs])
        assert np.isfinite(s).all()
        ties.append(int(np.sum(np.diff(np.sort(s,axis=-1),axis=-1)==0)))
        passes=(wins>=31)&(wins>power[None,None,:])&(wins>rms[:,None,:])
        outcomes.append(passes)
        if day==lib.DATES[0]:
            selected=train(wins,s)
            before=selected[ix,:].tolist()
            if layout=='King':
                assert selected[ix,0]==locked
                reference=[acq.positions(recipe,layout)[0] for recipe in recs]
                np.testing.assert_allclose(s[:,ix,:],np.array(reference),rtol=2e-10,atol=1e-12)
    cubes=np.stack(outcomes)
    chosen=np.take_along_axis(cubes,selected[None,None,:,:],axis=1)[:,0]
    def summarize(ok):
        def tally(x):
            matches=[]
            for hi,j in zip(*np.where(x)):
                matches.append([int(j),float(GRID[hi]),int(selected[hi,j]),np.where(cubes[:, :, hi, j].all(axis=0))[0].tolist()])
            return dict(hits=int(x.sum()),n_earlier_grid=int(x[np.abs(GRID)<=44].sum()),
                distinct_points=int(np.any(x,axis=0).sum()),at_actual_center=GRID[x[:,0]],
                at43_points=np.where(x[ix])[0],matches=matches)
        return {label:tally(f) for label,f in ok.items()}
    def outcomes_for(y):
        return summarize(dict(transfer=y[1]&y[2],all_three=y.all(axis=0)))
    return dict(n_center_label_pairs=len(GRID)*33,rank_ties=ties,
        at43_chosen=before,selection_counts=dict(Counter(map(int,selected.ravel()))),
        selected=outcomes_for(chosen),fixed=outcomes_for(cubes[:,locked]),
        any_one_recipe=summarize(dict(transfer=(cubes[1]&cubes[2]).any(axis=0),all_three=cubes.all(axis=0).any(axis=0))))

def exact(lib,data):
    plan=old.read(HERE/'height_plan.json')
    r=np.array([plan['wall_base_inches'],plan['floor_inches'],plan['soffit_inches']])*plan['inch_m']
    low,high=r[1]+np.array([-1,1])*plan['floor_allowance_in']*plan['inch_m']
    a=np.array([low,high,43,r[1].mean(),r[2].mean(),r[1:].mean()])
    grid=np.unique(np.r_[np.arange(20500,24501,dtype=np.int64)*.002,r.ravel(),a])
    def margins(t):
        y=np.array(t).reshape(-1)
        out=[]
        for acq in data:
            b=acq.banks[LOCK[0]]
            cut=max(31,int(win(b.rms[:33])[0])+1,int(win(acq.power[:33])[0])+1)
            assert cut<=32
            if len(y)==1:
                s=b.match(LOCK[1],LOCK[2],LOCK[3],np.arange(33),float(y[0]))[None,:]
            else:
                s=np.vstack([surface(lib,acq,LOCK,slice(0,33),block) for block in np.array_split(y,max(1,int(np.ceil(len(y)/200))))])
            delta=s[:,0]-np.sort(s[:,1:],axis=1)[:,cut-1]
            out.append((delta,win(s)[:,0],s[:,0]))
        return np.stack(out)
    m=margins(grid)
    def regions(which):
        delta=m[which,0,:].min(axis=0)
        ok=delta>0
        breaks=[]
        for i in np.where(np.diff(ok))[0]:
            fun=lambda h: float(margins(h)[which,0,0].min())
            breaks.append(brentq(fun,grid[i],grid[i+1],xtol=2e-10))
        if ok[0]:breaks.insert(0,grid[0])
        if ok[-1]:breaks.append(grid[-1])
        ranges=np.asarray(breaks).reshape(-1,2)
        def fraction(low,high):
            return float(np.maximum(0,np.minimum(high,ranges[:,1])-np.maximum(low,ranges[:,0])).sum()/(high-low))
        return dict(open_intervals_m=ranges,pass_fraction_of_surveyed_floor=fraction(*r[1]),
            fraction_with_allowance=fraction(low,high),fraction_of_soffit=fraction(*r[2]))
    probes=[]
    for h in np.unique(np.r_[a,r.ravel()]):
        delta,w,v=m[:,:,np.searchsorted(grid,h)].T
        probes.append(dict(h=h,wins=w.astype(int),scores=v,margins=delta))
    return dict(actual_ranges_wall_floor_soffit_m=r,wider_floor_m=[low,high],
        check_points=probes,days=list(lib.DATES),mode=LOCK,transfer=regions([1,2]),all_three=regions([0,1,2]),
        rule="Intervals are relative to signed offsets at King's point. Thresholds are strict. Interval ends are interpolated roots of pairwise score comparisons. Scan spacing 0.002 m may miss very narrow windows. Additional digits allow comparisons across passes and do not measure survey precision.")

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--replay',type=Path,default=HERE.parent/'replay')
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--mode',choices=['exact','count','all'],default='all')
    args=p.parse_args()
    lib,data=load(args.replay)
    if args.mode in ('exact','all'):
        out=exact(lib,data)
        save(args.folder/'height_intervals.json',out)
        print('Intervals matching on all dates',out['all_three'])
    if args.mode in ('count','all'):
        out=dict(order=[lib.key(r) for r in lib.recipes()],
           columns=['point index','signed height','setting index picked on September','setting indices passing all dates'],
           note="Each point has 32 comparison points. These deliberately overlapping comparisons are not independent.",
           plan=old.digest(HERE/'height_plan.json'),code=old.digest(Path(__file__)),
           scorer=old.digest(Path(lib.__file__)),layouts={})
        for layout in CATS:
            out['layouts'][layout]=count(lib,data,layout)
            save(args.folder/'height_comparisons.json',out)

